import { type BandRegion, brickCoord, bytesPerVoxel, CELL_SIZE } from '../brick-store';
import { BlendMode } from '../blend';
import type { VolumeFormat, VolumeGeometry } from '../geometry';
import { dot, type Vec3 } from '../math';
import { OVERLAP_DEPTH, type SegmentationDirtyRegion } from '../segmentation';
import type { DebugView, Viewport } from '../viewport';
import { applyRescale, type Volume } from '../volume';
import {
  atlasSide,
  cellTextureFormat,
  depthTiling,
  MAX_SLOTS_PER_AXIS,
  packSlotEntry,
  poolSampleType,
  poolTexelType,
  poolTextureFormat,
  slotCoord,
  type SlotCoord,
  tiledOrigin,
  type DepthTiling,
  unpackSlotEntry,
  type TexelType,
} from './atlas';
import { imageShader, labelShader, segmentationResolveShader } from './raycast-shader';
import type { Renderer } from './renderer';

const UNIFORM_ROWS = 15;
const UNIFORM_FLOATS = UNIFORM_ROWS * 4;
const RANGE_FLOATS = 4;
const SEG_VOXEL_BYTES = OVERLAP_DEPTH * 2;
const TIMESTAMP_BYTES = 16;

interface VolumeResource {
  format: VolumeFormat;
  tiling: DepthTiling;
  pool: GPUTexture;
  poolView: GPUTextureView;
  cellTexture: GPUTexture;
  cellView: GPUTextureView;
  coarseTexture: GPUTexture;
  coarseView: GPUTextureView;
  rangeTexture: GPUTexture;
  rangeView: GPUTextureView;
  rangeData: Float32Array;
  pageTexture: GPUTexture;
  pageView: GPUTextureView;
  pageData: Int32Array;
  segAtlas: GPUTexture | null;
  segAtlasView: GPUTextureView | null;
  segSlotCount: number;
  paintedLow: [number, number, number];
  paintedHigh: [number, number, number];
  labelBuffer: GPUBuffer;
  labelVersion: number;
}

type BindGroupRole = 'image' | 'label' | 'resolve';

interface CachedBindGroup {
  readonly layout: GPUBindGroupLayout;
  readonly entries: readonly GPUBindGroupEntry[];
  readonly group: GPUBindGroup;
}

interface ViewportResource {
  context: GPUCanvasContext;
  uniformBuffer: GPUBuffer;
  uniformData: Float32Array;
  bindGroups: Map<BindGroupRole, CachedBindGroup>;
  segTarget: ScreenTarget | null;
  depthTarget: ScreenTarget | null;
  timing: FrameTiming | null;
}

interface ScreenTarget {
  texture: GPUTexture;
  view: GPUTextureView;
}

const SCREEN_TARGETS = {
  segTarget: { format: 'rgba32uint', resolveBinding: 1 },
  depthTarget: { format: 'rgba16uint', resolveBinding: 3 },
} as const;

type ScreenTargetSlot = keyof typeof SCREEN_TARGETS;

interface OverlayStage {
  targetSlots: readonly ScreenTargetSlot[];
  layout: GPUBindGroupLayout;
  labelPipeline: GPURenderPipeline;
  resolvePipeline: GPURenderPipeline;
}

interface Frame {
  viewport: Viewport;
  resource: ViewportResource;
  volumeResource: VolumeResource;
}

interface FrameTiming {
  querySet: GPUQuerySet;
  resolveBuffer: GPUBuffer;
  readBuffer: GPUBuffer;
  pending: boolean;
}

export class GPURenderer implements Renderer {
  private device!: GPUDevice;
  private format!: GPUTextureFormat;
  private outlineOverlay!: OverlayStage;
  private surfaceOverlay!: OverlayStage;
  private labelLayout!: GPUBindGroupLayout;
  private volumeSampler!: GPUSampler;
  private emptySegTexture!: GPUTexture;
  private emptySegView!: GPUTextureView;

  private timestampsSupported = false;

  private readonly layouts = new Map<TexelType, GPUBindGroupLayout>();
  private readonly modules = new Map<TexelType, GPUShaderModule>();
  private readonly pipelines = new Map<string, GPURenderPipeline>();
  private readonly volumes = new Map<string, VolumeResource>();
  private readonly viewports = new Map<string, ViewportResource>();

  async initialize(): Promise<void> {
    if (!navigator.gpu) {
      throw new Error('WebGPU is not available in this browser.');
    }
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      throw new Error('No WebGPU adapter found.');
    }
    this.timestampsSupported = adapter.features.has('timestamp-query');
    this.device = await adapter.requestDevice({
      requiredFeatures: this.timestampsSupported ? ['timestamp-query'] : [],
      requiredLimits: {
        maxBufferSize: adapter.limits.maxBufferSize,
        maxTextureDimension3D: adapter.limits.maxTextureDimension3D,
        maxTextureDimension2D: adapter.limits.maxTextureDimension2D,
        maxTextureArrayLayers: adapter.limits.maxTextureArrayLayers,
      },
    });
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.emptySegTexture = this.device.createTexture({
      size: { width: 1, height: 1, depthOrArrayLayers: 1 },
      dimension: '3d',
      format: 'rgba16uint',
      usage: GPUTextureUsage.TEXTURE_BINDING,
    });
    this.emptySegView = this.emptySegTexture.createView();

    this.volumeSampler = this.device.createSampler();
    this.labelLayout = this.device.createBindGroupLayout({
      entries: [
        uniformEntry(),
        texture3dEntry(1, 'uint'),
        labelTableEntry(),
        texture3dEntry(3, 'unfilterable-float'),
        texture3dEntry(4, 'sint'),
      ],
    });
    this.outlineOverlay = this.createOverlayStage(false);
    this.surfaceOverlay = this.createOverlayStage(true);
  }

  private createOverlayStage(surface: boolean): OverlayStage {
    const targetSlots: ScreenTargetSlot[] = surface ? ['segTarget', 'depthTarget'] : ['segTarget'];
    const labelModule = this.device.createShaderModule({ code: labelShader(surface) });
    const labelPipeline = this.device.createRenderPipeline({
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.labelLayout] }),
      vertex: { module: labelModule, entryPoint: 'vs' },
      fragment: {
        module: labelModule,
        entryPoint: 'fs',
        targets: targetSlots.map((slot) => ({ format: SCREEN_TARGETS[slot].format })),
      },
      primitive: { topology: 'triangle-list' },
    });
    const module = this.device.createShaderModule({ code: segmentationResolveShader(surface) });
    const projected = targetSlots.map(
      (slot): GPUBindGroupLayoutEntry => ({
        binding: SCREEN_TARGETS[slot].resolveBinding,
        visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType: 'uint' },
      }),
    );
    const layout = this.device.createBindGroupLayout({
      entries: [uniformEntry(), labelTableEntry(), ...projected],
    });
    const resolvePipeline = this.device.createRenderPipeline({
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      vertex: { module, entryPoint: 'vs' },
      fragment: {
        module,
        entryPoint: 'fs',
        targets: [
          {
            format: this.format,
            blend: {
              color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
              alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
            },
          },
        ],
      },
      primitive: { topology: 'triangle-list' },
    });
    return { targetSlots, layout, labelPipeline, resolvePipeline };
  }

  private layoutFor(format: VolumeFormat): GPUBindGroupLayout {
    return getOrCreate(this.layouts, poolTexelType(format), () =>
      this.device.createBindGroupLayout({
        entries: [
          uniformEntry(),
          {
            binding: 1,
            visibility: GPUShaderStage.FRAGMENT,
            texture: { sampleType: poolSampleType(format), viewDimension: '2d-array' },
          },
          { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'non-filtering' } },
          texture3dEntry(3, 'unfilterable-float'),
          texture3dEntry(4, poolSampleType(format)),
        ],
      }),
    );
  }

  private moduleFor(format: VolumeFormat): GPUShaderModule {
    const texelType = poolTexelType(format);
    return getOrCreate(this.modules, texelType, () =>
      this.device.createShaderModule({ code: imageShader(texelType) }),
    );
  }

  private pipelineFor(
    format: VolumeFormat,
    blendMode: BlendMode,
    debugView: DebugView,
    tiled: boolean,
  ): GPURenderPipeline {
    const key = `${poolTexelType(format)}:${blendMode}:${debugView}:${tiled}`;
    return getOrCreate(this.pipelines, key, () => {
      const module = this.moduleFor(format);
      return this.device.createRenderPipeline({
        layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.layoutFor(format)] }),
        vertex: { module, entryPoint: 'vs' },
        fragment: {
          module,
          entryPoint: 'fs',
          constants: { BLEND_MODE: blendMode, DEBUG_VIEW: debugView, TILED: tiled ? 1 : 0 },
          targets: [{ format: this.format }],
        },
        primitive: { topology: 'triangle-list' },
      });
    });
  }

  onVolumeCreated(volume: Volume): void {
    const { brickCount, brickSize, coarseCellSize } = volume.store;
    const [dx, dy, dz] = volume.geometry.dims;
    const tiling = depthTiling(
      volume.geometry.dims,
      brickSize,
      this.device.limits.maxTextureArrayLayers,
    );
    const { tiles, tileDepth } = tiling;
    this.assertFitsDevice(volume.geometry.dims, tiles);
    const depth = Math.min(tileDepth, dz);
    const pool = this.device.createTexture({
      size: { width: dx * tiles, height: dy, depthOrArrayLayers: depth },
      format: poolTextureFormat(volume.format),
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const [cellTexture, coarseTexture] = [CELL_SIZE, coarseCellSize].map((size) =>
      this.device.createTexture({
        size: {
          width: Math.ceil(dx / size) * tiles,
          height: Math.ceil(dy / size),
          depthOrArrayLayers: Math.ceil(depth / size),
        },
        dimension: '3d',
        format: cellTextureFormat(volume.format),
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      }),
    ) as [GPUTexture, GPUTexture];
    const rangeTexture = this.createBrickGridTexture(volume.store.bricksPerAxis, 'rgba32float');
    const pageTexture = this.createBrickGridTexture(volume.store.bricksPerAxis, 'r32sint');
    this.volumes.set(volume.id, {
      format: volume.format,
      tiling,
      pool,
      poolView: pool.createView({ dimension: '2d-array' }),
      cellTexture,
      cellView: cellTexture.createView(),
      coarseTexture,
      coarseView: coarseTexture.createView(),
      rangeTexture,
      rangeView: rangeTexture.createView(),
      rangeData: new Float32Array(brickCount * RANGE_FLOATS),
      pageTexture,
      pageView: pageTexture.createView(),
      pageData: new Int32Array(brickCount),
      segAtlas: null,
      paintedLow: [dx, dy, dz],
      paintedHigh: [-1, -1, -1],
      segAtlasView: null,
      segSlotCount: 0,
      labelBuffer: this.device.createBuffer({
        size: volume.segmentation.labelTable.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      }),
      labelVersion: -1,
    });
  }

  private assertFitsDevice([dx, dy, dz]: Vec3, tiles: number): void {
    const { maxTextureDimension2D, maxTextureDimension3D } = this.device.limits;
    if (dy > maxTextureDimension2D || tiles * dx > maxTextureDimension2D) {
      throw new Error(
        `Volume ${dx}×${dy}×${dz} exceeds the device's texture limit of ${maxTextureDimension2D} even with its depth folded into ${tiles} tiles.`,
      );
    }
    const cellWidth = Math.ceil(dx / CELL_SIZE) * tiles;
    if (cellWidth > maxTextureDimension3D) {
      throw new Error(
        `Volume ${dx}×${dy}×${dz} needs a cell-range texture ${cellWidth} wide, over the device's 3D texture limit of ${maxTextureDimension3D}.`,
      );
    }
  }

  private createBrickGridTexture(
    [nbx, nby, nbz]: readonly [number, number, number],
    format: GPUTextureFormat,
  ): GPUTexture {
    return this.device.createTexture({
      size: { width: nbx, height: nby, depthOrArrayLayers: nbz },
      dimension: '3d',
      format,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
  }

  onVolumeDestroyed(id: string): void {
    const resource = this.volumes.get(id);
    if (!resource) return;
    releaseVolumeResource(resource);
    this.volumes.delete(id);
  }

  uploadBand(volume: Volume, bz: number): void {
    const resource = this.volumes.get(volume.id);
    if (!resource) return;
    const band = volume.store.readBand(bz);
    this.writeBandSlices(resource, volume, band);
    this.writeBandCellRanges(resource, volume, band);
    this.writeBandBrickRanges(resource, volume, bz, band.brickRanges);
  }

  private writeBandSlices(resource: VolumeResource, volume: Volume, band: BandRegion): void {
    const texelBytes = bytesPerVoxel(volume.format);
    const [dx, dy] = volume.geometry.dims;
    for (let s = 0; s < band.slices.length; s++) {
      this.device.queue.writeTexture(
        {
          texture: resource.pool,
          origin: tiledOrigin([0, 0, band.z + s], resource.tiling.tileDepth, dx),
        },
        band.slices[s]!,
        { bytesPerRow: dx * texelBytes, rowsPerImage: dy },
        { width: dx, height: dy, depthOrArrayLayers: 1 },
      );
    }
  }

  private writeBandCellRanges(resource: VolumeResource, volume: Volume, band: BandRegion): void {
    const texelBytes = bytesPerVoxel(volume.format);
    const [dx] = volume.geometry.dims;
    const rangeLevels = [
      [resource.cellTexture, CELL_SIZE, band.cellGrid, band.cellRanges],
      [resource.coarseTexture, volume.store.coarseCellSize, band.coarseGrid, band.coarseRanges],
    ] as const;
    for (const [texture, size, [cx, cy, cz], ranges] of rangeLevels) {
      this.device.queue.writeTexture(
        {
          texture,
          origin: tiledOrigin(
            [0, 0, band.z / size],
            resource.tiling.tileDepth / size,
            Math.ceil(dx / size),
          ),
        },
        ranges,
        { bytesPerRow: cx * texelBytes * 2, rowsPerImage: cy },
        { width: cx, height: cy, depthOrArrayLayers: cz },
      );
    }
  }

  private writeBandBrickRanges(
    resource: VolumeResource,
    volume: Volume,
    bz: number,
    brickRanges: Float64Array,
  ): void {
    const [nbx, nby] = volume.store.bricksPerAxis;
    const firstBrick = bz * nbx * nby;
    for (let b = 0; b < nbx * nby; b++) {
      const lo = applyRescale(volume.rescale, brickRanges[b * 2]!);
      const hi = applyRescale(volume.rescale, brickRanges[b * 2 + 1]!);
      const texel = (firstBrick + b) * RANGE_FLOATS;
      resource.rangeData[texel] = Math.min(lo, hi);
      resource.rangeData[texel + 1] = Math.max(lo, hi);
      resource.rangeData[texel + 3] = 1;
    }
    this.device.queue.writeTexture(
      { texture: resource.rangeTexture, origin: { x: 0, y: 0, z: bz } },
      resource.rangeData,
      {
        offset: firstBrick * RANGE_FLOATS * 4,
        bytesPerRow: nbx * RANGE_FLOATS * 4,
        rowsPerImage: nby,
      },
      { width: nbx, height: nby, depthOrArrayLayers: 1 },
    );
  }

  uploadSegmentationRegions(volume: Volume, regions: readonly SegmentationDirtyRegion[]): void {
    const resource = this.volumes.get(volume.id);
    if (!resource) return;
    const brickSize = volume.segmentation.brickSize;
    const unmapped = regions.filter(({ brick }) => resource.pageData[brick] === 0);
    this.ensureSegAtlasCapacity(resource, brickSize, resource.segSlotCount + unmapped.length);
    const grid = volume.segmentation.bricksPerAxis;
    for (const region of regions) {
      const index = region.brick;
      const brick = volume.segmentation.readBrick(index);
      const [w, h] = brick.size;
      const [ox, oy, oz] = region.offset;
      growPaintedBounds(resource, brick.origin, region);
      const slot = this.segSlotOf(resource, grid, index);
      this.device.queue.writeTexture(
        {
          texture: resource.segAtlas!,
          origin: {
            x: slot.x * brickSize + ox,
            y: slot.y * brickSize + oy,
            z: slot.z * brickSize + oz,
          },
        },
        brick.data,
        {
          offset: (ox + (oy + oz * h) * w) * SEG_VOXEL_BYTES,
          bytesPerRow: w * SEG_VOXEL_BYTES,
          rowsPerImage: h,
        },
        { width: region.size[0], height: region.size[1], depthOrArrayLayers: region.size[2] },
      );
      this.syncBrickOccupancy(resource, grid, index, volume.segmentation.brickOccupied(index));
    }
  }

  private syncBrickOccupancy(
    resource: VolumeResource,
    grid: readonly [number, number, number],
    index: number,
    isOccupied: boolean,
  ): void {
    const occupied = isOccupied ? 1 : 0;
    const texel = index * RANGE_FLOATS + 2;
    if (resource.rangeData[texel] === occupied) return;
    resource.rangeData[texel] = occupied;
    this.writeRangeTexel(resource, grid, index);
  }

  private segSlotOf(
    resource: VolumeResource,
    grid: readonly [number, number, number],
    index: number,
  ): SlotCoord {
    if (resource.pageData[index] === 0) {
      resource.pageData[index] = packSlotEntry(slotCoord(resource.segSlotCount++));
      this.writePageTexel(resource, grid, index);
    }
    return unpackSlotEntry(resource.pageData[index]!);
  }

  private writeRangeTexel(
    resource: VolumeResource,
    grid: readonly [number, number, number],
    index: number,
  ): void {
    this.device.queue.writeTexture(
      { texture: resource.rangeTexture, origin: [...brickCoord(grid, index)] },
      resource.rangeData,
      { offset: index * RANGE_FLOATS * 4, bytesPerRow: RANGE_FLOATS * 4, rowsPerImage: 1 },
      { width: 1, height: 1, depthOrArrayLayers: 1 },
    );
  }

  private writePageTexel(
    resource: VolumeResource,
    grid: readonly [number, number, number],
    index: number,
  ): void {
    this.device.queue.writeTexture(
      { texture: resource.pageTexture, origin: [...brickCoord(grid, index)] },
      resource.pageData,
      { offset: index * 4, bytesPerRow: 4, rowsPerImage: 1 },
      { width: 1, height: 1, depthOrArrayLayers: 1 },
    );
  }

  private ensureSegAtlasCapacity(
    resource: VolumeResource,
    brickSize: number,
    slotsNeeded: number,
  ): void {
    const currentSide = resource.segAtlas ? resource.segAtlas.width / brickSize : 0;
    if (slotsNeeded <= currentSide ** 3) return;
    const maxSide = Math.min(
      MAX_SLOTS_PER_AXIS,
      Math.floor(this.device.limits.maxTextureDimension3D / brickSize),
    );
    const side = atlasSide(slotsNeeded);
    if (side > maxSide) {
      throw new Error(
        `Segmentation atlas cannot hold ${slotsNeeded} bricks (max ${maxSide ** 3}).`,
      );
    }
    const atlas = this.device.createTexture({
      size: {
        width: side * brickSize,
        height: side * brickSize,
        depthOrArrayLayers: side * brickSize,
      },
      dimension: '3d',
      format: 'rgba16uint',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC,
    });
    if (resource.segAtlas) {
      const encoder = this.device.createCommandEncoder();
      encoder.copyTextureToTexture(
        { texture: resource.segAtlas },
        { texture: atlas },
        {
          width: resource.segAtlas.width,
          height: resource.segAtlas.height,
          depthOrArrayLayers: resource.segAtlas.depthOrArrayLayers,
        },
      );
      this.device.queue.submit([encoder.finish()]);
      resource.segAtlas.destroy();
    }
    resource.segAtlas = atlas;
    resource.segAtlasView = atlas.createView();
  }

  registerViewport(viewport: Viewport): void {
    const context = viewport.canvas.getContext('webgpu');
    if (!context) {
      throw new Error('Could not acquire a WebGPU canvas context.');
    }
    context.configure({ device: this.device, format: this.format, alphaMode: 'opaque' });
    this.viewports.set(viewport.id, {
      context,
      uniformBuffer: this.device.createBuffer({
        size: UNIFORM_FLOATS * 4,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      }),
      uniformData: new Float32Array(UNIFORM_FLOATS),
      bindGroups: new Map(),
      segTarget: null,
      depthTarget: null,
      timing: this.timestampsSupported ? this.createFrameTiming() : null,
    });
  }

  private createFrameTiming(): FrameTiming {
    return {
      querySet: this.device.createQuerySet({ type: 'timestamp', count: 2 }),
      resolveBuffer: this.device.createBuffer({
        size: TIMESTAMP_BYTES,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      }),
      readBuffer: this.device.createBuffer({
        size: TIMESTAMP_BYTES,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      }),
      pending: false,
    };
  }

  resizeViewport(_viewport: Viewport): void {}

  destroyViewport(id: string): void {
    const resource = this.viewports.get(id);
    if (!resource) return;
    resource.context.unconfigure();
    resource.uniformBuffer.destroy();
    resource.segTarget?.texture.destroy();
    resource.depthTarget?.texture.destroy();
    if (resource.timing) {
      resource.timing.querySet.destroy();
      resource.timing.resolveBuffer.destroy();
      resource.timing.readBuffer.destroy();
    }
    this.viewports.delete(id);
  }

  render(viewports: readonly Viewport[]): void {
    const frames = viewports.flatMap((viewport): Frame[] => {
      const resource = this.viewports.get(viewport.id);
      const volumeResource = this.volumes.get(viewport.volume.id);
      return resource && volumeResource ? [{ viewport, resource, volumeResource }] : [];
    });
    if (frames.length === 0) return;
    const encoder = this.device.createCommandEncoder();
    const timed: { viewport: Viewport; timing: FrameTiming }[] = [];
    for (const frame of frames) {
      const timing = this.encodeFrame(encoder, frame);
      if (timing) timed.push({ viewport: frame.viewport, timing });
    }
    this.device.queue.submit([encoder.finish()]);
    for (const { viewport, timing } of timed) void readFrameTiming(viewport, timing);
  }

  private encodeFrame(encoder: GPUCommandEncoder, frame: Frame): FrameTiming | null {
    const { viewport, resource, volumeResource } = frame;
    const { segmentation } = viewport.volume;
    if (volumeResource.labelVersion !== segmentation.labelVersion) {
      this.device.queue.writeBuffer(volumeResource.labelBuffer, 0, segmentation.labelTable);
      volumeResource.labelVersion = segmentation.labelVersion;
    }
    writeUniforms(resource.uniformData, viewport, volumeResource);
    this.device.queue.writeBuffer(resource.uniformBuffer, 0, resource.uniformData);

    const canvasTexture = resource.context.getCurrentTexture();
    const canvasView = canvasTexture.createView();
    const timing = resource.timing !== null && !resource.timing.pending ? resource.timing : null;
    const overlaid = viewport.segmentationVisible && volumeResource.segAtlas !== null;
    const gateView = gatesOnCells(viewport.blendMode)
      ? volumeResource.cellView
      : volumeResource.coarseView;
    drawFullscreen(
      encoder,
      {
        colorAttachments: [clearing(canvasView, 1)],
        timestampWrites: timestampWrites(timing, {
          beginningOfPassWriteIndex: 0,
          endOfPassWriteIndex: overlaid ? undefined : 1,
        }),
      },
      this.pipelineFor(
        volumeResource.format,
        viewport.blendMode,
        viewport.debugView,
        volumeResource.tiling.tiles > 1,
      ),
      this.bindGroupFor(resource, 'image', this.layoutFor(volumeResource.format), [
        { binding: 0, resource: { buffer: resource.uniformBuffer } },
        { binding: 1, resource: volumeResource.poolView },
        { binding: 2, resource: this.volumeSampler },
        { binding: 3, resource: volumeResource.rangeView },
        { binding: 4, resource: gateView },
      ]),
    );
    if (overlaid) this.encodeOverlay(encoder, frame, canvasTexture, canvasView, timing);
    if (timing) {
      encoder.resolveQuerySet(timing.querySet, 0, 2, timing.resolveBuffer, 0);
      encoder.copyBufferToBuffer(timing.resolveBuffer, 0, timing.readBuffer, 0, TIMESTAMP_BYTES);
      timing.pending = true;
    }
    return timing;
  }

  private encodeOverlay(
    encoder: GPUCommandEncoder,
    { viewport, resource, volumeResource }: Frame,
    canvasTexture: GPUTexture,
    canvasView: GPUTextureView,
    timing: FrameTiming | null,
  ): void {
    const stage =
      viewport.blendMode === BlendMode.Composite ? this.surfaceOverlay : this.outlineOverlay;
    const targetViews = stage.targetSlots.map(
      (slot) => this.screenTargetFor(resource, slot, canvasTexture).view,
    );
    drawFullscreen(
      encoder,
      { colorAttachments: targetViews.map((view) => clearing(view, 0)) },
      stage.labelPipeline,
      this.bindGroupFor(resource, 'label', this.labelLayout, [
        { binding: 0, resource: { buffer: resource.uniformBuffer } },
        { binding: 1, resource: volumeResource.segAtlasView ?? this.emptySegView },
        { binding: 2, resource: { buffer: volumeResource.labelBuffer } },
        { binding: 3, resource: volumeResource.rangeView },
        { binding: 4, resource: volumeResource.pageView },
      ]),
    );
    drawFullscreen(
      encoder,
      {
        colorAttachments: [{ view: canvasView, loadOp: 'load', storeOp: 'store' }],
        timestampWrites: timestampWrites(timing, { endOfPassWriteIndex: 1 }),
      },
      stage.resolvePipeline,
      this.bindGroupFor(resource, 'resolve', stage.layout, [
        { binding: 0, resource: { buffer: resource.uniformBuffer } },
        { binding: 2, resource: { buffer: volumeResource.labelBuffer } },
        ...stage.targetSlots.map((slot, index) => ({
          binding: SCREEN_TARGETS[slot].resolveBinding,
          resource: targetViews[index]!,
        })),
      ]),
    );
  }

  private bindGroupFor(
    resource: ViewportResource,
    role: BindGroupRole,
    layout: GPUBindGroupLayout,
    entries: GPUBindGroupEntry[],
  ): GPUBindGroup {
    const cached = resource.bindGroups.get(role);
    if (cached?.layout === layout && bindSameObjects(cached.entries, entries)) return cached.group;
    const group = this.device.createBindGroup({ layout, entries });
    resource.bindGroups.set(role, { layout, entries, group });
    return group;
  }

  private screenTargetFor(
    resource: ViewportResource,
    slot: ScreenTargetSlot,
    canvasTexture: GPUTexture,
  ): ScreenTarget {
    const { width, height } = canvasTexture;
    const current = resource[slot];
    if (current?.texture.width === width && current.texture.height === height) return current;
    current?.texture.destroy();
    const texture = this.device.createTexture({
      size: { width, height },
      format: SCREEN_TARGETS[slot].format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    const target = { texture, view: texture.createView() };
    resource[slot] = target;
    return target;
  }

  destroy(): void {
    for (const id of this.viewports.keys()) this.destroyViewport(id);
    for (const resource of this.volumes.values()) releaseVolumeResource(resource);
    this.volumes.clear();
    this.emptySegTexture.destroy();
    this.device.destroy();
  }
}

async function readFrameTiming(viewport: Viewport, timing: FrameTiming): Promise<void> {
  try {
    await timing.readBuffer.mapAsync(GPUMapMode.READ);
    const stamps = new BigUint64Array(timing.readBuffer.getMappedRange());
    viewport.renderTimeMs = Number(stamps[1]! - stamps[0]!) / 1e6;
    timing.readBuffer.unmap();
  } catch {
    return;
  } finally {
    timing.pending = false;
  }
}

function growPaintedBounds(
  resource: VolumeResource,
  brickOrigin: readonly [number, number, number],
  region: SegmentationDirtyRegion,
): void {
  brickOrigin.forEach((brickStart, axis) => {
    const first = brickStart + region.offset[axis]!;
    const last = first + region.size[axis]! - 1;
    resource.paintedLow[axis] = Math.min(resource.paintedLow[axis]!, first);
    resource.paintedHigh[axis] = Math.max(resource.paintedHigh[axis]!, last);
  });
}

function releaseVolumeResource(resource: VolumeResource): void {
  resource.pool.destroy();
  resource.cellTexture.destroy();
  resource.coarseTexture.destroy();
  resource.rangeTexture.destroy();
  resource.pageTexture.destroy();
  resource.segAtlas?.destroy();
  resource.labelBuffer.destroy();
}

function gatesOnCells(blendMode: BlendMode): boolean {
  return blendMode === BlendMode.Composite;
}

function getOrCreate<Key, Value>(cache: Map<Key, Value>, key: Key, create: () => Value): Value {
  const existing = cache.get(key);
  if (existing !== undefined) return existing;
  const created = create();
  cache.set(key, created);
  return created;
}

function boundObject({ resource }: GPUBindGroupEntry): unknown {
  return 'buffer' in resource ? resource.buffer : resource;
}

function bindSameObjects(
  a: readonly GPUBindGroupEntry[],
  b: readonly GPUBindGroupEntry[],
): boolean {
  return (
    a.length === b.length &&
    a.every(
      (entry, index) =>
        entry.binding === b[index]!.binding && boundObject(entry) === boundObject(b[index]!),
    )
  );
}

function clearing(view: GPUTextureView, alpha: number): GPURenderPassColorAttachment {
  return { view, clearValue: { r: 0, g: 0, b: 0, a: alpha }, loadOp: 'clear', storeOp: 'store' };
}

function timestampWrites(
  timing: FrameTiming | null,
  writes: Omit<GPURenderPassTimestampWrites, 'querySet'>,
): GPURenderPassTimestampWrites | undefined {
  return timing ? { querySet: timing.querySet, ...writes } : undefined;
}

function drawFullscreen(
  encoder: GPUCommandEncoder,
  descriptor: GPURenderPassDescriptor,
  pipeline: GPURenderPipeline,
  bindGroup: GPUBindGroup,
): void {
  const pass = encoder.beginRenderPass(descriptor);
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.draw(3);
  pass.end();
}

function uniformEntry(): GPUBindGroupLayoutEntry {
  return {
    binding: 0,
    visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
    buffer: { type: 'uniform' },
  };
}

function labelTableEntry(): GPUBindGroupLayoutEntry {
  return {
    binding: 2,
    visibility: GPUShaderStage.FRAGMENT,
    buffer: { type: 'read-only-storage' },
  };
}

function texture3dEntry(
  binding: number,
  sampleType: GPUTextureSampleType,
): GPUBindGroupLayoutEntry {
  return {
    binding,
    visibility: GPUShaderStage.FRAGMENT,
    texture: { sampleType, viewDimension: '3d' },
  };
}

function voxelsPerWorldUnit({ direction, spacing }: VolumeGeometry, along: Vec3): number {
  return Math.hypot(
    dot(along, direction[0]) / spacing[0],
    dot(along, direction[1]) / spacing[1],
    dot(along, direction[2]) / spacing[2],
  );
}

function writeUniforms(arr: Float32Array, viewport: Viewport, resource: VolumeResource): void {
  const { tiling, paintedLow, paintedHigh } = resource;
  const { camera, canvas, slabThickness, windowLevel } = viewport;
  const { geometry, store, rescale } = viewport.volume;
  const { direction, origin, spacing, dims } = geometry;
  const { right, trueUp, normal } = camera.basis();
  const halfHeight = camera.zoom;
  const halfWidth = camera.zoom * (canvas.width / canvas.height);
  const sampleCount = Math.max(1, Math.ceil(slabThickness * voxelsPerWorldUnit(geometry, normal)));
  const worldPerPixel = (2 * halfHeight) / canvas.height;
  const pixelVoxels = worldPerPixel * voxelsPerWorldUnit(geometry, right);
  const gateSize = gatesOnCells(viewport.blendMode) ? CELL_SIZE : store.coarseCellSize;
  const gateCellsPerAxis = dims.map((dim) => Math.ceil(dim / gateSize));

  const rows: (readonly [xyz: readonly number[], w: number])[] = [
    [right, halfWidth],
    [trueUp, halfHeight],
    [normal, slabThickness],
    [camera.focalPoint, sampleCount],
    [direction[0], windowLevel.center],
    [direction[1], windowLevel.width],
    [direction[2], viewport.segmentationAntialiasing ? 1 : 0],
    [origin, pixelVoxels],
    [spacing, store.brickSize],
    [dims, rescale.slope],
    [store.bricksPerAxis, rescale.intercept],
    [gateCellsPerAxis, gateSize],
    [[tiling.tileDepth, tiling.tiles, 1 / (dims[0] * tiling.tiles)], 1 / dims[1]],
    [paintedLow.map((voxel) => Math.max(voxel - 0.5, 0)), 0],
    [paintedHigh.map((voxel, axis) => Math.min(voxel + 0.5, dims[axis]! - 1)), 0],
  ];
  rows.forEach(([xyz, w], row) => arr.set([...xyz, w], row * 4));
}
