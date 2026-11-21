import { bytesPerVoxel, CELL_SIZE } from '../brick-store';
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
  tiledOrigin,
  unpackSlotEntry,
  type TexelType,
} from './atlas';
import { raycastShader, segmentationResolveShader, type SegMode } from './raycast-shader';
import type { Renderer } from './renderer';

const UNIFORM_ROWS = 13;
const UNIFORM_FLOATS = UNIFORM_ROWS * 4;
const RANGE_FLOATS = 4;
const SEG_VOXEL_BYTES = OVERLAP_DEPTH * 2;
const TIMESTAMP_BYTES = 16;

interface VolumeResource {
  format: VolumeFormat;
  tileDepth: number;
  pool: GPUTexture;
  poolView: GPUTextureView;
  cellTexture: GPUTexture;
  cellView: GPUTextureView;
  rangeTexture: GPUTexture;
  rangeView: GPUTextureView;
  rangeData: Float32Array;
  pageTexture: GPUTexture;
  pageView: GPUTextureView;
  pageData: Int32Array;
  segOccupancy: Uint8Array;
  segAtlas: GPUTexture | null;
  segAtlasView: GPUTextureView | null;
  segSlotCount: number;
  labelBuffer: GPUBuffer;
  labelVersion: number;
}

interface ViewportResource {
  context: GPUCanvasContext;
  uniformBuffer: GPUBuffer;
  uniformData: Float32Array;
  bindGroup: GPUBindGroup | null;
  bindGroupVolumeId: string | null;
  bindGroupSegView: GPUTextureView | null;
  segTarget: SegTarget | null;
  depthTarget: SegTarget | null;
  resolveBindGroup: GPUBindGroup | null;
  resolveBindGroupVolumeId: string | null;
  resolveBindGroupSurface: boolean;
  timing: FrameTiming | null;
}

interface SegTarget {
  texture: GPUTexture;
  view: GPUTextureView;
}

const SCREEN_TARGET_FORMATS = { segTarget: 'rgba32uint', depthTarget: 'rgba16uint' } as const;

interface ResolveStage {
  layout: GPUBindGroupLayout;
  pipeline: GPURenderPipeline;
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
  private outlineResolve!: ResolveStage;
  private surfaceResolve!: ResolveStage;
  private emptySegTexture!: GPUTexture;
  private emptySegView!: GPUTextureView;

  private timestampsSupported = false;

  private readonly layouts = new Map<TexelType, GPUBindGroupLayout>();
  private readonly modules = new Map<string, GPUShaderModule>();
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

    this.outlineResolve = this.createResolveStage(false);
    this.surfaceResolve = this.createResolveStage(true);
  }

  private createResolveStage(surface: boolean): ResolveStage {
    const module = this.device.createShaderModule({ code: segmentationResolveShader(surface) });
    const projected: GPUBindGroupLayoutEntry[] = [1, ...(surface ? [3] : [])].map((binding) => ({
      binding,
      visibility: GPUShaderStage.FRAGMENT,
      texture: { sampleType: 'uint' },
    }));
    const layout = this.device.createBindGroupLayout({
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform' },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          buffer: { type: 'read-only-storage' },
        },
        ...projected,
      ],
    });
    const pipeline = this.device.createRenderPipeline({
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
    return { layout, pipeline };
  }

  private layoutFor(format: VolumeFormat): GPUBindGroupLayout {
    const texelType = poolTexelType(format);
    const existing = this.layouts.get(texelType);
    if (existing) return existing;
    const layout = this.device.createBindGroupLayout({
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform' },
        },
        texture3dEntry(1, poolSampleType(format)),
        texture3dEntry(2, 'uint'),
        {
          binding: 3,
          visibility: GPUShaderStage.FRAGMENT,
          buffer: { type: 'read-only-storage' },
        },
        texture3dEntry(4, 'unfilterable-float'),
        texture3dEntry(5, 'sint'),
        texture3dEntry(6, poolSampleType(format)),
      ],
    });
    this.layouts.set(texelType, layout);
    return layout;
  }

  private moduleFor(format: VolumeFormat, segMode: SegMode): GPUShaderModule {
    const texelType = poolTexelType(format);
    const key = `${texelType}:${segMode}`;
    const existing = this.modules.get(key);
    if (existing) return existing;
    const module = this.device.createShaderModule({ code: raycastShader(texelType, segMode) });
    this.modules.set(key, module);
    return module;
  }

  private pipelineFor(
    format: VolumeFormat,
    blendMode: BlendMode,
    segMode: SegMode,
    debugView: DebugView,
  ): GPURenderPipeline {
    const key = `${poolTexelType(format)}:${blendMode}:${segMode}:${debugView}`;
    const existing = this.pipelines.get(key);
    if (existing) return existing;
    const module = this.moduleFor(format, segMode);
    const targets: GPUColorTargetState[] = [{ format: this.format }];
    if (segMode !== 'hidden') targets.push({ format: SCREEN_TARGET_FORMATS.segTarget });
    if (segMode === 'surface') targets.push({ format: SCREEN_TARGET_FORMATS.depthTarget });
    const pipeline = this.device.createRenderPipeline({
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.layoutFor(format)] }),
      vertex: { module, entryPoint: 'vs' },
      fragment: {
        module,
        entryPoint: 'fs',
        constants: { BLEND_MODE: blendMode, DEBUG_VIEW: debugView },
        targets,
      },
      primitive: { topology: 'triangle-list' },
    });
    this.pipelines.set(key, pipeline);
    return pipeline;
  }

  onVolumeCreated(volume: Volume): void {
    const [nbx, nby, nbz] = volume.store.bricksPerAxis;
    const { brickCount } = volume.store;
    const [dx, dy, dz] = volume.geometry.dims;
    const maxDimension = this.device.limits.maxTextureDimension3D;
    const { tiles, tileDepth } = depthTiling(
      volume.geometry.dims,
      volume.store.brickSize,
      maxDimension,
    );
    if (dy > maxDimension || tiles * dx > maxDimension) {
      throw new Error(
        `Volume ${dx}×${dy}×${dz} exceeds the device's 3D texture limit of ${maxDimension} even with its depth folded into ${tiles} tiles.`,
      );
    }
    const depth = Math.min(tileDepth, dz);
    const pool = this.device.createTexture({
      size: { width: dx * tiles, height: dy, depthOrArrayLayers: depth },
      dimension: '3d',
      format: poolTextureFormat(volume.format),
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const cellTexture = this.device.createTexture({
      size: {
        width: Math.ceil(dx / CELL_SIZE) * tiles,
        height: Math.ceil(dy / CELL_SIZE),
        depthOrArrayLayers: Math.ceil(depth / CELL_SIZE),
      },
      dimension: '3d',
      format: cellTextureFormat(volume.format),
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const rangeTexture = this.device.createTexture({
      size: { width: nbx, height: nby, depthOrArrayLayers: nbz },
      dimension: '3d',
      format: 'rgba32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const pageTexture = this.device.createTexture({
      size: { width: nbx, height: nby, depthOrArrayLayers: nbz },
      dimension: '3d',
      format: 'r32sint',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.volumes.set(volume.id, {
      format: volume.format,
      tileDepth,
      pool,
      poolView: pool.createView(),
      cellTexture,
      cellView: cellTexture.createView(),
      rangeTexture,
      rangeView: rangeTexture.createView(),
      rangeData: new Float32Array(brickCount * RANGE_FLOATS),
      pageTexture,
      pageView: pageTexture.createView(),
      pageData: new Int32Array(brickCount),
      segOccupancy: new Uint8Array(brickCount),
      segAtlas: null,
      segAtlasView: null,
      segSlotCount: 0,
      labelBuffer: this.device.createBuffer({
        size: volume.segmentation.labelTable.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      }),
      labelVersion: -1,
    });
  }

  onVolumeDestroyed(id: string): void {
    const resource = this.volumes.get(id);
    if (!resource) return;
    releaseVolumeResource(resource);
    this.volumes.delete(id);
    for (const viewport of this.viewports.values()) {
      if (viewport.bindGroupVolumeId === id) {
        viewport.bindGroup = null;
        viewport.bindGroupVolumeId = null;
        viewport.bindGroupSegView = null;
      }
      if (viewport.resolveBindGroupVolumeId === id) {
        viewport.resolveBindGroup = null;
        viewport.resolveBindGroupVolumeId = null;
      }
    }
  }

  uploadBands(volume: Volume, bands: number[]): void {
    const resource = this.volumes.get(volume.id);
    if (!resource) return;
    const [nbx, nby] = volume.store.bricksPerAxis;
    const texelBytes = bytesPerVoxel(volume.format);
    const [dx, dy] = volume.geometry.dims;
    const cellWidth = Math.ceil(dx / CELL_SIZE);
    for (const bz of bands) {
      const band = volume.store.readBand(bz);
      for (let s = 0; s < band.slices.length; s++) {
        this.device.queue.writeTexture(
          {
            texture: resource.pool,
            origin: tiledOrigin([0, 0, band.z + s], resource.tileDepth, dx),
          },
          band.slices[s]!,
          { bytesPerRow: dx * texelBytes, rowsPerImage: dy },
          { width: dx, height: dy, depthOrArrayLayers: 1 },
        );
      }
      const [cx, cy, cz] = band.cellGrid;
      this.device.queue.writeTexture(
        {
          texture: resource.cellTexture,
          origin: tiledOrigin(
            [0, 0, band.z / CELL_SIZE],
            resource.tileDepth / CELL_SIZE,
            cellWidth,
          ),
        },
        band.cellRanges,
        { bytesPerRow: cx * texelBytes * 2, rowsPerImage: cy },
        { width: cx, height: cy, depthOrArrayLayers: cz },
      );
      const firstBrick = bz * nbx * nby;
      for (let b = 0; b < nbx * nby; b++) {
        const lo = applyRescale(volume.rescale, band.brickRanges[b * 2]!);
        const hi = applyRescale(volume.rescale, band.brickRanges[b * 2 + 1]!);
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
  }

  uploadSegmentationRegions(volume: Volume, regions: readonly SegmentationDirtyRegion[]): void {
    const resource = this.volumes.get(volume.id);
    if (!resource) return;
    const brickSize = volume.segmentation.brickSize;
    let slotsNeeded = resource.segSlotCount;
    for (const { brick } of regions) {
      if (resource.pageData[brick] === 0) slotsNeeded++;
    }
    this.ensureSegAtlasCapacity(resource, brickSize, slotsNeeded);
    const grid = volume.segmentation.bricksPerAxis;
    const changed: number[] = [];
    for (const region of regions) {
      const index = region.brick;
      const brick = volume.segmentation.readBrick(index);
      const [w, h] = brick.size;
      const [ox, oy, oz] = region.offset;
      let slotEntry = resource.pageData[index]!;
      if (slotEntry === 0) {
        slotEntry = packSlotEntry(slotCoord(resource.segSlotCount++));
        resource.pageData[index] = slotEntry;
        this.writePageTexel(resource, grid, index);
      }
      const slot = unpackSlotEntry(slotEntry);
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
      const occupied = volume.segmentation.brickOccupied(index) ? 1 : 0;
      if (resource.segOccupancy[index] !== occupied) {
        resource.segOccupancy[index] = occupied;
        changed.push(index);
      }
    }
    if (changed.length === 0) return;
    const affected = new Set<number>();
    for (const index of changed) {
      for (const neighbor of brickNeighborhood(grid, index)) affected.add(neighbor);
    }
    for (const index of affected) {
      let dilated = 0;
      for (const neighbor of brickNeighborhood(grid, index)) {
        dilated = Math.max(dilated, resource.segOccupancy[neighbor]!);
      }
      if (resource.rangeData[index * RANGE_FLOATS + 2] !== dilated) {
        resource.rangeData[index * RANGE_FLOATS + 2] = dilated;
        this.writeRangeTexel(resource, grid, index);
      }
    }
  }

  private writeRangeTexel(
    resource: VolumeResource,
    grid: readonly [number, number, number],
    index: number,
  ): void {
    this.device.queue.writeTexture(
      { texture: resource.rangeTexture, origin: brickTexel(grid, index) },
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
      { texture: resource.pageTexture, origin: brickTexel(grid, index) },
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
      bindGroup: null,
      bindGroupVolumeId: null,
      bindGroupSegView: null,
      segTarget: null,
      depthTarget: null,
      resolveBindGroup: null,
      resolveBindGroupVolumeId: null,
      resolveBindGroupSurface: false,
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
    const encoder = this.device.createCommandEncoder();
    let submitted = false;
    const timed: { viewport: Viewport; timing: FrameTiming }[] = [];
    for (const viewport of viewports) {
      const resource = this.viewports.get(viewport.id);
      const volumeResource = this.volumes.get(viewport.volume.id);
      if (!resource || !volumeResource) continue;

      const segmentation = viewport.volume.segmentation;
      if (volumeResource.labelVersion !== segmentation.labelVersion) {
        this.device.queue.writeBuffer(volumeResource.labelBuffer, 0, segmentation.labelTable);
        volumeResource.labelVersion = segmentation.labelVersion;
      }

      const segEnabled = viewport.segmentationVisible && volumeResource.segAtlas !== null;
      writeUniforms(resource.uniformData, viewport, volumeResource.tileDepth);
      this.device.queue.writeBuffer(resource.uniformBuffer, 0, resource.uniformData);

      const canvasTexture = resource.context.getCurrentTexture();
      const canvasView = canvasTexture.createView();
      const colorAttachments: GPURenderPassColorAttachment[] = [
        {
          view: canvasView,
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ];
      const surface = segEnabled && viewport.blendMode === BlendMode.Composite;
      const segMode: SegMode = surface ? 'surface' : segEnabled ? 'outline' : 'hidden';
      const segTarget = segEnabled
        ? this.screenTargetFor(resource, 'segTarget', canvasTexture)
        : null;
      const depthTarget = surface
        ? this.screenTargetFor(resource, 'depthTarget', canvasTexture)
        : null;
      for (const target of [segTarget, depthTarget]) {
        if (!target) continue;
        colorAttachments.push({
          view: target.view,
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp: 'clear',
          storeOp: 'store',
        });
      }

      const timing = resource.timing !== null && !resource.timing.pending ? resource.timing : null;
      const pass = encoder.beginRenderPass({
        colorAttachments,
        timestampWrites: timing
          ? {
              querySet: timing.querySet,
              beginningOfPassWriteIndex: 0,
              endOfPassWriteIndex: segEnabled ? undefined : 1,
            }
          : undefined,
      });
      pass.setPipeline(
        this.pipelineFor(volumeResource.format, viewport.blendMode, segMode, viewport.debugView),
      );
      pass.setBindGroup(0, this.bindGroupFor(resource, viewport.volume.id, volumeResource));
      pass.draw(3);
      pass.end();

      if (segTarget) {
        const stage = depthTarget ? this.surfaceResolve : this.outlineResolve;
        if (
          resource.resolveBindGroup === null ||
          resource.resolveBindGroupVolumeId !== viewport.volume.id ||
          resource.resolveBindGroupSurface !== surface
        ) {
          const entries: GPUBindGroupEntry[] = [
            { binding: 0, resource: { buffer: resource.uniformBuffer } },
            { binding: 1, resource: segTarget.view },
            { binding: 2, resource: { buffer: volumeResource.labelBuffer } },
          ];
          if (depthTarget) entries.push({ binding: 3, resource: depthTarget.view });
          resource.resolveBindGroup = this.device.createBindGroup({
            layout: stage.layout,
            entries,
          });
          resource.resolveBindGroupVolumeId = viewport.volume.id;
          resource.resolveBindGroupSurface = surface;
        }
        const resolvePass = encoder.beginRenderPass({
          colorAttachments: [{ view: canvasView, loadOp: 'load', storeOp: 'store' }],
          timestampWrites: timing
            ? { querySet: timing.querySet, endOfPassWriteIndex: 1 }
            : undefined,
        });
        resolvePass.setPipeline(stage.pipeline);
        resolvePass.setBindGroup(0, resource.resolveBindGroup);
        resolvePass.draw(3);
        resolvePass.end();
      }
      if (timing) {
        encoder.resolveQuerySet(timing.querySet, 0, 2, timing.resolveBuffer, 0);
        encoder.copyBufferToBuffer(timing.resolveBuffer, 0, timing.readBuffer, 0, TIMESTAMP_BYTES);
        timing.pending = true;
        timed.push({ viewport, timing });
      }
      submitted = true;
    }
    if (submitted) {
      this.device.queue.submit([encoder.finish()]);
    }
    for (const entry of timed) void readFrameTiming(entry.viewport, entry.timing);
  }

  private bindGroupFor(
    resource: ViewportResource,
    volumeId: string,
    volumeResource: VolumeResource,
  ): GPUBindGroup {
    const segView = volumeResource.segAtlasView ?? this.emptySegView;
    if (
      resource.bindGroup !== null &&
      resource.bindGroupVolumeId === volumeId &&
      resource.bindGroupSegView === segView
    ) {
      return resource.bindGroup;
    }
    resource.bindGroup = this.device.createBindGroup({
      layout: this.layoutFor(volumeResource.format),
      entries: [
        { binding: 0, resource: { buffer: resource.uniformBuffer } },
        { binding: 1, resource: volumeResource.poolView },
        { binding: 2, resource: segView },
        { binding: 3, resource: { buffer: volumeResource.labelBuffer } },
        { binding: 4, resource: volumeResource.rangeView },
        { binding: 5, resource: volumeResource.pageView },
        { binding: 6, resource: volumeResource.cellView },
      ],
    });
    resource.bindGroupVolumeId = volumeId;
    resource.bindGroupSegView = segView;
    return resource.bindGroup;
  }

  private screenTargetFor(
    resource: ViewportResource,
    slot: 'segTarget' | 'depthTarget',
    canvasTexture: GPUTexture,
  ): SegTarget {
    const { width, height } = canvasTexture;
    const current = resource[slot];
    if (current?.texture.width === width && current.texture.height === height) return current;
    current?.texture.destroy();
    const texture = this.device.createTexture({
      size: { width, height },
      format: SCREEN_TARGET_FORMATS[slot],
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    const target = { texture, view: texture.createView() };
    resource[slot] = target;
    resource.resolveBindGroup = null;
    resource.resolveBindGroupVolumeId = null;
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

function releaseVolumeResource(resource: VolumeResource): void {
  resource.pool.destroy();
  resource.cellTexture.destroy();
  resource.rangeTexture.destroy();
  resource.pageTexture.destroy();
  resource.segAtlas?.destroy();
  resource.labelBuffer.destroy();
}

function brickTexel(
  grid: readonly [number, number, number],
  index: number,
): { x: number; y: number; z: number } {
  const [nbx, nby] = grid;
  return {
    x: index % nbx,
    y: Math.floor(index / nbx) % nby,
    z: Math.floor(index / (nbx * nby)),
  };
}

function brickNeighborhood(grid: readonly [number, number, number], index: number): number[] {
  const [nbx, nby, nbz] = grid;
  const { x: bx, y: by, z: bz } = brickTexel(grid, index);
  const out: number[] = [];
  for (let z = Math.max(0, bz - 1); z <= Math.min(nbz - 1, bz + 1); z++) {
    for (let y = Math.max(0, by - 1); y <= Math.min(nby - 1, by + 1); y++) {
      for (let x = Math.max(0, bx - 1); x <= Math.min(nbx - 1, bx + 1); x++) {
        out.push(x + y * nbx + z * nbx * nby);
      }
    }
  }
  return out;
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

function writeUniforms(arr: Float32Array, viewport: Viewport, tileDepth: number): void {
  const { camera, canvas, slabThickness, windowLevel } = viewport;
  const { geometry, store, rescale } = viewport.volume;
  const { direction, origin, spacing, dims } = geometry;
  const { right, trueUp, normal } = camera.basis();
  const halfHeight = camera.zoom;
  const halfWidth = camera.zoom * (canvas.width / canvas.height);
  const sampleCount = Math.max(1, Math.ceil(slabThickness * voxelsPerWorldUnit(geometry, normal)));
  const worldPerPixel = (2 * halfHeight) / canvas.height;
  const pixelVoxels = worldPerPixel * voxelsPerWorldUnit(geometry, right);
  const cellsPerAxis = dims.map((dim) => Math.ceil(dim / CELL_SIZE));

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
    [cellsPerAxis, CELL_SIZE],
    [[tileDepth, 0, 0], 0],
  ];
  rows.forEach(([xyz, w], row) => arr.set([...xyz, w], row * 4));
}
