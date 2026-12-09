import { type BrickBounds, brickBounds, brickGridSize } from './brick-store';
import { type VolumeGeometry, worldToIndex } from './geometry';
import type { Vec3 } from './math';

export const OVERLAP_DEPTH = 4;
const SEGMENT_COUNT = 65536;

export interface LabelStyle {
  readonly color: readonly [number, number, number];
  readonly opacity: number;
  readonly visible: boolean;
}

export interface SegmentationBrickRegion {
  readonly origin: readonly [number, number, number];
  readonly size: readonly [number, number, number];
  readonly data: Uint16Array;
}

export interface SegmentationDirtyRegion {
  readonly brick: number;
  readonly offset: readonly [number, number, number];
  readonly size: readonly [number, number, number];
}

type DirtyBox = [
  lowI: number,
  lowJ: number,
  lowK: number,
  highI: number,
  highJ: number,
  highK: number,
];

function hslColor(
  hue: number,
  saturation: number,
  lightness: number,
): readonly [number, number, number] {
  const a = saturation * Math.min(lightness, 1 - lightness);
  const channel = (n: number): number => {
    const k = (n + hue / 30) % 12;
    return lightness - a * Math.max(-1, Math.min(k - 3, 9 - k, 1));
  };
  return [channel(0), channel(8), channel(4)];
}

function defaultStyle(segment: number): LabelStyle {
  return {
    color: hslColor((segment * 137.508) % 360, 0.8, 0.6),
    opacity: 0.2,
    visible: true,
  };
}

function assertSegment(segment: number): void {
  if (!Number.isInteger(segment) || segment < 1 || segment >= SEGMENT_COUNT) {
    throw new Error(`Segment index must be an integer in [1, 65535], got ${segment}.`);
  }
}

function writeLabel(table: Float32Array, segment: number, style: LabelStyle): void {
  table.set(style.visible ? [...style.color, style.opacity] : [0, 0, 0, 0], segment * 4);
}

function buildDefaultLabelTable(): Float32Array {
  const table = new Float32Array(SEGMENT_COUNT * 4);
  for (let segment = 1; segment < SEGMENT_COUNT; segment++) {
    writeLabel(table, segment, defaultStyle(segment));
  }
  return table;
}

function emptySlots([w, h, d]: readonly [number, number, number]): Uint16Array {
  return new Uint16Array(w * h * d * OVERLAP_DEPTH);
}

let sharedDefaultTable: Float32Array | undefined;

function defaultLabelTable(): Float32Array {
  sharedDefaultTable ??= buildDefaultLabelTable();
  return sharedDefaultTable;
}

export class Segmentation {
  readonly geometry: VolumeGeometry;
  readonly brickSize: number;
  readonly bricksPerAxis: readonly [number, number, number];
  readonly labelTable = defaultLabelTable().slice();

  private readonly bricks: (Uint16Array | null)[];
  private readonly styles = new Map<number, LabelStyle>();
  private readonly voxelsPerSegment = new Uint32Array(SEGMENT_COUNT);
  private readonly slotsPerBrick: Uint32Array;
  private readonly dirty = new Map<number, DirtyBox>();
  private lastDirtyBrick = -1;
  private lastDirtyBox: DirtyBox = [0, 0, 0, 0, 0, 0];
  private version = 0;

  constructor(geometry: VolumeGeometry, brickSize: number) {
    this.geometry = geometry;
    this.brickSize = brickSize;
    this.bricksPerAxis = brickGridSize(geometry.dims, brickSize);
    const [nbx, nby, nbz] = this.bricksPerAxis;
    this.bricks = Array.from({ length: nbx * nby * nbz }, () => null);
    this.slotsPerBrick = new Uint32Array(nbx * nby * nbz);
  }

  get labelVersion(): number {
    return this.version;
  }

  getLabelStyle(segment: number): LabelStyle {
    return this.styles.get(segment) ?? defaultStyle(segment);
  }

  setLabelStyle(segment: number, style: LabelStyle): void {
    this.styles.set(segment, style);
    writeLabel(this.labelTable, segment, style);
    this.version++;
  }

  segmentsPresent(): number[] {
    const present: number[] = [];
    for (let segment = 1; segment < SEGMENT_COUNT; segment++) {
      if (this.voxelsPerSegment[segment]! > 0) present.push(segment);
    }
    return present;
  }

  paintSphere(centerWorld: Vec3, radiusMm: number, segment: number): void {
    assertSegment(segment);
    const [dx, dy, dz] = this.geometry.dims;
    const [sx, sy, sz] = this.geometry.spacing;
    const center = worldToIndex(this.geometry, centerWorld);
    const i0 = Math.max(0, Math.ceil(center[0] - radiusMm / sx));
    const i1 = Math.min(dx - 1, Math.floor(center[0] + radiusMm / sx));
    const j0 = Math.max(0, Math.ceil(center[1] - radiusMm / sy));
    const j1 = Math.min(dy - 1, Math.floor(center[1] + radiusMm / sy));
    const k0 = Math.max(0, Math.ceil(center[2] - radiusMm / sz));
    const k1 = Math.min(dz - 1, Math.floor(center[2] + radiusMm / sz));
    const radiusSq = radiusMm * radiusMm;
    for (let k = k0; k <= k1; k++) {
      for (let j = j0; j <= j1; j++) {
        for (let i = i0; i <= i1; i++) {
          const wx = (i - center[0]) * sx;
          const wy = (j - center[1]) * sy;
          const wz = (k - center[2]) * sz;
          if (wx * wx + wy * wy + wz * wz > radiusSq) continue;
          this.paintVoxel(i, j, k, segment);
        }
      }
    }
  }

  paintMask(origin: Vec3, size: Vec3, mask: Uint8Array, segment: number): void {
    assertSegment(segment);
    if (!origin.every(Number.isInteger) || !size.every((n) => Number.isInteger(n) && n >= 0)) {
      throw new Error(
        `Mask origin and size must be integer voxel counts, got ${origin} / ${size}.`,
      );
    }
    const [w, h, d] = size;
    if (mask.length !== w * h * d) {
      throw new Error(`Mask holds ${mask.length} voxels, expected ${w}×${h}×${d}.`);
    }
    const [ox, oy, oz] = origin;
    const [dx, dy, dz] = this.geometry.dims;
    const i0 = Math.max(0, -ox);
    const i1 = Math.min(w, dx - ox);
    const j0 = Math.max(0, -oy);
    const j1 = Math.min(h, dy - oy);
    const k0 = Math.max(0, -oz);
    const k1 = Math.min(d, dz - oz);
    for (let k = k0; k < k1; k++) {
      for (let j = j0; j < j1; j++) {
        const row = (j + k * h) * w;
        for (let i = i0; i < i1; i++) {
          if (mask[row + i] === 0) continue;
          this.paintVoxel(ox + i, oy + j, oz + k, segment);
        }
      }
    }
  }

  takeDirtyRegions(): SegmentationDirtyRegion[] {
    const out = Array.from(
      this.dirty,
      ([brick, box]): SegmentationDirtyRegion => ({
        brick,
        offset: [box[0], box[1], box[2]],
        size: [box[3] - box[0] + 1, box[4] - box[1] + 1, box[5] - box[2] + 1],
      }),
    );
    this.dirty.clear();
    this.lastDirtyBrick = -1;
    return out;
  }

  brickOccupied(linearIndex: number): boolean {
    return this.slotsPerBrick[linearIndex]! > 0;
  }

  readBrick(linearIndex: number): SegmentationBrickRegion {
    const { origin, size } = this.boundsOf(linearIndex);
    const data = this.bricks[linearIndex] ?? emptySlots(size);
    return { origin, size, data };
  }

  private boundsOf(linearIndex: number): BrickBounds {
    return brickBounds(this.geometry.dims, this.brickSize, this.bricksPerAxis, linearIndex);
  }

  private allocateBrick(index: number): Uint16Array {
    const brick = emptySlots(this.boundsOf(index).size);
    this.bricks[index] = brick;
    return brick;
  }

  private paintVoxel(i: number, j: number, k: number, segment: number): void {
    const size = this.brickSize;
    const [dx, dy] = this.geometry.dims;
    const [nbx, nby] = this.bricksPerAxis;
    const bx = Math.floor(i / size);
    const by = Math.floor(j / size);
    const bz = Math.floor(k / size);
    const brickIndex = bx + by * nbx + bz * nbx * nby;
    const w = Math.min(size, dx - bx * size);
    const h = Math.min(size, dy - by * size);
    const slots = this.bricks[brickIndex] ?? this.allocateBrick(brickIndex);
    const li = i - bx * size;
    const lj = j - by * size;
    const lk = k - bz * size;
    const offset = (li + lj * w + lk * w * h) * OVERLAP_DEPTH;

    let lowestSlot = offset;
    for (let slot = offset; slot < offset + OVERLAP_DEPTH; slot++) {
      if (slots[slot] === segment) return;
      if (slots[slot]! < slots[lowestSlot]!) lowestSlot = slot;
    }
    const replaced = slots[lowestSlot]!;
    if (replaced > segment) return;
    slots[lowestSlot] = segment;
    if (replaced === 0) this.slotsPerBrick[brickIndex] = this.slotsPerBrick[brickIndex]! + 1;
    else this.voxelsPerSegment[replaced] = this.voxelsPerSegment[replaced]! - 1;
    this.voxelsPerSegment[segment] = this.voxelsPerSegment[segment]! + 1;
    this.growDirtyBox(brickIndex, li, lj, lk);
  }

  private dirtyBoxOf(brickIndex: number, i: number, j: number, k: number): DirtyBox {
    const existing = this.dirty.get(brickIndex);
    if (existing) return existing;
    const box: DirtyBox = [i, j, k, i, j, k];
    this.dirty.set(brickIndex, box);
    return box;
  }

  private growDirtyBox(brickIndex: number, i: number, j: number, k: number): void {
    if (brickIndex !== this.lastDirtyBrick) {
      this.lastDirtyBox = this.dirtyBoxOf(brickIndex, i, j, k);
      this.lastDirtyBrick = brickIndex;
    }
    const box = this.lastDirtyBox;
    box[0] = Math.min(box[0], i);
    box[1] = Math.min(box[1], j);
    box[2] = Math.min(box[2], k);
    box[3] = Math.max(box[3], i);
    box[4] = Math.max(box[4], j);
    box[5] = Math.max(box[5], k);
  }
}
