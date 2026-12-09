import type { VolumeFormat, VolumeGeometry } from './geometry';
import { scale, type Vec3 } from './math';

export const BrickState = { Absent: 0, Loading: 1, Resident: 2 } as const;
export type BrickState = (typeof BrickState)[keyof typeof BrickState];

export type VoxelArray = Int16Array | Uint16Array | Uint8Array | Float32Array;

export const CELL_SIZE = 4;
const COARSE_CELL_SIZE = 8;

export interface BandRegion {
  readonly z: number;
  readonly slices: readonly VoxelArray[];
  readonly cellGrid: readonly [number, number, number];
  readonly cellRanges: VoxelArray;
  readonly coarseGrid: readonly [number, number, number];
  readonly coarseRanges: VoxelArray;
  readonly brickRanges: Float64Array;
}

export interface BrickBounds {
  readonly origin: readonly [number, number, number];
  readonly size: readonly [number, number, number];
}

const VOXEL_ARRAYS = {
  int16: Int16Array,
  uint16: Uint16Array,
  uint8: Uint8Array,
  float32: Float32Array,
} as const;

export function brickGridSize(dims: Vec3, brickSize: number): readonly [number, number, number] {
  return [
    Math.ceil(dims[0] / brickSize),
    Math.ceil(dims[1] / brickSize),
    Math.ceil(dims[2] / brickSize),
  ];
}

export function brickCoord(grid: readonly [number, number, number], linearIndex: number): Vec3 {
  const [nbx, nby] = grid;
  return [
    linearIndex % nbx,
    Math.floor(linearIndex / nbx) % nby,
    Math.floor(linearIndex / (nbx * nby)),
  ];
}

export function brickBounds(
  dims: Vec3,
  brickSize: number,
  grid: readonly [number, number, number],
  linearIndex: number,
): BrickBounds {
  const [ox, oy, oz] = scale(brickCoord(grid, linearIndex), brickSize);
  return {
    origin: [ox, oy, oz],
    size: [
      Math.min(brickSize, dims[0] - ox),
      Math.min(brickSize, dims[1] - oy),
      Math.min(brickSize, dims[2] - oz),
    ],
  };
}

function cellsTouching(plane: number, cellCount: number): number[] {
  const cell = Math.floor(plane / CELL_SIZE);
  const cells: number[] = [];
  if (cell < cellCount) cells.push(cell);
  if (plane % CELL_SIZE === 0 && cell > 0) cells.push(cell - 1);
  return cells;
}

interface RangeGrid {
  readonly size: readonly [number, number, number];
  readonly lo: Float64Array;
  readonly hi: Float64Array;
}

function emptyRangeGrid(size: readonly [number, number, number]): RangeGrid {
  const cellCount = size[0] * size[1] * size[2];
  return {
    size,
    lo: new Float64Array(cellCount).fill(Number.POSITIVE_INFINITY),
    hi: new Float64Array(cellCount).fill(Number.NEGATIVE_INFINITY),
  };
}

function cellRangesOf(
  slices: readonly VoxelArray[],
  dx: number,
  dy: number,
  depth: number,
): RangeGrid {
  const cells = emptyRangeGrid([
    Math.ceil(dx / CELL_SIZE),
    Math.ceil(dy / CELL_SIZE),
    Math.ceil(depth / CELL_SIZE),
  ]);
  const { lo, hi } = cells;
  const [cx, cy, cz] = cells.size;
  const rowLo = new Float64Array(cx);
  const rowHi = new Float64Array(cx);
  slices.forEach((slice, s) => {
    const layers = cellsTouching(s, cz);
    for (let y = 0; y < dy; y++) {
      const row = y * dx;
      const lastVoxel = row + dx - 1;
      for (let c = 0; c < cx; c++) {
        const first = row + c * CELL_SIZE;
        const last = Math.min(first + CELL_SIZE, lastVoxel);
        let l = slice[first]!;
        let h = l;
        for (let v = first + 1; v <= last; v++) {
          const value = slice[v]!;
          if (value < l) l = value;
          if (value > h) h = value;
        }
        rowLo[c] = l;
        rowHi[c] = h;
      }
      for (const layer of layers) {
        for (const cellY of cellsTouching(y, cy)) {
          const cellRow = (layer * cy + cellY) * cx;
          for (let c = 0; c < cx; c++) {
            if (rowLo[c]! < lo[cellRow + c]!) lo[cellRow + c] = rowLo[c]!;
            if (rowHi[c]! > hi[cellRow + c]!) hi[cellRow + c] = rowHi[c]!;
          }
        }
      }
    }
  });
  return cells;
}

function coarsenRanges(fine: RangeGrid, factor: Vec3): RangeGrid {
  const [fx, fy, fz] = fine.size;
  const coarse = emptyRangeGrid([
    Math.ceil(fx / factor[0]),
    Math.ceil(fy / factor[1]),
    Math.ceil(fz / factor[2]),
  ]);
  const [gx, gy] = coarse.size;
  for (let z = 0; z < fz; z++) {
    for (let y = 0; y < fy; y++) {
      const fineRow = (z * fy + y) * fx;
      const coarseRow = (Math.floor(z / factor[2]) * gy + Math.floor(y / factor[1])) * gx;
      for (let x = 0; x < fx; x++) {
        const cell = coarseRow + Math.floor(x / factor[0]);
        if (fine.lo[fineRow + x]! < coarse.lo[cell]!) coarse.lo[cell] = fine.lo[fineRow + x]!;
        if (fine.hi[fineRow + x]! > coarse.hi[cell]!) coarse.hi[cell] = fine.hi[fineRow + x]!;
      }
    }
  }
  return coarse;
}

function interleaveRanges<T extends VoxelArray | Float64Array>(ranges: RangeGrid, into: T): T {
  for (let cell = 0; cell < ranges.lo.length; cell++) {
    into[cell * 2] = ranges.lo[cell]!;
    into[cell * 2 + 1] = ranges.hi[cell]!;
  }
  return into;
}

export function bytesPerVoxel(format: VolumeFormat): number {
  return VOXEL_ARRAYS[format].BYTES_PER_ELEMENT;
}

export function createVoxelArray(format: VolumeFormat, count: number): VoxelArray {
  return new VOXEL_ARRAYS[format](count);
}

export class BrickStore {
  readonly geometry: VolumeGeometry;
  readonly format: VolumeFormat;
  readonly brickSize: number;
  readonly coarseCellSize: number;
  readonly bricksPerAxis: readonly [number, number, number];

  private readonly slices: (VoxelArray | null)[];
  private readonly states: Uint8Array;
  private readonly bandCount: Int32Array;
  private readonly dirtyBands = new Set<number>();

  constructor(geometry: VolumeGeometry, format: VolumeFormat, brickSize: number) {
    if (brickSize % CELL_SIZE !== 0) {
      throw new Error(`Brick size ${brickSize} must be a multiple of the cell size ${CELL_SIZE}.`);
    }
    this.geometry = geometry;
    this.format = format;
    this.brickSize = brickSize;
    this.coarseCellSize = brickSize % COARSE_CELL_SIZE === 0 ? COARSE_CELL_SIZE : CELL_SIZE;
    this.bricksPerAxis = brickGridSize(geometry.dims, brickSize);
    const brickCount = this.bricksPerAxis[0] * this.bricksPerAxis[1] * this.bricksPerAxis[2];
    this.slices = Array.from({ length: geometry.dims[2] }, () => null);
    this.states = new Uint8Array(brickCount);
    this.bandCount = new Int32Array(this.bricksPerAxis[2]);
  }

  get brickCount(): number {
    return this.states.length;
  }

  brickStateAt(linearIndex: number): BrickState {
    return this.states[linearIndex] as BrickState;
  }

  isSliceWritten(k: number): boolean {
    return this.slices[k] !== null;
  }

  writeSlice(k: number, data: ArrayLike<number>): void {
    const [dx, dy, dz] = this.geometry.dims;
    if (k < 0 || k >= dz) {
      throw new Error(`Slice ${k} is outside the volume depth ${dz}.`);
    }
    if (data.length !== dx * dy) {
      throw new Error(`Slice ${k} has ${data.length} samples, expected ${dx * dy}.`);
    }
    const Type = VOXEL_ARRAYS[this.format];
    const firstWrite = this.slices[k] === null;
    this.slices[k] = data instanceof Type ? data : new Type(data);
    if (!firstWrite) return;

    const bz = Math.floor(k / this.brickSize);
    const previous = this.bandCount[bz]!;
    const current = previous + 1;
    this.bandCount[bz] = current;
    if (previous === 0) this.markBand(bz, BrickState.Loading);
    if (current === this.bandDepth(bz)) this.markBand(bz, BrickState.Resident);
    if (this.isBandRenderable(bz)) this.dirtyBands.add(bz);
    const opensBand = k === bz * this.brickSize;
    if (opensBand && bz > 0 && this.isBandRenderable(bz - 1)) this.dirtyBands.add(bz - 1);
  }

  takeDirtyBand(): number | undefined {
    const [band] = this.dirtyBands;
    if (band !== undefined) this.dirtyBands.delete(band);
    return band;
  }

  readBand(bz: number): BandRegion {
    const [dx, dy] = this.geometry.dims;
    const z = bz * this.brickSize;
    const depth = this.bandDepth(bz);
    const planes = bz === this.bricksPerAxis[2] - 1 ? depth : depth + 1;
    const slices: VoxelArray[] = [];
    for (let k = z; k < z + planes; k++) {
      const slice = this.slices[k];
      if (!slice) throw new Error(`Band ${bz} is not renderable: slice ${k} is missing.`);
      slices.push(slice);
    }
    const cells = cellRangesOf(slices, dx, dy, depth);
    const cellsPerCoarse = this.coarseCellSize / CELL_SIZE;
    const coarse = coarsenRanges(cells, [cellsPerCoarse, cellsPerCoarse, cellsPerCoarse]);
    const cellsPerBrick = this.brickSize / CELL_SIZE;
    const bricks = coarsenRanges(cells, [cellsPerBrick, cellsPerBrick, cells.size[2]]);
    return {
      z,
      slices,
      cellGrid: cells.size,
      cellRanges: this.packRanges(cells),
      coarseGrid: coarse.size,
      coarseRanges: this.packRanges(coarse),
      brickRanges: interleaveRanges(bricks, new Float64Array(bricks.lo.length * 2)),
    };
  }

  sampleVoxel(i: number, j: number, k: number): number {
    const [dx, dy] = this.geometry.dims;
    if (i < 0 || j < 0 || i >= dx || j >= dy) return Number.NaN;
    return this.slices[k]?.[i + j * dx] ?? Number.NaN;
  }

  private packRanges(ranges: RangeGrid): VoxelArray {
    return interleaveRanges(ranges, createVoxelArray(this.format, ranges.lo.length * 2));
  }

  private isBandRenderable(bz: number): boolean {
    if (this.bandCount[bz] !== this.bandDepth(bz)) return false;
    const next = (bz + 1) * this.brickSize;
    return next >= this.geometry.dims[2] || this.slices[next] !== null;
  }

  private bandDepth(bz: number): number {
    const dz = this.geometry.dims[2];
    return Math.min((bz + 1) * this.brickSize, dz) - bz * this.brickSize;
  }

  private markBand(bz: number, state: BrickState): void {
    const [nbx, nby] = this.bricksPerAxis;
    const first = bz * nbx * nby;
    this.states.fill(state, first, first + nbx * nby);
  }
}
