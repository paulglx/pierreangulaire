import type { VolumeFormat } from '../geometry';
import type { Vec3 } from '../math';

export type TexelType = 'f32' | 'i32' | 'u32';

const SLOT_COORD_BITS = 10;
const SLOT_COORD_MASK = (1 << SLOT_COORD_BITS) - 1;
export const MAX_SLOTS_PER_AXIS = 1 << SLOT_COORD_BITS;

export interface SlotCoord {
  x: number;
  y: number;
  z: number;
}

export function atlasSide(slotCount: number): number {
  let side = Math.ceil(Math.cbrt(slotCount));
  while (side > 0 && (side - 1) ** 3 >= slotCount) side--;
  while (side ** 3 < slotCount) side++;
  return side;
}

export function slotCoord(slot: number): SlotCoord {
  const shell = atlasSide(slot + 1) - 1;
  const side = shell + 1;
  let offset = slot - shell ** 3;
  if (offset < side * side) {
    return { x: offset % side, y: Math.floor(offset / side), z: shell };
  }
  offset -= side * side;
  if (offset < side * shell) {
    return { x: offset % side, y: shell, z: Math.floor(offset / side) };
  }
  offset -= side * shell;
  return { x: shell, y: offset % shell, z: Math.floor(offset / shell) };
}

export function packSlotEntry(coord: SlotCoord): number {
  return 1 + (coord.x | (coord.y << SLOT_COORD_BITS) | (coord.z << (2 * SLOT_COORD_BITS)));
}

export function unpackSlotEntry(entry: number): SlotCoord {
  const packed = entry - 1;
  return {
    x: packed & SLOT_COORD_MASK,
    y: (packed >> SLOT_COORD_BITS) & SLOT_COORD_MASK,
    z: packed >> (2 * SLOT_COORD_BITS),
  };
}

export interface DepthTiling {
  readonly tiles: number;
  readonly tileDepth: number;
}

export function depthTiling(dims: Vec3, brickSize: number, maxDimension: number): DepthTiling {
  const bricksDeep = Math.ceil(dims[2] / brickSize);
  const tiles = Math.ceil(bricksDeep / Math.floor(maxDimension / brickSize));
  return { tiles, tileDepth: Math.ceil(bricksDeep / tiles) * brickSize };
}

export function tiledOrigin(
  origin: readonly [number, number, number],
  tileDepth: number,
  tileWidth: number,
): GPUOrigin3DDict {
  const [x, y, z] = origin;
  const tile = Math.floor(z / tileDepth);
  return { x: x + tile * tileWidth, y, z: z - tile * tileDepth };
}

interface PoolFormat {
  readonly texture: GPUTextureFormat;
  readonly cellTexture: GPUTextureFormat;
  readonly sampleType: GPUTextureSampleType;
  readonly texelType: TexelType;
}

const POOL_FORMATS: Record<VolumeFormat, PoolFormat> = {
  int16: { texture: 'r16sint', cellTexture: 'rg16sint', sampleType: 'sint', texelType: 'i32' },
  uint16: { texture: 'r16uint', cellTexture: 'rg16uint', sampleType: 'uint', texelType: 'u32' },
  uint8: { texture: 'r8uint', cellTexture: 'rg8uint', sampleType: 'uint', texelType: 'u32' },
  float32: {
    texture: 'r32float',
    cellTexture: 'rg32float',
    sampleType: 'unfilterable-float',
    texelType: 'f32',
  },
};

export function poolTextureFormat(format: VolumeFormat): GPUTextureFormat {
  return POOL_FORMATS[format].texture;
}

export function cellTextureFormat(format: VolumeFormat): GPUTextureFormat {
  return POOL_FORMATS[format].cellTexture;
}

export function poolSampleType(format: VolumeFormat): GPUTextureSampleType {
  return POOL_FORMATS[format].sampleType;
}

export function poolTexelType(format: VolumeFormat): TexelType {
  return POOL_FORMATS[format].texelType;
}
