import type { Rescale } from 'pierreangulaire';

export interface FrameInfo {
  rows: number;
  columns: number;
  bitsAllocated: number;
  signed: boolean;
}

export type PixelSamples = Uint8Array | Int8Array | Uint16Array | Int16Array;

export interface SliceSource {
  file: File;
  byteOffset: number;
  byteLength: number;
  transferSyntax: string;
  info: FrameInfo;
  rescale: Rescale;
}

export interface SliceRequest extends SliceSource {
  index: number;
  targetRescale: Rescale;
}

export interface DecodedSlice {
  kind: 'slice';
  index: number;
  samples: PixelSamples;
  min: number;
  max: number;
}

export interface FailedSlice {
  kind: 'error';
  index: number;
  message: string;
}

export type SliceResponse = DecodedSlice | FailedSlice;

export const RLE_LOSSLESS = '1.2.840.10008.1.2.5';
export const JPEG_LOSSLESS = new Set(['1.2.840.10008.1.2.4.57', '1.2.840.10008.1.2.4.70']);

export function bytesPerSample(info: FrameInfo): number {
  return info.bitsAllocated <= 8 ? 1 : 2;
}

function sampleArrayType(info: FrameInfo) {
  if (info.bitsAllocated <= 8) return info.signed ? Int8Array : Uint8Array;
  return info.signed ? Int16Array : Uint16Array;
}

function allocSamples(info: FrameInfo, length: number): PixelSamples {
  return new (sampleArrayType(info))(length);
}

function unpackBits(src: Uint8Array, start: number, end: number, outLength: number): Uint8Array {
  const out = new Uint8Array(outLength);
  let read = start;
  let written = 0;
  while (written < outLength && read < end) {
    const control = src[read++]!;
    if (control < 128) {
      for (let n = 0; n <= control && written < outLength && read < end; n++) {
        out[written++] = src[read++]!;
      }
    } else if (control > 128) {
      const value = src[read++]!;
      for (let n = 0; n < 257 - control && written < outLength; n++) {
        out[written++] = value;
      }
    }
  }
  return out;
}

export function decodeRle(encoded: Uint8Array, info: FrameInfo): PixelSamples {
  if (encoded.length < 64) throw new Error('RLE data is too short to contain a header.');
  const header = new DataView(encoded.buffer, encoded.byteOffset, 64);
  const segmentCount = header.getUint32(0, true);
  const pixelCount = info.rows * info.columns;
  const sampleBytes = bytesPerSample(info);

  const planes: Uint8Array[] = [];
  for (let segment = 0; segment < sampleBytes; segment++) {
    const start = header.getUint32((segment + 1) * 4, true);
    const end =
      segment + 1 < segmentCount ? header.getUint32((segment + 2) * 4, true) : encoded.length;
    planes.push(unpackBits(encoded, start, end, pixelCount));
  }

  const out = allocSamples(info, pixelCount);
  if (sampleBytes === 1) {
    out.set(planes[0]!);
  } else {
    const high = planes[0]!;
    const low = planes[1]!;
    for (let i = 0; i < pixelCount; i++) out[i] = (high[i]! << 8) | low[i]!;
  }
  return out;
}

interface HuffmanTable {
  maxCode: Int32Array;
  minCode: Int32Array;
  valuePointer: Int32Array;
  values: number[];
}

function buildHuffmanTable(counts: number[], values: number[]): HuffmanTable {
  const maxCode = new Int32Array(17).fill(-1);
  const minCode = new Int32Array(17);
  const valuePointer = new Int32Array(17);
  let code = 0;
  let offset = 0;
  for (let length = 1; length <= 16; length++) {
    const count = counts[length]!;
    if (count > 0) {
      valuePointer[length] = offset;
      minCode[length] = code;
      maxCode[length] = code + count - 1;
    }
    offset += count;
    code = (code + count) << 1;
  }
  return { maxCode, minCode, valuePointer, values };
}

function parseHuffmanTables(
  data: Uint8Array,
  start: number,
  end: number,
  tables: Map<number, HuffmanTable>,
): void {
  let pos = start;
  while (pos < end) {
    const id = data[pos++]! & 0x0f;
    const counts: number[] = Array.from({ length: 17 }, () => 0);
    let total = 0;
    for (let length = 1; length <= 16; length++) {
      counts[length] = data[pos++]!;
      total += counts[length]!;
    }
    const values: number[] = [];
    for (let i = 0; i < total; i++) values.push(data[pos++]!);
    tables.set(id, buildHuffmanTable(counts, values));
  }
}

class JpegBitReader {
  private readonly data: Uint8Array;
  private pos: number;
  private bitBuffer = 0;
  private bitCount = 0;

  constructor(data: Uint8Array, start: number) {
    this.data = data;
    this.pos = start;
  }

  private nextEntropyByte(): number {
    const byte = this.data[this.pos];
    if (byte === undefined) return 0;
    if (byte !== 0xff) {
      this.pos++;
      return byte;
    }
    const isStuffedByte = this.data[this.pos + 1] === 0x00;
    if (!isStuffedByte) return 0;
    this.pos += 2;
    return 0xff;
  }

  bit(): number {
    if (this.bitCount === 0) {
      this.bitBuffer = this.nextEntropyByte();
      this.bitCount = 8;
    }
    this.bitCount--;
    return (this.bitBuffer >> this.bitCount) & 1;
  }

  receive(count: number): number {
    let value = 0;
    for (let i = 0; i < count; i++) value = (value << 1) | this.bit();
    return value;
  }

  restart(): void {
    this.bitCount = 0;
    this.bitBuffer = 0;
    while (this.pos + 1 < this.data.length && !this.atRestartMarker()) this.pos++;
    this.pos += 2;
  }

  private atRestartMarker(): boolean {
    return this.data[this.pos] === 0xff && isRestartMarker(this.data[this.pos + 1]!);
  }
}

function decodeHuffman(reader: JpegBitReader, table: HuffmanTable): number {
  let code = reader.bit();
  let length = 1;
  while (length < 16 && code > table.maxCode[length]!) {
    code = (code << 1) | reader.bit();
    length++;
  }
  return table.values[table.valuePointer[length]! + code - table.minCode[length]!] ?? 0;
}

function receiveAndExtend(reader: JpegBitReader, magnitude: number): number {
  if (magnitude === 0) return 0;
  if (magnitude === 16) return 32768;
  const value = reader.receive(magnitude);
  return value < 1 << (magnitude - 1) ? value - (1 << magnitude) + 1 : value;
}

type Predictor = (left: number, above: number, aboveLeft: number) => number;

const PREDICT_LEFT: Predictor = (left) => left;
const PREDICT_ABOVE: Predictor = (_left, above) => above;

const PREDICTORS: Record<number, Predictor> = {
  2: PREDICT_ABOVE,
  3: (_left, _above, aboveLeft) => aboveLeft,
  4: (left, above, aboveLeft) => left + above - aboveLeft,
  5: (left, above, aboveLeft) => left + ((above - aboveLeft) >> 1),
  6: (left, above, aboveLeft) => above + ((left - aboveLeft) >> 1),
  7: (left, above) => (left + above) >> 1,
};

function predictorAt(index: number, width: number, interior: Predictor): Predictor {
  if (index % width === 0) return PREDICT_ABOVE;
  return index < width ? PREDICT_LEFT : interior;
}

function isRestartMarker(marker: number): boolean {
  return marker >= 0xd0 && marker <= 0xd7;
}

function hasNoSegment(marker: number): boolean {
  return marker === 0xd9 || marker === 0x01 || isRestartMarker(marker);
}

function uint16At(data: Uint8Array, pos: number): number {
  return (data[pos]! << 8) | data[pos + 1]!;
}

interface LosslessScan {
  precision: number;
  width: number;
  height: number;
  componentCount: number;
  restartInterval: number;
  predictor: number;
  pointTransform: number;
  tableId: number;
  dataStart: number;
  tables: Map<number, HuffmanTable>;
}

type SegmentParser = (scan: LosslessScan, data: Uint8Array, start: number, end: number) => void;

const SEGMENT_PARSERS: Record<number, SegmentParser> = {
  0xc3: (scan, data, start) => {
    scan.precision = data[start]!;
    scan.height = uint16At(data, start + 1);
    scan.width = uint16At(data, start + 3);
    scan.componentCount = data[start + 5]!;
  },
  0xc4: (scan, data, start, end) => parseHuffmanTables(data, start, end, scan.tables),
  0xdd: (scan, data, start) => {
    scan.restartInterval = uint16At(data, start);
  },
  0xda: (scan, data, start, end) => {
    const afterComponents = start + 1 + data[start]! * 2;
    scan.tableId = data[start + 2]! >> 4;
    scan.predictor = data[afterComponents]!;
    scan.pointTransform = data[afterComponents + 2]! & 0x0f;
    scan.dataStart = end;
  },
};

function parseLosslessScan(encoded: Uint8Array): LosslessScan {
  if (uint16At(encoded, 0) !== 0xffd8) throw new Error('Not a JPEG stream (missing SOI marker).');
  const scan: LosslessScan = {
    precision: 0,
    width: 0,
    height: 0,
    componentCount: 0,
    restartInterval: 0,
    predictor: 1,
    pointTransform: 0,
    tableId: 0,
    dataStart: -1,
    tables: new Map(),
  };
  let pos = 2;
  while (pos + 1 < encoded.length && scan.dataStart < 0) {
    const marker = encoded[pos + 1]!;
    if (encoded[pos] !== 0xff) {
      pos++;
    } else if (hasNoSegment(marker)) {
      pos += 2;
    } else {
      const segmentStart = pos + 4;
      pos += 2 + uint16At(encoded, pos + 2);
      SEGMENT_PARSERS[marker]?.(scan, encoded, segmentStart, pos);
    }
  }
  return scan;
}

export function decodeJpegLossless(encoded: Uint8Array, info: FrameInfo): PixelSamples {
  const scan = parseLosslessScan(encoded);
  const { width, height, restartInterval, pointTransform } = scan;
  if (scan.componentCount !== 1) {
    throw new Error('Only single-component (grayscale) JPEG Lossless is supported.');
  }
  const table = scan.tables.get(scan.tableId);
  if (!table) throw new Error('JPEG Lossless stream is missing its Huffman table.');
  if (scan.dataStart < 0 || width === 0 || height === 0) {
    throw new Error('JPEG Lossless stream is missing scan data.');
  }

  const reader = new JpegBitReader(encoded, scan.dataStart);
  const reconstructed = new Int32Array(width * height);
  const defaultPrediction = 1 << (scan.precision - pointTransform - 1);
  const interior = PREDICTORS[scan.predictor] ?? PREDICT_LEFT;

  for (let index = 0; index < reconstructed.length; index++) {
    const restarts = restartInterval > 0 && index > 0 && index % restartInterval === 0;
    if (restarts) reader.restart();
    const prediction =
      index === 0 || restarts
        ? defaultPrediction
        : predictorAt(index, width, interior)(
            reconstructed[index - 1]!,
            reconstructed[index - width]!,
            reconstructed[index - width - 1]!,
          );
    const difference = receiveAndExtend(reader, decodeHuffman(reader, table));
    reconstructed[index] = (prediction + difference) & 0xffff;
  }

  const out = allocSamples(info, width * height);
  for (let i = 0; i < out.length; i++) out[i] = reconstructed[i]! << pointTransform;
  return out;
}

const ITEM_GROUP = 0xfffe;
const ITEM_ELEMENT = 0xe000;

function readEncapsulatedFrame(bytes: Uint8Array): Uint8Array {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const fragments: Uint8Array[] = [];
  let total = 0;
  let pos = 0;
  let isOffsetTable = true;
  while (pos + 8 <= bytes.length) {
    const group = view.getUint16(pos, true);
    const element = view.getUint16(pos + 2, true);
    const length = view.getUint32(pos + 4, true);
    pos += 8;
    if (group !== ITEM_GROUP || element !== ITEM_ELEMENT) break;
    if (!isOffsetTable) {
      fragments.push(bytes.subarray(pos, pos + length));
      total += length;
    }
    isOffsetTable = false;
    pos += length;
  }
  if (fragments.length === 1) return fragments[0]!;
  const out = new Uint8Array(total);
  let offset = 0;
  for (const fragment of fragments) {
    out.set(fragment, offset);
    offset += fragment.length;
  }
  return out;
}

function nativeSamples(bytes: Uint8Array<ArrayBuffer>, info: FrameInfo): PixelSamples {
  const SampleArray = sampleArrayType(info);
  return new SampleArray(bytes.buffer, bytes.byteOffset, info.rows * info.columns);
}

function alignRescale(raw: PixelSamples, from: Rescale, to: Rescale): PixelSamples {
  if (from.slope === to.slope && from.intercept === to.intercept) return raw;
  const aligned = raw.slice();
  for (let i = 0; i < raw.length; i++) {
    aligned[i] = Math.round((raw[i]! * from.slope + from.intercept - to.intercept) / to.slope);
  }
  return aligned;
}

function decodeFrame(bytes: Uint8Array<ArrayBuffer>, request: SliceRequest): PixelSamples {
  const { info, transferSyntax } = request;
  if (transferSyntax === RLE_LOSSLESS) return decodeRle(readEncapsulatedFrame(bytes), info);
  if (JPEG_LOSSLESS.has(transferSyntax)) {
    return decodeJpegLossless(readEncapsulatedFrame(bytes), info);
  }
  return nativeSamples(bytes, info);
}

function sampleRange(samples: PixelSamples): { min: number; max: number } {
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < samples.length; i++) {
    const value = samples[i]!;
    if (value < min) min = value;
    if (value > max) max = value;
  }
  return { min, max };
}

export function decodeSliceBytes(buffer: ArrayBuffer, request: SliceRequest): DecodedSlice {
  const raw = decodeFrame(new Uint8Array(buffer), request);
  const samples = alignRescale(raw, request.rescale, request.targetRescale);
  return { kind: 'slice', index: request.index, samples, ...sampleRange(samples) };
}
