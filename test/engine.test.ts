import { afterEach, beforeEach, expect, test, vi } from 'vitest';
import type { VolumeGeometry } from '../src/geometry';
import { RenderingEngine } from '../src/rendering-engine';
import type { Renderer } from '../src/renderer/renderer';
import type { SegmentationDirtyRegion } from '../src/segmentation';
import type { Viewport } from '../src/viewport';
import type { Volume } from '../src/volume';

const geometry: VolumeGeometry = {
  dims: [8, 8, 8],
  spacing: [1, 1, 1],
  origin: [0, 0, 0],
  direction: [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ],
};

function fakeRenderer() {
  return {
    initialize: vi.fn(async () => {}),
    registerViewport: vi.fn((_viewport: Viewport) => {}),
    resizeViewport: vi.fn((_viewport: Viewport) => {}),
    destroyViewport: vi.fn((_id: string) => {}),
    onVolumeCreated: vi.fn((_volume: Volume) => {}),
    onVolumeDestroyed: vi.fn((_id: string) => {}),
    uploadBand: vi.fn((_volume: Volume, _bz: number) => {}),
    uploadSegmentationRegions: vi.fn(
      (_volume: Volume, _regions: readonly SegmentationDirtyRegion[]) => {},
    ),
    render: vi.fn((_viewports: readonly Viewport[]) => {}),
    destroy: vi.fn(() => {}),
  } satisfies Renderer;
}

function fakeCanvas(): HTMLCanvasElement {
  return {
    clientWidth: 256,
    clientHeight: 256,
    width: 0,
    height: 0,
    addEventListener: () => {},
    removeEventListener: () => {},
  } as unknown as HTMLCanvasElement;
}

let cancelled: number[];
let frames: FrameRequestCallback[];

beforeEach(() => {
  cancelled = [];
  frames = [];
  let handle = 0;
  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
    frames.push(callback);
    return ++handle;
  });
  vi.stubGlobal('cancelAnimationFrame', (id: number) => cancelled.push(id));
});

afterEach(() => {
  vi.unstubAllGlobals();
});

test('destroyVolume releases the volume and notifies the renderer', async () => {
  const renderer = fakeRenderer();
  const engine = await RenderingEngine.create({}, renderer);
  const volume = engine.createVolume(geometry, 'int16');

  engine.destroyVolume(volume.id);

  expect(renderer.onVolumeDestroyed).toHaveBeenCalledWith(volume.id);
  expect(engine.getVolume(volume.id)).toBeUndefined();
});

test('destroyVolume is a no-op for an unknown id', async () => {
  const renderer = fakeRenderer();
  const engine = await RenderingEngine.create({}, renderer);

  engine.destroyVolume('nope');

  expect(renderer.onVolumeDestroyed).not.toHaveBeenCalled();
});

test('destroyVolume refuses while a viewport still references the volume', async () => {
  const renderer = fakeRenderer();
  const engine = await RenderingEngine.create({}, renderer);
  const volume = engine.createVolume(geometry, 'int16');
  engine.createViewport({ id: 'vp', canvas: fakeCanvas(), volume });

  expect(() => engine.destroyVolume(volume.id)).toThrow(/still references it/);
  expect(engine.getVolume(volume.id)).toBe(volume);
  expect(renderer.onVolumeDestroyed).not.toHaveBeenCalled();

  engine.destroyViewport('vp');
  engine.destroyVolume(volume.id);
  expect(renderer.onVolumeDestroyed).toHaveBeenCalledWith(volume.id);
});

test('segmentation edits upload dirty bricks and re-render the viewports', async () => {
  const renderer = fakeRenderer();
  const engine = await RenderingEngine.create({}, renderer);
  const volume = engine.createVolume(geometry, 'int16');
  const viewport = engine.createViewport({ id: 'vp', canvas: fakeCanvas(), volume });
  viewport.dirty = false;

  volume.segmentation.paintSphere([4, 4, 4], 2, 1);
  frames.at(-1)!(0);

  expect(renderer.uploadSegmentationRegions).toHaveBeenCalledWith(volume, [
    { brick: 0, offset: [2, 2, 2], size: [5, 5, 5] },
  ]);
  expect(renderer.uploadBand).not.toHaveBeenCalled();
  expect(renderer.render).toHaveBeenCalledWith([viewport]);
});

test('each frame uploads at most one resident band across all volumes', async () => {
  const renderer = fakeRenderer();
  const engine = await RenderingEngine.create({ brickSize: 4 }, renderer);
  const deep = { ...geometry, dims: [4, 4, 8] as const };
  const first = engine.createVolume(deep, 'int16');
  const second = engine.createVolume(deep, 'int16');
  const viewport = engine.createViewport({ id: 'vp', canvas: fakeCanvas(), volume: second });
  for (let k = 7; k >= 0; k--) first.writeSlice(k, new Int16Array(16));
  for (let k = 0; k < 4; k++) second.writeSlice(k, new Int16Array(16));

  const uploads: [Volume, number][] = [];
  for (let frame = 0; frame < 4; frame++) {
    viewport.dirty = false;
    frames.at(-1)!(0);
    uploads.push(...(renderer.uploadBand.mock.calls.slice(uploads.length) as [Volume, number][]));
    expect(uploads).toHaveLength(Math.min(frame + 1, 3));
    expect(viewport.dirty).toBe(false);
    expect(renderer.render).toHaveBeenCalledTimes(frame < 2 ? 0 : 1);
  }
  expect(uploads).toEqual([
    [first, 1],
    [first, 0],
    [second, 0],
  ]);
});

test('resizeViewport resizes the canvas and redraws it synchronously', async () => {
  const renderer = fakeRenderer();
  const engine = await RenderingEngine.create({}, renderer);
  const volume = engine.createVolume(geometry, 'int16');
  const canvas = fakeCanvas();
  const viewport = engine.createViewport({ id: 'vp', canvas, volume });
  (canvas as { clientWidth: number }).clientWidth = 512;

  engine.resizeViewport('vp');

  expect(canvas.width).toBe(512);
  expect(renderer.resizeViewport).toHaveBeenCalledWith(viewport);
  expect(renderer.render).toHaveBeenCalledWith([viewport]);
  expect(viewport.dirty).toBe(false);

  engine.resizeViewport('nope');
  expect(renderer.render).toHaveBeenCalledOnce();
});

test('destroy stops the loop, tears down the renderer, and clears state', async () => {
  const renderer = fakeRenderer();
  const engine = await RenderingEngine.create({}, renderer);
  const volume = engine.createVolume(geometry, 'int16');
  engine.createViewport({ id: 'vp', canvas: fakeCanvas(), volume });

  engine.destroy();

  expect(cancelled).toHaveLength(1);
  expect(renderer.destroy).toHaveBeenCalledOnce();
  expect(engine.getVolume(volume.id)).toBeUndefined();
  expect(engine.getViewport('vp')).toBeUndefined();

  engine.destroy();
  expect(renderer.destroy).toHaveBeenCalledOnce();
});
