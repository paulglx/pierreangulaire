import { type Vec3, type Volume, type VolumeGeometry, worldExtent } from 'pierreangulaire';
import {
  CELL,
  CELL_VOXELS,
  type Mat3,
  perAxis,
  PHANTOMS,
  type PhantomCells,
  type PhantomJob,
} from './phantoms';

const TAU = 2 * Math.PI;
const MAX_PHANTOM_WORKERS = 8;
const CELL_SIZE: Vec3 = [CELL, CELL, CELL];

function randomRotation(): Mat3 {
  const u1 = Math.random();
  const u2 = TAU * Math.random();
  const u3 = TAU * Math.random();
  const a = Math.sqrt(1 - u1);
  const b = Math.sqrt(u1);
  const x = a * Math.sin(u2);
  const y = a * Math.cos(u2);
  const z = b * Math.sin(u3);
  const w = b * Math.cos(u3);
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
  ];
}

function randomJob(geometry: VolumeGeometry): PhantomJob {
  const { dims, spacing } = geometry;
  const phantom = Math.floor(Math.random() * PHANTOMS.length);
  const { halfExtent, scale } = PHANTOMS[phantom]!;
  const radiusMm = Math.min(...worldExtent(geometry)) * (0.012 + Math.random() * 0.02) * scale;
  const center = perAxis((a) => dims[a] * (0.1 + Math.random() * 0.8));
  const reach = Math.hypot(...halfExtent) * radiusMm;
  const origin = perAxis((a) => Math.max(0, Math.floor(center[a] - reach / spacing[a])));
  const end = perAxis((a) => Math.min(dims[a] - 1, Math.ceil(center[a] + reach / spacing[a])));
  return {
    phantom,
    center,
    radiusMm,
    rotation: randomRotation(),
    seed: [Math.random() * 1e3, Math.random() * 1e3, Math.random() * 1e3],
    spacing,
    origin,
    size: perAxis((a) => end[a] - origin[a] + 1),
  };
}

function paintCells(volume: Volume, { origins, masks }: PhantomCells): number {
  const { segmentation } = volume;
  const segment = Math.min(65535, (segmentation.segmentsPresent().at(-1) ?? 0) + 1);
  for (let cell = 0; cell < origins.length / 3; cell++) {
    segmentation.paintMask(
      [origins[cell * 3]!, origins[cell * 3 + 1]!, origins[cell * 3 + 2]!],
      CELL_SIZE,
      masks.subarray(cell * CELL_VOXELS, (cell + 1) * CELL_VOXELS),
      segment,
    );
  }
  return segment;
}

export function paintRandomPhantoms(
  volume: Volume,
  count: number,
  isActive: () => boolean,
  onPainted: (segment: number, painted: number) => void,
): Promise<void> {
  const workerCount = Math.max(
    1,
    Math.min(navigator.hardwareConcurrency || 4, MAX_PHANTOM_WORKERS, count),
  );
  const workers = Array.from(
    { length: workerCount },
    () => new Worker(new URL('./phantom-worker.ts', import.meta.url), { type: 'module' }),
  );

  return new Promise<void>((resolve, reject) => {
    let dispatched = 0;
    let painted = 0;

    const stop = (): void => {
      for (const worker of workers) worker.terminate();
    };
    const dispatch = (worker: Worker): void => {
      if (dispatched >= count) return;
      dispatched++;
      worker.postMessage(randomJob(volume.geometry));
    };

    for (const worker of workers) {
      worker.addEventListener('message', (event: MessageEvent<PhantomCells>) => {
        if (!isActive()) {
          stop();
          resolve();
          return;
        }
        painted++;
        onPainted(paintCells(volume, event.data), painted);
        if (painted === count) {
          stop();
          resolve();
          return;
        }
        dispatch(worker);
      });
      worker.addEventListener('error', (event) => {
        stop();
        reject(new Error(event.message || 'Phantom rasterisation failed.'));
      });
      dispatch(worker);
    }
  });
}
