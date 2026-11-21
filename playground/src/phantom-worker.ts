import { type PhantomJob, rasterize } from './phantoms';

const scope = self as unknown as DedicatedWorkerGlobalScope;

scope.addEventListener('message', (event: MessageEvent<PhantomJob>): void => {
  const cells = rasterize(event.data);
  scope.postMessage(cells, [cells.origins.buffer, cells.masks.buffer]);
});
