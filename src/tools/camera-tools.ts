import { scrollSlices, sliceRange } from '../camera';
import { sub } from '../math';
import type { Viewport } from '../viewport';
import type { DragGesture, Tool, ToolEvent, ToolStepEvent } from './tool';

const ZOOM_PER_STEP = 1.5;
const ZOOM_PER_CANVAS_HEIGHT = Math.exp(4);
const ROTATION_PER_CANVAS_HEIGHT = Math.PI;
const WINDOW_WIDTH_PER_CANVAS_HEIGHT = Math.exp(2);

interface Travel {
  readonly horizontal: number;
  readonly vertical: number;
}

function travelTracker(start: ToolEvent): (event: ToolEvent) => Travel {
  let previous = start.canvasPoint;
  return ({ canvasPoint, viewport }) => {
    const travel = {
      horizontal: (canvasPoint.x - previous.x) / viewport.canvas.height,
      vertical: (canvasPoint.y - previous.y) / viewport.canvas.height,
    };
    previous = canvasPoint;
    return travel;
  };
}

function scrollWholeSlices(viewport: Viewport, pendingSlices: number): number {
  const whole = Math.trunc(pendingSlices);
  if (whole !== 0) {
    scrollSlices(viewport.camera, viewport.volume.geometry, whole);
    viewport.markDirty();
  }
  return pendingSlices - whole;
}

export class PanTool implements Tool {
  readonly name = 'Pan';

  beginDrag(start: ToolEvent): DragGesture {
    let grabbed = start.worldPoint;
    return {
      move(event) {
        const { viewport } = event;
        viewport.camera.pan(sub(grabbed, viewport.canvasToWorld(event.canvasPoint)));
        grabbed = viewport.canvasToWorld(event.canvasPoint);
        viewport.markDirty();
      },
    };
  }
}

export class ZoomTool implements Tool {
  readonly name = 'Zoom';

  beginDrag(start: ToolEvent): DragGesture {
    const travelSince = travelTracker(start);
    return {
      move(event) {
        const { vertical } = travelSince(event);
        event.viewport.camera.zoomAt(ZOOM_PER_CANVAS_HEIGHT ** -vertical, start.worldPoint);
        event.viewport.markDirty();
      },
    };
  }

  step(event: ToolStepEvent): void {
    event.viewport.camera.zoomAt(ZOOM_PER_STEP ** event.steps, event.worldPoint);
    event.viewport.markDirty();
  }
}

export class SlabScrollTool implements Tool {
  readonly name = 'SlabScroll';
  private readonly pendingSteps = new Map<string, number>();

  beginDrag(start: ToolEvent): DragGesture {
    const travelSince = travelTracker(start);
    let pending = 0;
    return {
      move(event) {
        const { viewport } = event;
        const { first, last } = sliceRange(
          viewport.volume.geometry,
          viewport.camera.basis().normal,
        );
        pending += travelSince(event).vertical * (last - first + 1);
        pending = scrollWholeSlices(viewport, pending);
      },
    };
  }

  step({ viewport, steps }: ToolStepEvent): void {
    const pending = (this.pendingSteps.get(viewport.id) ?? 0) + steps;
    this.pendingSteps.set(viewport.id, scrollWholeSlices(viewport, pending));
  }
}

export class RotateTool implements Tool {
  readonly name = 'Rotate';

  beginDrag(start: ToolEvent): DragGesture {
    const travelSince = travelTracker(start);
    return {
      move(event) {
        const { camera } = event.viewport;
        const { right, trueUp } = camera.basis();
        const { horizontal, vertical } = travelSince(event);
        camera.rotateAround(start.worldPoint, trueUp, -horizontal * ROTATION_PER_CANVAS_HEIGHT);
        camera.rotateAround(start.worldPoint, right, -vertical * ROTATION_PER_CANVAS_HEIGHT);
        event.viewport.markDirty();
      },
    };
  }
}

export class WindowLevelTool implements Tool {
  readonly name = 'WindowLevel';

  beginDrag(start: ToolEvent): DragGesture {
    const travelSince = travelTracker(start);
    return {
      move(event) {
        const { viewport } = event;
        const { center, width } = viewport.windowLevel;
        const { horizontal, vertical } = travelSince(event);
        viewport.setWindowLevel({
          center: center + vertical * width,
          width: width * WINDOW_WIDTH_PER_CANVAS_HEIGHT ** horizontal,
        });
      },
    };
  }
}
