# `pierreangulaire`

A medical 3D imaging library for the browser, written in TypeScript.

---

## 0. Philosophy

- This lib works hard so implementers don't have to. The domain is complex but pierreangulaire must not be complicated.
- We only depend on other libraries if absolutely necessary.
- Coverage % must never go down.
- The best code is no code, we follow the KISS principle.
- Never leave room for things that don't exist yet. Every method should be used.

## 1. Scope

- A viewport shows one grayscale image volume and its segmentation.
- The camera is orthographic. A viewport renders a slab of any orientation and thickness, accumulated by a blend mode: a thin slab is a slice, a thick slab is a projection.
- Image appearance is controlled by window/level.
- Segmentations are voxel-wise labelmaps.
- Loading and rendering are progressive.
- Camera tools: pan, zoom, rotate, window/level, slab scroll, crosshairs.
- Annotation tools: length, angle, bidirectional, arrow, rectangle ROI, probe.
- Segmentation creation tools: box prompt, point prompt. They call a callback; the caller implements the segmentation.
- Segmentation editing tools: brush, eraser.

---

## 2. Core concepts

| Concept             | Definition                                                                                                                  |
| ------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| **Volume**          | A 3D grid of grayscale voxels plus geometry (dimensions, spacing, origin, direction). Loaded once, shared across viewports. |
| **Segmentation**    | A label volume on its image volume's grid. Supports overlap. Every volume has exactly one, created and destroyed with it.   |
| **Viewport**        | A view of one volume and its segmentation on one canvas: camera, slab thickness, blend mode, window/level.                  |
| **RenderingEngine** | Singleton. Owns the renderer, the volumes, the viewports, and the render loop.                                              |
| **Renderer**        | Turns volumes and viewport state into pixels. One implementation: `GPURenderer` (WebGPU).                                   |
| **Brick**           | A cubic block of voxels (default 32³). Unit of loading state, empty-space skipping, and segmentation allocation.            |
| **Band**            | All the bricks sharing a z index. Image voxels become renderable band by band.                                              |

---

## 3. Architecture

Three layers, top to bottom:

1. **Application** — the `RenderingEngine`, the viewports, the tools, the SVG overlay, the loaders, and the render loop. The only layer that touches the DOM and input.
2. **State** — the single source of truth, in plain TypeScript objects: the brick store (image and segmentation voxels), the label table, and each viewport's camera, window/level, blend mode, and slab thickness.
3. **Renderer** — turns the state into pixels on each viewport canvas, behind an interface. Nothing above it depends on WebGPU.

The renderer interface has three groups:

- **Lifecycle**: initialize; volume created / destroyed; viewport canvas registered / resized / destroyed; destroy.
- **State changes**: image band resident, segmentation bricks dirtied, label table edited, and camera / window-level / blend mode / slab thickness / segmentation visibility changed.
- **Render**: draw the given viewport ids.

Voxel sampling for probes and measurements is served from the brick store.

---

## 4. Geometry & coordinate systems

- **Index space**: integer voxel coordinates `(i, j, k)`.
- **World space**: millimeters, `origin + direction * (index .* spacing)`.
- **Canvas space**: pixels in a viewport's canvas.

A segmentation shares the geometry of its image volume. Inputs on another grid are resampled to it at ingest.

---

## 5. Volume model & progressive loading

### 5.1 Storage

Voxels live in a CPU **brick store**, the authoritative data. The renderer mirrors it.

- A brick is cubic, 32³ voxels by default, and always a multiple of 4.
- Each brick is **Absent**, **Loading**, or **Resident**.
- The image store keeps the slice arrays it is handed.
- The segmentation store is sparse: a brick is allocated on first paint, so an untouched segmentation costs nothing.

The `GPURenderer` stores each image volume whole, in its native format, written band by band. A sample is bit-exact with trilinear interpolation of the stored voxels. When the depth exceeds the device's texture limit it is folded into brick-aligned tiles; a volume that still exceeds the limits is rejected at creation. For the segmentation, only painted bricks are stored.

**Value ranges.** The store computes a min/max range for every image brick, every 4³ **cell**, and every 8³ **coarse cell**, once, when a band is handed to the renderer. They drive empty-space skipping (§7.4).

- A range covers everything a trilinear sample inside the block can read: its own voxels and the voxel plane past its far faces.
- A band is therefore handed to the renderer once the first slice of the next band has landed. The last band waits for nothing.
- When the brick size is not a multiple of 8, the coarse cell is the cell.

### 5.2 Lifecycle

A volume is created from its geometry, its voxel format (Int16, Uint16, Uint8, or Float32), and an optional linear **rescale** (slope and intercept, default identity). It is renderable from the first frame.

Voxels are stored raw; the rescale is applied on sampling and rendering.

Slices are then written one by one, in any order. Each is a complete plane along the acquisition axis, at native resolution, in raw values. The store takes ownership of the array: a typed array of the volume's format is kept as-is and the loader must not modify it afterwards; anything else is converted once. A slice of the wrong length or index is rejected.

A brick becomes Resident once all its slices have arrived. Regions whose slices are missing render as empty and sample as NaN.

### 5.3 Scheduler

Slice requests are prioritized by viewport state:

- **Thin slab**: the slices intersecting the slab first, then outward along `normal`.
- **Thick slab**: the slices spanning the slab first, then the rest of the volume in order.

The scheduler is told which viewport has priority and notifies on each slice's arrival. Arrivals flag the affected viewports dirty; they re-render once per frame.

At most one newly resident band is uploaded per frame, across all volumes, in completion order.

---

## 6. Segmentation

Every image volume owns exactly one segmentation, reached through the volume.

### 6.1 Representation

Each voxel stores a set of up to K segment indices (K = 4 by default). An index is a `u16`: 1–65535, 0 = empty. Segmentations are point-sampled.

### 6.2 Label table

A 65,536-entry table holds each segment's color, fill opacity, and visibility, shared across viewports.

The segmentation exposes its volume, an editor, label style reads and writes, and the list of segments present.

### 6.3 Rendering

**Projection.** Each ray collects the distinct visible segments it meets in the slab, and each contributes once to the pixel. A segment's opacity is therefore independent of slab thickness. A ray keeps the first 8 segments it meets; hidden segments are not counted.

**Outline style (every blend mode but Composite).** A segment is a border (α ≈ 0.9) around a fill at its label opacity. The border is 1.25 voxels wide and at least one screen pixel. Segments composite front to back with the "over" operator, in the order the ray met them: `C += (1 − A) · color · α`, `A += (1 − A) · α`. The result is blended over the grayscale by `A`.

**Surface style (Composite).** A segment is a lit surface (α ≈ 0.85) ringed by a contour (α ≈ 0.9) in its unlit color. Its fill opacity is ignored.

- A ray keeps the 4 nearest segments.
- The surface normal comes from a plane fitted to the depths at which neighbouring rays first meet the segment, so the surface shows no voxel terracing. A degenerate neighbourhood falls back to a viewer-facing surface.
- The light is fixed, slightly up and left of the viewer: ambient, diffuse, and a soft specular highlight. Surfaces dim with depth.
- Segments composite nearest first.
- Tissue in front of a segment never hides it.

**Antialiasing.** A per-viewport toggle, on by default.

- Off: silhouettes and borders follow the voxel grid.
- On: each segment's coverage is its projected footprint smoothed by a 2D kernel wider than a voxel, anchored to the voxel grid. The silhouette is the coverage 0.5 contour and the border's inner edge is a higher contour. Both edges stay about one pixel wide at any zoom. Features smaller than a voxel are slightly rounded.

Antialiasing changes appearance only, never the stored voxels.

### 6.4 Editing

- **Paint segment `s`** over a brush region (sphere or circle): add `s` to each voxel's set.
- **Paint a voxel mask**: a label mask of any size, placed at an integer voxel origin and clipped to the volume, paints `s` over its nonzero voxels.
- **Erase segment `s`**: remove `s` from each voxel's set. The other segments keep rendering.
- **Set full**: painting a (K+1)th segment at a voxel evicts the lowest index.
- **Undo/redo**: per stroke, restored brick by brick.

The editor carries an active segment and groups writes into undoable strokes.

Each edit records, per brick, the box of voxels that changed. The renderer re-uploads only that box.

---

## 7. Rendering

Three rules govern every renderer:

- **A settled frame is exact.** Once input has stopped, the frame is what marching every sample of the native voxels would produce. No acceleration may change it.
- **Interaction frames may approximate.** While the view is changing, a frame may trade accuracy for speed, provided it converges to the settled frame as soon as input stops.
- **Derived data is never authoritative.** Value ranges, coarser copies of a volume, and cached layers are rebuilt from the brick store and the view state. Nothing samples or measures them in place of the stored voxels.

### 7.1 Pipeline

1. **Image raycast.** Parallel rays are cast along `normal` and marched through the slab, accumulated by the blend mode, then mapped to grayscale by window/level.
2. **Label raycast.** The same rays collect segments (§6.3).
3. **Overlay resolve.** The segment style is evaluated once per pixel, in 2D, and blended over the grayscale.

Passes 2 and 3 run only when the segmentation is visible and something has been painted.

A ray takes one sample per voxel step along its direction. The count is uncapped.

| orientation  | slab thickness | blend                 | result                        |
| ------------ | -------------- | --------------------- | ----------------------------- |
| axis-aligned | ~1 voxel       | any                   | single slice                  |
| oblique      | ~1 voxel       | any                   | oblique reslice               |
| any          | medium         | MIP / MinIP / Average | thick-slab projection         |
| any          | full volume    | MIP                   | full MIP                      |
| any          | full volume    | Composite             | orthographic volume rendering |

### 7.2 Blend modes

- **MIP**: the maximum along the ray.
- **MinIP**: the minimum along the ray.
- **Average**: the mean of the Resident samples along the ray.
- **Composite**: front-to-back accumulation.

### 7.3 Window/level

Window width and center, applied as a linear ramp into grayscale.

### 7.4 Acceleration

None of these changes a pixel.

- **Ray clipping.** Image rays are clipped to the volume. Label rays are clipped to the bounding box of the painted voxels.
- **Empty-space skipping.** A brick or cell is skipped when its value range cannot change the pixel:
  - MIP: its max is at or below the running maximum, which starts at the window low.
  - MinIP: its min is at or above the running minimum, which starts at the window high.
  - Composite: its max maps below the window low.
  - Average: only Absent bricks are skipped.

  Composite tests bricks, then cells. MIP and MinIP test bricks, then coarse cells.

- **Label skipping.** Bricks with no labeled voxel are skipped. A label ray stops once its segment set is full.
- **Leaping.** A skipped brick or cell is crossed in one step.
- **Early termination.** An image ray stops once the pixel can no longer change: in Composite when opacity saturates, in MIP when the running maximum maps to white, in MinIP when the running minimum maps to black. Label rays are unaffected, so an opaque structure never clips a segment behind it.
- **Shader specialisation.** Blend mode, debug view, and depth folding are compile-time constants. Each combination in use is its own pipeline, created on first use and cached.

### 7.5 Diagnostics

- **Empty blocks** debug view: a pink wireframe around the bricks with no in-window content. It disables leaping and early termination.
- **Fetch heatmap** debug view: each pixel shows how many voxel fetches its ray performed, on a log scale from blue (1) to red (256 or more), black for none. Acceleration stays on.
- **GPU render time**: published on the viewport after each timed frame, where the adapter supports timestamp queries.

### 7.6 Render loop

Viewports carry dirty flags, set by slice arrivals and state changes. Each frame the engine renders the dirty viewports.

A resized viewport is redrawn synchronously, so a cleared canvas is never presented.

---

## 8. Camera

- **Presets**: axial, sagittal, coronal. Each names a reference patient basis (e.g. axial: normal +z, up −y). The camera takes the volume's own direction vectors closest to that basis, flipped to face the same way. A preset view therefore always cuts along the acquisition grid.
- **State**:

  | Field        | Type     | Meaning                                                                     |
  | ------------ | -------- | --------------------------------------------------------------------------- |
  | `normal`     | `vec3`   | Unit vector ⊥ the view plane — the ray direction.                           |
  | `up`         | `vec3`   | Unit vector ⊥ `normal` — screen up. `right = normalize(normal × up)`.       |
  | `focalPoint` | `vec3`   | World point (mm) at the canvas center — gives in-plane pan and slab center. |
  | `zoom`       | `number` | World mm per viewport half-height.                                          |

- **Slices**: the slice spacing along `normal` is one voxel step along the volume axis most aligned with it. Slice `i` is the plane at depth `i × spacing` from the volume origin along `normal`. The valid range covers the voxel centers of the volume.
- **Operations**:
  - `pan` translates `focalPoint` by a world vector.
  - `zoomAt` scales `zoom` while keeping a world anchor fixed on the canvas.
  - `rotateAround` rotates `normal`, `up`, and `focalPoint` around a world pivot and axis. The pivot stays fixed on the canvas and at the same depth in the slab.
  - Slab scroll moves `focalPoint` along `normal`.
  - Slice scroll snaps the slab center to the nearest slice, then steps, and clamps to the valid range.

The camera computes world↔canvas transforms synchronously. The renderer derives its matrices from the same state.

---

## 9. Viewport

A viewport is bound to one canvas and one image volume, and exposes:

- A camera.
- Window/level, blend mode, and slab thickness.
- Segmentation visibility toggle.
- Segmentation antialiasing toggle.
- Debug view (default none).
- Last GPU render time in milliseconds, `null` when unavailable.
- Synchronous world↔canvas transforms.
- Single-voxel sampling.
- Resize and render.

---

## 10. RenderingEngine

There is one `RenderingEngine`, reached through a module-level accessor. It is initialized once; initializing again is a no-op.

- **Options**: brick size (default 32) and segmentation overlap depth K (default 4, optionally 8).
- **Volumes**: each exposes its geometry, format, rescale, segmentation, slice writes, a slice-loaded query, and rescaled voxel sampling. A volume referenced by a live viewport cannot be destroyed.
- **Viewports**: created, looked up, and destroyed through the engine.
- **Scheduler**: owned by the engine.
- **Render**: renders the given viewports, or all dirty ones.
- **Teardown**: stops the render loop, releases every viewport and volume, destroys the renderer, and resets the singleton.

---

## 11. Tools

Tools consume normalized events and call viewport, editor, and overlay APIs.

A tool's state is global to the application:

- **Active**: bound to one or more bindings and handling new gestures.
- **Passive**: existing annotations stay interactive, no new gesture starts.
- **Disabled**. A newly added tool is disabled.

Tools are managed through `engine.tools`: `add`, `setActive(tool, bindings)`, `setPassive`, `setDisabled`, `state`, `bindings`.

**Bindings.** A binding is a trigger plus an exact set of modifiers (`shift`, `ctrl`, `alt`, `meta`):

| Trigger | Shape                                                 | Drives                                                                   |
| ------- | ----------------------------------------------------- | ------------------------------------------------------------------------ |
| Button  | `{ button: 'primary' \| 'secondary' \| 'auxiliary' }` | A drag gesture (`beginDrag`).                                            |
| Wheel   | `{ wheel: true, steps? }`                             | Steps (`step`): the wheel delta times `steps` (default 1; `-1` inverts). |
| Key     | `{ key, steps }` (`KeyboardEvent.key`)                | `steps` steps (`step`) per keydown, auto-repeat included.                |

- Modifiers match exactly: a binding without modifiers does not fire while a modifier is held.
- A binding belongs to at most one tool. `setActive` replaces the tool's bindings and takes each from the tool that held it. A tool with no bindings is passive.
- A tool supports button bindings by implementing `beginDrag`, and wheel and key bindings by implementing `step`. Binding an unsupported trigger throws.
- The application sets all bindings.
- One wheel step is 100 pixels, 3 lines, or 1 page of wheel delta, so trackpads produce fractional steps. On macOS a trackpad pinch is a wheel event with `ctrl` held.

### 11.1 Camera tools

| Tool              | Action                                                 | Drag                                                                                                                                                                        | Step (wheel / key)                                                            |
| ----------------- | ------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| `PanTool`         | Translate the camera in-plane.                         | The grabbed world point follows the cursor.                                                                                                                                 | —                                                                             |
| `ZoomTool`        | Adjust `zoom`.                                         | Vertical travel, ×e⁴ per canvas height (dragging down zooms in), anchored at the press point.                                                                               | ×1.5 per step (positive steps zoom out), anchored at the cursor.              |
| `RotateTool`      | Rotate `normal` and `up`, without roll.                | Horizontal travel rotates around screen up, vertical travel around screen right, π per canvas height, pivoting on the press point.                                          | —                                                                             |
| `WindowLevelTool` | Adjust window width and center.                        | Horizontal travel scales the width, ×e² per canvas height (dragging right widens). Vertical travel shifts the center by the width per canvas height (dragging down raises). | —                                                                             |
| `SlabScrollTool`  | Scroll the slab along `normal`, slice by slice.        | Vertical travel; one canvas height spans every slice (dragging down moves along +`normal`).                                                                                 | One slice per step along +`normal`; fractional steps accumulate per viewport. |
| `CrosshairsTool`  | Linked navigation across viewports of the same volume. |                                                                                                                                                                             |                                                                               |

### 11.2 Annotation tools

| Tool                | Output                                           |
| ------------------- | ------------------------------------------------ |
| `LengthTool`        | Distance in mm between two world points.         |
| `AngleTool`         | Angle between three world points.                |
| `BidirectionalTool` | Long + short perpendicular axes.                 |
| `ArrowTool`         | Arrow pointing at a world point, optional label. |
| `RectangleROITool`  | Rectangular ROI, statistics from voxel sampling. |
| `ProbeTool`         | Single-point voxel value.                        |

Annotations are stored in world space and drawn on the SVG overlay.

### 11.3 Segmentation editing tools

| Tool         | Action                                       |
| ------------ | -------------------------------------------- |
| `BrushTool`  | Paint the active segment in a sphere/circle. |
| `EraserTool` | Erase the active segment in a region.        |

### 11.4 Segmentation creation tools

These tools capture a gesture and hand it, with the segmentation editor, to a caller-supplied callback. The callback performs the segmentation and writes voxels through the editor.

| Tool              | Gesture                                                       |
| ----------------- | ------------------------------------------------------------- |
| `BoxPromptTool`   | Drag a 3D box; emits its world-space bounds.                  |
| `PointPromptTool` | Click foreground/background points; emits the labeled points. |

---

## 12. Overlay & event layers

- **Overlay**: an SVG element over each viewport's canvas. It draws annotations, cursors, reference lines, and text, and is redrawn on camera and annotation changes.

- **Events**: the `ToolManager` listens to pointer and wheel events on each viewport's canvas and to keydown on its document. It finds the active tool holding the matching binding and hands it a normalized event: viewport, canvas point, world point, and the step count for wheel and key. Unmatched events are left untouched.
  - **Pointer**: the gesture's tool is fixed at pointerdown. The canvas captures the pointer, and other buttons and modifier changes are ignored until release. One gesture runs at a time. The canvas suppresses the context menu and middle-button autoscroll.
  - **Keyboard**: a keydown goes to the viewport under the pointer, at the last pointer position. It is ignored when focus is in an editable element (`input`, `textarea`, `select`, `contenteditable`).

---

## 13. Browser & runtime requirements

- WebGPU.
- Decode and heavy voxel operations run in Web Workers, exchanging transferable buffers with the main thread.
- The host supplies fully decoded image slices.

---

## 14. Project layout & tooling

The library ships as a single ESM-only package, `pierreangulaire` (build target `es2022`). It is a pnpm workspace: the library at the repo root, and a `playground/` Vite app for manual rendering tests.

```
pierreangulaire/
├── src/index.ts        public API entry
├── test/               Vitest suites
├── playground/         private Vite app; imports the library from source
├── tsdown.config.ts    library build
├── tsconfig.json       strict, browser libs (DOM, WebWorker, @webgpu/types)
├── vitest.config.ts    test runner
├── .oxlintrc.json      lint config
├── .oxfmtrc.json       format config
└── lefthook.yml        git hooks
```

| Concern    | Tool                                                             |
| ---------- | ---------------------------------------------------------------- |
| Runtime    | Node `>=24`, pnpm 10                                             |
| Build      | `tsdown` (Rolldown) → ESM + bundled `.d.ts`, `platform: browser` |
| Type-check | `tsc --noEmit`, `strict` + `noUncheckedIndexedAccess`            |
| Lint       | `oxlint`                                                         |
| Format     | `oxfmt`                                                          |
| Tests      | `vitest` (Node environment)                                      |
| Git hooks  | `lefthook` — pre-commit runs `oxfmt` + `oxlint` on staged files  |

The published artifact is `dist/` (`index.js` + `index.d.ts`).

---

## 15. Defaults

| Parameter                  | Default              |
| -------------------------- | -------------------- |
| Brick size                 | 32³ voxels           |
| Segmentation overlap depth | 4                    |
| Slot overflow policy       | Evict lowest index   |
| Segment fill opacity       | 0.2                  |
| Segment border             | α ≈ 0.9, 1.25 voxels |
| Segmentation antialiasing  | On                   |
| Segmentation visibility    | Visible              |
| Slab thickness             | One voxel            |
| Debug view                 | None                 |

---

## 16. Implementation status

Not built yet:

- The segmentation editor: active segment, erase, stroke grouping, undo/redo. Sphere and voxel-mask paint are exposed on the segmentation meanwhile.
- The segmentation editing and creation tools.
- The `CrosshairsTool`.
- The annotation tools and the SVG overlay.
- Scheduler prioritization: bands are uploaded in completion order.
- Interaction frames: every frame is rendered as a settled frame.
