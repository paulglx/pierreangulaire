# `pierreangulaire`

A medical 3D imaging library for the browser, implemented entirely in TypeScript.

---

## 0. Philosophy

- This lib works hard so implementers don't have to. The domain is complex but pierreangulaire must not be complicated.
- We only depend on other libraries if absolutely necessary.
- Coverage % must never go down.
- The best code is no code, we follow the KISS principle.
- Never leave room for things that don't exist yet. Every method should be used.

## 1. Scope

- 3D viewport only. A viewport shows **exactly one** grayscale image volume, plus **zero or one** segmentation volume.
- The camera is always orthographic. A viewport renders a slab of arbitrary orientation (axial / sagittal / coronal / oblique) and arbitrary thickness, accumulated by a blend mode: a thin slab yields a single slice, a thick slab yields a projection through the volume.
- Image volumes are grayscale. Appearance is controlled by window/level only.
- Segmentations are voxel-wise (labelmap) only.
- Loading and rendering are always progressive.
- Camera tools: pan, zoom, rotate (3D pivot tool), window/level, slab scroll, crosshairs.
- Annotation tools: length, angle, bidirectional, arrow, rectangle ROI, probe.
- Segmentation creation tool : Box prompt tool, Point prompt tool. those use a callback function, the caller implements the segmentation action
- Segmentation editing tools: brush, eraser.

The scope is tight and no extra feature should be extrapolated

---

## 2. Core concepts

| Concept             | Definition                                                                                                                                                                                 | Cardinality                                           |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------- |
| **Volume**          | A 3D grid of scalar voxels plus geometry (dims, spacing, origin, direction). Grayscale image data.                                                                                         | Loaded once, shared across viewports.                 |
| **Segmentation**    | A 3D label volume co-registered to an image volume's grid. Voxel-wise. Supports overlap. Built in: created and destroyed with its image volume, never managed by the consumer.             | Exactly one per image volume (1:1, always present).   |
| **Viewport**        | A view onto one image volume (and that volume's built-in segmentation, visibility toggleable): orthographic camera at any orientation, slab thickness, blend mode, window/level.           | One per canvas.                                       |
| **RenderingEngine** | Owns the active renderer, the volumes, the viewports, and the render loop.                                                                                                                 | Singleton — exactly one for the application lifetime. |
| **Renderer**        | Turns volumes and viewport state into pixels on each viewport canvas, behind a swappable interface. `GPURenderer` (WebGPU).                                                                | One active per RenderingEngine.                       |
| **Brick**           | A fixed-size cubic block of voxels (default 32³). Unit of residency, empty-space skipping, and segmentation allocation; image voxels stream and upload one brick-thick **band** at a time. | Many per volume.                                      |

A viewport references one image volume directly; that volume's built-in segmentation is rendered when visible.

---

## 3. Architecture

The library is a single TypeScript stack in three layers, top to bottom:

1. **Application / public API** — the `RenderingEngine`, the viewports, the tools, the SVG overlay, the loaders and decode workers, and the `requestAnimationFrame` render loop. This is the surface consumers touch and the only layer that handles the DOM and input.
2. **Renderer-agnostic state** — the single source of truth, held in plain TypeScript objects: the CPU-resident brick store (image and segmentation voxels), the camera, the label table, and per-viewport window/level, blend mode, and slab thickness.
3. **Renderer** — a swappable interface with exactly one active implementation, which turns the state above into pixels on each viewport canvas: the `GPURenderer` (WebGPU), mirroring bricks into GPU textures and drawing via WGSL slab-raycast pipelines.

The application layer drives the render loop and pushes state changes down; each frame it asks the active renderer to redraw the dirty viewports by id. Everything flows down through the renderer interface.

### 3.1 Layer responsibilities

Everything is TypeScript. Responsibilities split between the renderer-agnostic core, the active renderer, and the application layer.

**Renderer-agnostic core** owns the single source of truth:

- The CPU-resident **brick store** — the authoritative voxel data for every volume and segmentation — and the label table.
- Camera state, window/level, blend mode, and slab thickness.
- Voxel-write operations for segmentation editing, and on-demand voxel sampling.

**Renderer** (behind a swappable interface, §13) turns that state into pixels on each viewport canvas. The `GPURenderer` (WebGPU) owns a single `GPUDevice`/`GPUQueue`, one canvas context per viewport canvas, the WGSL slab-raycast pipelines and all draw submission, and the GPU-side mirror of brick/segmentation data (textures) plus camera matrices derived from the core's camera state.

**Application layer** owns:

- The DOM: canvas elements, resize observers, the render loop (`requestAnimationFrame`).
- All pointer / wheel / keyboard events and their normalization.
- All tools (camera, annotation, segmentation editing).
- The annotation overlay (SVG), stacked above the renderer's canvas.
- Coordinate transforms (world↔canvas) computed synchronously from the one camera state.
- Volume/segmentation loading orchestration and decode workers.
- The public, ergonomic API.

### 3.2 Renderer contract

The core holds state; the active renderer is asked to (re)draw given viewports and is notified of state changes. This contract is what makes renderers swappable.

- **On load (streamed):** full image slices written into the brick store, one by one. The renderer mirrors each band of bricks as it completes, and each dirty segmentation brick.
- **On interaction:** camera, window/level, blend mode, slab thickness, segmentation visibility, and label-table changes are pushed to the renderer.
- **Per frame:** a render signal carrying only viewport identifiers.
- **On demand:** single-voxel sampling for probes and measurements, served from the brick store.

State lives in TypeScript objects the renderer reads; the only process boundary is main-thread ↔ Web Workers (decode), crossed with transferable buffers.

---

## 4. Geometry & coordinate systems

A volume defines the mapping from voxel index space to patient/world space.

- **Index space**: integer voxel coordinates `(i, j, k)`.
- **World space**: millimeters, derived from `origin + direction * (index .* spacing)`.
- **Canvas space**: pixels in a viewport's canvas.

A segmentation shares the geometry of its image volume. Image and segmentation are sampled with identical coordinates by the renderer. Inputs not on the image grid are resampled to it at ingest.

---

## 5. Volume model & progressive loading

### 5.1 Brick pool & page table

Every volume (image and segmentation) is stored as bricks in a renderer-agnostic, CPU-resident **brick store** — the authoritative voxel data. The renderer derives its own representation from it.

- **Brick**: cubic block, default 32³ voxels; always a multiple of the 4-voxel cell (below).
- **Band**: one brick-thick slab of the volume along the acquisition axis — every brick sharing a z index. Image slices land in bands, bands flip resident as a whole, and the renderer uploads image data band by band.
- **Page table**: one entry per brick, encoding brick state and, for sparse stores, the brick's slot in a pool.
- **Brick pool**: the packed store of resident (non-empty / loaded) bricks. The CPU image store keeps the slice arrays it is handed, whole and unscattered, so a slice write costs nothing and a band is read straight from its slices; the CPU segmentation store holds per-brick arrays.

The `GPURenderer` mirrors the two kinds of volume differently. The **image volume** is dense: every brick of a loaded volume is resident and slots are never evicted, so indirection would only add cost. It is stored whole in the volume's native texel format, bands written in place as they become resident — one write per slice straight from the store's array, with no per-brick gather — and a voxel fetch needs no page-table lookup and no slot arithmetic. How the texels are laid out and fetched is the renderer's choice (§17.1 describes the current one), under one constraint: a reconstructed sample is bit-exact with trilinear interpolation of the stored voxels at their indices. Because GPUs cap texture dimensions and an exam can run to thousands of slices, the layout **folds** the depth into brick-aligned **depth tiles** whenever an axis would exceed the cap. Bricks not yet resident read as raw zero, which rescales to the intercept, and are skipped by the raymarcher through the per-brick residency flag below. The **segmentation** is sparse — most bricks are never painted — so it keeps the pool: painted bricks are packed into a slot atlas addressed through the page table (§6).

Each brick is in one of three states: **Absent**, **Loading**, or **Resident**.

Alongside the page table, each image brick carries a **value range**, computed once when its band is handed to the renderer, together with its residency flag and the segmentation occupancy flag (§7.2), in one per-brick texel. This is the acceleration structure for empty-space skipping during raycast (§7.2): because a brick's contribution depends on the current window/level and blend mode — air is signal in MinIP, background in a soft-tissue composite — the range is tested per frame against the live view state. A range covers everything a trilinear sample inside the block can read: the block's own voxels and the one voxel plane past its far faces, which the last samples in the block interpolate with. Along z that plane is the first slice of the next band, so a band is handed to the renderer — with that slice — only once it has landed too; the last band waits for nothing. It is a skip _hint_ layered over full storage: every voxel is always stored, so switching blend mode or window never loses data.

Below the brick, each image brick is also divided into **cells** of 4³ voxels, and the brick store computes a min/max **cell range** for every cell alongside the brick range (the brick range is their reduction), over the same footprint, in a single pass over the band when it is handed to the renderer. The `GPURenderer` mirrors the cell ranges into one dense 3D texture at a quarter of the volume's dimensions per axis, folded into the same depth tiles as the voxels, in the volume's native two-channel texel format (`rg16sint` / `rg16uint` / `rg8uint` / `rg32float`) so integer ranges stay exact and the rescale is applied in the shader as for voxels; it costs one sixteenth of a byte per voxel, about 3% of an int16 volume. Cell ranges are the second level of empty-space skipping (§7.2): a brick that cannot be gated as a whole — one bright vessel in a corner — is still skipped cell by cell everywhere the vessel is not. The store also reduces the cell ranges into **coarse cells** of 8³ voxels (2³ cells), mirrored into a second texture of the same format and folding at an eighth of the volume's dimensions; a coarse cell costs half the lookups of a cell along a ray, which suits the blend modes whose gate closes less often (§7.2). Coarse cells must tile a band exactly, so when the brick size is not a multiple of 8 the coarse cell is the cell itself.

### 5.2 Two-phase volume lifecycle

Geometry is known before voxel data (from headers), so allocation precedes fill. A volume is created from its geometry, its voxel format, and an optional linear **rescale** (slope and intercept, default identity) mapping stored values to physical units; it is allocated in the brick store and renderable from the first frame (the `GPURenderer` allocates the matching GPU textures). Voxels are stored raw in the native format; the rescale is applied on sampling and in the renderer, never to the stored data. Full slices are then written one by one — each a complete plane along the acquisition axis, in raw native values — as the loader delivers them. The store **takes ownership** of the array it is handed: a typed array of the volume's format is kept as-is (the loader must not modify it afterwards), anything else is converted once; a slice of the wrong length or index is rejected.

Renders run against partially-filled volumes. A brick becomes **Resident** once all slices spanning it have arrived; regions whose slices have not yet arrived are **Absent**, render as empty, and sample as NaN. A Resident band renders once the first slice of the next band has landed as well (§5.1).

### 5.3 Progressive arrival

Progressive means slices arrive **in full, one by one**, each at native resolution: the loader hands the engine complete slices, in any order, and each is written on arrival. The volume fills along the acquisition axis as its slices land; bricks flip to **Resident** band by band and become visible as soon as they complete.

### 5.4 Scheduler

Slice requests are prioritized by current viewport state:

- **Thin slab**: the slices intersecting the active slab first, then outward along the `normal` vector.
- **Thick slab**: the slices spanning the slab first, then the rest of the volume in order.

The scheduler is told which viewport has priority, accepts prioritized slice requests, and notifies on each slice's arrival. On arrival the affected viewports are flagged dirty and re-rendered once per frame (arrivals are coalesced). Making a band renderable costs main-thread time — its cell and brick ranges are computed and its voxels handed to the renderer — so at most **one newly resident band is uploaded per frame**, across all volumes, in completion order; the rest wait their turn. A burst of arrivals therefore fills the volume in band by band at the display's frame rate instead of stalling the loop for the whole burst.

---

## 6. Segmentation model

Every image volume owns **exactly one** segmentation, created automatically when the volume is created and destroyed with it, reached through the owning volume, and always present. Because storage is sparse (§5.1), an untouched segmentation allocates no bricks and costs effectively nothing until painted.

### 6.1 Representation

A segmentation supports up to **65,536 distinct segment indices** (1–65535; 0 = empty) and an **overlap depth** of K segments per voxel (default 4).

Each voxel stores a **set of up to K segment indices** ("slots"), each a `u16`:

| K (overlap depth) | Texture format | bytes/voxel | distinct labels |
| ----------------- | -------------- | ----------- | --------------- |
| 4                 | `rgba16uint`   | 8           | 65,536          |

Slots store the **full set** present at a voxel. Segmentation textures are point-sampled.

### 6.2 Label table

A 65,536-entry table holds per-segment style — color (rgb), fill opacity, and visibility — shared across all viewports showing the segmentation. The segmentation exposes its owning volume, an editor, and the means to read and write label styles and to list the segments currently present.

### 6.3 Compositing rule

**Projection along the ray.** The overlay is a **projection** of the slab: marching the slab collects the **set of distinct visible segments** encountered anywhere along the ray, and each collected segment contributes **exactly once** to the pixel. A segment's rendered opacity is therefore independent of slab thickness — a 20% fill reads as 20% whether the slab crosses the segment at one sample or three hundred. The per-ray set is capped at **8 distinct segments**, kept in front-to-back encounter order (later segments are dropped); hidden segments never consume a slot.

**In-plane styling.** In every blend mode but Composite, each projected segment renders as a **quasi-opaque border with a transparent fill**, evaluated on the segment's projected footprint in the view plane: a pixel within the border width of the footprint's boundary (an in-plane neighbor at that distance lacking the segment) contributes at near-full opacity (α ≈ 0.9), interior pixels at the segment's label opacity. The border width is a fixed number of voxels (default 1.25, matched to the anti-aliased outline thickness so the two modes read alike), widened to at least one on-screen pixel when zoomed out so borders never vanish. Segments composite **front to back** with the "over" operator, in the ray's encounter order: each contributing segment adds its premultiplied color (`color × α`) attenuated by the transmittance left by the segments in front of it, `C += (1 − A) · color · α`, `A += (1 − A) · α`. The nearest segment keeps its own hue and deeper segments show through only by what the ones in front let pass, so a thick slab crossing many segments never saturates to white. The premultiplied result is blended over the grayscale by the accumulated coverage `A`; a pixel whose ray crosses only hidden (or no) segments gets no overlay.

**Surface styling (Composite).** In Composite the overlay is not an outline: each projected segment renders as a **lit, nearly opaque surface** (α ≈ 0.85) ringed by a **quasi-opaque contour** (α ≈ 0.9) in the segment's unlit color, so a segmented organ reads as a solid in the volume rendering while what lies behind it stays faintly visible. The label's fill opacity is ignored (only its color and visibility apply). The march records, for each collected segment (the 4 nearest per ray in this mode), the **depth of its first encounter** along the ray; the resolve pass fits a **plane to those depths** over the same grid-anchored, smoothly weighted view-plane kernel the antialiasing uses, restricted to the taps that contain the segment and lightly regularised so a near-degenerate neighborhood falls back to a viewer-facing surface. The fit gives a smooth depth and a smooth slope at the pixel from a binary labelmap — it is what removes the voxel terracing — and the slope is the surface normal. The surface is shaded with a fixed light slightly up and left of the viewer (ambient + diffuse + a soft specular highlight), which darkens grazing surfaces toward the silhouette, and is dimmed with depth across the volume's extent, since an orthographic camera gives no perspective cue. Segments composite with the "over" operator **nearest first by fitted depth**, so a nearer segment all but hides a deeper one. The silhouette is the coverage `0.5` isocontour of the same kernel when antialiasing is on, and the pixel's own point-sampled membership when it is off; the contour is the band between the silhouette and the same higher coverage isocontour that bounds the outline in the other modes; shading is identical with antialiasing on or off. The overlay is still **drawn through** the image: tissue in front of a segment never attenuates it, the surface simply covers the grayscale behind it.

Full storage of the slot set is what allows a segment to be erased or hidden and the remaining segments to keep rendering. The compositing function is isolated, so it's easy to replace later.

**Antialiasing** is a per-viewport toggle (default on, §9). With it off, membership is the point-sampled projected footprint and both the silhouette and the border follow the voxel grid. With it on, each segment's coverage is computed by **low-pass filtering its projected membership with a compact, smooth 2D kernel in the view plane, wider than a voxel**; the smooth coverage in `[0, 1]` then drives **both** boundaries of the drawn segment as isocontours, so neither follows the voxel grid — at the cost of slightly rounding sub-voxel features. The outer silhouette is the coverage `0.5` contour (segment vs. background); the inner edge of the quasi-opaque outline is a **higher isocontour** (a fixed step deeper in coverage), which sits a roughly constant distance inside the boundary. Because both edges are `smoothstep` transitions of the same continuous coverage field, the border is anti-aliased on its outer _and_ inner edge. The kernel is **anchored to the voxel grid** (centred on the in-plane projection of the nearest voxel, taps spaced one in-plane voxel step apart) and weights each tap by a smooth function of its continuous in-plane distance to the sample point that falls to zero at the window edge; this makes the coverage field continuous as the sample point moves across the screen, which is what removes the staircase. The transition width of each contour tracks the on-screen pixel footprint, so edges stay crisp, roughly one pixel wide, at any zoom. In this mode the outline width is set by the gap between the two isocontours. The kernel gathers segments from neighbouring rays, each with its own encounter order, so each gathered segment takes as its depth rank the nearest slot it occupies in any tap, and segments composite in increasing rank. Antialiasing changes only appearance, never the stored slot sets, and it costs extra fetches in the overlay resolve pass (§7.2), so it can be toggled off.

### 6.4 Editing

Editing operations write voxel slot sets into the CPU-resident brick store and record, per touched brick, the brick-local box of voxels whose slots actually changed; the renderer re-uploads only that box of each dirty brick, so a small edit inside a large brick costs a small upload. Each brick also carries a count of its filled slots, so its occupancy (§7.2) is known without rescanning its voxels.

- **Paint segment `s`** over a brush region: allocate brick if **Absent**; add `s` to each voxel's slot set (fill an empty slot).
- **Paint a voxel mask**: a label mask of any size placed at an integer voxel origin (clipped to the volume) paints `s` over its nonzero voxels — the bulk path for segmentations computed outside the editor.
- **Erase segment `s`**: clear the slot holding `s`. The remaining segments render automatically.
- **Slots full** (a (K+1)th overlap at a voxel): evict the lowest index (default policy).
- **Undo/redo**: snapshot dirty bricks before a stroke; restore at brick granularity.

The editor carries an active segment, paints and erases over a brush region (sphere or circle), groups writes into undoable strokes, and supports undo/redo.

---

## 7. Rendering

Three rules govern every renderer; the rest of this section is how the `GPURenderer` meets them.

- **A settled frame is exact.** Once input has stopped, the frame is what marching every sample of the native voxels would produce. No acceleration may change it.
- **Interaction frames may approximate.** While the view is changing, a frame may trade accuracy for speed — coarser data, a cheaper overlay, a reused layer — provided it converges to the settled frame as soon as input stops.
- **Derived data is never authoritative.** Value ranges, coarser copies of a volume, and cached layers are rebuilt from the brick store and the view state; nothing samples or measures them in place of the stored voxels, and a settled frame uses one only where that leaves the frame unchanged.

### 7.1 Renderers

Rendering goes through a swappable `Renderer` interface (§13). The `RenderingEngine` holds exactly one active renderer: the `GPURenderer` (WebGPU) — one `GPUDevice` / `GPUQueue` per application; one canvas context per viewport canvas; WGSL pipelines.

### 7.2 Pipeline

One algorithm in up to three passes: an **orthographic slab raycast** of the image, then — only while the segmentation is visible — a **label raycast** along the same rays and a **screen-space overlay resolve**. In the image raycast, parallel rays are cast along the `normal` vector and marched from the near slab plane to `near + slabThickness`, accumulated by the blend mode; grayscale is mapped via window/level. The label raycast projects the segmentation along the same rays (§6.3) in a march of its own, which keeps both loops tight and lets each stop on its own terms: each sample contributes one point-sampled slot-set fetch, merged into the ray's set of up to 8 distinct visible segments, written to a screen-size integer target (`rgba32uint`, 8 packed 16-bit indices per pixel). In Composite a second target (`rgba16uint`) carries each collected segment's first-encounter depth as a 16-bit sample index, and the per-ray set is capped at the **4 nearest** segments — the surfaces are nearly opaque, so deeper ones would barely show. The depth is offset so the volume's centre sits mid-range and depths are comparable across pixels. The resolve pass then evaluates the compositing rule on that projected buffer — border test, optional antialiasing and "over" compositing, or the surface fit and shading in Composite — **once per pixel, in 2D**, and blends the overlay over the grayscale; the label raycast and the resolve are skipped entirely when the segmentation is hidden or nothing has been painted yet. Overlay cost is therefore independent of slab thickness: the neighborhood work (border test, antialiasing kernel) never multiplies with the sample count. Absent/empty bricks are skipped.

**Empty-space skipping.** For thick-slab and full-volume modes, marching every sample is dominated by trilinear fetches through regions that cannot affect the result. The march consults each brick's texel — residency and value range (§5.1) — once per brick boundary crossed, and skips the trilinear fetch when the brick cannot change the pixel under the current view state: for MIP when the brick max is at or below the running maximum, for MinIP when the brick min is at or above the running minimum, for Composite when the brick max maps below the window low (contributes zero). The MIP running maximum is seeded with the window low and the MinIP running minimum with the window high rather than ±∞: a value beyond that bound maps to the same black (or white) as the bound itself, so every brick whose whole range lies outside the window is gated from the very first sample instead of only after the ray has fetched something brighter. Average visits every resident sample (the mean depends on all of them) and divides by the number it visited, so absent bricks never dilute it. The skip never changes output: a value the gate skips at a brick boundary is captured where the ray passes through the brick that actually holds it.

**Cell-level skipping.** When the brick gate stays open, the same test can run one level down against the sample's 4³ cell range (§5.1), again looked up once per cell crossed. The brick texel is still consulted first, so a brick that gates as a whole costs one lookup and one leap, and only bricks with mixed content pay for cell lookups — at most eight per brick crossing. The cell gate is the same predicate as the brick gate at a finer granularity, so it is exact for the same reason. Which levels a blend mode consults is the renderer's choice: both gates are exact, so the choice changes speed only. The `GPURenderer` consults cells in Composite, whose gate depends only on the window and closes over all the empty space around the anatomy; MIP and MinIP consult the 8³ coarse cells (§5.1), because their gate follows each ray's own running extremum and closes less often, so the finer level's extra lookups cost more than the fetches they save. Average gates on residency alone. The image raycast binds exactly one sub-brick level — the one its blend mode consults — with that level's size and grid in the uniforms.

**Leaping.** A gated block is never stepped through sample by sample. On entering a brick or a cell the march computes analytically the index of the last sample inside it, so the block's texel is looked up once per crossing and a closed gate resumes iteration at the first sample past the block in a single step. Label rays are first clipped to the bounding box of every voxel painted so far, widened by the half voxel over which a sample still rounds to a painted voxel, so a small segmentation in a large volume costs only the rays that cross it and only along the stretch where labels can exist; the box only ever grows, since painting never removes a brick. Inside it the label raycast leaps unoccupied bricks the same way, over the box whose samples read that segmentation brick — the brick's box shifted back by half a voxel. The exit is biased inward by a small margin so floating-point error can never claim a sample that belongs to the next block: a sample that close to a face is attributed afresh on arrival. Leaping therefore visits exactly the samples the gates would have accepted and never changes output. It is disabled by the empty-blocks debug view (§9), which walks every sample to draw brick outlines.

**Segmentation-space skipping.** The same per-brick texel carries a segmentation occupancy flag, set exactly on the bricks that hold a labeled voxel. The point-sampled fetch rounds to the nearest voxel, so a sample in the last half voxel of a brick reads the next brick over: the flag is therefore looked up at the brick of the **rounded** voxel — the brick the fetch will actually read — looked up once per brick crossed like the image brick's texel, rather than at the brick containing the sample. No dilation is needed, so a brick is walked for labels only if it holds some. Samples in unmarked bricks skip the segmentation fetch entirely — most of a thick-slab ray crosses unlabeled space. A ray whose segment set is already full (8 distinct segments) also stops fetching. Like the value-range gate, this never changes output.

**Ray clipping.** Before marching, the sample index range where the slab segment overlaps the volume bounds is computed analytically, for thin and thick slabs alike. This is the only bounds test: samples inside the range are never re-checked. Rays that miss the volume return background immediately, and the portions of a thick slab outside the volume are never iterated.

**Shader specialisation.** Blend mode, the debug view, and whether the volume's depth is folded into tiles (§5.1) are compile-time constants of the image raycast shader, not uniforms. Each combination in use is its own render pipeline, created on first use and cached, so the compiler strips every path the view cannot take — a MIP viewport marches a loop of step, gate, fetch, max, with no live-register cost for the other modes, and a volume that fits one tile, as nearly all do, pays no tile arithmetic per fetch. The texel size of the voxel texture is passed as a uniform so a fetch multiplies instead of dividing. The label raycast depends on neither the blend mode nor the voxel format; it has an outline variant and a surface variant (Composite), the latter adding the first-encounter depth target, and the resolve pass has the matching two. With the overlay hidden neither runs and the integer targets are never touched.

**Early ray termination.** Image accumulation stops once the grayscale can no longer change: in Composite when accumulated opacity saturates, in MIP when the running maximum already maps to full white, in MinIP when the running minimum already maps to black — window/level clamps the ramp, so deeper samples cannot change the pixel. Average never terminates early. The label raycast is unaffected by it, so an in-front opaque structure never clips a segment projected from behind it; a label ray stops early only once its segment set is full. Like the gates, termination is exact: it only ever skips samples whose contribution is already clamped away.

These optimizations target the marching-heavy thick-slab and full-volume paths and cost thin-slab views (the default, ~1 sample per ray) nothing.

**Instrumentation.** Two diagnostics expose what the march actually does. The fetch-heatmap debug view (§9) replaces the grayscale with a per-pixel count of trilinear fetches the ray performed, on a log scale from blue (one fetch, the single-slab cost) through green and yellow to red (256 or more), black where the ray fetched nothing; unlike the empty-blocks view it leaves gating, leaping, and termination active, so it shows the real cost distribution. Where the adapter supports timestamp queries, the `GPURenderer` brackets each viewport's frame (raycast pass start to last pass end) and publishes the GPU duration on the viewport once the readback resolves (§9); a viewport whose previous readback is still in flight is simply not timed that frame.

Sample count per ray scales with slab thickness at the volume's voxel pitch **along the ray** — one sample per index-space step in the slab direction, so anisotropic volumes are not oversampled along their coarse axes and arbitrarily deep stacks are never undersampled. The count is uncapped: ray clipping bounds the marched range to the volume overlap, so per-ray work is bounded by the volume's extent along the ray. One pipeline spans the full range of views:

| orientation          | slab thickness | blend                 | result                        |
| -------------------- | -------------- | --------------------- | ----------------------------- |
| axis-aligned         | ~1 voxel       | any                   | single slice                  |
| oblique (any normal) | ~1 voxel       | any                   | oblique reslice               |
| any                  | medium         | MIP / MinIP / Average | thick-slab projection         |
| any                  | full volume    | MIP                   | full MIP                      |
| any                  | full volume    | Composite             | orthographic volume rendering |

### 7.3 Blend modes

Composite, MIP, MinIP, and Average. Blend mode and slab thickness are viewport-level properties.

### 7.4 Window/level

The image appearance is window/level only (window width and window center), applied as a linear ramp into grayscale.

### 7.5 Render loop

The loop lives in TypeScript. Viewports carry dirty flags. Each frame, the `RenderingEngine` renders the dirty viewports through the active renderer. Brick arrivals and state changes set dirty flags; newly resident bands are uploaded one per frame (§5.4). A resize is the exception: changing a canvas's size clears it, and resize notifications are delivered after the frame's render callback, so the engine redraws the resized viewport synchronously in the same call rather than waiting for the next frame — a cleared canvas is never presented. The loop is stopped on engine teardown (§10).

---

## 8. Camera

The camera is always orthographic.

- **Orientation**: preset axes (axial, sagittal, coronal) or an arbitrary oblique `normal`.
- **Presets follow the volume grid, never the patient axes.** Each preset names a reference patient basis (e.g. axial: normal +z, up −y). The camera axes are the volume's own direction vectors snapped to that reference: the direction vector with the largest absolute dot product against the reference normal is claimed as `normal`, then the closest remaining one as `up`, each flipped so its dot product with the reference is positive. A preset view therefore always cuts along the acquisition grid — an obliquely acquired or gantry-tilted exam appears upright, slices render on their native planes without oblique resampling, and a flipped or permuted direction matrix still faces the patient the conventional way. There is no world-axis-aligned preset mode; true patient-axis planes on an oblique exam are reached by rotating `normal`.
- **State** — the bare-minimum set that is stored and reapplied as-is (7 degrees of freedom):

  | Field        | Type     | Meaning                                                                        |
  | ------------ | -------- | ------------------------------------------------------------------------------ |
  | `normal`     | `vec3`   | Unit vector ⊥ the view plane — the look / ray-march direction.                 |
  | `up`         | `vec3`   | Unit vector ⊥ `normal` — screen up (roll). `right = normalize(normal × up)`.   |
  | `focalPoint` | `vec3`   | World-space point (mm) at the canvas center — supplies in-plane pan and depth. |
  | `zoom`       | `number` | Orthographic zoom (world mm per viewport half-height).                         |

  A `position` is derivable as `focalPoint + normal * d` for any `d` (the rendered image is invariant to camera translation along `normal`), and the slab center is `focalPoint` projected onto `normal`.

- **Slab navigation**: relative scrolling along the `normal` vector is an _operation_ that moves `focalPoint` along `normal`; the slab center is therefore read from `focalPoint`.
- **Slices**: the slice spacing along `normal` is the spacing of the volume axis most aligned with `normal`, divided by the absolute cosine between them, i.e. one voxel step along that axis. Slice `i` is the plane at depth `i × spacing` from the volume origin along `normal`; the valid range covers the voxel centers of the volume. Scrolling by slices snaps the slab center onto the nearest slice first, then steps, and clamps to the valid range; on a preset view the slab center therefore always lands on a voxel plane.
- **Operations**: `pan` translates `focalPoint` by a world vector; `zoomAt` scales `zoom` by a factor while keeping a world anchor point fixed on the canvas; `rotateAround` rotates `normal`, `up`, and `focalPoint` around a world pivot and axis, which leaves the pivot fixed on the canvas and at the same depth in the slab.

Camera state lives in TypeScript as the single source of truth. It computes world↔canvas transforms synchronously for the overlay, and the active renderer derives the view and orthographic-projection matrices from the same state.

---

## 9. Viewport

A viewport is bound to one canvas and one image volume, and exposes:

- A camera (§8).
- Visibility toggle for the volume's built-in segmentation.
- Antialiasing toggle for the segmentation (§6.3).
- Debug view (default none). **Empty blocks** draws a pink wireframe around the edges of bricks with no in-window content — the empty space the raycast skips (§7.2) — and disables early ray termination and brick leaping so the whole skipped structure is visible. **Fetch heatmap** colors each pixel by the number of trilinear fetches its ray performed (§7.2) with all skipping left active. Diagnostic only.
- Last GPU render time in milliseconds (§7.2), `null` until the first timed frame or when the adapter has no timestamp queries.
- Window/level, blend mode, and slab thickness.
- Synchronous world↔canvas coordinate transforms (computed TS-side).
- On-demand single-voxel sampling (reads the CPU-resident brick store).
- Resize and render.

---

## 10. RenderingEngine

There is exactly one `RenderingEngine` for the lifetime of the application, reached through a module-level accessor that always returns the same instance. Initialization happens once before first use; calling it again is a no-op.

- **Options**: brick size (default 32) and segmentation overlap depth K (default 4, optionally 8).
- **Volumes**: created from geometry, a voxel format (Int16, Uint16, Uint8, or Float32), and an optional rescale; each volume exposes its geometry, format, rescale, built-in segmentation, slice writes, a slice-loaded query, and rescaled voxel sampling. Destroying a volume releases its brick store and the renderer's mirror of it; a volume still referenced by a live viewport cannot be destroyed — destroy the viewport first.
- **Viewports**: created, looked up, and destroyed through the engine.
- **Scheduler**: owned by the engine (§5.4).
- **Render**: a single entry point that renders the given viewports, or all dirty ones when unspecified.
- **Teardown**: destroying the engine stops the render loop, releases every viewport and volume, tears down the active renderer (the `GPURenderer` destroys its device), and resets the singleton so a later init starts fresh.

---

## 11. Tools

Tools are TypeScript. They consume normalized interaction events and call viewport / editor / overlay APIs.

Tool activation is **global**. A tool is registered once and is in exactly one state — active (bound to one or more bindings and handling new gestures), passive (existing annotations stay interactive but no new gestures start), or disabled — for the whole application. That state applies to every viewport. Tools are registered and activated through the engine's `ToolManager` (`engine.tools`): `add`, `setActive(tool, bindings)`, `setPassive`, `setDisabled`, `state`, `bindings`. A newly added tool is disabled.

**Bindings.** A binding is a trigger plus an exact set of modifiers (`shift`, `ctrl`, `alt`, `meta`):

| Trigger | Shape                                                 | Drives                                                                                                   |
| ------- | ----------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| Button  | `{ button: 'primary' \| 'secondary' \| 'auxiliary' }` | A drag gesture (`beginDrag`).                                                                            |
| Wheel   | `{ wheel: true, steps? }`                             | Steps (`step`), signed by the wheel delta and multiplied by `steps` (default 1; `-1` inverts the wheel). |
| Key     | `{ key, steps }` (`KeyboardEvent.key`)                | `steps` steps (`step`) per keydown, auto-repeat included.                                                |

- Modifiers match exactly: a binding without modifiers does not fire while any modifier is held, and vice versa. Order and duplicates do not matter.
- A binding belongs to at most one tool. `setActive` replaces the tool's bindings and takes each of them away from whichever tool held it; a tool left with no bindings drops to passive, as does a tool activated with none.
- A tool declares the triggers it supports by implementing `beginDrag` (button bindings) and/or `step` (wheel and key bindings); binding an unsupported trigger throws.
- The library ships no default bindings; the application sets them all.
- One wheel step is 100 pixels, 3 lines, or 1 page of wheel delta; trackpads therefore produce fractional steps. On macOS a trackpad pinch arrives as a wheel event with `ctrl` held, so a `ctrl` wheel binding to `ZoomTool` gives pinch-to-zoom.

### 11.1 Camera tools

| Tool              | Action                                                 | Drag                                                                                                                                                                                                                      | Step (wheel / key)                                                            |
| ----------------- | ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| `PanTool`         | Translate camera in-plane.                             | The grabbed world point follows the cursor 1:1.                                                                                                                                                                           | —                                                                             |
| `ZoomTool`        | Adjust `zoom` (orthographic zoom).                     | Vertical travel, exponential (×e⁴ per canvas height, dragging down zooms in), anchored at the press point.                                                                                                                | ×1.5 per step (positive steps zoom out), anchored at the cursor.              |
| `RotateTool`      | Rotate `normal` and `up` (oblique reslice, no roll).   | Horizontal travel rotates around screen up, vertical travel around screen right, π per canvas height, pivoting on the press point.                                                                                        | —                                                                             |
| `WindowLevelTool` | Adjust window width and center.                        | Horizontal travel scales the width exponentially (×e² per canvas height, dragging right widens); vertical travel shifts the center by the current width per canvas height (dragging down raises it, darkening the image). | —                                                                             |
| `SlabScrollTool`  | Scroll the slab position along the `normal` vector.    | Vertical travel; one canvas height spans every slice of the volume (dragging down moves along +`normal`).                                                                                                                 | One slice per step along +`normal`; fractional steps accumulate per viewport. |
| `CrosshairsTool`  | Linked navigation across viewports of the same volume. |                                                                                                                                                                                                                           |                                                                               |

Slab scrolling snaps to slices and clamps to the volume (§8).

### 11.2 Annotation tools

| Tool                | Output                                           |
| ------------------- | ------------------------------------------------ |
| `LengthTool`        | Distance in mm between two world points.         |
| `AngleTool`         | Angle between three world points.                |
| `BidirectionalTool` | Long + short perpendicular axes.                 |
| `ArrowTool`         | Arrow pointing at a world point, optional label. |
| `RectangleROITool`  | Rectangular ROI, statistics from voxel sampling. |
| `ProbeTool`         | Single-point voxel value.                        |

Annotations are stored as world-space geometry and rendered to the SVG overlay via the world→canvas transform.

### 11.3 Segmentation editing tools

| Tool         | Action                                       |
| ------------ | -------------------------------------------- |
| `BrushTool`  | Paint the active segment in a sphere/circle. |
| `EraserTool` | Clear the active segment in a region.        |

These call the segmentation editor, which writes voxel slots and triggers dirty-brick upload.

### 11.4 Segmentation creation (prompt) tools

These tools capture a prompt gesture and hand it to a caller-supplied callback. The callback (e.g. a model inference call) performs the segmentation and writes voxels through the editor it is given.

| Tool              | Gesture                                                       |
| ----------------- | ------------------------------------------------------------- |
| `BoxPromptTool`   | Drag a 3D box; emits its world-space bounds.                  |
| `PointPromptTool` | Click foreground/background points; emits the labeled points. |

The callback receives the prompt geometry (box bounds, or labeled points) together with the target segmentation editor.

---

## 12. Overlay & event layers

- **OverlayLayer**: an SVG element positioned over each viewport's render canvas. Renders annotations, cursors, reference lines, and text. Redrawn on camera change and on annotation change. Segmentations render through the volume pipeline.

- **Event layer**: the `ToolManager` attaches to each viewport's canvas when the viewport is created and detaches when it is destroyed. It listens to native pointer and wheel events on the canvas and keydown on the canvas's document, resolves the event's trigger and modifiers to the active tool holding that binding, and hands the tool a normalized event (viewport, canvas point in canvas pixels, world point; plus the step count for wheel and key). Events no binding matches are left untouched.
  - **Pointer**: the gesture's tool is fixed at pointerdown; the canvas captures the pointer so the drag continues outside it, and other buttons or modifier changes are ignored until the pointer is released. One gesture runs at a time. The canvas suppresses the context menu and middle-button autoscroll.
  - **Keyboard**: a keydown goes to the viewport under the pointer (the last one the pointer moved over, cleared when it leaves), at the last pointer position; nothing happens when no viewport is hovered or when focus is in an editable element (`input`, `textarea`, `select`, `contenteditable`).
  - **Touch** is not handled.

---

## 13. Renderer interface

Renderers are swappable behind a single interface; nothing above it depends on WebGPU. An implementation receives the renderer-agnostic state (brick store, label table, camera, per-viewport view state) and is responsible only for producing pixels.

The interface groups into: lifecycle (initialize; volume created / destroyed; register / resize / destroy a viewport canvas; destroy the renderer itself); state-sync notifications (image band resident, segmentation bricks dirtied, label-table edit, and camera / window-level / blend / slab / segmentation-visibility changes); and render (draw the given viewport ids). Identifiers are plain string ids / object references.

The rest of the engine surface is ordinary TypeScript: viewport lifecycle; volume create and destroy plus slice writes and slice-loaded queries (volume creation also allocates the built-in segmentation); segmentation access by owning volume, label edits, paint / erase, stroke grouping, and undo / redo; viewport state setters (attached volume, segmentation visibility, camera, window/level, blend mode, slab thickness); and on-demand voxel sampling.

---

## 14. Browser & runtime requirements

- WebGPU (`GPURenderer`).
- The `GPURenderer`'s device/context/present run on the main thread. Decode and heavy voxel operations run in Web Workers.
- The host supplies fully decoded image slices.

---

## 15. Project layout & tooling

The library ships as a single ESM-only package, `pierreangulaire`, targeting modern browsers (build target `es2022`). It is a pnpm workspace: the library lives at the repo root, with a `playground/` Vite app as a workspace member for manual rendering tests.

```
pierreangulaire/
├── src/index.ts        public API entry (the only published source)
├── test/               Vitest suites
├── playground/         private Vite app; imports the library via a source alias
├── tsdown.config.ts    library build
├── tsconfig.json       strict, browser libs (DOM, WebWorker, @webgpu/types)
├── vitest.config.ts    test runner
├── .oxlintrc.json      lint config
├── .oxfmtrc.json       format config
└── lefthook.yml        git hooks
```

| Concern    | Tool                                                                     |
| ---------- | ------------------------------------------------------------------------ |
| Runtime    | Node `>=24`, pnpm 10                                                     |
| Build      | `tsdown` (Rolldown) → ESM + bundled `.d.ts`, `platform: browser`         |
| Type-check | `tsc --noEmit`, `strict` + `noUncheckedIndexedAccess`                    |
| Lint       | `oxlint`                                                                 |
| Format     | `oxfmt`                                                                  |
| Tests      | `vitest` (Node environment; browser mode to be added for renderer tests) |
| Git hooks  | `lefthook` — pre-commit runs `oxfmt --check` + `oxlint` on staged files  |

The published artifact is `dist/` (`index.js` + `index.d.ts`); only `src/` is shipped as source of truth. The playground resolves the `pierreangulaire` import to `src/index.ts` directly, so it renders against live source with no build step.

---

## 16. Defaults

| Parameter                      | Default                                                                                                                                                |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Brick size                     | 32³ voxels                                                                                                                                             |
| Segmentation overlap depth (K) | 4 (`rgba16uint`)                                                                                                                                       |
| Distinct segment indices       | 65,536 (1–65535; 0 = empty)                                                                                                                            |
| Overlap compositing            | "Over", front to back — every visible segment contributes by what the ones in front let pass                                                           |
| Segment border                 | Quasi-opaque (α ≈ 0.9), 1.25 voxels wide, in the view plane                                                                                            |
| Segment fill opacity           | 0.2 (per-segment, from the label table)                                                                                                                |
| Segment style in Composite     | Lit surface (α ≈ 0.85) with a quasi-opaque contour, drawn through the image; fill opacity ignored                                                      |
| Segmentation antialiasing      | On (per-viewport, toggleable)                                                                                                                          |
| Slot overflow policy           | Evict lowest index                                                                                                                                     |
| Segmentation sampling          | Nearest (point)                                                                                                                                        |
| Segmentation visibility        | Visible (per viewport, toggleable)                                                                                                                     |
| Image sampling                 | Linear, bit-exact with interpolation at voxel indices                                                                                                  |
| Image voxel storage            | Native format — CPU per-slice arrays owned by the store, mirrored whole on the GPU with its depth folded into brick-aligned tiles past the texture cap |
| Loading                        | Progressive, full slice by slice, always                                                                                                               |
| Projection                     | Orthographic, always                                                                                                                                   |
| Default slab thickness         | One voxel (thin slab)                                                                                                                                  |

---

## 17. Implementation status

The codebase currently implements the **minimal grayscale rendering path** end to end — load a volume from geometry, stream its slices, and render it in orthographic slab viewports through the `GPURenderer` — plus the **segmentation model and its rendering**. Everything below conforms to the model defined above; the rest of the surface is not built yet.

### 17.1 Implemented

- **Geometry & coordinates** (§4): `VolumeGeometry` with index↔world transforms.
- **Brick store** (§5.1–5.3): page table with `Absent` / `Loading` / `Resident` states, the slice arrays the loader hands over kept as-is in the volume's native format (converted once when another element type arrives), bands flipping `Resident` as their last slice lands and turning dirty once the next band's first slice has landed too, per-band cell, coarse cell and brick ranges over the trilinear footprint computed in one pass when a dirty band is read, and on-demand voxel sampling (NaN for slices not yet written).
- **Volume** (§5.2): two-phase lifecycle (geometry first, slices streamed), optional rescale, slice writes, slice-loaded query, rescaled voxel sampling.
- **Camera** (§8): orthographic camera (`normal`, `up`, `focalPoint`, `zoom`), `axial` / `coronal` / `sagittal` presets snapped to the volume grid, synchronous world↔canvas transforms, slab scroll along `normal`, slice spacing / range and snapped slice scrolling, `pan` / `zoomAt` / `rotateAround`.
- **Tools & event layer** (§11, §12): the `ToolManager` with global tool states, button / wheel / key bindings with exact modifiers, binding takeover, and pointer / wheel / keyboard dispatch; the camera tools `PanTool`, `ZoomTool`, `SlabScrollTool`, `RotateTool`, and `WindowLevelTool`.
- **Viewport** (§9): one canvas + one volume, window/level, blend mode, slab thickness, voxel sampling.
- **RenderingEngine** (§10): singleton module accessor + one-time async init, the global `ToolManager`, `createVolume` / `createViewport`, volume and viewport destruction (a volume referenced by a live viewport is rejected), full engine teardown (stops the loop, releases resources, destroys the renderer, resets the singleton), and a `requestAnimationFrame` loop that uploads at most one newly resident band and every dirty segmentation brick, then redraws dirty viewports.
- **GPURenderer** (§7, §13): WebGPU orthographic slab raycast in WGSL, one canvas context per viewport. Each image volume is one dense 2D-array texture in its native texel format (`r16sint` / `r16uint` / `r8uint` / `r32float`), one layer per slice at the volume's own width and height, its depth folded into brick-aligned tiles along x when it exceeds `maxTextureArrayLayers` (§5.1), allocated at creation and filled band by band in place as bands become resident — one write per slice straight from the store's array, one for the band's cell ranges, and one for the band's row of per-brick texels; a volume whose height, or width times tile count, exceeds `maxTextureDimension2D`, or whose cell-range texture would exceed `maxTextureDimension3D`, is rejected at creation. The image raycast reconstructs trilinear samples from two `textureGather` calls, one per z plane, each returning the four raw texels around the sample through a non-filtering sampler (the base corner is clamped once, scaled by the texel size passed as a uniform, and each plane is remapped into its tile only in the pipelines specialised for a folded volume), interpolates them itself so the result is bit-exact, applies the rescale once to the interpolated value, and skips non-resident bricks through the per-brick texel. A second dense 3D texture at a quarter of the volume's dimensions, folded into the same depth tiles, carries the 4³ **cell ranges** (§5.1) in the volume's native two-channel format, written per band alongside the voxels, and a third at an eighth carries the 8³ **coarse cell ranges** the same way; a viewport's image bind group holds whichever of the two its blend mode consults. A `r32sint` **page-table texture** (one texel per brick) carries only the segmentation atlas slot as a packed slot coordinate (10 bits per axis, offset by one so 0 = unpainted). The image raycast has one bind-group layout and one shader module per texel type (`f32` / `i32` / `u32`) and one render pipeline per (texel type, blend mode, debug view, folded or not) combination, specialised through WGSL `override` constants (§7.2) and created on first use; the label raycast has one layout and an outline and a surface pipeline, created with the renderer. When the adapter offers `timestamp-query` each viewport carries a two-entry query set plus resolve and readback buffers, and the measured frame time is published on the viewport.
- **Blend modes** (§7.3): MIP, MinIP, Average. Composite is a basic front-to-back accumulation (grayscale used as opacity).
- **Empty-space skipping, segmentation-space skipping & early ray termination** (§5.1, §7.2): a small `rgba32float` 3D texture (one texel per brick) carries the per-image-brick min/max value range in rescaled units, computed on residency, plus an undilated segmentation occupancy flag, maintained on segmentation upload and read at the rounded voxel's brick; the range gates the per-sample trilinear fetch per blend mode against the live window/level (MIP and MinIP seeded at the window bound), in Composite a brick that passes is gated again against its 4³ cell range and in MIP and MinIP against its 8³ coarse cell range, the occupancy flag gates all segmentation sampling in the label raycast, whose rays are clipped to the painted voxels' bounding box (tracked from the uploaded regions and passed as uniforms), and rays are clipped analytically to the volume bounds before marching. A gated brick or cell, and an unoccupied brick in the label raycast, is leapt in one step (§7.2). Composite, MIP, and MinIP end the image ray once the grayscale is clamped; a label ray ends once its segment set is full. A per-viewport **debug view** (§9) draws the skipped bricks as a pink wireframe or the per-pixel fetch count as a heatmap.
- **Segmentation** (§6.1–6.2): built-in 1:1 segmentation per volume with K=4 slot sets, stored sparsely — CPU voxels live in per-brick arrays allocated on first paint, and the `GPURenderer` packs painted bricks into a **`rgba16uint` slot atlas** (created on first paint, grown as a cube of slots and copied in place) addressed through the packed slot coordinate in the page-table texture, so an untouched segmentation allocates no voxel storage. Sphere and voxel-mask paint writes with slot-overflow eviction (lowest index), present-segment listing, the label table (color / opacity / visibility, versioned) maintained as a packed array mirrored to a per-volume storage buffer re-uploaded when its version changes, and dirty-region sync through the renderer contract: each paint grows a per-brick box of the voxels it changed, the engine hands those regions to the renderer once per frame, and the renderer writes only that sub-box of the brick into its atlas slot (a fresh slot is zero-initialized, so a partial first write is complete) and takes the occupancy flag from the brick's filled-slot count.
- **Segmentation rendering** (§6.3): point-sampled slot sets projected by the label raycast and composited in the resolve pass — quasi-opaque border (1.25 voxels wide) where an in-plane neighbor lacks the segment, transparent fill inside, visible segments composited front to back with the "over" operator in encounter order and blended over the grayscale — with per-viewport visibility and antialiasing toggles (antialiasing derives a smooth silhouette and outline from a grid-anchored, continuous blurred coverage field with a screen-space-adaptive edge, on by default). In Composite the overlay is instead a lit, slightly translucent surface with a contour per segment, shaded from a plane fitted to the first-encounter depths the march records in a second `rgba16uint` target for the 4 nearest segments per ray, ordered nearest first and drawn through the image.

### 17.2 Simplifications

- Every frame is rendered as a settled frame (§7): there is no interaction-quality path, no coarser copy of a volume, and no cached layer. Each frame re-marches the native voxels, and the labels when visible, and presents straight to the canvas.
- The image volume is a single dense texture: there is no residency budget or eviction, so a volume must fit in GPU memory in its native format (plus about 3.5% for the cell-range and coarse-cell-range textures), and its height and its width times the depth-tile count must fit `maxTextureDimension2D`. Depth tiles fold only along x; folding along y as well is not needed until exams that overflow it appear. Because volume textures and the staging for brick uploads can be large, the device is requested with the adapter's maximum `maxBufferSize`, `maxTextureDimension2D`, `maxTextureDimension3D`, and `maxTextureArrayLayers`.
- Trilinear image reconstruction is interpolated in the shader from gathered raw texels rather than by a filtering sampler, which integer formats do not support and which would not be bit-exact.
- The segmentation atlas is a cube of slots sized to the smallest side that holds the painted-brick count. Slots are handed out in cube-shell order (all slots with a larger maximum coordinate come later), so growing the side never moves an existing slot and growth is a single sub-box copy. It holds at most `⌊maxTextureDimension3D / brickSize⌋³` painted bricks (capped at 1024 slots per axis by the packed coordinate); in practice GPU memory runs out first, since each 32³ slot costs 256 KiB.
- Voxel writes are exposed directly on the segmentation (sphere and voxel-mask paint); the editor abstraction (§6.4 — active segment, erase, stroke grouping, undo/redo) is not built yet.
- Segmentation atlas slots are only ever allocated; a brick fully erased later keeps its slot until the volume is destroyed (reclamation waits for the eraser, §6.4).
- The scheduler (§5.4) is not prioritized: resident bands are uploaded one per frame in completion order, volumes in creation order.

### 17.3 Not yet implemented

The segmentation editor (§6.4 — erase, stroke grouping, undo/redo) and the editing/prompt tools (§11.3–11.4), the `CrosshairsTool` (§11.1), the annotation tools and the SVG overlay (§11.2, §12), the prioritized scheduler (§5.4), a software `CPURenderer` behind the `Renderer` interface (§13), and GPU compute fast paths (gradient precompute, histogram auto window/level).
