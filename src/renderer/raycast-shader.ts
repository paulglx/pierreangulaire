import type { TexelType } from './atlas';

const SHARED = /* wgsl */ `
struct Uniforms {
  right: vec3<f32>,
  halfWidth: f32,
  trueUp: vec3<f32>,
  halfHeight: f32,
  normal: vec3<f32>,
  slabThickness: f32,
  focalPoint: vec3<f32>,
  sampleCount: f32,
  dirCol0: vec3<f32>,
  windowCenter: f32,
  dirCol1: vec3<f32>,
  windowWidth: f32,
  dirCol2: vec3<f32>,
  segAntialias: f32,
  origin: vec3<f32>,
  pixelVoxels: f32,
  spacing: vec3<f32>,
  brickSize: f32,
  dims: vec3<f32>,
  rescaleSlope: f32,
  bricksPerAxis: vec3<f32>,
  rescaleIntercept: f32,
  cellsPerAxis: vec3<f32>,
  cellSize: f32,
  tileDepth: f32,
  tiles: f32,
  texelSize: vec2<f32>,
  labelLow: vec3<f32>,
  labelHigh: vec3<f32>,
};

@group(0) @binding(0) var<uniform> U: Uniforms;

struct VertexOut {
  @builtin(position) position: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) index: u32) -> VertexOut {
  var corners = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  var out: VertexOut;
  out.position = vec4<f32>(corners[index], 0.0, 1.0);
  out.uv = corners[index];
  return out;
}

fn worldDirToIndex(v: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(
    dot(v, U.dirCol0) / U.spacing.x,
    dot(v, U.dirCol1) / U.spacing.y,
    dot(v, U.dirCol2) / U.spacing.z,
  );
}

fn worldToIndex(p: vec3<f32>) -> vec3<f32> {
  return worldDirToIndex(p - U.origin);
}

fn indexDirToWorld(v: vec3<f32>) -> vec3<f32> {
  return U.dirCol0 * (v.x * U.spacing.x)
    + U.dirCol1 * (v.y * U.spacing.y)
    + U.dirCol2 * (v.z * U.spacing.z);
}

fn viewPlanePoint(uv: vec2<f32>) -> vec3<f32> {
  return U.focalPoint + U.right * (uv.x * U.halfWidth) + U.trueUp * (uv.y * U.halfHeight);
}
`;

const RAY = /* wgsl */ `
const LEAP_MARGIN = 0.02;

struct Ray {
  start: vec3<f32>,
  step: vec3<f32>,
  inverse: vec3<f32>,
  exitFace: vec3<f32>,
  inset: vec3<f32>,
  still: vec3<f32>,
  first: i32,
  last: i32,
};

fn clipAxis(startC: f32, dirC: f32, loC: f32, hiC: f32, t: vec2<f32>) -> vec2<f32> {
  if (abs(dirC) < 1e-6) {
    if (startC < loC || startC > hiC) {
      return vec2<f32>(1.0, 0.0);
    }
    return t;
  }
  let a = (loC - startC) / dirC;
  let b = (hiC - startC) / dirC;
  return vec2<f32>(max(t.x, min(a, b)), min(t.y, max(a, b)));
}

fn castRay(uv: vec2<f32>, low: vec3<f32>, high: vec3<f32>) -> Ray {
  let plane = viewPlanePoint(uv);
  let lastIndex = max(U.sampleCount, 1.0) - 1.0;
  var ray: Ray;
  ray.start = worldToIndex(plane);
  ray.step = vec3<f32>(0.0);
  if (lastIndex > 0.0) {
    ray.start = worldToIndex(plane - U.normal * (U.slabThickness * 0.5));
    ray.step = worldDirToIndex(U.normal) * (U.slabThickness / lastIndex);
  }
  let moving = abs(ray.step) > vec3<f32>(1e-12);
  let forward = ray.step > vec3<f32>(0.0);
  ray.inverse = select(vec3<f32>(0.0), vec3<f32>(1.0) / select(vec3<f32>(1.0), ray.step, moving), moving);
  ray.still = select(vec3<f32>(1.0e30), vec3<f32>(0.0), moving);
  ray.exitFace = select(vec3<f32>(0.0), vec3<f32>(1.0), forward);
  ray.inset = select(vec3<f32>(LEAP_MARGIN), vec3<f32>(-LEAP_MARGIN), forward);

  var t = vec2<f32>(0.0, lastIndex);
  t = clipAxis(ray.start.x, ray.step.x, low.x, high.x, t);
  t = clipAxis(ray.start.y, ray.step.y, low.y, high.y, t);
  t = clipAxis(ray.start.z, ray.step.z, low.z, high.z, t);
  ray.first = 0;
  ray.last = -1;
  if (t.x <= t.y) {
    ray.first = i32(ceil(t.x - 1e-4));
    ray.last = i32(floor(t.y + 1e-4));
  }
  return ray;
}

fn lastSampleInside(lo: vec3<f32>, size: f32, ray: Ray) -> i32 {
  let t = (lo + ray.exitFace * size + ray.inset - ray.start) * ray.inverse + ray.still;
  return i32(clamp(floor(min(min(t.x, t.y), t.z)), -2.0e9, 2.0e9));
}
`;

export function imageShader(texelType: TexelType): string {
  return /* wgsl */ `
${SHARED}
${RAY}
override BLEND_MODE: u32;
override DEBUG_VIEW: u32;
override TILED: bool;
const MIP = 0u;
const MINIP = 1u;
const AVERAGE = 2u;
const COMPOSITE = 3u;
@group(0) @binding(1) var volume: texture_2d_array<${texelType}>;
@group(0) @binding(2) var volumeSampler: sampler;
@group(0) @binding(3) var brickRange: texture_3d<f32>;
@group(0) @binding(4) var cellRange: texture_3d<${texelType}>;

fn tileOf(z: i32, tileDepth: f32) -> f32 {
  return floor((f32(z) + 0.5) / tileDepth);
}

fn gatherPlane(base: vec2<i32>, z: i32) -> vec4<f32> {
  var corner = vec2<f32>(base) + vec2<f32>(1.0);
  var layer = z;
  if (TILED) {
    let tile = tileOf(z, U.tileDepth);
    corner.x = corner.x + tile * U.dims.x;
    layer = z - i32(tile * U.tileDepth);
  }
  return vec4<f32>(textureGather(0, volume, volumeSampler, corner * U.texelSize, layer));
}

fn sampleTrilinear(q: vec3<f32>) -> f32 {
  let maxIndex = vec3<i32>(U.dims) - vec3<i32>(1);
  let base = clamp(vec3<i32>(floor(q)), vec3<i32>(0), max(maxIndex - vec3<i32>(1), vec3<i32>(0)));
  let f = clamp(q - vec3<f32>(base), vec3<f32>(0.0), vec3<f32>(1.0));
  let front = gatherPlane(base.xy, base.z);
  let back = gatherPlane(base.xy, min(base.z + 1, maxIndex.z));
  let frontRows = mix(front.wx, front.zy, f.x);
  let backRows = mix(back.wx, back.zy, f.x);
  let planes = mix(vec2<f32>(frontRows.x, backRows.x), vec2<f32>(frontRows.y, backRows.y), f.y);
  return mix(planes.x, planes.y, f.z) * U.rescaleSlope + U.rescaleIntercept;
}

fn brickCoord(q: vec3<f32>) -> vec3<i32> {
  let grid = vec3<i32>(U.bricksPerAxis) - vec3<i32>(1);
  return clamp(vec3<i32>(floor(q / U.brickSize)), vec3<i32>(0), grid);
}

fn cellCoord(q: vec3<f32>) -> vec3<i32> {
  let grid = vec3<i32>(U.cellsPerAxis) - vec3<i32>(1);
  return clamp(vec3<i32>(floor(q / U.cellSize)), vec3<i32>(0), grid);
}

fn cellRangeAt(cc: vec3<i32>) -> vec2<f32> {
  var texel = cc;
  if (TILED) {
    let tileCells = U.tileDepth / U.cellSize;
    let tile = i32(tileOf(cc.z, tileCells));
    texel = vec3<i32>(cc.x + tile * i32(U.cellsPerAxis.x), cc.y, cc.z - tile * i32(tileCells));
  }
  let raw = vec2<f32>(textureLoad(cellRange, texel, 0).xy) * U.rescaleSlope + U.rescaleIntercept;
  return vec2<f32>(min(raw.x, raw.y), max(raw.x, raw.y));
}

fn gateClosed(rangeMin: f32, rangeMax: f32, maxValue: f32, minValue: f32, windowLow: f32) -> bool {
  if (BLEND_MODE == MIP) {
    return rangeMax <= maxValue;
  }
  if (BLEND_MODE == MINIP) {
    return rangeMin >= minValue;
  }
  if (BLEND_MODE == COMPOSITE) {
    return rangeMax <= windowLow;
  }
  return false;
}

fn applyWindow(value: f32) -> f32 {
  let low = U.windowCenter - U.windowWidth * 0.5;
  return clamp((value - low) / U.windowWidth, 0.0, 1.0);
}

fn heatColor(heat: f32) -> vec3<f32> {
  let t = clamp(heat, 0.0, 1.0);
  let blue = vec3<f32>(0.1, 0.2, 1.0);
  let green = vec3<f32>(0.1, 0.9, 0.2);
  let yellow = vec3<f32>(1.0, 0.9, 0.1);
  let red = vec3<f32>(1.0, 0.1, 0.1);
  if (t < 1.0 / 3.0) {
    return mix(blue, green, t * 3.0);
  }
  if (t < 2.0 / 3.0) {
    return mix(green, yellow, (t - 1.0 / 3.0) * 3.0);
  }
  return mix(yellow, red, (t - 2.0 / 3.0) * 3.0);
}

@fragment
fn fs(in: VertexOut) -> @location(0) vec4<f32> {
  let ray = castRay(in.uv, vec3<f32>(0.0), U.dims - vec3<f32>(1.0));
  if (ray.first > ray.last) {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }
  let windowLow = U.windowCenter - U.windowWidth * 0.5;
  let windowHigh = windowLow + U.windowWidth;
  var maxValue = windowLow;
  var minValue = windowHigh;
  var sum = 0.0;
  var visited = 0.0;
  var compositeColor = 0.0;
  var compositeAlpha = 0.0;
  var imageDone = false;
  var fetched = 0u;
  var brickEnd = ray.first - 1;
  var brickOrigin = vec3<f32>(0.0);
  var brickResident = false;
  var brickMin = 0.0;
  var brickMax = 0.0;
  var cellEnd = ray.first - 1;
  var cell = vec2<f32>(0.0);
  var debugAlpha = 0.0;
  let walkEverything = DEBUG_VIEW == 1u;
  let gateCells = BLEND_MODE != AVERAGE;

  var i = ray.first;
  loop {
    if (i > ray.last || (imageDone && !walkEverything)) {
      break;
    }
    let q = ray.start + ray.step * f32(i);

    if (i > brickEnd) {
      let bc = brickCoord(q);
      let r = textureLoad(brickRange, bc, 0);
      brickMin = r.x;
      brickMax = r.y;
      brickResident = r.w > 0.5;
      brickOrigin = vec3<f32>(bc) * U.brickSize;
      brickEnd = min(max(lastSampleInside(brickOrigin, U.brickSize, ray), i), ray.last);
    }
    var skip = imageDone || !brickResident
      || gateClosed(brickMin, brickMax, maxValue, minValue, windowLow);
    var blockEnd = brickEnd;
    if (gateCells && !skip) {
      if (i > cellEnd) {
        let cc = cellCoord(q);
        cell = cellRangeAt(cc);
        let cellOrigin = vec3<f32>(cc) * U.cellSize;
        cellEnd = min(max(lastSampleInside(cellOrigin, U.cellSize, ray), i), brickEnd);
      }
      skip = gateClosed(cell.x, cell.y, maxValue, minValue, windowLow);
      blockEnd = cellEnd;
    }

    if (skip && !walkEverything) {
      i = blockEnd + 1;
      continue;
    }

    if (walkEverything && applyWindow(brickMax) <= 0.0) {
      let local = q - brickOrigin;
      let toFace = min(local, vec3<f32>(U.brickSize) - local);
      let band = clamp(U.pixelVoxels, 0.5, U.brickSize * 0.25);
      var nearFaces = 0;
      if (toFace.x < band) { nearFaces = nearFaces + 1; }
      if (toFace.y < band) { nearFaces = nearFaces + 1; }
      if (toFace.z < band) { nearFaces = nearFaces + 1; }
      if (nearFaces >= 2) {
        debugAlpha = 1.0;
      }
    }

    i = i + 1;
    if (skip) {
      continue;
    }

    let value = sampleTrilinear(q);
    fetched = fetched + 1u;
    if (BLEND_MODE == MIP) {
      maxValue = max(maxValue, value);
      imageDone = applyWindow(maxValue) >= 1.0;
    } else if (BLEND_MODE == MINIP) {
      minValue = min(minValue, value);
      imageDone = applyWindow(minValue) <= 0.0;
    } else if (BLEND_MODE == AVERAGE) {
      sum = sum + value;
      visited = visited + 1.0;
    } else {
      let gray = applyWindow(value);
      compositeColor = compositeColor + (1.0 - compositeAlpha) * gray * gray;
      compositeAlpha = compositeAlpha + (1.0 - compositeAlpha) * gray;
      imageDone = compositeAlpha > 0.995;
    }
  }

  var gray = 0.0;
  if (BLEND_MODE == MIP) {
    gray = applyWindow(maxValue);
  } else if (BLEND_MODE == MINIP) {
    gray = applyWindow(minValue);
  } else if (BLEND_MODE == AVERAGE) {
    gray = applyWindow(sum / max(visited, 1.0));
  } else {
    gray = compositeColor;
  }
  var rgb = vec3<f32>(gray);
  if (debugAlpha > 0.0) {
    rgb = mix(rgb, vec3<f32>(1.0, 0.08, 0.55), debugAlpha);
  }
  if (DEBUG_VIEW == 2u) {
    rgb = select(heatColor(log2(1.0 + f32(fetched)) / 8.0), vec3<f32>(0.0), fetched == 0u);
  }
  return vec4<f32>(rgb, 1.0);
}
`;
}

export function labelShader(surface: boolean): string {
  return /* wgsl */ `
${SHARED}
${RAY}
const SEG_CAP = ${surface ? 4 : 8}u;
const DEPTH_ZERO = 32768.0;
@group(0) @binding(1) var segmentation: texture_3d<u32>;
@group(0) @binding(2) var<storage, read> labels: array<vec4<f32>>;
@group(0) @binding(3) var brickRange: texture_3d<f32>;
@group(0) @binding(4) var segPageTable: texture_3d<i32>;

fn slotCoord(slotEntry: i32) -> vec3<i32> {
  let packed = slotEntry - 1;
  return vec3<i32>(packed & 1023, (packed >> 10u) & 1023, packed >> 20u);
}

fn segVoxel(q: vec3<f32>) -> vec3<i32> {
  let maxIndex = vec3<i32>(U.dims) - vec3<i32>(1);
  return clamp(vec3<i32>(round(q)), vec3<i32>(0), maxIndex);
}

fn brickOfVoxel(voxel: vec3<i32>) -> vec3<i32> {
  return vec3<i32>(floor((vec3<f32>(voxel) + vec3<f32>(0.5)) / U.brickSize));
}

fn packSegments(seen: array<u32, 8>) -> vec4<u32> {
  return vec4<u32>(
    seen[0] | (seen[1] << 16u),
    seen[2] | (seen[3] << 16u),
    seen[4] | (seen[5] << 16u),
    seen[6] | (seen[7] << 16u),
  );
}

struct FragOut {
  @location(0) segments: vec4<u32>,
${surface ? '  @location(1) depths: vec4<u32>,' : ''}
};

@fragment
fn fs(in: VertexOut) -> FragOut {
  let ray = castRay(in.uv, U.labelLow, U.labelHigh);
  var seen: array<u32, 8>;
  var seenCount = 0u;
${
  surface
    ? `  var firstHit = vec4<u32>(0u);
  let lastIndex = max(U.sampleCount, 1.0) - 1.0;
  let centre = U.origin + indexDirToWorld((U.dims - vec3<f32>(1.0)) * 0.5);
  let centreDepth = dot(centre - U.focalPoint, U.normal) + U.slabThickness * 0.5;
  let centreIndex = floor(centreDepth * lastIndex / max(U.slabThickness, 1e-6));
  let depthBias = DEPTH_ZERO - centreIndex;`
    : ''
}
  let brickSize = i32(U.brickSize);
  var brickEnd = ray.first - 1;
  var occupied = false;
  var atlasOffset = vec3<i32>(0);

  var i = ray.first;
  loop {
    if (i > ray.last || seenCount >= SEG_CAP) {
      break;
    }
    let voxel = segVoxel(ray.start + ray.step * f32(i));
    if (i > brickEnd) {
      let brick = brickOfVoxel(voxel);
      let brickOrigin = vec3<f32>(brick) * U.brickSize - vec3<f32>(0.5);
      brickEnd = min(max(lastSampleInside(brickOrigin, U.brickSize, ray), i), ray.last);
      occupied = textureLoad(brickRange, brick, 0).z > 0.5;
      if (occupied) {
        atlasOffset = (slotCoord(textureLoad(segPageTable, brick, 0).x) - brick) * brickSize;
      }
    }
    if (!occupied) {
      i = brickEnd + 1;
      continue;
    }

    let slots = textureLoad(segmentation, atlasOffset + voxel, 0);
    for (var s = 0u; s < 4u; s = s + 1u) {
      let segment = slots[s];
      if (segment == 0u || labels[segment].a == 0.0) {
        continue;
      }
      var known = false;
      for (var p = 0u; p < seenCount; p = p + 1u) {
        if (seen[p] == segment) {
          known = true;
        }
      }
      if (!known && seenCount < SEG_CAP) {
        seen[seenCount] = segment;
${surface ? '        firstHit[seenCount] = u32(clamp(f32(i) + depthBias, 0.0, 65535.0));' : ''}
        seenCount = seenCount + 1u;
      }
    }
    i = i + 1;
  }

  var out: FragOut;
  out.segments = packSegments(seen);
${surface ? '  out.depths = firstHit;' : ''}
  return out;
}
`;
}

const RESOLVE_SHARED = /* wgsl */ `
${SHARED}
@group(0) @binding(1) var projectedSegments: texture_2d<u32>;
@group(0) @binding(2) var<storage, read> labels: array<vec4<f32>>;

const BORDER_ALPHA = 0.9;
const SEG_ISO = 0.5;
const SEG_ISO_INNER = 0.82;
const SEG_KERNEL: i32 = 3;
const SEG_SUPPORT = 3.5;

fn planeStep(v: vec3<f32>) -> vec3<f32> {
  let d = worldDirToIndex(v);
  let m = max(max(abs(d.x), abs(d.y)), abs(d.z));
  return d / max(m, 1e-6);
}

fn planeProject(v: vec3<f32>) -> vec3<f32> {
  return v - worldDirToIndex(U.normal) * dot(indexDirToWorld(v), U.normal);
}

fn indexOffsetToPixels(v: vec3<f32>) -> vec2<f32> {
  let w = indexDirToWorld(v);
  let dims = vec2<f32>(textureDimensions(projectedSegments));
  return vec2<f32>(
    dot(w, U.right) / U.halfWidth * dims.x * 0.5,
    -(dot(w, U.trueUp) / U.halfHeight) * dims.y * 0.5,
  );
}

fn atLeastOneTexel(v: vec2<f32>) -> vec2<f32> {
  let len = length(v);
  return v * (max(len, 1.0) / max(len, 1e-6));
}

fn segmentsAt(px: vec2<f32>) -> vec4<u32> {
  let dims = vec2<i32>(textureDimensions(projectedSegments));
  let c = clamp(vec2<i32>(floor(px)), vec2<i32>(0), dims - vec2<i32>(1));
  return textureLoad(projectedSegments, c, 0);
}

fn segmentAt(ids: vec4<u32>, k: u32) -> u32 {
  var words = ids;
  return (words[k / 2u] >> ((k % 2u) * 16u)) & 0xffffu;
}

fn containsSegment(ids: vec4<u32>, segment: u32) -> bool {
  for (var k = 0u; k < 8u; k = k + 1u) {
    if (segmentAt(ids, k) == segment) {
      return true;
    }
  }
  return false;
}

fn nothingNearby(px: vec2<f32>) -> bool {
  let gateRight = indexOffsetToPixels(planeStep(U.right) * f32(SEG_KERNEL));
  let gateUp = indexOffsetToPixels(planeStep(U.trueUp) * f32(SEG_KERNEL));
  return all(segmentsAt(px) == vec4<u32>(0u))
    && all(segmentsAt(px - gateRight) == vec4<u32>(0u)) && all(segmentsAt(px + gateRight) == vec4<u32>(0u))
    && all(segmentsAt(px - gateUp) == vec4<u32>(0u)) && all(segmentsAt(px + gateUp) == vec4<u32>(0u));
}

fn edgeHalfBand() -> f32 {
  return clamp(0.6 * U.pixelVoxels / SEG_SUPPORT, 0.01, 0.15);
}
`;

const OUTLINE_RESOLVE = /* wgsl */ `
const SEG_BORDER_WIDTH = 1.25;

fn resolveAliased(px: vec2<f32>) -> vec4<f32> {
  let center = segmentsAt(px);
  if (all(center == vec4<u32>(0u))) {
    return vec4<f32>(0.0);
  }
  let borderRight = atLeastOneTexel(indexOffsetToPixels(planeStep(U.right) * SEG_BORDER_WIDTH));
  let borderUp = atLeastOneTexel(indexOffsetToPixels(planeStep(U.trueUp) * SEG_BORDER_WIDTH));
  let nl = segmentsAt(px - borderRight);
  let nr = segmentsAt(px + borderRight);
  let nd = segmentsAt(px - borderUp);
  let nu = segmentsAt(px + borderUp);
  var color = vec3<f32>(0.0);
  var alpha = 0.0;
  for (var k = 0u; k < 8u; k = k + 1u) {
    let segment = segmentAt(center, k);
    if (segment == 0u) {
      continue;
    }
    let style = labels[segment];
    if (style.a == 0.0) {
      continue;
    }
    let interior = containsSegment(nl, segment) && containsSegment(nr, segment)
      && containsSegment(nd, segment) && containsSegment(nu, segment);
    var a = style.a;
    if (!interior) {
      a = max(a, BORDER_ALPHA);
    }
    let transmittance = 1.0 - alpha;
    color = color + transmittance * style.rgb * a;
    alpha = alpha + transmittance * a;
  }
  return vec4<f32>(color, alpha);
}

fn resolveAntialiased(px: vec2<f32>, q: vec3<f32>) -> vec4<f32> {
  let rightStep = planeStep(U.right);
  let upStep = planeStep(U.trueUp);
  if (nothingNearby(px)) {
    return vec4<f32>(0.0);
  }

  var seen: array<u32, 16>;
  var cov: array<f32, 16>;
  var depthRank: array<u32, 16>;
  var seenCount = 0u;
  var weightSum = 0.0;
  let anchor = planeProject(round(q) - q);
  for (var dy = -SEG_KERNEL; dy <= SEG_KERNEL; dy = dy + 1) {
    for (var dx = -SEG_KERNEL; dx <= SEG_KERNEL; dx = dx + 1) {
      let offset = anchor + rightStep * f32(dx) + upStep * f32(dy);
      let t = dot(offset, offset) / (SEG_SUPPORT * SEG_SUPPORT);
      if (t >= 1.0) {
        continue;
      }
      let edge = 1.0 - t;
      let weight = edge * edge;
      weightSum = weightSum + weight;
      let ids = segmentsAt(px + indexOffsetToPixels(offset));
      for (var k = 0u; k < 8u; k = k + 1u) {
        let segment = segmentAt(ids, k);
        if (segment == 0u) {
          continue;
        }
        var idx = seenCount;
        for (var p = 0u; p < seenCount; p = p + 1u) {
          if (seen[p] == segment) {
            idx = p;
          }
        }
        if (idx == seenCount) {
          if (seenCount >= 16u) {
            continue;
          }
          seen[seenCount] = segment;
          cov[seenCount] = 0.0;
          depthRank[seenCount] = k;
          seenCount = seenCount + 1u;
        }
        cov[idx] = cov[idx] + weight;
        depthRank[idx] = min(depthRank[idx], k);
      }
    }
  }
  if (weightSum <= 0.0) {
    return vec4<f32>(0.0);
  }

  let halfBand = edgeHalfBand();
  var color = vec3<f32>(0.0);
  var alpha = 0.0;
  for (var rank = 0u; rank < 8u; rank = rank + 1u) {
    for (var i = 0u; i < seenCount; i = i + 1u) {
      if (depthRank[i] != rank) {
        continue;
      }
      let segment = seen[i];
      let style = labels[segment];
      if (style.a == 0.0) {
        continue;
      }
      let c = cov[i] / weightSum;
      let outer = smoothstep(SEG_ISO - halfBand, SEG_ISO + halfBand, c);
      if (outer <= 0.0) {
        continue;
      }
      let inner = smoothstep(SEG_ISO_INNER - halfBand, SEG_ISO_INNER + halfBand, c);
      let a = inner * style.a + max(outer - inner, 0.0) * BORDER_ALPHA;
      let transmittance = 1.0 - alpha;
      color = color + transmittance * style.rgb * a;
      alpha = alpha + transmittance * a;
    }
  }
  return vec4<f32>(color, alpha);
}

@fragment
fn fs(in: VertexOut) -> @location(0) vec4<f32> {
  let px = in.position.xy;
  if (U.segAntialias > 0.5) {
    return resolveAntialiased(px, worldToIndex(viewPlanePoint(in.uv)));
  }
  return resolveAliased(px);
}
`;

const SURFACE_RESOLVE = /* wgsl */ `
@group(0) @binding(3) var projectedDepths: texture_2d<u32>;

const DEPTH_ZERO = 32768.0;
const SURFACE_LIGHT = vec3<f32>(-0.4, 0.5, -1.0);
const SURFACE_AMBIENT = 0.3;
const SURFACE_DIFFUSE = 0.7;
const SURFACE_SPECULAR = 0.2;
const SURFACE_SHININESS = 24.0;
const SURFACE_FOG = 0.4;
const SURFACE_ALPHA = 0.85;
const SURFACE_RIDGE = 0.1;

fn depthsAt(px: vec2<f32>) -> vec4<u32> {
  let dims = vec2<i32>(textureDimensions(projectedDepths));
  let c = clamp(vec2<i32>(floor(px)), vec2<i32>(0), dims - vec2<i32>(1));
  return textureLoad(projectedDepths, c, 0);
}

fn shadeSurface(base: vec3<f32>, slope: vec2<f32>, depth: f32) -> vec3<f32> {
  let surfaceNormal = normalize(vec3<f32>(slope, -1.0));
  let light = normalize(SURFACE_LIGHT);
  let halfway = normalize(light + vec3<f32>(0.0, 0.0, -1.0));
  let diffuse = max(dot(surfaceNormal, light), 0.0);
  let specular = pow(max(dot(surfaceNormal, halfway), 0.0), SURFACE_SHININESS);
  let radius = 0.5 * length(U.dims * U.spacing);
  let fog = 1.0 - SURFACE_FOG * clamp(0.5 + 0.5 * depth / radius, 0.0, 1.0);
  return (base * (SURFACE_AMBIENT + SURFACE_DIFFUSE * diffuse) + vec3<f32>(SURFACE_SPECULAR * specular)) * fog;
}

fn resolveSurface(px: vec2<f32>, q: vec3<f32>) -> vec4<f32> {
  if (nothingNearby(px)) {
    return vec4<f32>(0.0);
  }

  let rightStep = planeStep(U.right);
  let upStep = planeStep(U.trueUp);
  let tapSpacing = length(indexDirToWorld(rightStep));
  let ridge = SURFACE_RIDGE * tapSpacing * tapSpacing;
  let sampleSpacing = U.slabThickness / max(U.sampleCount - 1.0, 1.0);
  let centreIds = segmentsAt(px);

  var seen: array<u32, 16>;
  var positionSum: array<vec3<f32>, 16>;
  var spreadSum: array<vec3<f32>, 16>;
  var depthSum: array<vec3<f32>, 16>;
  var seenCount = 0u;
  var weightSum = 0.0;
  let anchor = planeProject(round(q) - q);
  for (var dy = -SEG_KERNEL; dy <= SEG_KERNEL; dy = dy + 1) {
    for (var dx = -SEG_KERNEL; dx <= SEG_KERNEL; dx = dx + 1) {
      let offset = anchor + rightStep * f32(dx) + upStep * f32(dy);
      let t = dot(offset, offset) / (SEG_SUPPORT * SEG_SUPPORT);
      if (t >= 1.0) {
        continue;
      }
      let edge = 1.0 - t;
      let weight = edge * edge;
      weightSum = weightSum + weight;
      let tapPx = px + indexOffsetToPixels(offset);
      let ids = segmentsAt(tapPx);
      var hits = depthsAt(tapPx);
      let world = indexDirToWorld(offset);
      let u = dot(world, U.right);
      let v = dot(world, U.trueUp);
      for (var k = 0u; k < 4u; k = k + 1u) {
        let segment = segmentAt(ids, k);
        if (segment == 0u) {
          continue;
        }
        var idx = seenCount;
        for (var p = 0u; p < seenCount; p = p + 1u) {
          if (seen[p] == segment) {
            idx = p;
          }
        }
        if (idx == seenCount) {
          if (seenCount >= 16u) {
            continue;
          }
          seen[seenCount] = segment;
          positionSum[seenCount] = vec3<f32>(0.0);
          spreadSum[seenCount] = vec3<f32>(0.0);
          depthSum[seenCount] = vec3<f32>(0.0);
          seenCount = seenCount + 1u;
        }
        let depth = (f32(hits[k]) - DEPTH_ZERO) * sampleSpacing;
        positionSum[idx] = positionSum[idx] + weight * vec3<f32>(1.0, u, v);
        spreadSum[idx] = spreadSum[idx] + weight * vec3<f32>(u * u, u * v, v * v);
        depthSum[idx] = depthSum[idx] + weight * depth * vec3<f32>(1.0, u, v);
      }
    }
  }
  if (weightSum <= 0.0) {
    return vec4<f32>(0.0);
  }

  let halfBand = edgeHalfBand();
  var layer: array<vec4<f32>, 16>;
  var layerDepth: array<f32, 16>;
  for (var i = 0u; i < seenCount; i = i + 1u) {
    let segment = seen[i];
    let covered = positionSum[i].x;
    let fraction = covered / weightSum;
    var coverage = smoothstep(SEG_ISO - halfBand, SEG_ISO + halfBand, fraction);
    var interior = smoothstep(SEG_ISO_INNER - halfBand, SEG_ISO_INNER + halfBand, fraction);
    if (U.segAntialias < 0.5) {
      coverage = select(0.0, 1.0, containsSegment(centreIds, segment));
      interior = coverage * step(SEG_ISO_INNER, fraction);
    }
    let contour = max(coverage - interior, 0.0);
    let mean = positionSum[i].yz / covered;
    let meanDepth = depthSum[i].x / covered;
    let uu = spreadSum[i].x / covered - mean.x * mean.x + ridge;
    let uv = spreadSum[i].y / covered - mean.x * mean.y;
    let vv = spreadSum[i].z / covered - mean.y * mean.y + ridge;
    let ud = depthSum[i].y / covered - mean.x * meanDepth;
    let vd = depthSum[i].z / covered - mean.y * meanDepth;
    let slope = vec2<f32>(vv * ud - uv * vd, uu * vd - uv * ud) / (uu * vv - uv * uv);
    let depth = meanDepth - dot(slope, mean);
    let base = labels[segment].rgb;
    layer[i] = vec4<f32>(shadeSurface(base, slope, depth), 1.0) * (interior * SURFACE_ALPHA)
      + vec4<f32>(base, 1.0) * (contour * BORDER_ALPHA);
    layerDepth[i] = depth;
  }

  var color = vec3<f32>(0.0);
  var alpha = 0.0;
  for (var n = 0u; n < seenCount; n = n + 1u) {
    var nearest = 0u;
    for (var i = 1u; i < seenCount; i = i + 1u) {
      if (layerDepth[i] < layerDepth[nearest]) {
        nearest = i;
      }
    }
    let transmittance = 1.0 - alpha;
    color = color + transmittance * layer[nearest].rgb;
    alpha = alpha + transmittance * layer[nearest].a;
    layerDepth[nearest] = 1.0e30;
  }
  return vec4<f32>(color, alpha);
}

@fragment
fn fs(in: VertexOut) -> @location(0) vec4<f32> {
  return resolveSurface(in.position.xy, worldToIndex(viewPlanePoint(in.uv)));
}
`;

export function segmentationResolveShader(surface: boolean): string {
  return RESOLVE_SHARED + (surface ? SURFACE_RESOLVE : OUTLINE_RESOLVE);
}
