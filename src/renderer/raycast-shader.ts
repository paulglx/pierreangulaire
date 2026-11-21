import type { TexelType } from './atlas';

export type SegMode = 'hidden' | 'outline' | 'surface';

const VOLUME_FETCH = /* wgsl */ `
fn slotCoord(slotEntry: i32) -> vec3<i32> {
  let packed = slotEntry - 1;
  return vec3<i32>(packed & 1023, (packed >> 10u) & 1023, packed >> 20u);
}

fn tileTexel(c: vec3<i32>, tileDepth: i32, tileWidth: i32) -> vec3<i32> {
  let tile = c.z / tileDepth;
  return vec3<i32>(c.x + tile * tileWidth, c.y, c.z - tile * tileDepth);
}

fn loadVoxel(c: vec3<i32>) -> f32 {
  return f32(textureLoad(volume, c, 0).x);
}

fn sampleTrilinear(q: vec3<f32>) -> f32 {
  let maxIndex = vec3<i32>(U.dims) - vec3<i32>(1);
  let base = clamp(vec3<i32>(floor(q)), vec3<i32>(0), max(maxIndex - vec3<i32>(1), vec3<i32>(0)));
  let next = min(base + vec3<i32>(1), maxIndex);
  let f = clamp(q - vec3<f32>(base), vec3<f32>(0.0), vec3<f32>(1.0));
  let step = next - base;
  let lo = tileTexel(base, i32(U.tileDepth), i32(U.dims.x));
  let hi = tileTexel(vec3<i32>(base.xy, next.z), i32(U.tileDepth), i32(U.dims.x));
  let c000 = loadVoxel(lo);
  let c100 = loadVoxel(lo + vec3<i32>(step.x, 0, 0));
  let c010 = loadVoxel(lo + vec3<i32>(0, step.y, 0));
  let c110 = loadVoxel(lo + vec3<i32>(step.x, step.y, 0));
  let c001 = loadVoxel(hi);
  let c101 = loadVoxel(hi + vec3<i32>(step.x, 0, 0));
  let c011 = loadVoxel(hi + vec3<i32>(0, step.y, 0));
  let c111 = loadVoxel(hi + vec3<i32>(step.x, step.y, 0));
  let x00 = mix(c000, c100, f.x);
  let x10 = mix(c010, c110, f.x);
  let x01 = mix(c001, c101, f.x);
  let x11 = mix(c011, c111, f.x);
  let y0 = mix(x00, x10, f.y);
  let y1 = mix(x01, x11, f.y);
  return mix(y0, y1, f.z) * U.rescaleSlope + U.rescaleIntercept;
}
`;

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

export function raycastShader(texelType: TexelType, segMode: SegMode): string {
  const segEnabled = segMode !== 'hidden';
  const surface = segMode === 'surface';
  return /* wgsl */ `
${SHARED}
override BLEND_MODE: u32;
override DEBUG_VIEW: u32;
const SEG_ENABLED = ${segEnabled};
const SEG_CAP = ${surface ? 4 : 8}u;
@group(0) @binding(1) var volume: texture_3d<${texelType}>;
@group(0) @binding(2) var segmentation: texture_3d<u32>;
@group(0) @binding(3) var<storage, read> labels: array<vec4<f32>>;
@group(0) @binding(4) var brickRange: texture_3d<f32>;
@group(0) @binding(5) var segPageTable: texture_3d<i32>;
@group(0) @binding(6) var cellRange: texture_3d<${texelType}>;
${VOLUME_FETCH}
fn segVoxel(q: vec3<f32>) -> vec3<i32> {
  let maxIndex = vec3<i32>(U.dims) - vec3<i32>(1);
  return clamp(vec3<i32>(round(q)), vec3<i32>(0), maxIndex);
}

fn slotsAt(q: vec3<f32>) -> vec4<u32> {
  let c = segVoxel(q);
  let brickSize = i32(U.brickSize);
  let bc = c / brickSize;
  let slotEntry = textureLoad(segPageTable, bc, 0).x;
  if (slotEntry == 0) {
    return vec4<u32>(0u);
  }
  let coord = slotCoord(slotEntry) * brickSize + c - bc * brickSize;
  return textureLoad(segmentation, coord, 0);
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
  let texel = tileTexel(cc, i32(U.tileDepth) / i32(U.cellSize), i32(U.cellsPerAxis.x));
  let raw = vec2<f32>(textureLoad(cellRange, texel, 0).xy) * U.rescaleSlope + U.rescaleIntercept;
  return vec2<f32>(min(raw.x, raw.y), max(raw.x, raw.y));
}

fn gateClosed(rangeMin: f32, rangeMax: f32, maxValue: f32, minValue: f32, windowLow: f32) -> bool {
  if (BLEND_MODE == 0u) {
    return rangeMax <= maxValue;
  }
  if (BLEND_MODE == 1u) {
    return rangeMin >= minValue;
  }
  if (BLEND_MODE == 3u) {
    return rangeMax <= windowLow;
  }
  return false;
}

fn leapExitIndex(lo: vec3<f32>, hi: vec3<f32>, qStart: vec3<f32>, qStep: vec3<f32>) -> u32 {
  let moving = abs(qStep) > vec3<f32>(1e-6);
  let exitFace = select(lo, hi, qStep > vec3<f32>(0.0));
  let safeStep = select(vec3<f32>(1.0), qStep, moving);
  let tAxis = select(vec3<f32>(1.0e30), (exitFace - qStart) / safeStep, moving);
  let tExit = min(min(tAxis.x, tAxis.y), tAxis.z);
  return u32(max(ceil(tExit) - 1.0, 0.0));
}

fn applyWindow(value: f32) -> f32 {
  let low = U.windowCenter - U.windowWidth * 0.5;
  return clamp((value - low) / U.windowWidth, 0.0, 1.0);
}

fn clipAxis(startC: f32, dirC: f32, hiC: f32, t: vec2<f32>) -> vec2<f32> {
  if (abs(dirC) < 1e-6) {
    if (startC < 0.0 || startC > hiC) {
      return vec2<f32>(1.0, 0.0);
    }
    return t;
  }
  let a = (0.0 - startC) / dirC;
  let b = (hiC - startC) / dirC;
  return vec2<f32>(max(t.x, min(a, b)), min(t.y, max(a, b)));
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

struct FragOut {
  @location(0) color: vec4<f32>,
${segEnabled ? '  @location(1) segments: vec4<u32>,' : ''}
${surface ? '  @location(2) depths: vec4<u32>,' : ''}
};

const DEPTH_ZERO = 32768.0;

fn packSegments(seen: array<u32, 8>) -> vec4<u32> {
  return vec4<u32>(
    seen[0] | (seen[1] << 16u),
    seen[2] | (seen[3] << 16u),
    seen[4] | (seen[5] << 16u),
    seen[6] | (seen[7] << 16u),
  );
}

@fragment
fn fs(in: VertexOut) -> FragOut {
  var out: FragOut;
  out.color = vec4<f32>(0.0, 0.0, 0.0, 1.0);

  let plane = viewPlanePoint(in.uv);
  let count = max(u32(U.sampleCount), 1u);
  let lastIndex = f32(count - 1u);
  var qStart = worldToIndex(plane);
  var qStep = vec3<f32>(0.0);
  if (count > 1u) {
    qStart = worldToIndex(plane - U.normal * (U.slabThickness * 0.5));
    qStep = worldDirToIndex(U.normal) * (U.slabThickness / lastIndex);
  }

  var t = vec2<f32>(0.0, lastIndex);
  t = clipAxis(qStart.x, qStep.x, U.dims.x - 1.0, t);
  t = clipAxis(qStart.y, qStep.y, U.dims.y - 1.0, t);
  t = clipAxis(qStart.z, qStep.z, U.dims.z - 1.0, t);
  if (t.x > t.y) {
    return out;
  }
  let iLo = u32(ceil(t.x - 1e-4));
  let iHi = u32(floor(t.y + 1e-4));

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
  var seen: array<u32, 8>;
  var seenCount = 0u;
${
  surface
    ? `  var firstHit = vec4<u32>(0u);
  let centre = U.origin + indexDirToWorld((U.dims - vec3<f32>(1.0)) * 0.5);
  let centreDepth = dot(centre - U.focalPoint, U.normal) + U.slabThickness * 0.5;
  let centreIndex = floor(centreDepth * lastIndex / max(U.slabThickness, 1e-6));
  let depthBias = DEPTH_ZERO - centreIndex;`
    : ''
}
  var lastBrick = vec3<i32>(-2);
  var brickResident = false;
  var brickMin = 0.0;
  var brickMax = 0.0;
  var lastSegBrick = vec3<i32>(-2);
  var segOccupied = false;
  var lastCell = vec3<i32>(-2);
  var cell = vec2<f32>(0.0);
  var debugAlpha = 0.0;
  let walkEverything = DEBUG_VIEW == 1u;

  for (var i = iLo; i <= iHi; i = i + 1u) {
    if (imageDone && !walkEverything && (!SEG_ENABLED || seenCount >= SEG_CAP)) {
      break;
    }
    let q = qStart + qStep * f32(i);

    let bc = brickCoord(q);
    if (any(bc != lastBrick)) {
      let r = textureLoad(brickRange, bc, 0);
      brickMin = r.x;
      brickMax = r.y;
      brickResident = r.w > 0.5;
      lastBrick = bc;
    }

    var imageSkip = !brickResident || imageDone
      || gateClosed(brickMin, brickMax, maxValue, minValue, windowLow);
    var leapLo = vec3<f32>(bc) * U.brickSize;
    var leapHi = leapLo + vec3<f32>(U.brickSize);
    if (!imageSkip) {
      let cc = cellCoord(q);
      if (any(cc != lastCell)) {
        cell = cellRangeAt(cc);
        lastCell = cc;
      }
      imageSkip = gateClosed(cell.x, cell.y, maxValue, minValue, windowLow);
      leapLo = vec3<f32>(cc) * U.cellSize;
      leapHi = leapLo + vec3<f32>(U.cellSize);
    }
    if (SEG_ENABLED) {
      let sb = segVoxel(q) / i32(U.brickSize);
      if (any(sb != lastSegBrick)) {
        segOccupied = textureLoad(brickRange, sb, 0).z > 0.5;
        lastSegBrick = sb;
      }
      let segLo = vec3<f32>(sb) * U.brickSize - vec3<f32>(0.5);
      leapLo = max(leapLo, segLo);
      leapHi = min(leapHi, segLo + vec3<f32>(U.brickSize));
    }
    let segNeeded = SEG_ENABLED && segOccupied && seenCount < SEG_CAP;

    if (count > 1u && imageSkip && !segNeeded && !walkEverything) {
      i = max(leapExitIndex(leapLo, leapHi, qStart, qStep), i + 1u) - 1u;
      continue;
    }

    if (walkEverything && applyWindow(brickMax) <= 0.0) {
      let local = q - vec3<f32>(bc) * U.brickSize;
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

    if (segNeeded) {
      let slots = slotsAt(q);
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
${surface ? '          firstHit[seenCount] = u32(clamp(f32(i) + depthBias, 0.0, 65535.0));' : ''}
          seenCount = seenCount + 1u;
        }
      }
    }

    if (imageSkip) {
      continue;
    }

    let value = sampleTrilinear(q);
    fetched = fetched + 1u;
    maxValue = max(maxValue, value);
    minValue = min(minValue, value);
    sum = sum + value;
    visited = visited + 1.0;
    let gray = applyWindow(value);
    compositeColor = compositeColor + (1.0 - compositeAlpha) * gray * gray;
    compositeAlpha = compositeAlpha + (1.0 - compositeAlpha) * gray;
    if (BLEND_MODE == 0u) {
      imageDone = applyWindow(maxValue) >= 1.0;
    } else if (BLEND_MODE == 1u) {
      imageDone = applyWindow(minValue) <= 0.0;
    } else if (BLEND_MODE == 3u) {
      imageDone = compositeAlpha > 0.995;
    }
  }

  var gray = 0.0;
  if (BLEND_MODE == 0u) {
    gray = applyWindow(maxValue);
  } else if (BLEND_MODE == 1u) {
    gray = applyWindow(minValue);
  } else if (BLEND_MODE == 2u) {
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
  out.color = vec4<f32>(rgb, 1.0);
${segEnabled ? '  out.segments = packSegments(seen);' : ''}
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
