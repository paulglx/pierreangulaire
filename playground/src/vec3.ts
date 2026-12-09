import type { Vec3 } from 'pierreangulaire';

export function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

export function normalize(a: Vec3): Vec3 {
  const length = Math.hypot(a[0], a[1], a[2]);
  return length === 0 ? [0, 0, 0] : [a[0] / length, a[1] / length, a[2] / length];
}

export function rotateAroundAxis(v: Vec3, axis: Vec3, angle: number): Vec3 {
  const len = Math.hypot(axis[0], axis[1], axis[2]) || 1;
  const kx = axis[0] / len;
  const ky = axis[1] / len;
  const kz = axis[2] / len;
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  const parallel = (kx * v[0] + ky * v[1] + kz * v[2]) * (1 - cos);
  return [
    v[0] * cos + (ky * v[2] - kz * v[1]) * sin + kx * parallel,
    v[1] * cos + (kz * v[0] - kx * v[2]) * sin + ky * parallel,
    v[2] * cos + (kx * v[1] - ky * v[0]) * sin + kz * parallel,
  ];
}
