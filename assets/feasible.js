// Joint limits and self-collision of a configuration of the robots shown in the page.
// A classic script that defines window.Feasible (the page loads it by a <script> tag; the build loads the same
// file in Node), so the marks in the page and the choice of the preset targets come from one piece of code.
//
//   const model = Feasible.prepare(meta);            // meta of data/<robot>.js
//   const r = Feasible.check(model, q);              // q: all joint angles of the robot
//   r.limit      true if a joint is outside its limits (angles are compared up to multiples of 2 pi)
//   r.collision  true if two links intersect
//
// Self-collision uses one convex hull per link (the collision shapes of the robot model), as motion planners
// usually do.  Two kinds of link pairs are not tested: the pairs that the robot model itself ignores
// (meta.ignore: links joined by a joint, for some models also the next link), and links whose hulls already
// overlap in the rest configuration of the model (meta.rest; compact wrists, for example).
(function () {
const TWO_PI = 2 * Math.PI;

// ------------------------------------------------------------------ kinematics of the link tree
function rotAxis(ax, t, M) {
  // 4x4 rotation about the unit axis ax by t, row-major, into M
  const c = Math.cos(t), s = Math.sin(t), v = 1 - c, x = ax[0], y = ax[1], z = ax[2];
  M[0] = c + x * x * v; M[1] = x * y * v - z * s; M[2] = x * z * v + y * s; M[3] = 0;
  M[4] = y * x * v + z * s; M[5] = c + y * y * v; M[6] = y * z * v - x * s; M[7] = 0;
  M[8] = z * x * v - y * s; M[9] = z * y * v + x * s; M[10] = c + z * z * v; M[11] = 0;
  M[12] = 0; M[13] = 0; M[14] = 0; M[15] = 1;
}

function mul(A, B, C) {
  // C = A B for rigid 4x4 matrices (row-major); C may be neither A nor B
  for (let i = 0; i < 3; i++) {
    const a0 = A[4 * i], a1 = A[4 * i + 1], a2 = A[4 * i + 2];
    C[4 * i] = a0 * B[0] + a1 * B[4] + a2 * B[8];
    C[4 * i + 1] = a0 * B[1] + a1 * B[5] + a2 * B[9];
    C[4 * i + 2] = a0 * B[2] + a1 * B[6] + a2 * B[10];
    C[4 * i + 3] = a0 * B[3] + a1 * B[7] + a2 * B[11] + A[4 * i + 3];
  }
  C[12] = 0; C[13] = 0; C[14] = 0; C[15] = 1;
}

const _R = new Float64Array(16), _M = new Float64Array(16);

function fk(model, q, out) {
  // world transform of every link (out: array of Float64Array(16)), base link at the identity
  const L = model.links;
  for (let i = 0; i < L.length; i++) {
    const o = out[i];
    if (L[i].parent < 0) { o.fill(0); o[0] = o[5] = o[10] = o[15] = 1; continue; }
    mul(out[L[i].parent], L[i].tf0, _M);
    rotAxis(L[i].axis, q[L[i].q], _R);
    mul(_M, _R, o);
  }
  return out;
}

// ------------------------------------------------------------------ joint limits
function withinLimits(model, q) {
  for (const { q: j, lo, up } of model.lims) {
    const a = q[j] + TWO_PI * Math.ceil((lo - q[j]) / TWO_PI - 1e-12);      // the smallest equivalent angle >= lo
    if (a > up + 1e-9) return false;
  }
  return true;
}

// ------------------------------------------------------------------ convex hulls: GJK intersection test
const _d = new Float64Array(3), _a = new Float64Array(3), _S = new Float64Array(12);   // direction, new point, simplex

function support(A, B, d, out) {
  // farthest point of A minus farthest point of B in the direction d (a vertex of the Minkowski difference)
  let ia = 0, ib = 0, va = -Infinity, vb = Infinity;
  for (let i = 0; i < A.length; i += 3) { const v = A[i] * d[0] + A[i + 1] * d[1] + A[i + 2] * d[2]; if (v > va) { va = v; ia = i; } }
  for (let i = 0; i < B.length; i += 3) { const v = B[i] * d[0] + B[i + 1] * d[1] + B[i + 2] * d[2]; if (v < vb) { vb = v; ib = i; } }
  out[0] = A[ia] - B[ib]; out[1] = A[ia + 1] - B[ib + 1]; out[2] = A[ia + 2] - B[ib + 2];
  return va - vb;                                                          // = out . d
}

function gjk(A, B) {
  // true if the convex hulls of the point sets A and B (x, y, z triples) intersect
  // simplex points S[0..n-1], the newest one last; d: search direction towards the origin
  const S = _S, d = _d, a = _a;
  d[0] = 1; d[1] = 0; d[2] = 0;
  support(A, B, d, a);
  S[0] = a[0]; S[1] = a[1]; S[2] = a[2];
  let n = 1;
  d[0] = -a[0]; d[1] = -a[1]; d[2] = -a[2];
  for (let it = 0; it < 64; it++) {
    const dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    if (dd < 1e-24) return true;                                           // the origin lies on the simplex
    if (support(A, B, d, a) < 0) return false;                             // a separating direction
    S[3 * n] = a[0]; S[3 * n + 1] = a[1]; S[3 * n + 2] = a[2];
    n++;
    n = nearestSimplex(S, n, d);
    if (n === 0) return true;                                              // the origin is inside the tetrahedron
  }
  return true;                                                             // no decision: touching hulls
}

function nearestSimplex(S, n, d) {
  // reduce the simplex to the feature nearest to the origin, set the direction from it to the origin;
  // returns the new number of points, 0 if the origin is enclosed.  The newest point is the last one.
  const ax = S[3 * n - 3], ay = S[3 * n - 2], az = S[3 * n - 1];           // A, the newest point
  const ox = -ax, oy = -ay, oz = -az;                                      // AO
  if (n === 2) {
    const bx = S[0] - ax, by = S[1] - ay, bz = S[2] - az;                  // AB
    if (bx * ox + by * oy + bz * oz > 0) {
      // (AB x AO) x AB
      const cx = by * oz - bz * oy, cy = bz * ox - bx * oz, cz = bx * oy - by * ox;
      d[0] = cy * bz - cz * by; d[1] = cz * bx - cx * bz; d[2] = cx * by - cy * bx;
      return 2;
    }
    S[0] = ax; S[1] = ay; S[2] = az; d[0] = ox; d[1] = oy; d[2] = oz;
    return 1;
  }
  if (n === 3) return triangle(S, d, ax, ay, az, ox, oy, oz);
  // tetrahedron D = S0, C = S1, B = S2, A: test the three faces that contain A
  const bx = S[6] - ax, by = S[7] - ay, bz = S[8] - az;
  const cx = S[3] - ax, cy = S[4] - ay, cz = S[5] - az;
  const dx = S[0] - ax, dy = S[1] - ay, dz = S[2] - az;
  // outward normals (the simplex is built so that A B C is counter-clockwise seen from outside, opposite D)
  let nx = by * cz - bz * cy, ny = bz * cx - bx * cz, nz = bx * cy - by * cx;        // ABC
  if (nx * dx + ny * dy + nz * dz > 0) { nx = -nx; ny = -ny; nz = -nz; }
  if (nx * ox + ny * oy + nz * oz > 0) {                                   // in front of ABC: drop D
    S[0] = S[3]; S[1] = S[4]; S[2] = S[5]; S[3] = S[6]; S[4] = S[7]; S[5] = S[8]; S[6] = ax; S[7] = ay; S[8] = az;
    return triangle(S, d, ax, ay, az, ox, oy, oz);
  }
  nx = cy * dz - cz * dy; ny = cz * dx - cx * dz; nz = cx * dy - cy * dx;            // ACD
  if (nx * bx + ny * by + nz * bz > 0) { nx = -nx; ny = -ny; nz = -nz; }
  if (nx * ox + ny * oy + nz * oz > 0) {                                   // drop B
    S[6] = ax; S[7] = ay; S[8] = az;
    return triangle(S, d, ax, ay, az, ox, oy, oz);
  }
  nx = dy * bz - dz * by; ny = dz * bx - dx * bz; nz = dx * by - dy * bx;            // ADB
  if (nx * cx + ny * cy + nz * cz > 0) { nx = -nx; ny = -ny; nz = -nz; }
  if (nx * ox + ny * oy + nz * oz > 0) {                                   // drop C
    S[3] = S[6]; S[4] = S[7]; S[5] = S[8]; S[6] = ax; S[7] = ay; S[8] = az;
    return triangle(S, d, ax, ay, az, ox, oy, oz);
  }
  return 0;
}

function triangle(S, d, ax, ay, az, ox, oy, oz) {
  // triangle C = S0, B = S1, A = S2 (A newest)
  const bx = S[3] - ax, by = S[4] - ay, bz = S[5] - az;
  const cx = S[0] - ax, cy = S[1] - ay, cz = S[2] - az;
  const nx = by * cz - bz * cy, ny = bz * cx - bx * cz, nz = bx * cy - by * cx;      // ABC = AB x AC
  // edge AC: (ABC x AC) . AO
  let ex = ny * cz - nz * cy, ey = nz * cx - nx * cz, ez = nx * cy - ny * cx;
  if (ex * ox + ey * oy + ez * oz > 0) {
    if (cx * ox + cy * oy + cz * oz > 0) {                                 // region of the edge AC
      const tx = cy * oz - cz * oy, ty = cz * ox - cx * oz, tz = cx * oy - cy * ox;
      d[0] = ty * cz - tz * cy; d[1] = tz * cx - tx * cz; d[2] = tx * cy - ty * cx;
      S[3] = ax; S[4] = ay; S[5] = az;                                     // keep C, A
      return 2;
    }
    return edgeAB(S, d, ax, ay, az, bx, by, bz, ox, oy, oz);
  }
  // edge AB: (AB x ABC) . AO
  ex = by * nz - bz * ny; ey = bz * nx - bx * nz; ez = bx * ny - by * nx;
  if (ex * ox + ey * oy + ez * oz > 0) return edgeAB(S, d, ax, ay, az, bx, by, bz, ox, oy, oz);
  // above or below the triangle
  const s = nx * ox + ny * oy + nz * oz;
  if (s > 0) { d[0] = nx; d[1] = ny; d[2] = nz; return 3; }
  if (s < 0) {                                                             // swap B and C to keep the orientation
    const t0 = S[0], t1 = S[1], t2 = S[2];
    S[0] = S[3]; S[1] = S[4]; S[2] = S[5]; S[3] = t0; S[4] = t1; S[5] = t2;
    d[0] = -nx; d[1] = -ny; d[2] = -nz;
    return 3;
  }
  d[0] = 0; d[1] = 0; d[2] = 0;                                            // the origin lies in the triangle
  return 3;
}

function edgeAB(S, d, ax, ay, az, bx, by, bz, ox, oy, oz) {
  // the origin is nearest to the edge AB or to A; B = S1
  if (bx * ox + by * oy + bz * oz > 0) {
    const tx = by * oz - bz * oy, ty = bz * ox - bx * oz, tz = bx * oy - by * ox;
    d[0] = ty * bz - tz * by; d[1] = tz * bx - tx * bz; d[2] = tx * by - ty * bx;
    S[0] = S[3]; S[1] = S[4]; S[2] = S[5]; S[3] = ax; S[4] = ay; S[5] = az;
    return 2;
  }
  S[0] = ax; S[1] = ay; S[2] = az; d[0] = ox; d[1] = oy; d[2] = oz;
  return 1;
}

// ------------------------------------------------------------------ the robot
function unit(v) { const n = Math.hypot(v[0], v[1], v[2]); return [v[0] / n, v[1] / n, v[2] / n]; }

function prepare(meta) {
  const links = meta.links.map(L => ({
    parent: L.parent, q: L.q, axis: unit(L.axis), tf0: Float64Array.from(L.tf0.flat()),
    hulls: (L.hulls || []).map(h => {                                      // points in the link frame, a ball around them
      const P = Float64Array.from(h), c = [0, 0, 0];
      for (let i = 0; i < P.length; i += 3) for (let k = 0; k < 3; k++) c[k] += P[i + k] * 3 / P.length;
      let r = 0;
      for (let i = 0; i < P.length; i += 3) r = Math.max(r, Math.hypot(P[i] - c[0], P[i + 1] - c[1], P[i + 2] - c[2]));
      return { P, W: new Float64Array(P.length), c, r, w: [0, 0, 0] };
    }),
  }));
  const lims = meta.links.filter(L => L.q >= 0 && L.lim).map(L => ({ q: L.q, lo: L.lim[0], up: L.lim[1] }));
  const model = { links, lims, n_q: meta.n_q, T: links.map(() => new Float64Array(16)), pairs: [] };
  // link pairs to test: not ignored by the robot model, and not already overlapping in the rest configuration
  const ignore = new Set((meta.ignore || meta.links.map((L, i) => [L.parent, i])).map(([a, b]) => Math.min(a, b) + '-' + Math.max(a, b)));
  place(model, meta.rest || new Array(meta.n_q).fill(0));
  for (let i = 0; i < links.length; i++)
    for (let j = i + 1; j < links.length; j++)
      if (!ignore.has(i + '-' + j) && !hullsMeet(links[i], links[j])) model.pairs.push([i, j]);
  return model;
}

function place(model, q) {
  // link transforms and hull points in the world for the configuration q
  fk(model, q, model.T);
  model.links.forEach((L, i) => {
    const M = model.T[i];
    for (const h of L.hulls) {
      const P = h.P, W = h.W;
      for (let k = 0; k < P.length; k += 3) {
        const x = P[k], y = P[k + 1], z = P[k + 2];
        W[k] = M[0] * x + M[1] * y + M[2] * z + M[3];
        W[k + 1] = M[4] * x + M[5] * y + M[6] * z + M[7];
        W[k + 2] = M[8] * x + M[9] * y + M[10] * z + M[11];
      }
      for (let k = 0; k < 3; k++) h.w[k] = M[4 * k] * h.c[0] + M[4 * k + 1] * h.c[1] + M[4 * k + 2] * h.c[2] + M[4 * k + 3];
    }
  });
}

function hullsMeet(La, Lb) {
  for (const a of La.hulls)
    for (const b of Lb.hulls) {
      if (Math.hypot(a.w[0] - b.w[0], a.w[1] - b.w[1], a.w[2] - b.w[2]) > a.r + b.r) continue;   // balls apart
      if (gjk(a.W, b.W)) return true;
    }
  return false;
}

function collidingPair(model, q) {
  // the first pair of links [i, j] that intersect in the configuration q, or null
  place(model, q);
  for (const [i, j] of model.pairs) if (hullsMeet(model.links[i], model.links[j])) return [i, j];
  return null;
}

function check(model, q) {
  const pair = collidingPair(model, q);
  return { limit: !withinLimits(model, q), collision: pair !== null, pair };
}

const api = { prepare, fk, withinLimits, collidingPair, check, gjk };
(typeof window !== 'undefined' ? window : globalThis).Feasible = api;
})();
