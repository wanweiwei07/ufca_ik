// ufca_ik for the project page: ufca_ik/ufca_ik.js as a classic script (generated, do not edit)
(function () {
// ufca_ik: all inverse kinematics solutions of a general 6R manipulator.  JavaScript version of the
// optimized implementation (cpp/ufca_ik.cpp), step by step, with no dependencies (ES module, browser or Node).
//
//   FK:  T = B Rz(q1) F1 Rz(q2) F2 ... Rz(q6) F6, each joint turning about the z axis of its frame.
//
//   const ik = UfcaIK.fromDH({ d, a, alpha });         // or UfcaIK.fromURDF(text), new UfcaIK(B, Fs)
//   const T = ik.fk([0.1, -0.5, 0.3, -1.2, 0.4, 0.9]);   // 4x4 as nested arrays
//   const Q = ik.ik(T);                                   // all solutions found, near-singular ones included
//   const far = ik.ik(T, null, { includeNearSingular: false });
//
// Lengths must be in meters and angles in radians. A sum of the six link offset lengths above 50 m is rejected.
// Two joint vectors closer than 1e-5 rad (norm of the six joint differences) are one
// solution and are returned once.
//
// Outline
//   0. The loop-closure equation can be written starting from any joint.  Starting at joint k + 1 gives a chain
//      G1 .. G6 of the same form whose joints 3, 4, 5 are the RETAINED joints (original joints k+3, k+4, k+5,
//      cyclically).  Per target the 16 x 16 problem of one set is tried; which one is decided from the passes and
//      failures that the solves have counted (nothing is tested at construction).
//   1. Two arrangements of the loop-closure equation retain the same joints.  Each gives 14 quantities whose
//      right-hand side is linear in 8 products of sines and cosines; removing them leaves 6 equations per
//      arrangement, 8 independent ones together, each of degree one in (1, cos, sin) of q3, q4 and q5.
//      All coefficients are obtained from values of the forward kinematics at three equally spaced angles per joint.
//   2. q4, the MIDDLE retained angle: eight combinations of the equations times the four multipliers
//      {cos, sin}(q3/2) x {cos, sin}(q5/2) give M(q4), 32 x 16.  Projected on the left null space of M(q*),
//      the values of q4 are the real eigenvalues of a real 16 x 16 matrix.
//   3. With q4 fixed the equations are a LINEAR system in the 8 products of (1, cos q3, sin q3) x (1, cos q5, sin q5):
//      its null vector gives q3 and q5 (a 6 x 6 eigenvalue problem when several solutions share q4).
//   4. q1, q2, q6 in closed form, then Newton steps and a final check of the pose: a returned solution is always
//      correct, which allows the tests that select the candidates to be permissive.
//   5. If that set is not regular for a target, two multipliers and a 24 x 24 eigenvalue problem are used, for the set
//      whose problem is well conditioned.
//   6. The solutions are returned in a fixed order.  Without joint limits: by the first joint angle, then the second, ...
//      With joint limits (read from a URDF text, or the option limits: [[lower, upper] or null, ...] in radians): every
//      angle of a joint with a limit is given in the turn nearest to the middle of its range, and the solutions are
//      ordered by their margin, the largest first (the distance of an angle from its nearer limit, as a share of the
//      range, for the joint where this is smallest).  Solutions outside the limits follow; info.inside counts the others,
//      and info.margin holds the margin of each returned solution (negative outside the limits, Infinity without limits).
//      The option limits: false sets the limits of a URDF text aside.  A joint whose range is wider than a whole turn has
//      two angles inside its range for one posture, 2 pi apart: the one nearer to the middle of the range is given.
//      info.regular is false when no problem is regular, when an angle is not determined at a root, or when the
//      Jacobian is singular at a returned solution (a multiple solution or a point of a continuum).
//      Near-singular rows are kept by default. Set includeNearSingular to false to remove them after sorting.
//      info.nearSingular describes the unfiltered set, info.filteredNearSingular counts the removed rows,
//      and info.nearSingularMask flags each returned row. Filtering leaves regular and the learned counts unchanged.
//
// Working storage is reused. The low-level solve() allocates nothing.

const PI = Math.PI, TAU = 2 * PI;
const MAXR = 28;                                   // rows of the merged system (12 in general, more when a right-hand side loses rank)
const MAXSOL = 64, MAXOUT = 32;                    // pairs (q3, q5) read at one root q4; solutions returned
const MAXC = 640;                                  // candidates of one target: 24 roots q4 x 13 pairs x 2 values of q2 at most
const ROOT_TOL = 2e-3, SING_TOL = 1e-3;            // loose: every candidate is refined and its pose is checked
const DELTAS = [0.6435, 2.2143, -1.3101, -2.8274]; // reference angles, tried in turn
const KORDER = [0, 5, 4, 1, 3, 2];                 // sets of retained joints in order of cost: no / one / two left sides depend on the target
const CONST_A = [true, false, false, false, true, true];   // the left side of arrangement A does not depend on the target
const CONST_B = [true, true, false, false, false, true];   // the same for arrangement B
const f64 = n => new Float64Array(n);

const CG = f64(3), SG = f64(3), D3 = f64(9), DD = f64(81);  // 3-point grid; values on the grid -> coefficients of (1, cos, sin)
for (let a = 0; a < 3; a++) {
  CG[a] = Math.cos(TAU * a / 3); SG[a] = Math.sin(TAU * a / 3);
  D3[a] = 1 / 3; D3[3 + a] = 2 * CG[a] / 3; D3[6 + a] = 2 * SG[a] / 3;
}
for (let x = 0; x < 3; x++) for (let y = 0; y < 3; y++) for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++)
  DD[(x * 3 + y) * 9 + a * 3 + b] = D3[x * 3 + a] * D3[y * 3 + b];
const PC = Float64Array.of(1, 0, 0, 0, 0.5, 0, 0.5, 0, 0, 0.5, 0, 0.5);    // (1, cos q, sin q) cos(q/2) in (C1, S1, C3, S3)
const PS = Float64Array.of(0, 1, 0, 0, 0, -0.5, 0, 0.5, 0.5, 0, -0.5, 0);  // (1, cos q, sin q) sin(q/2)

// fixed generic matrices for the combinations of rows, and the angles of the three targets on which the sets of
// retained joints are tested (xorshift, the same numbers as in cpp/ufca_ik.cpp)
const GEN = f64(35 * MAXR), SELQ = f64(18);
{
  let st = 88172645463325252n;
  const rnd = () => {
    st ^= BigInt.asUintN(64, st << 13n); st ^= st >> 7n; st ^= BigInt.asUintN(64, st << 17n);
    return Number(st >> 11n) / 9007199254740992 * 2 - 1;
  };
  for (let i = 0; i < GEN.length; i++) GEN[i] = rnd();
  for (let i = 0; i < 18; i++) SELQ[i] = PI * rnd();
}
const GM = GEN.subarray(0, 24 * MAXR), G3 = GEN.subarray(24 * MAXR, 27 * MAXR), G8 = GEN.subarray(27 * MAXR);

// ---------------------------------------------------------------- 4x4 helpers (Float64Array(16), row-major)
const _t = f64(16);
function mul44(a, b, c) {                                           // c = a b; c may be a or b
  for (let i = 0; i < 16; i += 4) {
    const x = a[i], y = a[i + 1], z = a[i + 2], w = a[i + 3];
    _t[i] = x * b[0] + y * b[4] + z * b[8] + w * b[12];
    _t[i + 1] = x * b[1] + y * b[5] + z * b[9] + w * b[13];
    _t[i + 2] = x * b[2] + y * b[6] + z * b[10] + w * b[14];
    _t[i + 3] = x * b[3] + y * b[7] + z * b[11] + w * b[15];
  }
  for (let i = 0; i < 16; i++) c[i] = _t[i];
}
function invRigid(a, o) {                                           // inverse of a rigid transform; o may be a
  const r0 = a[0], r1 = a[1], r2 = a[2], r4 = a[4], r5 = a[5], r6 = a[6], r8 = a[8], r9 = a[9], r10 = a[10];
  const x = a[3], y = a[7], z = a[11];
  o[0] = r0; o[1] = r4; o[2] = r8; o[3] = -(r0 * x + r4 * y + r8 * z);
  o[4] = r1; o[5] = r5; o[6] = r9; o[7] = -(r1 * x + r5 * y + r9 * z);
  o[8] = r2; o[9] = r6; o[10] = r10; o[11] = -(r2 * x + r6 * y + r10 * z);
  o[12] = 0; o[13] = 0; o[14] = 0; o[15] = 1;
}
function rzLeft(c, s, m, o) {                                       // o = Rz m
  for (let j = 0; j < 4; j++) { const x = m[j], y = m[4 + j]; o[j] = c * x - s * y; o[4 + j] = s * x + c * y; o[8 + j] = m[8 + j]; o[12 + j] = m[12 + j]; }
}
function q14(m, o, k) {                                             // the 14 quantities of columns 3 and 4, written to o[k .. k+13]
  const u0 = m[2], u1 = m[6], u2 = m[10], p0 = m[3], p1 = m[7], p2 = m[11];
  const pp = p0 * p0 + p1 * p1 + p2 * p2, pu = p0 * u0 + p1 * u1 + p2 * u2;
  o[k] = u0; o[k + 1] = u1; o[k + 2] = u2; o[k + 3] = p0; o[k + 4] = p1; o[k + 5] = p2; o[k + 6] = pp; o[k + 7] = pu;
  o[k + 8] = p1 * u2 - p2 * u1; o[k + 9] = p2 * u0 - p0 * u2; o[k + 10] = p0 * u1 - p1 * u0;
  o[k + 11] = pp * u0 - 2 * pu * p0; o[k + 12] = pp * u1 - 2 * pu * p1; o[k + 13] = pp * u2 - 2 * pu * p2;
}
function wrap(a) { a = (a + PI) % TAU; if (a < 0) a += TAU; return a - PI; }
function sortDistinct(th, k) {                                      // ascending, values closer than 1e-9 merged; returns the count
  for (let i = 1; i < k; i++) { const v = th[i]; let j = i - 1; while (j >= 0 && th[j] > v) { th[j + 1] = th[j]; j--; } th[j + 1] = v; }
  let u = 0;
  for (let i = 0; i < k; i++) if (u === 0 || th[i] - th[u - 1] > 1e-9) th[u++] = th[i];
  return u;
}

// ---------------------------------------------------------------- eigenvalues of a real matrix (EISPACK balanc, elmhes, hqr)
// a is n x n, row-major; the loops keep the 1-based indices of the original routines: entry (i, j) is a[i * n + j + o].
function balanc(a, n) {
  const o = -n - 1;
  let last = false;
  while (!last) {
    last = true;
    for (let i = 1; i <= n; i++) {
      let r = 0, c = 0;
      for (let j = 1; j <= n; j++) if (j !== i) { c += Math.abs(a[j * n + i + o]); r += Math.abs(a[i * n + j + o]); }
      if (c !== 0 && r !== 0) {
        let g = r / 2, f = 1;
        const s = c + r;
        while (c < g) { f *= 2; c *= 4; }
        g = r * 2;
        while (c > g) { f /= 2; c /= 4; }
        if ((c + r) / f < 0.95 * s) {
          last = false; g = 1 / f;
          for (let j = 1; j <= n; j++) a[i * n + j + o] *= g;
          for (let j = 1; j <= n; j++) a[j * n + i + o] *= f;
        }
      }
    }
  }
}
function elmhes(a, n) {
  const o = -n - 1;
  for (let m = 2; m < n; m++) {
    let x = 0, i = m;
    for (let j = m; j <= n; j++) if (Math.abs(a[j * n + m - 1 + o]) > Math.abs(x)) { x = a[j * n + m - 1 + o]; i = j; }
    if (i !== m) {
      for (let j = m - 1; j <= n; j++) { const t = a[i * n + j + o]; a[i * n + j + o] = a[m * n + j + o]; a[m * n + j + o] = t; }
      for (let j = 1; j <= n; j++) { const t = a[j * n + i + o]; a[j * n + i + o] = a[j * n + m + o]; a[j * n + m + o] = t; }
    }
    if (x !== 0) {
      for (i = m + 1; i <= n; i++) {
        let y = a[i * n + m - 1 + o];
        if (y !== 0) {
          y /= x; a[i * n + m - 1 + o] = y;
          for (let j = m; j <= n; j++) a[i * n + j + o] -= y * a[m * n + j + o];
          for (let j = 1; j <= n; j++) a[j * n + m + o] += y * a[j * n + i + o];
        }
      }
    }
  }
  for (let i = 3; i <= n; i++) for (let j = 1; j <= i - 2; j++) a[i * n + j + o] = 0;
}
function hqr(a, n, wr, wi) {                                        // wr, wi 0-based; false if no convergence
  const o = -n - 1;
  let nn = n, l, m, its, z = 0, y, x, w, v, u, t = 0, s, r = 0, q = 0, p = 0, anorm = 0;
  for (let i = 1; i <= n; i++) for (let j = Math.max(i - 1, 1); j <= n; j++) anorm += Math.abs(a[i * n + j + o]);
  while (nn >= 1) {
    its = 0;
    do {
      for (l = nn; l >= 2; l--) {
        s = Math.abs(a[(l - 1) * n + l - 1 + o]) + Math.abs(a[l * n + l + o]);
        if (s === 0) s = anorm;
        if (Math.abs(a[l * n + l - 1 + o]) + s === s) { a[l * n + l - 1 + o] = 0; break; }
      }
      x = a[nn * n + nn + o];
      if (l === nn) { wr[nn - 1] = x + t; wi[nn - 1] = 0; nn--; }
      else {
        y = a[(nn - 1) * n + nn - 1 + o]; w = a[nn * n + nn - 1 + o] * a[(nn - 1) * n + nn + o];
        if (l === nn - 1) {
          p = 0.5 * (y - x); q = p * p + w; z = Math.sqrt(Math.abs(q)); x += t;
          if (q >= 0) {
            z = p + (p >= 0 ? z : -z); wr[nn - 2] = wr[nn - 1] = x + z;
            if (z !== 0) wr[nn - 1] = x - w / z;
            wi[nn - 2] = wi[nn - 1] = 0;
          } else { wr[nn - 2] = wr[nn - 1] = x + p; wi[nn - 1] = z; wi[nn - 2] = -z; }
          nn -= 2;
        } else {
          if (its === 30 * n) return false;                         // LAPACK allows 30 n iterations in total
          if (its > 0 && its % 10 === 0) {                          // exceptional shift
            t += x;
            for (let i = 1; i <= nn; i++) a[i * n + i + o] -= x;
            s = Math.abs(a[nn * n + nn - 1 + o]) + Math.abs(a[(nn - 1) * n + nn - 2 + o]);
            y = x = 0.75 * s; w = -0.4375 * s * s;
          }
          ++its;
          for (m = nn - 2; m >= l; m--) {
            z = a[m * n + m + o]; r = x - z; s = y - z;
            p = (r * s - w) / a[(m + 1) * n + m + o] + a[m * n + m + 1 + o];
            q = a[(m + 1) * n + m + 1 + o] - z - r - s;
            r = a[(m + 2) * n + m + 1 + o];
            s = Math.abs(p) + Math.abs(q) + Math.abs(r);
            p /= s; q /= s; r /= s;
            if (m === l) break;
            u = Math.abs(a[m * n + m - 1 + o]) * (Math.abs(q) + Math.abs(r));
            v = Math.abs(p) * (Math.abs(a[(m - 1) * n + m - 1 + o]) + Math.abs(z) + Math.abs(a[(m + 1) * n + m + 1 + o]));
            if (u + v === v) break;
          }
          for (let i = m + 2; i <= nn; i++) { a[i * n + i - 2 + o] = 0; if (i !== m + 2) a[i * n + i - 3 + o] = 0; }
          for (let k = m; k <= nn - 1; k++) {
            if (k !== m) {
              p = a[k * n + k - 1 + o]; q = a[(k + 1) * n + k - 1 + o]; r = 0;
              if (k !== nn - 1) r = a[(k + 2) * n + k - 1 + o];
              if ((x = Math.abs(p) + Math.abs(q) + Math.abs(r)) !== 0) { p /= x; q /= x; r /= x; }
            }
            s = Math.sqrt(p * p + q * q + r * r);
            if (p < 0) s = -s;
            if (s !== 0) {
              if (k === m) { if (l !== m) a[k * n + k - 1 + o] = -a[k * n + k - 1 + o]; }
              else a[k * n + k - 1 + o] = -s * x;
              p += s; x = p / s; y = q / s; z = r / s; q /= p; r /= p;
              for (let j = k; j <= nn; j++) {
                p = a[k * n + j + o] + q * a[(k + 1) * n + j + o];
                if (k !== nn - 1) { p += r * a[(k + 2) * n + j + o]; a[(k + 2) * n + j + o] -= p * z; }
                a[(k + 1) * n + j + o] -= p * y; a[k * n + j + o] -= p * x;
              }
              const mmin = nn < k + 3 ? nn : k + 3;
              for (let i = l; i <= mmin; i++) {
                p = x * a[i * n + k + o] + y * a[i * n + k + 1 + o];
                if (k !== nn - 1) { p += z * a[i * n + k + 2 + o]; a[i * n + k + 2 + o] -= p * r; }
                a[i * n + k + 1 + o] -= p * q; a[i * n + k + o] -= p;
              }
            }
          }
        }
      }
    } while (l < nn - 1);
  }
  return true;
}

// LU with partial pivoting of a (n x n, destroyed), nb right-hand sides b (n x nb, overwritten by the solution).
// Returns min |pivot| / max |pivot| (0 if singular).
function luSolve(a, n, b, nb) {
  let pmin = 1e300, pmax = 0;
  for (let k = 0; k < n; k++) {
    let piv = k, big = Math.abs(a[k * n + k]);
    for (let i = k + 1; i < n; i++) { const v = Math.abs(a[i * n + k]); if (v > big) { big = v; piv = i; } }
    if (big === 0) return 0;
    if (piv !== k) {
      for (let j = 0; j < n; j++) { const t = a[k * n + j]; a[k * n + j] = a[piv * n + j]; a[piv * n + j] = t; }
      for (let j = 0; j < nb; j++) { const t = b[k * nb + j]; b[k * nb + j] = b[piv * nb + j]; b[piv * nb + j] = t; }
    }
    if (big < pmin) pmin = big;
    if (big > pmax) pmax = big;
    const d = 1 / a[k * n + k];
    for (let i = k + 1; i < n; i++) {
      const f = a[i * n + k] * d;
      if (f !== 0) {
        for (let j = k + 1; j < n; j++) a[i * n + j] -= f * a[k * n + j];
        for (let j = 0; j < nb; j++) b[i * nb + j] -= f * b[k * nb + j];
      }
    }
  }
  for (let k = n - 1; k >= 0; k--) {
    const d = 1 / a[k * n + k];
    for (let j = 0; j < nb; j++) {
      let s = b[k * nb + j];
      for (let i = k + 1; i < n; i++) s -= a[k * n + i] * b[i * nb + j];
      b[k * nb + j] = s * d;
    }
  }
  return pmin / pmax;
}

// a^-1 b for nb right-hand sides and the 1-norm condition number of a.  b must have nb + n columns, the last n
// holding the identity on entry (they return a^-1).
function solveCond(a, n, b, nb) {
  const w = nb + n;
  let anorm = 0, inorm = 0;
  for (let j = 0; j < n; j++) { let c = 0; for (let i = 0; i < n; i++) c += Math.abs(a[i * n + j]); if (c > anorm) anorm = c; }
  if (luSolve(a, n, b, w) === 0) return 1e300;
  for (let j = 0; j < n; j++) { let c = 0; for (let i = 0; i < n; i++) c += Math.abs(b[i * w + nb + j]); if (c > inorm) inorm = c; }
  const c = anorm * inorm;
  return Number.isFinite(c) ? c : 1e300;
}

// Jacobi eigen-decomposition of a symmetric 3x3: eigenvalues ascending in w, eigenvectors in the columns of V
const _ea = f64(9), _ev = f64(9), _ei = new Int32Array(3);
function eig3(S, w, V) {
  const a = _ea, v = _ev, idx = _ei;
  for (let i = 0; i < 9; i++) { a[i] = S[i]; v[i] = 0; }
  v[0] = v[4] = v[8] = 1;
  for (let sweep = 0; sweep < 30; sweep++) {
    const off = Math.abs(a[1]) + Math.abs(a[2]) + Math.abs(a[5]);
    if (off < 1e-300 || off < 1e-17 * (Math.abs(a[0]) + Math.abs(a[4]) + Math.abs(a[8]))) break;
    for (let p = 0; p < 2; p++) for (let q = p + 1; q < 3; q++) {
      const apq = a[p * 3 + q];
      if (apq === 0) continue;
      const th = (a[q * 3 + q] - a[p * 3 + p]) / (2 * apq);
      const t = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < 3; k++) { const x = a[k * 3 + p], y = a[k * 3 + q]; a[k * 3 + p] = c * x - s * y; a[k * 3 + q] = s * x + c * y; }
      for (let k = 0; k < 3; k++) { const x = a[p * 3 + k], y = a[q * 3 + k]; a[p * 3 + k] = c * x - s * y; a[q * 3 + k] = s * x + c * y; }
      for (let k = 0; k < 3; k++) { const x = v[k * 3 + p], y = v[k * 3 + q]; v[k * 3 + p] = c * x - s * y; v[k * 3 + q] = s * x + c * y; }
    }
  }
  idx[0] = 0; idx[1] = 1; idx[2] = 2;
  for (let i = 1; i < 3; i++) { const e = idx[i]; let j = i - 1; while (j >= 0 && a[idx[j] * 4] > a[e * 4]) { idx[j + 1] = idx[j]; j--; } idx[j + 1] = e; }
  for (let k = 0; k < 3; k++) { w[k] = a[idx[k] * 4]; for (let i = 0; i < 3; i++) V[i * 3 + k] = v[i * 3 + idx[k]]; }
}

// state of the last call: flags that the routines below report besides their return value
const st = { regular: false, cond: 0, sure: false, cont: false, jcond: 0 };

// real angles t with det(K0 + Kc cos t + Ks sin t) = 0, n x n (n <= 12).  t = delta + phi, mu = cot(phi / 2):
// (K0 + Kc') mu^2 + 2 Ks' mu + (K0 - Kc') = 0  ->  real eigenvalues of the 2n x 2n companion matrix.
// Returns the number of angles written to th; st.regular, st.cond.
const _mQ0 = f64(144), _mX = f64(12 * 36), _mbX = f64(12 * 24), _mC = f64(576), _wr = f64(24), _wi = f64(24);
function mobiusRoots(K0, Kc, Ks, n, th) {
  const Q0 = _mQ0, X = _mX, bX = _mbX, w = 3 * n, N = 2 * n;
  let best = 1e300, bd = 0;
  for (let t = 0; t < 4; t++) {
    const cd = Math.cos(DELTAS[t]), sd = Math.sin(DELTAS[t]);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      const kc = Kc[i * n + j] * cd + Ks[i * n + j] * sd, ks = Ks[i * n + j] * cd - Kc[i * n + j] * sd, k0 = K0[i * n + j];
      Q0[i * n + j] = k0 + kc; X[i * w + j] = k0 - kc; X[i * w + n + j] = 2 * ks; X[i * w + 2 * n + j] = i === j ? 1 : 0;
    }
    const cnd = solveCond(Q0, n, X, N);
    if (cnd < best) { best = cnd; bd = DELTAS[t]; for (let i = 0; i < n; i++) for (let j = 0; j < N; j++) bX[i * N + j] = X[i * w + j]; }
    if (cnd < 1e7) break;
  }
  st.regular = best <= 1e13; st.cond = best;
  if (!st.regular) return 0;
  const C = _mC, wr = _wr, wi = _wi;
  C.fill(0, 0, N * N);
  for (let i = 0; i < n; i++) {
    C[i * N + n + i] = 1;
    for (let j = 0; j < N; j++) C[(n + i) * N + j] = -bX[i * N + j];
  }
  balanc(C, N); elmhes(C, N);
  if (!hqr(C, N, wr, wi)) { st.regular = false; return 0; }
  let k = 0;
  for (let i = 0; i < N; i++)
    if (Math.abs(wi[i]) <= ROOT_TOL * (1 + wr[i] * wr[i]) / 2) th[k++] = wrap(bd + 2 * Math.atan2(1, wr[i]));
  return k;
}

// Householder QR with column pivoting of Q (14 x 8, row-major, destroyed); the reflectors are applied to L (14 x nc).
// Returns the rank; rows rank .. 13 of L are then the combinations free of the eliminated products.
const _nv = f64(14);
function nullApply(Q, L, nc) {
  const m = 14, n = 8, v = _nv;
  let rank = 0, r00 = 0;
  for (let k = 0; k < n; k++) {
    let piv = k, big = -1;
    for (let j = k; j < n; j++) { let s = 0; for (let i = k; i < m; i++) s += Q[i * n + j] * Q[i * n + j]; if (s > big) { big = s; piv = j; } }
    if (piv !== k) for (let i = 0; i < m; i++) { const t = Q[i * n + k]; Q[i * n + k] = Q[i * n + piv]; Q[i * n + piv] = t; }
    const nrm = Math.sqrt(big);
    if (k === 0) r00 = nrm;
    if (nrm <= 1e-9 * r00 || nrm === 0) break;
    rank++;
    const alpha = Q[k * n + k] >= 0 ? -nrm : nrm;
    for (let i = k; i < m; i++) v[i] = Q[i * n + k];
    v[k] -= alpha;
    let vv = 0;
    for (let i = k; i < m; i++) vv += v[i] * v[i];
    if (vv === 0) continue;
    const beta = 2 / vv;
    for (let j = k; j < n; j++) { let s = 0; for (let i = k; i < m; i++) s += v[i] * Q[i * n + j]; s *= beta; for (let i = k; i < m; i++) Q[i * n + j] -= s * v[i]; }
    for (let j = 0; j < nc; j++) { let s = 0; for (let i = k; i < m; i++) s += v[i] * L[i * nc + j]; s *= beta; for (let i = k; i < m; i++) L[i * nc + j] -= s * v[i]; }
  }
  return rank;
}

// ---------------------------------------------------------------- step 0: the chain of a set of retained joints
// The loop Rz(q1) F1 ... Rz(q6) F6 (T^-1 B) = I started at joint k + 1: link transforms G[0..5] of a chain of the same
// form whose joints 3, 4, 5 are the retained joints.  The target sits in G[5 - k].
const ch = { G: new Array(6), Gi: new Array(6), gt: f64(16), gti: f64(16), k: 0 };
const wk = { R: f64(MAXR * 27), n: 0, W: null, path: 16 };          // the merged equations R[row][a3*9 + a4*3 + a5]
const _c1 = f64(16), _c2 = f64(16);
function makeChain(rb, k, T, c) {
  c.k = k;
  for (let i = 0; i < 6; i++) {
    let j = k + i;
    if (j === 5) { invRigid(T, _c1); mul44(rb.Fs[5], _c1, _c2); mul44(_c2, rb.B, c.gt); invRigid(c.gt, c.gti); c.G[i] = c.gt; c.Gi[i] = c.gti; }
    else { if (j > 5) j -= 6; c.G[i] = rb.Fs[j]; c.Gi[i] = rb.Fi[j]; }
  }
}

// values on the 3 x 3 x 3 grid -> coefficients of (1, cos, sin)^3, one axis at a time
const _d1 = f64(27 * 14), _d2 = f64(27 * 14);
function dft3(V, L) {
  const t1 = _d1, t2 = _d2;
  for (let x = 0; x < 3; x++) for (let bc = 0; bc < 9; bc++) for (let k = 0; k < 14; k++)
    t1[(x * 9 + bc) * 14 + k] = D3[x * 3] * V[bc * 14 + k] + D3[x * 3 + 1] * V[(9 + bc) * 14 + k] + D3[x * 3 + 2] * V[(18 + bc) * 14 + k];
  for (let x = 0; x < 3; x++) for (let y = 0; y < 3; y++) for (let c = 0; c < 3; c++) for (let k = 0; k < 14; k++)
    t2[(x * 9 + y * 3 + c) * 14 + k] = D3[y * 3] * t1[(x * 9 + c) * 14 + k] + D3[y * 3 + 1] * t1[(x * 9 + 3 + c) * 14 + k] + D3[y * 3 + 2] * t1[(x * 9 + 6 + c) * 14 + k];
  for (let xy = 0; xy < 9; xy++) for (let z = 0; z < 3; z++) for (let k = 0; k < 14; k++)
    L[(xy * 3 + z) * 14 + k] = D3[z * 3] * t2[xy * 3 * 14 + k] + D3[z * 3 + 1] * t2[(xy * 3 + 1) * 14 + k] + D3[z * 3 + 2] * t2[(xy * 3 + 2) * 14 + k];
}
const _lV = f64(27 * 14), _lX = f64(16), _lt = f64(16), _lY = [f64(16), f64(16), f64(16)];
function leftA(G, L) {                                              // Rz(q3) G3 Rz(q4) G4 Rz(q5) G5
  const V = _lV, X = _lX, t = _lt, Y = _lY;
  for (let c = 0; c < 3; c++) rzLeft(CG[c], SG[c], G[4], Y[c]);
  for (let b = 0; b < 3; b++) for (let c = 0; c < 3; c++) {
    mul44(G[3], Y[c], t); rzLeft(CG[b], SG[b], t, X); mul44(G[2], X, t);
    for (let a = 0; a < 3; a++) { rzLeft(CG[a], SG[a], t, X); q14(X, V, (a * 9 + b * 3 + c) * 14); }
  }
  dft3(V, L);
}
function leftB(Gi, L) {                                             // Rz(-q5) G4^-1 Rz(-q4) G3^-1 Rz(-q3) G2^-1
  const V = _lV, X = _lX, t = _lt, Y = _lY;
  for (let a = 0; a < 3; a++) rzLeft(CG[a], -SG[a], Gi[1], Y[a]);
  for (let b = 0; b < 3; b++) for (let a = 0; a < 3; a++) {
    mul44(Gi[2], Y[a], t); rzLeft(CG[b], -SG[b], t, X); mul44(Gi[3], X, t);
    for (let c = 0; c < 3; c++) { rzLeft(CG[c], -SG[c], t, X); q14(X, V, (a * 9 + b * 3 + c) * 14); }
  }
  dft3(V, L);
}

// ---------------------------------------------------------------- step 1: the merged equations of the chain
const _e1 = f64(16), _e2 = f64(16), _eP = [f64(16), f64(16), f64(16)], _eY = f64(9 * 14), _ec = f64(9 * 14);
const _eLt = f64(27 * 14), _eQ = f64(14 * 8), _eL = f64(14 * 27);
function equations(rb, c, w) {
  const W = c.Gi[5], Wi = c.G[5], tmp = _e1, X = _e2, P = _eP, Y = _eY, cf = _ec, Q8 = _eQ, L = _eL, R = w.R;
  w.W = W; w.n = 0;
  for (let route = 0; route < 2; route++) {
    for (let a = 0; a < 3; a++) {
      if (route === 0) { rzLeft(CG[a], -SG[a], W, tmp); mul44(c.Gi[0], tmp, P[a]); }             // G1^-1 Rz(-q1) W
      else { rzLeft(CG[a], SG[a], c.G[0], tmp); mul44(Wi, tmp, P[a]); }                          // W^-1 Rz(q1) G1
    }
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) {
      if (route === 0) { rzLeft(CG[b], -SG[b], P[a], tmp); mul44(c.Gi[1], tmp, X); }             // G2^-1 Rz(-q2) ...
      else { rzLeft(CG[b], SG[b], P[a], tmp); mul44(c.G[4], tmp, X); }                           // G5 Rz(q6) ...
      q14(X, Y, (a * 3 + b) * 14);
    }
    for (let xy = 0; xy < 9; xy++) for (let k = 0; k < 14; k++) {       // right-hand side: coefficients of (1, cos, sin)^2
      let s = 0;
      for (let ab = 0; ab < 9; ab++) s += DD[xy * 9 + ab] * Y[ab * 14 + k];
      cf[xy * 14 + k] = s;
    }
    let Ls = rb.Lk[c.k][route];                                         // the left side: stored, or computed for this target
    if (Ls === null) { Ls = _eLt; if (route === 0) leftA(c.G, Ls); else leftB(c.Gi, Ls); }
    for (let k = 0; k < 14; k++) {
      for (let j = 0; j < 8; j++) Q8[k * 8 + j] = cf[(j + 1) * 14 + k];
      for (let j = 0; j < 27; j++) L[k * 27 + j] = Ls[j * 14 + k];
      L[k * 27] -= cf[k];
    }
    const r = nullApply(Q8, L, 27);
    let mx = 0;
    for (let i = r * 27; i < 14 * 27; i++) { const v = Math.abs(L[i]); if (v > mx) mx = v; }
    if (mx === 0) mx = 1;
    for (let i = r; i < 14 && w.n < MAXR; i++, w.n++) { const o = w.n * 27, s = i * 27; for (let j = 0; j < 27; j++) R[o + j] = L[s + j] / mx; }
  }
}

// ---------------------------------------------------------------- step 2: the middle retained angle q4
// Fallback: two multipliers {cos, sin}(q3/2), 12 unknowns, a 24 x 24 eigenvalue problem.
const _M24 = f64(2 * MAXR * 12), _S24 = [f64(144), f64(144), f64(144)];
function rootsQ4_24(w, th) {
  const n = w.n, m2 = 2 * n, R = w.R, M = _M24;
  for (let b = 0; b < 3; b++) {
    const S = _S24[b];
    for (let r = 0; r < n; r++) for (let g = 0; g < 3; g++) {
      const a0 = R[r * 27 + b * 3 + g], a1 = R[r * 27 + 9 + b * 3 + g], a2 = R[r * 27 + 18 + b * 3 + g];
      const c = r * 12, s = (n + r) * 12;
      M[c + g] = a0 + 0.5 * a1; M[c + 3 + g] = 0.5 * a2; M[c + 6 + g] = 0.5 * a1; M[c + 9 + g] = 0.5 * a2;          // times cos(q3/2)
      M[s + g] = 0.5 * a2; M[s + 3 + g] = a0 - 0.5 * a1; M[s + 6 + g] = -0.5 * a2; M[s + 9 + g] = 0.5 * a1;         // times sin(q3/2)
    }
    for (let i = 0; i < 12; i++) for (let j = 0; j < 12; j++) {
      let acc = 0;
      const g = i * 2 * MAXR;
      for (let k = 0; k < m2; k++) acc += GM[g + k] * M[k * 12 + j];
      S[i * 12 + j] = acc;
    }
  }
  return sortDistinct(th, mobiusRoots(_S24[0], _S24[1], _S24[2], 12, th));
}

// Main path: 8 combinations of the equations times the FOUR multipliers {cos, sin}(q3/2) x {cos, sin}(q5/2) are
// linear in 16 unknowns {C1, S1, C3, S3}(q3) x {C1, S1, C3, S3}(q5):  M(q4) = M0 + Mc cos q4 + Ms sin q4, 32 x 16.
// Projected on the left null space of M(q*), S(q4) = N*^T M(q4) is 16 x 16 and vanishes at q*:
//   S = 2 sin(psi) (cos(psi) R' - sin(psi) P),  psi = (q4 - q*) / 2,
// so the roots are the real eigenvalues tan(psi) of P^-1 R', a 16 x 16 matrix: no root is added by the construction.
const _R8 = f64(8 * 27), _M16 = [f64(512), f64(512), f64(512)], _A = f64(512), _C = f64(1024), _P16 = f64(256);
const _X16 = f64(512), _bX16 = f64(256), _hv = f64(32), _hw = f64(32), _Xq = f64(24);
function rootsQ4_16(w, th) {
  const n = w.n, R = w.R, R8 = _R8, M0 = _M16[0], M1 = _M16[1], M2 = _M16[2], A = _A, C = _C, P = _P16, X = _X16, bX = _bX16;
  const v = _hv, hw = _hw, Xq = _Xq;
  for (let e = 0; e < 8; e++) for (let j = 0; j < 27; j++) {
    let acc = 0;
    for (let r = 0; r < n; r++) acc += G8[e * MAXR + r] * R[r * 27 + j];
    R8[e * 27 + j] = acc;
  }
  for (let b = 0; b < 3; b++) {
    const Mb = _M16[b];
    for (let e = 0; e < 8; e++) {
      for (let a = 0; a < 3; a++) {                                   // contraction with the q5 pattern
        const o = e * 27 + a * 9 + b * 3, r0 = R8[o], r1 = R8[o + 1], r2 = R8[o + 2];
        for (let l = 0; l < 4; l++) {
          Xq[a * 4 + l] = r0 * PC[l] + r1 * PC[4 + l] + r2 * PC[8 + l];
          Xq[12 + a * 4 + l] = r0 * PS[l] + r1 * PS[4 + l] + r2 * PS[8 + l];
        }
      }
      for (let m3 = 0; m3 < 2; m3++) {
        const P3 = m3 === 0 ? PC : PS;
        for (let m5 = 0; m5 < 2; m5++) {
          const row = ((m3 * 2 + m5) * 8 + e) * 16, x = m5 * 12;
          for (let k = 0; k < 4; k++) for (let l = 0; l < 4; l++)
            Mb[row + k * 4 + l] = P3[k] * Xq[x + l] + P3[4 + k] * Xq[x + 4 + l] + P3[8 + k] * Xq[x + 8 + l];
        }
      }
    }
  }
  let best = 1e300, bts = 0;
  for (let t = 0; t < 4; t++) {
    const ts = DELTAS[t] + PI, cs = Math.cos(ts), sn = Math.sin(ts);
    for (let i = 0; i < 32; i++) for (let j = 0; j < 16; j++) {       // A = M(q*),  C = [Mc | Ms]
      const m1 = M1[i * 16 + j], m2 = M2[i * 16 + j];
      A[i * 16 + j] = M0[i * 16 + j] + m1 * cs + m2 * sn; C[i * 32 + j] = m1; C[i * 32 + 16 + j] = m2;
    }
    let dmin = 1e300, dmax = 0;
    for (let k = 0; k < 16; k++) {                                    // Householder QR of A, applied to C
      let nrm = 0;
      for (let i = k; i < 32; i++) nrm += A[i * 16 + k] * A[i * 16 + k];
      nrm = Math.sqrt(nrm);
      if (nrm < dmin) dmin = nrm;
      if (nrm > dmax) dmax = nrm;
      if (nrm === 0) { dmin = 0; break; }
      const alpha = A[k * 16 + k] >= 0 ? -nrm : nrm;
      for (let i = k; i < 32; i++) v[i] = A[i * 16 + k];
      v[k] -= alpha;
      let vv = 0;
      for (let i = k; i < 32; i++) vv += v[i] * v[i];
      const beta = 2 / vv;
      for (let j = k + 1; j < 16; j++) {
        let sum = 0;
        for (let i = k; i < 32; i++) sum += v[i] * A[i * 16 + j];
        sum *= beta;
        for (let i = k; i < 32; i++) A[i * 16 + j] -= sum * v[i];
      }
      for (let j = 0; j < 32; j++) hw[j] = 0;
      for (let i = k; i < 32; i++) { const vi = v[i], o = i * 32; for (let j = 0; j < 32; j++) hw[j] += vi * C[o + j]; }
      for (let i = k; i < 32; i++) { const vi = v[i] * beta, o = i * 32; for (let j = 0; j < 32; j++) C[o + j] -= vi * hw[j]; }
    }
    if (dmin <= 1e-10 * dmax) continue;                               // q* is (close to) a root, or the 32 rows are dependent
    for (let i = 0; i < 16; i++) for (let j = 0; j < 16; j++) {       // right-hand sides: R' and the identity
      const sc = C[(16 + i) * 32 + j], ss = C[(16 + i) * 32 + 16 + j];
      P[i * 16 + j] = sc * cs + ss * sn; X[i * 32 + j] = -sc * sn + ss * cs; X[i * 32 + 16 + j] = i === j ? 1 : 0;
    }
    const cnd = solveCond(P, 16, X, 16);
    if (cnd < best) { best = cnd; bts = ts; for (let i = 0; i < 16; i++) for (let j = 0; j < 16; j++) bX[i * 16 + j] = X[i * 32 + j]; }
    if (cnd < 1e6) break;
  }
  st.regular = best <= 1e7;
  if (!st.regular) return 0;
  const wr = _wr, wi = _wi;
  balanc(bX, 16); elmhes(bX, 16);
  if (!hqr(bX, 16, wr, wi)) { st.regular = false; return 0; }
  let k = 0;
  for (let i = 0; i < 16; i++) if (Math.abs(wi[i]) <= ROOT_TOL * (1 + wr[i] * wr[i]) / 2) th[k++] = wrap(bts + 2 * Math.atan(wr[i]));
  return sortDistinct(th, k);
}

// ---------------------------------------------------------------- step 3: q3 and q5 for one q4
// Fast path: with q4 known the equations are LINEAR in the 8 products of (1, cos q3, sin q3) x (1, cos q5, sin q5).
// The n x 9 matrix H(q4) has rank 8 at a simple solution; its null vector is (1, c3, s3) x (1, c5, s5).
// Returns the number of pairs (0 or 1) written to t3[0], t5[0]; st.sure is false when the general path must be
// consulted too: rank < 8, or the null vector is not accurately such a product (an inaccurate root q4).
const _H = f64(MAXR * 9), _cp = new Int32Array(9), _x9 = f64(9), _m9 = f64(9);
function fastLinear(w, t4, t3, t5) {
  const n = w.n, R = w.R, H = _H, cp = _cp, x = _x9, m = _m9, c4 = Math.cos(t4), s4 = Math.sin(t4);
  for (let j = 0; j < 9; j++) cp[j] = j;
  for (let r = 0; r < n; r++) for (let a = 0; a < 3; a++) for (let g = 0; g < 3; g++) {
    const o = r * 27 + a * 9 + g;
    H[r * 9 + a * 3 + g] = R[o] + R[o + 3] * c4 + R[o + 6] * s4;
  }
  let p0 = 0;
  st.sure = false;
  for (let k = 0; k < 9; k++) {                                       // elimination with complete pivoting
    let pi = k, pj = k, big = -1;
    for (let i = k; i < n; i++) for (let j = k; j < 9; j++) { const v = Math.abs(H[i * 9 + j]); if (v > big) { big = v; pi = i; pj = j; } }
    if (k === 0) p0 = big;
    if (k === 8) { if (big > 1e-2 * p0) { st.sure = true; return 0; } break; }   // rank 9: no solution at this q4
    if (big <= 1e-7 * p0) return 0;                                   // rank < 8: several solutions share this q4
    if (pi !== k) for (let j = 0; j < 9; j++) { const t = H[k * 9 + j]; H[k * 9 + j] = H[pi * 9 + j]; H[pi * 9 + j] = t; }
    if (pj !== k) {
      for (let i = 0; i < n; i++) { const t = H[i * 9 + k]; H[i * 9 + k] = H[i * 9 + pj]; H[i * 9 + pj] = t; }
      const t = cp[k]; cp[k] = cp[pj]; cp[pj] = t;
    }
    const d = 1 / H[k * 9 + k];
    for (let i = k + 1; i < n; i++) { const f = H[i * 9 + k] * d; if (f !== 0) for (let j = k + 1; j < 9; j++) H[i * 9 + j] -= f * H[k * 9 + j]; }
  }
  x[8] = 1;
  for (let i = 7; i >= 0; i--) { let sum = 0; for (let j = i + 1; j < 9; j++) sum += H[i * 9 + j] * x[j]; x[i] = -sum / H[i * 9 + i]; }
  for (let j = 0; j < 9; j++) m[cp[j]] = x[j];
  const m0 = m[0];
  if (Math.abs(m0) < 1e-9 * (Math.abs(m[1]) + Math.abs(m[2]) + Math.abs(m[3]) + Math.abs(m[6]) + 1e-300)) return 0;
  const c5 = m[1] / m0, s5 = m[2] / m0, c3 = m[3] / m0, s3 = m[6] / m0;
  const dev = Math.max(Math.abs(c3 * c3 + s3 * s3 - 1), Math.abs(c5 * c5 + s5 * s5 - 1), Math.abs(m[4] / m0 - c3 * c5),
    Math.abs(m[5] / m0 - c3 * s5), Math.abs(m[7] / m0 - s3 * c5), Math.abs(m[8] / m0 - s3 * s5));
  if (!(dev < 0.3)) return 0;
  st.sure = dev < 1e-6;
  t3[0] = Math.atan2(s3, c3); t5[0] = Math.atan2(s5, c5);
  return 1;
}

// General path: (q3, q5) for one q4.  q3 from a 6 x 6 eigenvalue problem and q5 from a null vector, or with the
// roles of the two angles exchanged if that 6 x 6 problem is the better conditioned one.  Pairs are written from
// index off on; returns their number.  Sets st.cont when an angle is not determined at this q4.
const _K = [f64(MAXR * 3), f64(MAXR * 3), f64(MAXR * 3)], _Kz = [f64(9), f64(9), f64(9)], _th3 = f64(6);
const _S3 = f64(9), _w3 = f64(3), _V3 = f64(9);
let _k3 = 0, _reg3 = false;
function buildK(w, c4, s4, swap) {                                    // K[a][r, g]: a belongs to the angle of the 6 x 6 problem
  const n = w.n, R = w.R;
  for (let r = 0; r < n; r++) for (let a = 0; a < 3; a++) for (let g = 0; g < 3; g++) {
    const o = r * 27 + (swap ? g * 9 + a : a * 9 + g);
    _K[a][r * 3 + g] = R[o] + R[o + 3] * c4 + R[o + 6] * s4;
  }
  for (let a = 0; a < 3; a++) for (let i = 0; i < 3; i++) for (let g = 0; g < 3; g++) {
    let acc = 0;
    for (let r = 0; r < n; r++) acc += G3[i * MAXR + r] * _K[a][r * 3 + g];
    _Kz[a][i * 3 + g] = acc;
  }
  _k3 = mobiusRoots(_Kz[0], _Kz[1], _Kz[2], 3, _th3); _reg3 = st.regular;
  return st.cond;
}
function rootsQ3Q5(w, t4, t3o, t5o, off) {
  const n = w.n, c4 = Math.cos(t4), s4 = Math.sin(t4), K0 = _K[0], K1 = _K[1], K2 = _K[2], S = _S3, ev = _w3, V = _V3;
  let swap = false, cnt = 0;
  const c0 = buildK(w, c4, s4, false);
  if (c0 >= 1e6) { if (buildK(w, c4, s4, true) < c0) swap = true; else buildK(w, c4, s4, false); }
  if (!_reg3) st.cont = true;                                         // the angle is not determined at this q4
  const k3 = _k3;
  let scale2 = 0;
  for (let j = 0; j < n * 3; j++) scale2 += K0[j] * K0[j] + K1[j] * K1[j] + K2[j] * K2[j];
  for (let i = 0; i < k3; i++) {
    const th = _th3[i], c3 = Math.cos(th), s3 = Math.sin(th);
    S.fill(0);
    for (let r = 0; r < n; r++) {
      const v0 = K0[r * 3] + K1[r * 3] * c3 + K2[r * 3] * s3, v1 = K0[r * 3 + 1] + K1[r * 3 + 1] * c3 + K2[r * 3 + 1] * s3;
      const v2 = K0[r * 3 + 2] + K1[r * 3 + 2] * c3 + K2[r * 3 + 2] * s3;
      S[0] += v0 * v0; S[1] += v0 * v1; S[2] += v0 * v2; S[3] += v1 * v0; S[4] += v1 * v1; S[5] += v1 * v2;
      S[6] += v2 * v0; S[7] += v2 * v1; S[8] += v2 * v2;
    }
    eig3(S, ev, V);
    if (ev[2] <= 1e-14 * scale2) { st.cont = true; continue; }        // K vanishes: any value of the other angle solves the equations (a continuum)
    const tol2 = SING_TOL * SING_TOL * ev[2];
    if (ev[0] > tol2) continue;                                       // a root of the projection only
    if (ev[1] > tol2) {
      const v0 = V[0], v1 = V[3], v2 = V[6];
      if (Math.abs(v0) > 1e-9 && Math.abs(Math.sqrt(v1 * v1 + v2 * v2) / Math.abs(v0) - 1) < 0.1 && cnt < MAXSOL) {
        t3o[off + cnt] = th; t5o[off + cnt++] = Math.atan2(v2 / v0, v1 / v0);
      }
    } else {                                                          // two-dimensional null space: a conic
      const n00 = V[1], n01 = V[4], n02 = V[7], n10 = V[0], n11 = V[3], n12 = V[6];
      const a = n00 * n00 - n01 * n01 - n02 * n02, b = n00 * n10 - n01 * n11 - n02 * n12, c = n10 * n10 - n11 * n11 - n12 * n12;
      let nx = 0, x00 = 0, x01 = 0, x10 = 0, x11 = 0;
      if (Math.abs(c) > 1e-12 * Math.max(Math.abs(a), Math.abs(b), 1e-300)) {
        const disc = b * b - a * c;
        if (disc >= -1e-12 * (b * b + Math.abs(a * c))) { const rt = Math.sqrt(Math.max(disc, 0)); x00 = 1; x01 = (-b + rt) / c; x10 = 1; x11 = (-b - rt) / c; nx = 2; }
      } else { x00 = 0; x01 = 1; nx = 1; if (Math.abs(b) > 1e-300) { x10 = 1; x11 = -a / (2 * b); nx = 2; } }
      for (let j = 0; j < nx; j++) {
        const xa = j === 0 ? x00 : x10, xb = j === 0 ? x01 : x11;
        const v0 = n00 * xa + n10 * xb, v1 = n01 * xa + n11 * xb, v2 = n02 * xa + n12 * xb;
        if (Math.abs(v0) > 1e-9 && cnt < MAXSOL) { t3o[off + cnt] = th; t5o[off + cnt++] = Math.atan2(v2 / v0, v1 / v0); }
      }
    }
  }
  if (swap) for (let i = off; i < off + cnt; i++) { const t = t3o[i]; t3o[i] = t5o[i]; t5o[i] = t; }
  return cnt;
}

// ---------------------------------------------------------------- step 4: q1, q2, q6 in closed form
// Appends the solutions of the relabelled chain to Q (rows of 6); returns the new count.
const _kX = f64(16), _kT = f64(16), _kV = f64(16), _kY = f64(16), _kZ = f64(16), _q2 = f64(2);
function complete(c, W, t3, t4, t5, Q, cnt) {
  const X = _kX, tmp = _kT, V = _kV, Y = _kY, Z = _kZ, G = c.G, F1 = G[0], q2s = _q2;
  rzLeft(Math.cos(t5), Math.sin(t5), G[4], X); mul44(G[3], X, tmp);
  rzLeft(Math.cos(t4), Math.sin(t4), tmp, X); mul44(G[2], X, tmp);
  rzLeft(Math.cos(t3), Math.sin(t3), tmp, X); mul44(G[1], X, V);       // G2 Rz(q3) G3 Rz(q4) G4 Rz(q5) G5
  const vu0 = V[2], vu1 = V[6], vu2 = V[10], vp0 = V[3], vp1 = V[7], vp2 = V[11];
  const wu0 = W[2], wu1 = W[6], wu2 = W[10], wp0 = W[3], wp1 = W[7], wp2 = W[11];
  const t10 = F1[3], t11 = F1[7], t12 = F1[11], f0 = F1[8], f1 = F1[9], f2 = F1[10];
  const g0 = t10 * F1[0] + t11 * F1[4] + t12 * F1[8], g1 = t10 * F1[1] + t11 * F1[5] + t12 * F1[9], g2 = t10 * F1[2] + t11 * F1[6] + t12 * F1[10];
  // four equations  A (cos q2, sin q2) = b:  h . Rz(q2) v = (h0 v0 + h1 v1) cos q2 + (h1 v0 - h0 v1) sin q2 + h2 v2
  const a00 = f0 * vu0 + f1 * vu1, a01 = f1 * vu0 - f0 * vu1, a10 = f0 * vp0 + f1 * vp1, a11 = f1 * vp0 - f0 * vp1;
  const a20 = 2 * (g0 * vp0 + g1 * vp1), a21 = 2 * (g1 * vp0 - g0 * vp1), a30 = g0 * vu0 + g1 * vu1, a31 = g1 * vu0 - g0 * vu1;
  const b0 = wu2 - f2 * vu2, b1 = wp2 - t12 - f2 * vp2;
  const b2 = (wp0 * wp0 + wp1 * wp1 + wp2 * wp2) - (vp0 * vp0 + vp1 * vp1 + vp2 * vp2) - (t10 * t10 + t11 * t11 + t12 * t12) - 2 * g2 * vp2;
  const b3 = (wp0 * wu0 + wp1 * wu1 + wp2 * wu2) - (vp0 * vu0 + vp1 * vu1 + vp2 * vu2) - g2 * vu2;
  // singular values of the 4 x 2 matrix through its 2 x 2 Gram matrix (closed form)
  const s00 = a00 * a00 + a10 * a10 + a20 * a20 + a30 * a30, s01 = a00 * a01 + a10 * a11 + a20 * a21 + a30 * a31;
  const s11 = a01 * a01 + a11 * a11 + a21 * a21 + a31 * a31;
  const r0 = a00 * b0 + a10 * b1 + a20 * b2 + a30 * b3, r1 = a01 * b0 + a11 * b1 + a21 * b2 + a31 * b3;
  const d0 = s00 - s11, l0 = 0.5 * (s00 + s11 + Math.sqrt(d0 * d0 + 4 * s01 * s01));
  if (l0 < 1e-24) { st.cont = true; return cnt; }                     // q2 is not determined: a continuum
  // second singular value from a QR step (accurate when the Gram matrix is nearly singular)
  const ang = 0.5 * Math.atan2(2 * s01, d0), e00 = Math.cos(ang), e01 = Math.sin(ang), e10 = -e01, e11 = e00;
  const p0 = a00 * e00 + a01 * e01, p1 = a10 * e00 + a11 * e01, p2 = a20 * e00 + a21 * e01, p3 = a30 * e00 + a31 * e01;
  const q0 = a00 * e10 + a01 * e11, q1 = a10 * e10 + a11 * e11, q2 = a20 * e10 + a21 * e11, q3 = a30 * e10 + a31 * e11;
  const n0 = p0 * p0 + p1 * p1 + p2 * p2 + p3 * p3, n1 = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3, c01 = p0 * q0 + p1 * q1 + p2 * q2 + p3 * q3;
  const sv0 = Math.sqrt(n0), sv1 = Math.sqrt(Math.max(n1 - c01 * c01 / n0, 0));
  let nq = 0;
  if (sv1 > 1e-7 * sv0) {
    const det = s00 * s11 - s01 * s01, x = (s11 * r0 - s01 * r1) / det, y = (s00 * r1 - s01 * r0) / det;
    q2s[nq++] = Math.atan2(y, x);
  } else {                                                            // one independent equation: two values of q2
    const al = (p0 * b0 + p1 * b1 + p2 * b2 + p3 * b3) / n0, h = 1 - al * al;
    if (h >= -1e-9) {
      const rt = Math.sqrt(Math.max(h, 0));
      q2s[nq++] = Math.atan2(al * e01 - rt * e11, al * e00 - rt * e10);
      q2s[nq++] = Math.atan2(al * e01 + rt * e11, al * e00 + rt * e10);
    }
  }
  for (let i = 0; i < nq && cnt < MAXC; i++) {
    rzLeft(Math.cos(q2s[i]), Math.sin(q2s[i]), V, tmp); mul44(F1, tmp, Y);
    const yu0 = Y[2], yu1 = Y[6], yp0 = Y[3], yp1 = Y[7];
    const a1 = Math.atan2(yu0 * wu1 - yu1 * wu0 + yp0 * wp1 - yp1 * wp0, yu0 * wu0 + yu1 * wu1 + yp0 * wp0 + yp1 * wp1);
    rzLeft(Math.cos(a1), Math.sin(a1), Y, Z);
    const r10 = Z[1] * W[0] + Z[5] * W[4] + Z[9] * W[8], r00 = Z[0] * W[0] + Z[4] * W[4] + Z[8] * W[8];   // (Z^T W)[1][0], [0][0]
    const o = cnt * 6;
    Q[o] = a1; Q[o + 1] = q2s[i]; Q[o + 2] = t3; Q[o + 3] = t4; Q[o + 4] = t5; Q[o + 5] = Math.atan2(r10, r00);
    cnt++;
  }
  return cnt;
}

// ---------------------------------------------------------------- refinement
// Newton steps on the 12 pose residuals (Gauss-Newton through the 6 x 6 normal equations); returns the final max
// residual.  st.jcond: condition number of J^T J at the last step.
const _pM = f64(16), _pT = f64(16), _wax = f64(18), _org = f64(18), _pr = f64(12), _pJ = f64(72), _pN = f64(36), _pX = f64(42);
function polish(rb, T, q) {
  const M = _pM, tmp = _pT, wax = _wax, org = _org, r = _pr, J = _pJ, N = _pN, X = _pX, B = rb.B, Fs = rb.Fs;
  let res = 1e300;
  for (let it = 0; it < 31; it++) {                                   // 7 steps; more only while the pose is not yet met
    for (let i = 0; i < 16; i++) M[i] = B[i];
    for (let j = 0; j < 6; j++) {
      wax[j * 3] = M[2]; wax[j * 3 + 1] = M[6]; wax[j * 3 + 2] = M[10]; org[j * 3] = M[3]; org[j * 3 + 1] = M[7]; org[j * 3 + 2] = M[11];
      const c = Math.cos(q[j]), s = Math.sin(q[j]);
      for (let i = 0; i < 12; i += 4) { const x = M[i], y = M[i + 1]; tmp[i] = c * x + s * y; tmp[i + 1] = -s * x + c * y; tmp[i + 2] = M[i + 2]; tmp[i + 3] = M[i + 3]; }
      tmp[12] = tmp[13] = tmp[14] = 0; tmp[15] = 1;
      mul44(tmp, Fs[j], M);
    }
    res = 0;
    for (let i = 0; i < 3; i++) { r[i] = M[i * 4 + 3] - T[i * 4 + 3]; for (let j = 0; j < 3; j++) r[3 + i * 3 + j] = M[i * 4 + j] - T[i * 4 + j]; }
    for (let i = 0; i < 12; i++) res = Math.max(res, Math.abs(r[i]));
    if (res !== res) return 1e300;                                    // not a number: reject the candidate
    if ((res < 2e-15 && it > 0) || (it >= 6 && res < 1e-12) || it === 30) break;
    for (let k = 0; k < 6; k++) {
      const w0 = wax[k * 3], w1 = wax[k * 3 + 1], w2 = wax[k * 3 + 2];
      const d0 = M[3] - org[k * 3], d1 = M[7] - org[k * 3 + 1], d2 = M[11] - org[k * 3 + 2];
      J[k] = w1 * d2 - w2 * d1; J[6 + k] = w2 * d0 - w0 * d2; J[12 + k] = w0 * d1 - w1 * d0;
      for (let j = 0; j < 3; j++) {                                   // column j of [w]x R
        const c0 = M[j], c1 = M[4 + j], c2 = M[8 + j];
        J[(3 + j) * 6 + k] = w1 * c2 - w2 * c1; J[(6 + j) * 6 + k] = w2 * c0 - w0 * c2; J[(9 + j) * 6 + k] = w0 * c1 - w1 * c0;
      }
    }
    for (let a = 0; a < 6; a++) {                                     // right-hand sides: the gradient and the identity
      let s = 0;
      for (let i = 0; i < 12; i++) s += J[i * 6 + a] * r[i];
      X[a * 7] = s;
      for (let b = 0; b < 6; b++) {
        let t = 0;
        for (let i = 0; i < 12; i++) t += J[i * 6 + a] * J[i * 6 + b];
        N[a * 6 + b] = t; X[a * 7 + 1 + b] = a === b ? 1 : 0;
      }
    }
    st.jcond = solveCond(N, 6, X, 1);
    if (st.jcond >= 1e300) break;
    let mx = 0;
    for (let a = 0; a < 6; a++) { q[a] -= X[a * 7]; const v = Math.abs(X[a * 7]); if (v > mx) mx = v; }
    if (mx < 1e-15) it = 29;
  }
  return res;
}

// ---------------------------------------------------------------- all solutions for one target
const _th4 = f64(24), _t3 = f64(MAXSOL + 1), _t5 = f64(MAXSOL + 1), _cand = f64(MAXC * 6), _q = f64(6);
const _rs = f64(MAXOUT);                                               // pose residual of each solution kept
const _fb = new Int32Array(6), _settleMargins = f64(MAXOUT);
// A set of retained joints qualifies unless its 16 x 16 problem has failed twice or more and in more than one eighth of its
// counted tries.  A set that was never tried qualifies.
function qualifies(rb, k) { const f = rb.nf[k], n = f + rb.np[k]; return !(f >= 2 && f * 8 > n); }
// The set whose 16 x 16 problem is tried: the first one in KORDER that qualifies.  If none does: the one with the smallest share
// of failures, provided that share is below one half; otherwise none (-1), and the 24 x 24 problem is used at once.  In the
// case that no set qualifies the counts are cleared now and then (solving), so that the sets are looked at again.
function firstSet(rb, solving) {
  let best = -1, share = 0.5;
  for (let i = 0; i < 6; i++) {
    const k = KORDER[i];
    if (qualifies(rb, k)) return k;
    const f = rb.nf[k] / (rb.nf[k] + rb.np[k]);
    if (f < share) { share = f; best = k; }
  }
  if (solving && ++rb.stale > 4096) { rb.np.fill(0); rb.nf.fill(0); rb.stale = 0; }
  return best;
}
// what a solve has seen of the 16 x 16 problem of set k: counted, and old counts fade
function learn(rb, k, passed) {
  if (passed) rb.np[k]++; else rb.nf[k]++;
  if (rb.np[k] + rb.nf[k] >= 64) { rb.np[k] >>= 1; rb.nf[k] >>= 1; }
}
// whether set k would qualify with one more failure counted (the counts are left as they are)
function qualifiesAfterFailure(rb, k) {
  let a = rb.np[k], b = rb.nf[k] + 1;
  if (a + b >= 64) { a >>= 1; b >>= 1; }
  return !(b >= 2 && b * 8 > a + b);
}
function roundEven(x) { const r = Math.round(x); return Math.abs(x - Math.trunc(x)) === 0.5 && r % 2 !== 0 ? r - 1 : r; }   // as nearbyint
// force16: -2 = the set is chosen from the counts; otherwise this set is tried (-1: none).
// A failure of the 16 x 16 try is counted only if the solve ends with the target reported as regular (since version
// 0.2.2): a degenerate target, one with a continuum of solutions for example, says nothing about the set that was tried.
function solve(rb, T, Qout, force16 = -2) {                           // T: 16 numbers; Qout: MAXOUT x 6; returns the number of solutions
  const th4 = _th4, t3 = _t3, t5 = _t5, cand = _cand, q = _q, rs = _rs, fb = _fb;
  let regular = false, n4 = 0, kk = 0, failed16 = -1;
  wk.path = 16; wk.n = 0;
  const k16 = force16 >= -1 ? force16 : firstSet(rb, true);
  if (k16 >= 0) {                                                     // the 16 x 16 problem of one set of retained joints
    kk = k16; makeChain(rb, kk, T, ch); equations(rb, ch, wk); n4 = rootsQ4_16(wk, th4); regular = st.regular;
    if (regular) learn(rb, kk, true); else failed16 = kk;             // a failure is counted at the end, if the target is regular
  }
  if (!regular) {                                                     // it is not regular: the 24 x 24 problem, on the set whose problem
    let nf = 0;                                                       // is the best conditioned (the first good one in the order: the
    for (let pass = 0; pass < 2; pass++)                              // sets that qualify, then the others; the set that has just failed
      for (let i = 0; i < 6; i++) {                                   // stands where it would stand with that failure counted)
        const k = KORDER[i];
        if ((k === failed16 ? qualifiesAfterFailure(rb, k) : qualifies(rb, k)) === (pass === 0)) fb[nf++] = k;
      }
    let bestc = Infinity, bi = 0, lasti = 0;
    for (let i = 0; i < nf; i++) {
      kk = fb[i]; makeChain(rb, kk, T, ch); equations(rb, ch, wk); wk.path = 24; n4 = rootsQ4_24(wk, th4); regular = st.regular; lasti = i;
      if (st.cond < bestc) { bestc = st.cond; bi = i; }
      if (st.cond < 1e7) break;
    }
    if (bi !== lasti) {                                               // the best one was not the last one computed
      kk = fb[bi]; makeChain(rb, kk, T, ch); equations(rb, ch, wk); wk.path = 24; n4 = rootsQ4_24(wk, th4); regular = st.regular;
    }
  }
  let nc = 0, ns = 0;
  st.cont = false;
  for (let i = 0; i < n4; i++) {
    let k = fastLinear(wk, th4[i], t3, t5);
    if (!st.sure) k += rootsQ3Q5(wk, th4[i], t3, t5, k);
    for (let j = 0; j < k; j++) nc = complete(ch, wk.W, t3[j], th4[i], t5[j], cand, nc);
  }
  for (let i = 0; i < nc; i++) {
    for (let j = 0; j < 6; j++) q[(kk + j) % 6] = cand[i * 6 + j];    // back to the original numbering of the joints
    st.jcond = 0;
    const res = polish(rb, T, q);
    if (!(res < rb.tol)) continue;                                    // not converged on the target: no solution
    if (st.jcond > 1e14) st.cont = true;                              // a solution with a singular Jacobian: the target is not regular
    for (let j = 0; j < 6; j++) q[j] = wrap(q[j]);
    let same = -1;                                                    // a solution already kept that is closer than 1e-5 rad
    for (let s = 0; s < ns && same < 0; s++) {
      let d2 = 0;
      for (let j = 0; j < 6; j++) { const d = wrap(q[j] - Qout[s * 6 + j]); d2 += d * d; }
      if (d2 < 1e-10) same = s;
    }
    if (same >= 0) {                                                  // the more accurate of the two
      if (res < rs[same]) { for (let j = 0; j < 6; j++) Qout[same * 6 + j] = q[j]; rs[same] = res; }
    } else if (ns < MAXOUT) { for (let j = 0; j < 6; j++) Qout[ns * 6 + j] = q[j]; rs[ns] = res; ns++; }
  }
  const mg = force16 === -2 ? rb._margins : _settleMargins, lo = rb.lo, hi = rb.hi;
  let inside = ns;
  for (let i = 0; i < ns; i++) mg[i] = Infinity;
  if (rb.nlim) {
    inside = 0;
    for (let i = 0; i < ns; i++) {
      let m = Infinity;
      for (let c = 0; c < 6; c++) if (lo[c] < hi[c]) {
        const x = 0.5 * (lo[c] + hi[c]) - Qout[i * 6 + c];             // the turn nearest to the middle of the range
        const a = Qout[i * 6 + c] + 2 * PI * roundEven(x / (2 * PI));
        Qout[i * 6 + c] = a; m = Math.min(m, Math.min(a - lo[c], hi[c] - a) / (hi[c] - lo[c]));
      }
      mg[i] = m; if (m >= 0) inside++;
    }
  }
  for (let i = 1; i < ns; i++) {                                      // a fixed order: by the margin, the largest first, then by the
    for (let c = 0; c < 6; c++) q[c] = Qout[i * 6 + c];               // first joint angle, the second, ... (margins closer than 1e-12
    const m = mg[i];                                                  // and angles closer than 1e-9 count as equal), so that the list
    let j = i;                                                        // does not depend on the set that has solved the target
    for (; j > 0; j--) {
      let before = false;
      if (Math.abs(m - mg[j - 1]) > 1e-12) before = m > mg[j - 1];
      else for (let c = 0; c < 6; c++) { const d = q[c] - Qout[(j - 1) * 6 + c]; if (Math.abs(d) > 1e-9) { before = d < 0; break; } }
      if (!before) break;
      for (let c = 0; c < 6; c++) Qout[j * 6 + c] = Qout[(j - 1) * 6 + c];
      mg[j] = mg[j - 1];
    }
    for (let c = 0; c < 6; c++) Qout[j * 6 + c] = q[c];
    mg[j] = m;
  }
  if (failed16 >= 0 && regular && !st.cont) learn(rb, failed16, false);
  if (force16 === -2) {                                               // settle() leaves the caller's last result intact
    const last = rb._last;
    last.inside = inside;
    last.regular = regular && !st.cont; last.rows = wk.n; last.rootsQ4 = n4; last.candidates = nc; last.path = wk.path; last.kept = kk;
  }
  return ns;
}

// ---------------------------------------------------------------- description of the robot (DH, URDF, elements)
function eye4() { const M = f64(16); M[0] = M[5] = M[10] = M[15] = 1; return M; }
function mul4(A, B) { const C = f64(16); mul44(A, B, C); return C; }
function mul4s(...Ms) { return Ms.reduce((A, B) => mul4(A, B)); }
function inv4(A) { const C = f64(16); invRigid(A, C); return C; }
function rz(t) { const M = eye4(), c = Math.cos(t), s = Math.sin(t); M[0] = c; M[1] = -s; M[4] = s; M[5] = c; return M; }
function rotation(axis, angle) {
  const n = Math.hypot(axis[0], axis[1], axis[2]), k = axis.map(v => v / n);
  const c = Math.cos(angle), s = Math.sin(angle), v = 1 - c, M = eye4();
  M[0] = c + k[0] * k[0] * v;        M[1] = k[0] * k[1] * v - k[2] * s; M[2] = k[0] * k[2] * v + k[1] * s;
  M[4] = k[1] * k[0] * v + k[2] * s; M[5] = c + k[1] * k[1] * v;        M[6] = k[1] * k[2] * v - k[0] * s;
  M[8] = k[2] * k[0] * v - k[1] * s; M[9] = k[2] * k[1] * v + k[0] * s; M[10] = c + k[2] * k[2] * v;
  return M;
}
function translation(x = 0, y = 0, z = 0) { const M = eye4(); M[3] = x; M[7] = y; M[11] = z; return M; }
function rpy(r, p, y) { return mul4s(rotation([0, 0, 1], y), rotation([0, 1, 0], p), rotation([1, 0, 0], r)); }
function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function frameOnAxis(o, h) {                                          // a frame at o whose z axis is h
  const hn = Math.hypot(...h); h = h.map(v => v / hn);
  const e = Math.abs(h[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
  let x = cross(h, e); const xn = Math.hypot(...x); x = x.map(v => v / xn);
  const y = cross(h, x), G = eye4();
  for (let i = 0; i < 3; i++) { G[4 * i] = x[i]; G[4 * i + 1] = y[i]; G[4 * i + 2] = h[i]; G[4 * i + 3] = o[i]; }
  return G;
}
function toM4(T) { return T.length === 16 ? Float64Array.from(T) : Float64Array.from(T.flat()); }
function toNested(M) { return [0, 1, 2, 3].map(i => Array.from(M.subarray(4 * i, 4 * i + 4))); }

function chainToBF(elems, locked) {
  // elems: {type: 'fixed', tf} or {type: 'rev', axis, name, limit: [lower, upper] or absent}, walked at zero joint angles
  let tf = eye4(), k = 0;
  const G = [], names = [], limits = [];
  for (const e of elems) {
    if (e.type === 'fixed') { tf = mul4(tf, toM4(e.tf)); continue; }
    let c = null;
    if (locked) c = locked[k] ?? locked[e.name] ?? null;
    k++;
    if (c !== null) tf = mul4(tf, rotation(e.axis, c));
    else {
      const R = [0, 1, 2].map(i => tf[4 * i] * e.axis[0] + tf[4 * i + 1] * e.axis[1] + tf[4 * i + 2] * e.axis[2]);
      G.push(frameOnAxis([tf[3], tf[7], tf[11]], R)); names.push(e.name); limits.push(e.limit ?? null);
    }
  }
  if (G.length !== 6) throw new Error(`UfcaIK needs exactly 6 free revolute joints, got ${G.length} (hold the extra joints with locked)`);
  const Fs = [0, 1, 2, 3, 4].map(i => mul4(inv4(G[i]), G[i + 1])).concat([mul4(inv4(G[5]), tf)]);
  return { B: G[0], Fs, names, limits };
}

function parseURDF(text, baseLink, tipLink) {
  // joints from baseLink to tipLink as fixed / rev elements; a small parser for the URDF subset used
  const attr = (s, name) => { const m = s.match(new RegExp(`\\b${name}\\s*=\\s*["']([^"']*)["']`)); return m ? m[1] : null; };
  const tag = (body, name) => { const m = body.match(new RegExp(`<${name}\\b([^>]*)/?>`)); return m ? m[1] : null; };
  const nums = (s, d) => (s ?? d).trim().split(/\s+/).map(Number);
  const joints = {};
  for (const m of text.replace(/<!--[\s\S]*?-->/g, '').matchAll(/<joint\b([^>]*)>([\s\S]*?)<\/joint>/g)) {
    const body = m[2], o = tag(body, 'origin'), a = tag(body, 'axis'), l = tag(body, 'limit');
    const lower = l ? Number(attr(l, 'lower') ?? 0) : 0, upper = l ? Number(attr(l, 'upper') ?? 0) : 0;
    const j = { name: attr(m[1], 'name'), type: attr(m[1], 'type'), parent: attr(tag(body, 'parent'), 'link'),
      child: attr(tag(body, 'child'), 'link'), xyz: nums(o && attr(o, 'xyz'), '0 0 0'), rpy: nums(o && attr(o, 'rpy'), '0 0 0'),
      axis: nums(a && attr(a, 'xyz'), '1 0 0'), limit: lower < upper ? [lower, upper] : null };
    joints[j.child] = j;
  }
  const parents = new Set(Object.values(joints).map(j => j.parent));
  if (!baseLink) {
    const roots = [...parents].filter(l => !(l in joints));
    if (roots.length !== 1) throw new Error(`URDF: give baseLink, candidates ${roots}`);
    baseLink = roots[0];
  }
  if (!tipLink) {
    const leaves = Object.keys(joints).filter(l => !parents.has(l));
    if (leaves.length !== 1) throw new Error(`URDF: give tipLink, candidates ${leaves}`);
    tipLink = leaves[0];
  }
  const path = [];
  for (let link = tipLink; link !== baseLink; link = joints[link].parent) {
    if (!(link in joints)) throw new Error(`URDF: no path from ${baseLink} to ${tipLink}`);
    path.push(joints[link]);
  }
  const elems = [];
  for (const j of path.reverse()) {
    elems.push({ type: 'fixed', tf: mul4(translation(...j.xyz), rpy(...j.rpy)) });
    if (j.type === 'revolute' || j.type === 'continuous') elems.push({ type: 'rev', axis: j.axis, name: j.name, limit: j.type === 'revolute' ? j.limit : null });
    else if (j.type !== 'fixed') throw new Error(`URDF: joint ${j.name} of type ${j.type} is not supported`);
  }
  return elems;
}

// True if the smallest singular value of the spatial Jacobian is at most 1e-3.  Each row of Jt is the twist [o x w, w] of one
// joint in the frame of B, o in meters; J^T J - 1e-6 I has a Cholesky factor exactly when the smallest singular value is above 1e-3.
const _twists = f64(36), _chol = f64(36), _frame = f64(16), _link = f64(16);
function nearSingular(rb, q, offset) {
  const Jt = _twists, L = _chol, M = _frame;
  M.set(rb.B);
  for (let i = 0; i < 6; i++) {
    const x = M[3], y = M[7], z = M[11], wx = M[2], wy = M[6], wz = M[10], a = 6 * i;
    Jt[a] = y * wz - z * wy;
    Jt[a + 1] = z * wx - x * wz;
    Jt[a + 2] = x * wy - y * wx;
    Jt[a + 3] = wx; Jt[a + 4] = wy; Jt[a + 5] = wz;
    for (let j = 0; j <= i; j++) {
      const b = 6 * j;
      let s = 0;
      for (let k = 0; k < 6; k++) s += Jt[a + k] * Jt[b + k];
      if (i === j) s -= 1e-6;
      for (let k = 0; k < j; k++) s -= L[a + k] * L[b + k];
      if (i === j) {
        if (!(s > 0)) return true;
        L[a + j] = Math.sqrt(s);
      } else L[a + j] = s / L[b + j];
    }
    if (i < 5) {
      rzLeft(Math.cos(q[offset + i]), Math.sin(q[offset + i]), rb.Fs[i], _link);
      mul44(M, _link, M);
    }
  }
  return false;
}

// Near-singular rows are flagged, and removed when asked, after the solve, the counting and the ordering, so that the solutions
// and the counts do not depend on the option.  Without info and with all rows kept, the test is not made.
function solveForOutput(rb, T, options) {
  const include = options?.includeNearSingular ?? rb.includeNearSingular;
  const Q = rb._solutions, mg = rb._margins, n = solve(rb, T, Q);
  let kept = n;
  if (!include) {
    kept = 0;
    for (let i = 0; i < n; i++) {
      if (nearSingular(rb, Q, 6 * i)) {
        if (mg[i] >= 0) rb._last.inside--;
        continue;
      }
      if (kept !== i) {
        for (let j = 0; j < 6; j++) Q[6 * kept + j] = Q[6 * i + j];
        mg[kept] = mg[i];
      }
      kept++;
    }
  }
  rb._last.filteredNearSingular = n - kept;
  rb._lastInclusive = include;
  rb._lastCount = kept;
  return kept;
}

// ---------------------------------------------------------------- the solver
const I4 = eye4(), _settleQ = f64(MAXOUT * 6);

class UfcaIK {
  // All IK solutions of a 6R chain  FK(q) = B Rz(q1) F1 Rz(q2) F2 ... Rz(q6) F6.
  // Build it with UfcaIK.fromDH, UfcaIK.fromURDF, UfcaIK.fromElements, or from B and F1..F6
  // (4x4 rigid transforms as nested arrays or 16 numbers, row-major).  The constructor prepares the robot:
  // the left sides that do not depend on the target.  Which set of retained joints is tried for a target is decided
  // from the passes and failures counted during the solves (this.np, this.nf); settle() makes the first counts.
  // tol: largest pose residual of a returned solution (a candidate counts only when the Newton steps have converged).
  // limits: null (or false), or six entries [lower, upper] in radians or null; they set the form and the order of the solutions.
  constructor(B, Fs, { tol = 1e-12, jointNames = null, limits = null, includeNearSingular = true } = {}) {
    this.B = toM4(B);
    this.Fs = Fs.map(toM4);
    if (this.Fs.length !== 6) throw new Error('UfcaIK needs F1..F6');
    let size = 0;                                                     // sum of the lengths of the six link offsets
    for (const F of this.Fs) size += Math.hypot(F[3], F[7], F[11]);
    if (size > 50) {
      const message = 'UFCA-IK requires lengths in meters. The six link offsets total more than 50 m. Check the model and target units.';
      console.warn(message);
      throw new RangeError(message);
    }
    this.Fi = this.Fs.map(inv4);
    this.tol = tol;
    this.jointNames = jointNames;
    this.includeNearSingular = includeNearSingular;
    this._solutions = f64(MAXOUT * 6);
    this._margins = f64(MAXOUT);
    this._lastCount = 0;
    this._lastInclusive = false;
    this._last = { regular: false, rows: 0, rootsQ4: 0, candidates: 0, path: 16, kept: 0, inside: 0, filteredNearSingular: 0 };
    this.Lk = [];                                                     // [arrangement A, arrangement B] for each set of retained joints
    for (let k = 0; k < 6; k++) {
      makeChain(this, k, I4, ch);
      const LA = CONST_A[k] ? f64(27 * 14) : null, LB = CONST_B[k] ? f64(27 * 14) : null;
      if (LA) leftA(ch.G, LA);
      if (LB) leftB(ch.Gi, LB);
      this.Lk.push([LA, LB]);
    }
    // passes and failures of the 16 x 16 problem of each set of retained joints (k: joints k+3, k+4, k+5, cyclically)
    this.np = new Int32Array(6); this.nf = new Int32Array(6); this.stale = 0;
    this.lo = f64(6); this.hi = f64(6); this.nlim = 0;                // joint limits: joint c has one if lo[c] < hi[c]
    if (limits) {
      if (limits.length !== 6) throw new Error('limits needs six entries, each [lower, upper] in radians or null');
      limits.forEach((l, c) => { if (l && l[0] < l[1]) { this.lo[c] = l[0]; this.hi[c] = l[1]; this.nlim++; } });
    }
  }

  get limits() {
    // the joint limits in use: six entries [lower, upper] or null; null if no joint has one
    return this.nlim ? Array.from({ length: 6 }, (_, c) => (this.lo[c] < this.hi[c] ? [this.lo[c], this.hi[c]] : null)) : null;
  }

  settle() {
    // the first counts, from three random targets of the arm itself: the set that a solve would try is tried on them until
    // it has three counted tries.  Optional: the choice of the first solves then does not rest on the caller's targets.
    // The targets are solved completely, so a failure is counted as in any solve; on an arm whose targets are all degenerate
    // nothing is counted, and the three targets are tried once.
    let Ts = null;
    const skipped = [0, 0, 0, 0, 0, 0];                                 // tries of a set that were not counted
    for (let it = 0; it < 18; it++) {
      const k = firstSet(this, false);
      if (k < 0) return;
      const n = this.np[k] + this.nf[k];
      if (n >= 3) return;
      const at = n + skipped[k];
      if (at >= 3) return;                                              // the three targets are used up for this set
      if (!Ts) {
        Ts = [];
        for (let t = 0; t < 3; t++) {
          const M = Float64Array.from(this.B), tmp = f64(16);
          for (let j = 0; j < 6; j++) { const a = SELQ[6 * t + j]; rzLeft(Math.cos(a), Math.sin(a), this.Fs[j], tmp); mul44(M, tmp, M); }
          Ts.push(M);
        }
      }
      solve(this, Ts[at], _settleQ, k);                                 // tries set k and counts as any solve does
      if (this.np[k] + this.nf[k] === n) skipped[k]++;
    }
  }

  get triples() {
    // the sets of retained joints that qualify at present, in the order in which they would be tried (the first one is
    // tried by the next solve); makes the first counts if there are none
    this.settle();
    const good = KORDER.filter(k => qualifies(this, k));
    if (good.length) return good;
    const k = firstSet(this, false);
    return k >= 0 ? [k] : [];
  }

  static fromDH({ d, a, alpha, theta0 = null, modified = false, locked = null, base = null, tool = null, includeNearSingular = true }, opts = {}) {
    // standard: A_i = Rz(q_i + theta0_i) Tz(d_i) Tx(a_i) Rx(alpha_i)
    // modified (Craig): A_i = Rx(alpha_i) Tx(a_i) Rz(q_i + theta0_i) Tz(d_i)
    theta0 = theta0 ?? d.map(() => 0);
    const elems = [{ type: 'fixed', tf: base ? toM4(base) : eye4() }];
    for (let i = 0; i < d.length; i++) {
      if (modified) elems.push({ type: 'fixed', tf: mul4(rotation([1, 0, 0], alpha[i]), translation(a[i])) },
        { type: 'rev', axis: [0, 0, 1], name: i }, { type: 'fixed', tf: mul4(rz(theta0[i]), translation(0, 0, d[i])) });
      else elems.push({ type: 'rev', axis: [0, 0, 1], name: i },
        { type: 'fixed', tf: mul4s(rz(theta0[i]), translation(0, 0, d[i]), translation(a[i]), rotation([1, 0, 0], alpha[i])) });
    }
    if (tool) elems.push({ type: 'fixed', tf: toM4(tool) });
    return UfcaIK.fromElements(elems, locked, { includeNearSingular, ...opts });
  }

  static fromURDF(text, { baseLink = null, tipLink = null, locked = null, includeNearSingular = true } = {}, opts = {}) {
    // text of a URDF file; the chain from baseLink to tipLink (default: the root and the single leaf)
    return UfcaIK.fromElements(parseURDF(text, baseLink, tipLink), locked, { includeNearSingular, ...opts });
  }

  static fromElements(elems, locked = null, opts = {}) {
    // a serial chain as {type: 'fixed', tf: 4x4} / {type: 'rev', axis: [x, y, z], name} elements;
    // locked = {joint name or index among the revolute joints: angle}
    // the joint limits come from the elements (a URDF text gives them); opts.limits replaces them, and false sets them aside
    const { B, Fs, names, limits } = chainToBF(elems, locked);
    return new UfcaIK(B, Fs, { jointNames: names, limits: limits.some(l => l) ? limits : null, ...opts });
  }

  fk(q) {
    let M = this.B;
    for (let j = 0; j < 6; j++) M = mul4(mul4(M, rz(q[j])), this.Fs[j]);
    return toNested(M);
  }

  ik(T, info = null, options = null) {
    // options.includeNearSingular: true or false for this target; left out, the value given at construction is taken.
    const n = solveForOutput(this, toM4(T), options), out = new Array(n);
    for (let i = 0; i < n; i++) out[i] = Array.from(this._solutions.subarray(6 * i, 6 * i + 6));
    if (info) Object.assign(info, this.info);
    return out;
  }

  solve(T, Q, options = null) {
    // the same without allocation: T as a Float64Array(16), row-major; Q a Float64Array(192) that receives the
    // solutions, six angles each.  Returns their number; this.info describes the call.
    const n = solveForOutput(this, T, options);
    for (let i = 0; i < n * 6; i++) Q[i] = this._solutions[i];
    return n;
  }

  get info() {
    const n = this._lastCount, mask = new Array(n).fill(false);
    if (this._lastInclusive)
      for (let i = 0; i < n; i++) mask[i] = nearSingular(this, this._solutions, i * 6);
    return { ...this._last, margin: Array.from(this._margins.subarray(0, n)),
             nearSingularMask: mask, nearSingular: this._last.filteredNearSingular > 0 || mask.some(Boolean) };
  }

  residual(q, T) {
    // max abs pose residual of one solution q (6) or of each of several (n x 6)
    T = toM4(T);
    const one = x => {
      const M = this.fk(x);
      let m = 0;
      for (let i = 0; i < 3; i++) for (let j = 0; j < 4; j++) m = Math.max(m, Math.abs(M[i][j] - T[4 * i + j]));
      return m;
    };
    return Array.isArray(q[0]) ? q.map(one) : one(q);
  }
}

window.UfcaIK = UfcaIK;
})();
