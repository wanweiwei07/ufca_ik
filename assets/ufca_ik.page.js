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
// The computation is made with all lengths divided by the size of the arm, the sum of the lengths of its six link offsets,
// so that no test depends on the unit of length or on the size of the arm.
// Two joint vectors closer than 1e-5 rad (norm of the six joint differences) are one
// solution and are returned once.  Two solutions at which the Jacobian is singular (sixth singular value below about
// 1e-10 of the first) are one solution when they are closer than 1e-3 rad: around such a solution the pose is flat,
// and postures up to that distance meet it.
// The target: a rotation part that differs from a rotation matrix by rounding (a pose read from a file, a float32 matrix)
// is replaced by the nearest rotation matrix, and the solutions reach that target.  A target that is not a rigid
// transform is rejected with a RangeError.
//
// Outline
//   info.path tells which method solved the target.
//   Paired solutions (path 8). When a half turn of joint 1 can be offset exactly by changing joints 2..4, try the
//      equations for joints 5,6,1. Two equations independent of joint 1 give a polynomial of degree eight in the half
//      angle of joint 6. Every real root must give two distinct verified solutions. On this path info.kept = 2,
//      info.rootsQ4 counts those roots and info.candidates counts both rows of each pair. Otherwise continue with A to C.
//   A. Special group (path 2 or 4).  Three neighbouring joints whose axes pass through one point or are all parallel make
//      poses that fill a four-dimensional linear space (the loop is written in dual quaternions).  The three other joints
//      then satisfy four linear equations: a 4 x 4 problem in the half angle of the middle one, with at most four roots
//      (path is the degree found).  An uncertain result, including a possible split double root, goes to C.
//   B. Skew pair (path 16, info.rows = 4).  Two neighbouring joints with skew axes are eliminated linearly, which leaves
//      four equations in the four other joints.  One of these is hidden; the Dixon matrix of the three others is 6 x 6 of
//      degree 4 in the hidden unknown, and its roots other than the eight at +-i are the eigenvalues of a 16 x 16 matrix.
//      At each root the three angles are read from the null vectors of the Dixon matrix and the eliminated pair from the
//      span of its poses: linear steps, no iteration.  A root that two solutions share has two null vectors on each side,
//      and a quadratic equation separates the two solutions.  A root at which neither applies is read from the eight
//      equations of C.  A pair is used only if the mutual moment of its axes
//      (distance times sine of the angle, in units of the arm) is at least 1e-4, the three unknown joints are at least that
//      far from a special group, and the leading matrix has a condition number of at most 1e5 for the target.  An arm with
//      a special group is not solved this way: its problem has fewer than 16 solutions, and the other roots of the Dixon
//      determinant, which belong to no posture, can be real.
//   C. Otherwise the eight equations of a set of three retained joints (path 16, or 24 for the fallback), steps 0 to 5.
//   The sets, the count that certifies a set, and info.regular (steps 6 and 7) are the same for B and C: the hidden joint of
//   a set is its middle joint, and each set has two loops with a pair to eliminate and that joint hidden.
//   0. The loop-closure equation can be written starting from any joint.  Starting at joint k + 1 gives a chain
//      G1 .. G6 of the same form whose joints 3, 4, 5 are the RETAINED joints (original joints k+3, k+4, k+5,
//      cyclically).  Per target one set is solved first; which one is decided from the passes and failures that the
//      solves have counted (nothing is tested at construction beyond the geometry of the links).
//   1. Two arrangements of the loop-closure equation retain the same joints.  Each gives 14 quantities whose
//      right-hand side is linear in 8 products of sines and cosines; removing them leaves 6 equations per
//      arrangement, 8 independent ones together, each of degree one in (1, cos, sin) of q3, q4 and q5.
//      All coefficients are obtained from values of the forward kinematics at three equally spaced angles per joint.
//   2. q4, the MIDDLE retained angle: eight orthonormal combinations of the equations (a basis of their span) times the
//      four multipliers {cos, sin}(q3/2) x {cos, sin}(q5/2) give M(q4), 32 x 16.  Projected on the left null space of
//      M(q*), the values of q4 are the real eigenvalues of a real 16 x 16 pencil (R', P): those of the matrix P^-1 R' when
//      the condition number of P is at most 1e6; above that the entries of P^-1 R' are large and its eigenvalues are
//      inaccurate, and the QZ algorithm takes them from R' and P without an inverse.
//   3. With q4 fixed the equations are a LINEAR system in the 8 products of (1, cos q3, sin q3) x (1, cos q5, sin q5):
//      its null vector gives q3 and q5 (a 6 x 6 eigenvalue problem when several solutions share q4).
//   4. q1, q2, q6 in closed form, then Newton steps and a final check of the pose: a returned solution is always
//      correct, which allows the tests that select the candidates to be permissive.
//   5. Rank test.  A set whose 16 x 16 problem does not pass the test for a target is left out for that target.  The
//      fallback uses two multipliers and a 24 x 24 eigenvalue problem, for the set whose problem is well conditioned.
//      It is solved if the set tried first does not pass the test and no other set is certified (step 7).
//   6. The solutions are returned in a fixed order.  Without joint limits: by the first joint angle, then the second, ...
//      With joint limits (read from a URDF text, or the option limits: [[lower, upper] or null, ...] in radians): every
//      angle of a joint with a limit is given in the turn nearest to the middle of its range, and the solutions are
//      ordered by their margin, the largest first (the distance of an angle from its nearer limit, as a share of the
//      range, for the joint where this is smallest).  Solutions outside the limits follow; info.inside counts the others,
//      and info.margin holds the margin of each returned solution (negative outside the limits, Infinity without limits).
//      The option limits: false sets the limits of a URDF text aside.  A joint whose range is wider than a whole turn has
//      two angles inside its range for one posture, 2 pi apart: the one nearer to the middle of the range is given.
//      info.regular is true only if the solve is certified, no angle is left undetermined at a
//      root, and the Jacobian is not singular at a returned solution (a multiple solution or a point of a continuum).
//   7. Certificate.  Every root of the 16 x 16 problem belongs to one solution, so a set of retained joints is certified
//      for a target if the number of its roots that count as real, with multiplicity, equals the number of solutions it
//      returns: every such root has then given its solution.  A solution can be lost when several solutions share the
//      hidden angle or nearly do, because the two other retained angles are then read at an inaccurate multiple root.
//      Another set has another hidden joint, which separates these solutions.  The sets are therefore tried in their
//      order until one is certified, and its solutions are returned.  This is the first set for nearly all targets of
//      an ordinary arm.  A set is not certified either if a complex root lies so close to the real axis that it may be a
//      real one within the accuracy of the problem: two nearly equal real roots can be computed as a complex pair, and
//      the count would then hold with both solutions missing.  The distance allowed for is the error of a double root,
//      4 sqrt(eps c) by the QZ algorithm and 4 c sqrt(eps) otherwise, c being the condition number of P.
//      If no set is certified, the solutions of all sets that pass the rank test are returned
//      together, with those of the fallback if the set tried first fails the rank test, and with those of the 24 x 24
//      problems of all six sets if none passes it.  A pass is counted for the set that is certified, and a failure for
//      the set tried first if another one is certified.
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
const GEN = f64(27 * MAXR), SELQ = f64(18);
{
  let st = 88172645463325252n;
  const rnd = () => {
    st ^= BigInt.asUintN(64, st << 13n); st ^= st >> 7n; st ^= BigInt.asUintN(64, st << 17n);
    return Number(st >> 11n) / 9007199254740992 * 2 - 1;
  };
  for (let i = 0; i < GEN.length; i++) GEN[i] = rnd();
  for (let i = 0; i < 8 * MAXR; i++) rnd();                           // numbers that are not used: the angles keep their values
  for (let i = 0; i < 18; i++) SELQ[i] = PI * rnd();
}
const GM = GEN.subarray(0, 24 * MAXR), G3 = GEN.subarray(24 * MAXR, 27 * MAXR);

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
// The eigenvalues of the real pencil A - lambda B of order n <= 16 by the QZ algorithm (Moler and Stewart), which transforms A
// and B by orthogonal matrices only and never forms B^-1 A:  lambda_i = (ar[i] + i ai[i]) / be[i].  A and B (row-major) are
// destroyed.  False if the iteration does not converge.  B must not be singular to working precision.
const _qx = f64(16), _qv = f64(16), _qr = f64(3), _qw = f64(3);
function reflect(x, m, v) {                // v and beta of the reflection I - beta v v^T that maps x (m entries) to a multiple
  let s = 0;                               // of the first unit vector; beta = 0 if x = 0
  for (let i = 0; i < m; i++) s += x[i] * x[i];
  s = Math.sqrt(s);
  if (s === 0) return 0;
  for (let i = 0; i < m; i++) v[i] = x[i];
  v[0] += x[0] >= 0 ? s : -s;
  let vv = 0;
  for (let i = 0; i < m; i++) vv += v[i] * v[i];
  return 2 / vv;
}
function qzEigvals(A, B, n, ar, ai, be) {
  const x = _qx, v = _qv, xr = _qr, vr = _qw;
  for (let k = 0; k < n - 1; k++) {                                   // B to upper triangular form
    for (let i = k; i < n; i++) x[i - k] = B[i * n + k];
    const beta = reflect(x, n - k, v);
    if (beta !== 0) {
      for (let j = k; j < n; j++) { let d = 0; for (let i = k; i < n; i++) d += v[i - k] * B[i * n + j]; d *= beta; for (let i = k; i < n; i++) B[i * n + j] -= d * v[i - k]; }
      for (let j = 0; j < n; j++) { let d = 0; for (let i = k; i < n; i++) d += v[i - k] * A[i * n + j]; d *= beta; for (let i = k; i < n; i++) A[i * n + j] -= d * v[i - k]; }
    }
    for (let i = k + 1; i < n; i++) B[i * n + k] = 0;
  }
  for (let k = 0; k < n - 2; k++) for (let l = n - 1; l > k + 1; l--) { // A to upper Hessenberg form, B stays triangular
    let p = A[(l - 1) * n + k], q = A[l * n + k];
    if (q !== 0) {                                                    // rows l-1, l: A[l, k] becomes zero
      const r = Math.hypot(p, q), c = p / r, sn = q / r;
      for (let j = k; j < n; j++) { const u = A[(l - 1) * n + j], w = A[l * n + j]; A[(l - 1) * n + j] = c * u + sn * w; A[l * n + j] = c * w - sn * u; }
      for (let j = l - 1; j < n; j++) { const u = B[(l - 1) * n + j], w = B[l * n + j]; B[(l - 1) * n + j] = c * u + sn * w; B[l * n + j] = c * w - sn * u; }
      A[l * n + k] = 0;
    }
    p = B[l * n + l]; q = B[l * n + l - 1];
    if (q !== 0) {                                                    // columns l-1, l: B[l, l-1] becomes zero
      const r = Math.hypot(p, q), c = p / r, sn = q / r;
      for (let i = 0; i <= l; i++) { const u = B[i * n + l - 1], w = B[i * n + l]; B[i * n + l - 1] = c * u - sn * w; B[i * n + l] = sn * u + c * w; }
      for (let i = 0; i < n; i++) { const u = A[i * n + l - 1], w = A[i * n + l]; A[i * n + l - 1] = c * u - sn * w; A[i * n + l] = sn * u + c * w; }
      B[l * n + l - 1] = 0;
    }
  }
  // QZ steps with two shifts on the active block [l, en]: only that block is updated, which is enough for the eigenvalues
  let epsa = 0, epsb = 0;
  for (let i = 0; i < n; i++) {
    let ra = 0, rb = 0;
    for (let j = 0; j < n; j++) { ra += Math.abs(A[i * n + j]); rb += Math.abs(B[i * n + j]); }
    if (ra > epsa) epsa = ra;
    if (rb > epsb) epsb = rb;
  }
  epsa *= Number.EPSILON; epsb *= Number.EPSILON;
  const safe = b => (Math.abs(b) >= epsb ? b : (b >= 0 ? epsb : -epsb));
  let en = n - 1, its = 0, total = 0;
  while (en >= 0) {
    let l = en;
    while (l > 0 && Math.abs(A[l * n + l - 1]) > epsa) l--;
    if (l > 0) A[l * n + l - 1] = 0;
    if (l >= en - 1) { en = l - 1; its = 0; continue; }               // a block of order 1 or 2 has split off
    if (total === 30 * n) return false;
    its++; total++;
    const b11 = safe(B[l * n + l]), b22 = safe(B[(l + 1) * n + l + 1]), b33 = safe(B[(en - 1) * n + en - 1]), b44 = safe(B[en * n + en]);
    const a11 = A[l * n + l] / b11, a12 = A[l * n + l + 1] / b22, a21 = A[(l + 1) * n + l] / b11, a22 = A[(l + 1) * n + l + 1] / b22;
    const a33 = A[(en - 1) * n + en - 1] / b33, a34 = A[(en - 1) * n + en] / b44, a43 = A[en * n + en - 1] / b33, a44 = A[en * n + en] / b44;
    const b12 = B[l * n + l + 1] / b22, b34 = B[(en - 1) * n + en] / b44;
    // the shifts are the eigenvalues of the trailing block of order 2 of A B^-1: their sum and their product
    let ssum = a33 + a44 - a43 * b34, sprod = a33 * a44 - a34 * a43;
    if (its % 10 === 0) {
      // exceptional shifts: a pair next to the last diagonal entry, at a distance of the size of the entries below the
      // diagonal, so that the progress made so far is kept
      const e = Math.abs(a43) + Math.abs(A[(en - 1) * n + en - 2] / safe(B[(en - 2) * n + en - 2]));
      ssum = 2 * a44 + 1.5 * e; sprod = a44 * a44 + 1.5 * e * a44 + e * e;
    }
    // first column of (A B^-1 - s1)(A B^-1 - s2), divided by a21
    x[0] = (a11 * a11 - ssum * a11 + sprod) / a21 + a12 - a11 * b12; x[1] = a11 + a22 - a21 * b12 - ssum; x[2] = A[(l + 2) * n + l + 1] / b22;
    for (let k = l; k < en; k++) {
      const m = Math.min(3, en - k + 1), c0 = Math.max(k - 1, l), r1 = Math.min(k + 3, en) + 1;   // m rows and columns: 3, and 2 in the last step
      let beta = reflect(x, m, v);                                    // rows k .. k+m-1: the entries below A[k, k-1] become zero
      if (beta !== 0) {
        for (let j = c0; j <= en; j++) { let d = 0; for (let i = 0; i < m; i++) d += v[i] * A[(k + i) * n + j]; d *= beta; for (let i = 0; i < m; i++) A[(k + i) * n + j] -= d * v[i]; }
        for (let j = k; j <= en; j++) { let d = 0; for (let i = 0; i < m; i++) d += v[i] * B[(k + i) * n + j]; d *= beta; for (let i = 0; i < m; i++) B[(k + i) * n + j] -= d * v[i]; }
      }
      if (k > l) for (let i = 1; i < m; i++) A[(k + i) * n + k - 1] = 0;
      for (let j = m; j > 1; j--) {                                   // columns k .. k+j-1: B[k+j-1, k .. k+j-2] becomes zero
        for (let i = 0; i < j; i++) xr[i] = B[(k + j - 1) * n + k + j - 1 - i];
        beta = reflect(xr, j, vr);
        if (beta !== 0) {
          for (let i = l; i < r1; i++) { let d = 0; for (let t = 0; t < j; t++) d += A[i * n + k + t] * vr[j - 1 - t]; d *= beta; for (let t = 0; t < j; t++) A[i * n + k + t] -= d * vr[j - 1 - t]; }
          for (let i = l; i < k + j; i++) { let d = 0; for (let t = 0; t < j; t++) d += B[i * n + k + t] * vr[j - 1 - t]; d *= beta; for (let t = 0; t < j; t++) B[i * n + k + t] -= d * vr[j - 1 - t]; }
        }
        for (let t = 0; t < j - 1; t++) B[(k + j - 1) * n + k + t] = 0;
      }
      for (let i = 0; i < 3 && k + 1 + i <= en; i++) x[i] = A[(k + 1 + i) * n + k];
    }
  }
  for (let i = 0; i < n;) {                                           // the eigenvalues of the diagonal blocks of order 1 and 2
    if (i === n - 1 || A[(i + 1) * n + i] === 0) { ar[i] = A[i * n + i]; ai[i] = 0; be[i] = B[i * n + i]; i++; continue; }
    const p2 = B[i * n + i] * B[(i + 1) * n + i + 1];                 // p2 lambda^2 + p1 lambda + p0 = 0
    const p1 = -(A[i * n + i] * B[(i + 1) * n + i + 1] + A[(i + 1) * n + i + 1] * B[i * n + i] - A[(i + 1) * n + i] * B[i * n + i + 1]);
    const p0 = A[i * n + i] * A[(i + 1) * n + i + 1] - A[i * n + i + 1] * A[(i + 1) * n + i];
    const disc = p1 * p1 - 4 * p2 * p0;
    if (disc >= 0) {                                                  // two real eigenvalues, q / p2 and p0 / q
      const q = -0.5 * (p1 + (p1 >= 0 ? Math.sqrt(disc) : -Math.sqrt(disc)));
      ar[i] = q; be[i] = p2; ai[i] = ai[i + 1] = 0;
      if (q !== 0) { ar[i + 1] = p0; be[i + 1] = q; } else { ar[i + 1] = 0; be[i + 1] = 1; }
    } else {
      ar[i] = ar[i + 1] = -0.5 * p1; ai[i] = 0.5 * Math.sqrt(-disc); ai[i + 1] = -ai[i]; be[i] = be[i + 1] = p2;
    }
    i += 2;
  }
  return true;
}

// m orthonormal rows E (m x 27) that span the n rows of R (27 entries each): Gram-Schmidt with the largest remaining row first,
// each new row orthogonalized twice.  False if the rows of R span fewer than m dimensions.
const _rbA = f64(MAXR * 27);
function rowBasis(R, n, E, m) {
  const A = _rbA;
  for (let i = 0; i < n * 27; i++) A[i] = R[i];
  let top = 0;
  for (let e = 0; e < m; e++) {
    let piv = 0, big = -1;
    for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < 27; j++) s += A[i * 27 + j] * A[i * 27 + j]; if (s > big) { big = s; piv = i; } }
    if (e === 0) top = big;
    if (!(big > 1e-20 * top)) return false;
    const inv = 1 / Math.sqrt(big), o = e * 27;
    for (let j = 0; j < 27; j++) E[o + j] = A[piv * 27 + j] * inv;
    for (let f = 0; f < e; f++) { let d = 0; for (let j = 0; j < 27; j++) d += E[f * 27 + j] * E[o + j]; for (let j = 0; j < 27; j++) E[o + j] -= d * E[f * 27 + j]; }
    let s = 0;
    for (let j = 0; j < 27; j++) s += E[o + j] * E[o + j];
    s = 1 / Math.sqrt(s);
    for (let j = 0; j < 27; j++) E[o + j] *= s;
    for (let i = 0; i < n; i++) { let d = 0; for (let j = 0; j < 27; j++) d += A[i * 27 + j] * E[o + j]; for (let j = 0; j < 27; j++) A[i * 27 + j] -= d * E[o + j]; }
  }
  return true;
}

const st = { regular: false, cond: 0, sure: false, cont: false, jcond: 0, flat: false, candidates: 0, nreal: 0, added: false, kept: 0,
             mu: 0, built: false, groupRoots: 0, degree: 4 };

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
// form whose joints 3, 4, 5 are the retained joints.  The target sits in G[5 - k].  g: the links as unit dual quaternions.
const ch = { G: new Array(6), Gi: new Array(6), g: new Array(6), gt: f64(16), gti: f64(16), gtq: f64(8), k: 0 };
const chx = { G: new Array(6), Gi: new Array(6), g: new Array(6), gt: f64(16), gti: f64(16), gtq: f64(8), k: 0 };   // the chain of a Dixon loop that starts three joints after the set
const wk = { R: f64(MAXR * 27), n: 0, W: null, path: 16 };          // the merged equations R[row][a3*9 + a4*3 + a5]
const _c1 = f64(16), _c2 = f64(16);
function makeChain(rb, k, T, c) {
  c.k = k;
  for (let i = 0; i < 6; i++) {
    let j = k + i;
    if (j === 5) {
      invRigid(T, _c1); mul44(rb._Fu[5], _c1, _c2); mul44(_c2, rb._Bu, c.gt); invRigid(c.gt, c.gti); dqFrom44(c.gt, c.gtq);
      c.G[i] = c.gt; c.Gi[i] = c.gti; c.g[i] = c.gtq;
    } else { if (j > 5) j -= 6; c.G[i] = rb._Fu[j]; c.Gi[i] = rb._Fi[j]; c.g[i] = rb._gF[j]; }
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

// Main path: 8 orthonormal combinations of the equations times the FOUR multipliers {cos, sin}(q3/2) x {cos, sin}(q5/2) are
// linear in 16 unknowns {C1, S1, C3, S3}(q3) x {C1, S1, C3, S3}(q5):  M(q4) = M0 + Mc cos q4 + Ms sin q4, 32 x 16.
// Projected on the left null space of M(q*), S(q4) = N*^T M(q4) is 16 x 16 and vanishes at q*:
//   S = 2 sin(psi) (cos(psi) R' - sin(psi) P),  psi = (q4 - q*) / 2,
// so the roots are the real eigenvalues tan(psi) of the 16 x 16 pencil (R', P): no root is added by the construction.
// Returns the number of angles written to th (roots closer than 1e-9 once); st.regular, and st.nreal: the number of eigenvalues
// that count as real, with multiplicity, or -1 if a complex eigenvalue lies so close to the real band that it may be a real one.
const _R8 = f64(8 * 27), _M16 = [f64(512), f64(512), f64(512)], _A = f64(512), _C = f64(1024), _P16 = f64(256);
const _X16 = f64(512), _bX16 = f64(256), _hv = f64(32), _hw = f64(32), _Xq = f64(24);
const _cP = f64(256), _cR = f64(256), _bP = f64(256), _bR = f64(256), _wb = f64(16);
function rootsQ4_16(w, th) {
  const n = w.n, R = w.R, R8 = _R8, M0 = _M16[0], M1 = _M16[1], M2 = _M16[2], A = _A, C = _C, P = _P16, X = _X16, bX = _bX16;
  const v = _hv, hw = _hw, Xq = _Xq;
  st.nreal = 0;
  if (!rowBasis(R, n, R8, 8)) { st.regular = false; return 0; }     // 8 orthonormal equations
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
    for (let i = 0; i < 256; i++) _cP[i] = P[i];                      // P and R' are kept: the solve destroys P
    for (let i = 0; i < 16; i++) for (let j = 0; j < 16; j++) _cR[i * 16 + j] = X[i * 32 + j];
    const cnd = solveCond(P, 16, X, 16);
    if (cnd < best) {
      best = cnd; bts = ts;
      for (let i = 0; i < 256; i++) { _bP[i] = _cP[i]; _bR[i] = _cR[i]; }
      for (let i = 0; i < 16; i++) for (let j = 0; j < 16; j++) bX[i * 16 + j] = X[i * 32 + j];
    }
    if (cnd < 1e6) break;
  }
  st.regular = best <= 1e7;
  if (!st.regular) return 0;
  // The eigenvalues tan(psi) = wr / wb (+ i wi / wb).  P^-1 R' has entries of the size of the condition number of P, and its
  // eigenvalues are found with an error that grows with these entries.  Above 1e6 the eigenvalues are therefore taken from
  // the pencil (R', P) itself.  slack: the error of a double root, in radians.
  const wr = _wr, wi = _wi, wb = _wb;
  const qz = best > 1e6 && qzEigvals(_bR, _bP, 16, wr, wi, wb);
  if (!qz) {
    balanc(bX, 16); elmhes(bX, 16);
    if (!hqr(bX, 16, wr, wi)) { st.regular = false; return 0; }
    for (let i = 0; i < 16; i++) wb[i] = 1;
  }
  const slack = qz ? 4 * Math.sqrt(Number.EPSILON * best) : 4 * best * Math.sqrt(Number.EPSILON);
  let k = 0, doubt = false;
  for (let i = 0; i < 16; i++) {
    const im = 2 * Math.abs(wi[i] * wb[i]) / (wb[i] * wb[i] + wr[i] * wr[i]);   // imaginary part of the angle, to first order
    if (im <= ROOT_TOL) th[k++] = wrap(bts + 2 * Math.atan2(wr[i], wb[i]));
    else if (im <= ROOT_TOL + slack) doubt = true;
  }
  st.nreal = doubt ? -1 : k;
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
// The Gauss-Newton step: min ||J step - r|| by Householder QR (J, 12 x 6, and r are overwritten).  QR keeps the condition
// number of J, where the normal equations J^T J would square it.  The upper triangle of J is left holding R.
function qrStep(J, r, step) {
  for (let k = 0; k < 6; k++) {
    let norm2 = 0;
    for (let i = k; i < 12; i++) norm2 += J[i * 6 + k] * J[i * 6 + k];
    if (!(norm2 > 1e-28) || !Number.isFinite(norm2)) return false;
    const beta = J[k * 6 + k] < 0 ? Math.sqrt(norm2) : -Math.sqrt(norm2), v = J[k * 6 + k] - beta, tau = -v / beta;
    J[k * 6 + k] = beta;
    for (let i = k + 1; i < 12; i++) J[i * 6 + k] /= v;               // the Householder vector has an implicit leading 1
    for (let j = k + 1; j < 6; j++) {
      let t = J[k * 6 + j];
      for (let i = k + 1; i < 12; i++) t += J[i * 6 + k] * J[i * 6 + j];
      t *= tau;
      J[k * 6 + j] -= t;
      for (let i = k + 1; i < 12; i++) J[i * 6 + j] -= t * J[i * 6 + k];
    }
    let t = r[k];
    for (let i = k + 1; i < 12; i++) t += J[i * 6 + k] * r[i];
    t *= tau;
    r[k] -= t;
    for (let i = k + 1; i < 12; i++) r[i] -= t * J[i * 6 + k];
  }
  for (let i = 5; i >= 0; i--) {
    let t = r[i];
    for (let j = i + 1; j < 6; j++) t -= J[i * 6 + j] * step[j];
    step[i] = t / J[i * 6 + i];
    if (!Number.isFinite(step[i])) return false;
  }
  return true;
}

// cond_1(J^T J) from the factor R that qrStep leaves in the upper triangle of J (J^T J = R^T R).  Above 1e14 the Jacobian
// is singular (a multiple solution or a point of a continuum).  Above 1e20 (sixth singular value below about 1e-10 of the
// first) the pose is flat around the solution: postures up to 1e-4 or 1e-3 rad away meet it within the tolerance.
const _qrU = f64(36), _qrS = f64(12);
function gramCondition(R) {
  const U = _qrU, a = _qrS;
  for (let i = 5; i >= 0; i--) {                                      // U = inv(R)
    U[i * 6 + i] = 1 / R[i * 6 + i];
    for (let j = i + 1; j < 6; j++) {
      let z = 0;
      for (let k = i + 1; k <= j; k++) z += R[i * 6 + k] * U[k * 6 + j];
      U[i * 6 + j] = -z * U[i * 6 + i];
    }
  }
  a.fill(0);                                                          // column sums of R^T R in a[0..5], of U U^T in a[6..11]
  for (let i = 0; i < 6; i++) for (let j = i; j < 6; j++) {
    let v = 0, w = 0;
    for (let k = 0; k <= i; k++) v += R[k * 6 + i] * R[k * 6 + j];
    for (let k = j; k < 6; k++) w += U[i * 6 + k] * U[j * 6 + k];
    a[i] += Math.abs(v); a[6 + i] += Math.abs(w);
    if (i !== j) { a[j] += Math.abs(v); a[6 + j] += Math.abs(w); }
  }
  let ma = 0, mb = 0;
  for (let i = 0; i < 6; i++) { if (a[i] > ma) ma = a[i]; if (a[6 + i] > mb) mb = a[6 + i]; }
  const c = ma * mb;
  return Number.isFinite(c) ? c : 1e300;
}

// Gauss-Newton steps on the 12 pose residuals; returns the final max residual.  st.jcond: cond_1(J^T J) at the result
// (0 if the pose is not met), st.flat: the pose is flat around the result (see gramCondition).  The pose is weakly
// determined at the result when st.jcond is above 1e8, which is a sixth singular value below about 1e-4 of the first.
const _pM = f64(16), _pT = f64(16), _wax = f64(18), _org = f64(18), _pr = f64(12), _pJ = f64(72), _pS = f64(6);
function poseJacobian(M, wax, org, J) {                                // of the 12 residuals at the posture of M, wax, org
  for (let k = 0; k < 6; k++) {
    const w0 = wax[k * 3], w1 = wax[k * 3 + 1], w2 = wax[k * 3 + 2];
    const d0 = M[3] - org[k * 3], d1 = M[7] - org[k * 3 + 1], d2 = M[11] - org[k * 3 + 2];
    J[k] = w1 * d2 - w2 * d1; J[6 + k] = w2 * d0 - w0 * d2; J[12 + k] = w0 * d1 - w1 * d0;
    for (let j = 0; j < 3; j++) {                                     // column j of [w]x R
      const c0 = M[j], c1 = M[4 + j], c2 = M[8 + j];
      J[(3 + j) * 6 + k] = w1 * c2 - w2 * c1; J[(6 + j) * 6 + k] = w2 * c0 - w0 * c2; J[(9 + j) * 6 + k] = w0 * c1 - w1 * c0;
    }
  }
}
function polish(rb, T, q) {
  const M = _pM, tmp = _pT, wax = _wax, org = _org, r = _pr, J = _pJ, step = _pS, B = rb._Bu, Fs = rb._Fu;
  let res = 1e300;
  st.jcond = 0; st.flat = false;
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
    poseJacobian(M, wax, org, J);
    if (!qrStep(J, r, step)) { st.jcond = 1e300; return res; }        // the Jacobian is singular at this iterate
    let mx = 0;
    for (let a = 0; a < 6; a++) { q[a] -= step[a]; const v = Math.abs(step[a]); if (v > mx) mx = v; }
    if (mx < 1e-15) it = 29;
  }
  if (res < rb.tol) {
    let c = gramCondition(J);
    if (c > 1e8) {
      // The factor R in J belongs to the iterate before the last step.  Close to a singular solution the smallest singular
      // value changes much over that step, so the Jacobian is taken again at the result.
      poseJacobian(M, wax, org, J); r.fill(0);
      c = qrStep(J, r, step) ? gramCondition(J) : 1e300;
    }
    st.jcond = c; st.flat = c > 1e20;
  }
  return res;
}

// ---------------------------------------------------------------- the loop in dual quaternions (steps A and B)
// A rigid transform as a unit dual quaternion: 8 numbers, the real part (w, x, y, z) for the rotation and the dual part for
// the translation.  A joint that turns by q about its z axis is cos(q/2) + sin(q/2) k.  The loop of a chain is
//     z1 g1 z2 g2 z3 g3 z4 g4 z5 g5 z6 g6 = 1,   g the links of the chain.
//   groupSolve      a set whose three eliminated joints are a special group (their axes pass through one point or are all
//                   parallel: their poses fill a four-dimensional linear space).  The pose of the three retained joints must
//                   lie in that space: four equations of degree 1, a 4 x 4 problem in the half angle of the middle one.
//   dixonSetRoots   a pair of neighbouring joints with skew axes is eliminated linearly: four equations of degree 1 in the
//                   four other joints.  One of these is hidden; the Dixon matrix of the three others is 6 x 6 of degree 4 in
//                   the hidden unknown, and its roots other than the eight at x = +-i, which belong to no solution, are the
//                   eigenvalues of a 16 x 16 matrix.
//   dixonRead       at a root, the three other angles from the null vectors of the Dixon matrix (one solution, or two that
//                   share the root) and the eliminated pair
//                   from the coordinates of the left side in the span of the pair: linear, without iteration.
const DIXON_LIMIT = 1e5;   // largest condition number of the leading matrix for which the roots of a Dixon matrix are used
const FOLD_NEAR = 1e-3;    // a group counts as nearly one whose middle joint can bring its outer axes onto one line below this
const FIT_MIN = 1e-4;      // a pair is eliminated by a Dixon loop only if the mutual moment of its axes is at least this, and
                           // the three unknown joints of the loop are at least this far from a special group
function dqmul(a, ao, b, bo, c, co) {                                  // c = a b (8 numbers each, at the given offsets); c may be a or b
  const a0 = a[ao], a1 = a[ao + 1], a2 = a[ao + 2], a3 = a[ao + 3], a4 = a[ao + 4], a5 = a[ao + 5], a6 = a[ao + 6], a7 = a[ao + 7];
  const b0 = b[bo], b1 = b[bo + 1], b2 = b[bo + 2], b3 = b[bo + 3], b4 = b[bo + 4], b5 = b[bo + 5], b6 = b[bo + 6], b7 = b[bo + 7];
  c[co] = a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3;
  c[co + 1] = a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2;
  c[co + 2] = a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1;
  c[co + 3] = a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0;
  c[co + 4] = (a0 * b4 - a1 * b5 - a2 * b6 - a3 * b7) + (a4 * b0 - a5 * b1 - a6 * b2 - a7 * b3);
  c[co + 5] = (a0 * b5 + a1 * b4 + a2 * b7 - a3 * b6) + (a4 * b1 + a5 * b0 + a6 * b3 - a7 * b2);
  c[co + 6] = (a0 * b6 - a1 * b7 + a2 * b4 + a3 * b5) + (a4 * b2 - a5 * b3 + a6 * b0 + a7 * b1);
  c[co + 7] = (a0 * b7 + a1 * b6 - a2 * b5 + a3 * b4) + (a4 * b3 + a5 * b2 - a6 * b1 + a7 * b0);
}
function dqKright(a, ao, sg, c, co) {                                  // c = sg a k
  for (let h = 0; h < 8; h += 4) {
    const x0 = a[ao + h], x1 = a[ao + h + 1], x2 = a[ao + h + 2], x3 = a[ao + h + 3];
    c[co + h] = -sg * x3; c[co + h + 1] = sg * x2; c[co + h + 2] = -sg * x1; c[co + h + 3] = sg * x0;
  }
}
function dqKleft(a, ao, sg, c, co) {                                   // c = sg k a
  for (let h = 0; h < 8; h += 4) {
    const x0 = a[ao + h], x1 = a[ao + h + 1], x2 = a[ao + h + 2], x3 = a[ao + h + 3];
    c[co + h] = -sg * x3; c[co + h + 1] = -sg * x2; c[co + h + 2] = sg * x1; c[co + h + 3] = sg * x0;
  }
}
function dqConj(a, ao, c, co) {                                        // the inverse of a unit dual quaternion
  for (let h = 0; h < 8; h += 4) { c[co + h] = a[ao + h]; c[co + h + 1] = -a[ao + h + 1]; c[co + h + 2] = -a[ao + h + 2]; c[co + h + 3] = -a[ao + h + 3]; }
}
function dqFrom44(R, g) {                                              // the unit dual quaternion of a rigid transform
  const tr = R[0] + R[5] + R[10];
  let q0, q1, q2, q3;
  if (tr > 0) { const v = Math.sqrt(tr + 1) * 2; q0 = 0.25 * v; q1 = (R[9] - R[6]) / v; q2 = (R[2] - R[8]) / v; q3 = (R[4] - R[1]) / v; }
  else if (R[0] > R[5] && R[0] > R[10]) { const v = Math.sqrt(1 + R[0] - R[5] - R[10]) * 2; q0 = (R[9] - R[6]) / v; q1 = 0.25 * v; q2 = (R[1] + R[4]) / v; q3 = (R[2] + R[8]) / v; }
  else if (R[5] > R[10]) { const v = Math.sqrt(1 + R[5] - R[0] - R[10]) * 2; q0 = (R[2] - R[8]) / v; q1 = (R[1] + R[4]) / v; q2 = 0.25 * v; q3 = (R[6] + R[9]) / v; }
  else { const v = Math.sqrt(1 + R[10] - R[0] - R[5]) * 2; q0 = (R[4] - R[1]) / v; q1 = (R[2] + R[8]) / v; q2 = (R[6] + R[9]) / v; q3 = 0.25 * v; }
  const t1 = R[3], t2 = R[7], t3 = R[11];                              // (0, t) q / 2
  g[0] = q0; g[1] = q1; g[2] = q2; g[3] = q3;
  g[4] = 0.5 * (-t1 * q1 - t2 * q2 - t3 * q3); g[5] = 0.5 * (t1 * q0 + t2 * q3 - t3 * q2);
  g[6] = 0.5 * (-t1 * q3 + t2 * q0 + t3 * q1); g[7] = 0.5 * (t1 * q2 - t2 * q1 + t3 * q0);
}
// The axes of two neighbouring joints, the z axis before a link G and the z axis after it: 0 skew, 1 meeting, 2 parallel,
// 3 on one line.
function linkKind(G) {
  const cx = -G[6], cy = G[2], c2 = cx * cx + cy * cy;
  if (c2 < 1e-18) return G[3] * G[3] + G[7] * G[7] < 1e-18 ? 3 : 2;
  const d = cx * G[3] + cy * G[7], len = Math.sqrt(G[3] * G[3] + G[7] * G[7] + G[11] * G[11]);
  return Math.abs(d) < 1e-9 * Math.max(1, len) ? 1 : 0;
}
// The mutual moment of the two axes that a link joins: (z x w) . t, the distance of the axes times the sine of their angle.
function linkMoment(G) { return Math.abs(-G[6] * G[3] + G[2] * G[7]); }
// Orthonormal vectors of R^8 that span the n given ones (rows of v; the largest remaining first, each orthogonalized twice),
// written to the rows of basis.  Returns their number, the rank within the relative tolerance tol.
const _sA = f64(128), _sN = f64(16);
function span8(v, n, basis, tol) {
  const a = _sA, n2 = _sN;
  let top = 0, r = 0;
  for (let i = 0; i < n; i++) { let q = 0; for (let c = 0; c < 8; c++) { a[i * 8 + c] = v[i * 8 + c]; q += a[i * 8 + c] * a[i * 8 + c]; } n2[i] = q; }
  while (r < 8) {
    let p = 0;
    for (let i = 1; i < n; i++) if (n2[i] > n2[p]) p = i;
    if (r === 0) top = n2[p];
    if (top === 0 || !(n2[p] > tol * tol * top)) break;
    const b = r * 8;
    for (let c = 0; c < 8; c++) basis[b + c] = a[p * 8 + c];
    for (let pass = 0; pass < 2; pass++) for (let j = 0; j < r; j++) {
      let d = 0;
      for (let c = 0; c < 8; c++) d += basis[b + c] * basis[j * 8 + c];
      for (let c = 0; c < 8; c++) basis[b + c] -= d * basis[j * 8 + c];
    }
    let q = 0;
    for (let c = 0; c < 8; c++) q += basis[b + c] * basis[b + c];
    n2[p] = 0;
    if (!(q > tol * tol * top)) continue;
    q = 1 / Math.sqrt(q);
    for (let c = 0; c < 8; c++) basis[b + c] *= q;
    r++;
    for (let i = 0; i < n; i++) if (n2[i] > 0) {
      let d = 0, w = 0;
      for (let c = 0; c < 8; c++) d += a[i * 8 + c] * basis[b + c];
      for (let c = 0; c < 8; c++) { a[i * 8 + c] -= d * basis[b + c]; w += a[i * 8 + c] * a[i * 8 + c]; }
      n2[i] = w;
    }
  }
  return r;
}
// 8 - r orthonormal vectors orthogonal to the r orthonormal rows of basis.
const _cE = f64(64);
function complement8(basis, r, comp) {
  const e = _cE;
  for (let i = 0; i < 8; i++) {
    for (let c = 0; c < 8; c++) e[i * 8 + c] = i === c ? 1 : 0;
    for (let pass = 0; pass < 2; pass++) for (let j = 0; j < r; j++) {
      let d = 0;
      for (let c = 0; c < 8; c++) d += e[i * 8 + c] * basis[j * 8 + c];
      for (let c = 0; c < 8; c++) e[i * 8 + c] -= d * basis[j * 8 + c];
    }
  }
  return span8(e, 8, comp, 1e-6);
}
// The eight dual quaternions  e'_d g1* e'_e g6* e'_f  (row 4d + 2e + f, e' = 1 or -k): what the joints 2, 1, 6 of a loop can
// make, up to the fixed factors g2* on the left and g5* on the right.
const _gp = f64(32);
function groupPoses(g1, g6, out) {
  const w = _gp;                                                       // g1* at 0, g6* at 8, g6* (-k) at 16, a product at 24
  dqConj(g1, 0, w, 0); dqConj(g6, 0, w, 8); dqKright(w, 8, -1, w, 16);
  for (let e = 0; e < 2; e++) for (let f = 0; f < 2; f++) {
    const qf = 8 + 8 * f, o = 8 * (2 * e + f);
    if (e) dqKleft(w, qf, -1, w, 24); else for (let i = 0; i < 8; i++) w[24 + i] = w[qf + i];
    dqmul(w, 0, w, 24, out, o); dqKleft(out, o, -1, out, 32 + o);
  }
}
// How far three neighbouring joints are from a special group: the size of the fifth direction of their eight poses relative
// to the first (0 for a special group, whose poses span four dimensions).  g6: the link between the first two joints, g1:
// between the last two.
const _gmA = f64(64), _gmN = f64(8), _gmB = f64(8);
function groupMeasure(g1, g6) {
  const a = _gmA, n2 = _gmN, b = _gmB;
  let top = 0;
  groupPoses(g1, g6, a);
  for (let i = 0; i < 8; i++) { let q = 0; for (let c = 0; c < 8; c++) q += a[i * 8 + c] * a[i * 8 + c]; n2[i] = q; }
  for (let r = 0; r < 4; r++) {
    let p = 0;
    for (let i = 1; i < 8; i++) if (n2[i] > n2[p]) p = i;
    if (r === 0) top = n2[p];
    if (!(n2[p] > 0)) return 0;
    const inv = 1 / Math.sqrt(n2[p]);
    for (let c = 0; c < 8; c++) b[c] = a[p * 8 + c] * inv;
    n2[p] = -1;
    for (let i = 0; i < 8; i++) if (n2[i] >= 0) {
      let d = 0, w = 0;
      for (let c = 0; c < 8; c++) d += a[i * 8 + c] * b[c];
      for (let c = 0; c < 8; c++) { a[i * 8 + c] -= d * b[c]; w += a[i * 8 + c] * a[i * 8 + c]; }
      n2[i] = w;
    }
  }
  let m = 0;
  for (let i = 0; i < 8; i++) if (n2[i] > m) m = n2[i];
  return Math.sqrt(m / top);
}
// Whether the three eliminated joints of a set are a special group: their eight poses span exactly four dimensions.
const _gsP = f64(64), _gsB = f64(64);
function groupSpecial(g1, g6) { groupPoses(g1, g6, _gsP); return span8(_gsP, 8, _gsB, 1e-9) === 4; }

// The set in c has a special group.  With N the complement of the span of the group and the retained joints 3, 4, 5,
//     N ( g2 z3 g3 z4 g4 z5 g5 ) = 0 :   four equations, linear in (cos, sin) of half of each retained angle.
// With the middle angle hidden,  K(q4) m = 0,  K = K0 cos(q4/2) + K1 sin(q4/2)  4 x 4,  m = (c3 c5, c3 s5, s3 c5, s3 s5).
// The roots are at most four; the outer angles come from the null vector, which is a product (two solutions that share the
// hidden angle are the two products in a null space of dimension two), and the eliminated joints from complete().
// Anything uncertain rejects the result: returns the number of solutions in Qout (0: certainly none), -1 if the result is
// rejected, -2 if the group is not special.  st.groupRoots, st.candidates and st.degree describe an accepted result.
// A solution near a singularity (from 0.6.2) rejects the result only if a root that is counted once may be one half of a double
// root: the eigenvalue computation gives a double root as two roots about 1e-7 rad apart, and each then gives one solution
// although the root carries two.  The sign of it is a matrix at the root whose third pivot is below 1e-5 of the first, or
// below the error bound of a double root.  Before 0.6.2 every solution near a singularity rejected the result.
const _gN = f64(64), _gAq = f64(16), _gBq = f64(16), _gt8 = f64(8), _gLp = f64(8), _gK0 = f64(16), _gK1 = f64(16);
const _gBm = f64(16), _gX = f64(32), _gM = f64(16), _gU = f64(16), _gth = f64(4), _gnv = f64(8), _gms = f64(8), _gx = f64(4);
const _gcp = new Int32Array(4), _gcand = f64(64 * 6);
function groupSolve(rb, T, c, Qout) {
  const P = _gsP, basis = _gsB, N = _gN;
  groupPoses(c.g[0], c.g[5], P);
  if (span8(P, 8, basis, 1e-9) !== 4 || complement8(basis, 4, N) !== 4) return -2;
  const Aq = _gAq, Bq = _gBq, t8 = _gt8, Lp = _gLp, K0 = _gK0, K1 = _gK1;
  dqmul(c.g[1], 0, c.g[2], 0, Aq, 0); dqKright(c.g[1], 0, 1, t8, 0); dqmul(t8, 0, c.g[2], 0, Aq, 8);       // g2 e_a g3
  dqmul(c.g[3], 0, c.g[4], 0, Bq, 0); dqKright(c.g[3], 0, 1, t8, 0); dqmul(t8, 0, c.g[4], 0, Bq, 8);       // g4 e_c g5
  for (let a = 0; a < 2; a++) for (let e = 0; e < 2; e++) for (let b = 0; b < 2; b++) {
    if (b) { dqKright(Aq, 8 * a, 1, t8, 0); dqmul(t8, 0, Bq, 8 * e, Lp, 0); } else dqmul(Aq, 8 * a, Bq, 8 * e, Lp, 0);
    const K = b ? K1 : K0;
    for (let j = 0; j < 4; j++) { let v = 0; for (let n = 0; n < 8; n++) v += N[8 * j + n] * Lp[n]; K[4 * j + 2 * a + e] = v; }
  }
  // K(q* + 2 psi) = A cos(psi) + B sin(psi),  A = K(q*),  B = K(q* + pi):  tan(psi) = -eig(B^-1 A)
  const bM = _gM, B = _gBm, X = _gX;
  let best = 1e300, bq = 0;
  for (let t = 0; t < 4; t++) {
    const cs = Math.cos(DELTAS[t] / 2), sn = Math.sin(DELTAS[t] / 2);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
      B[4 * i + j] = -K0[4 * i + j] * sn + K1[4 * i + j] * cs; X[8 * i + j] = K0[4 * i + j] * cs + K1[4 * i + j] * sn; X[8 * i + 4 + j] = i === j ? 1 : 0;
    }
    const cn = solveCond(B, 4, X, 4);
    if (cn < best) { best = cn; bq = DELTAS[t]; for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) bM[4 * i + j] = -X[8 * i + j]; }
    if (cn < 1e3) break;
  }
  if (!(best <= 1e7)) return -1;
  const wr = _wr, wi = _wi, th = _gth;
  balanc(bM, 4); elmhes(bM, 4);
  if (!hqr(bM, 4, wr, wi)) return -1;
  const slack = 4 * best * Math.sqrt(Number.EPSILON);
  let n4 = 0, atI = 0;
  for (let i = 0; i < 4; i++) {
    const im = 2 * Math.abs(wi[i]) / (1 + wr[i] * wr[i] + wi[i] * wi[i]);
    if (Math.abs(wr[i]) < 1e-6 && Math.abs(Math.abs(wi[i]) - 1) < 1e-6) atI++;       // the half-angle tangent +-i: no solution
    if (im <= ROOT_TOL) th[n4++] = wrap(bq + 2 * Math.atan(wr[i]));
    else if (im <= ROOT_TOL + slack) return -1;                                      // real or not: undecided
  }
  for (let i = 1; i < n4; i++) { const v = th[i]; let j = i; while (j > 0 && th[j - 1] > v) { th[j] = th[j - 1]; j--; } th[j] = v; }   // ascending
  if (n4 > 1 && th[0] + 2 * PI - th[n4 - 1] <= 1e-9) {                               // two roots across the cut at pi: made neighbours
    const last = th[n4 - 1] - 2 * PI;
    for (let i = n4 - 1; i > 0; i--) th[i] = th[i - 1];
    th[0] = last;
  }
  const U = _gU, cp = _gcp, nv = _gnv, ms = _gms, x = _gx, cand = _gcand, q = _q;
  let nc = 0, products = 0;                                                          // products: real product vectors found
  let split = false;                                                                 // a root counted once may be half of a double root
  const splitTol = Math.max(1e-5, slack);
  for (let r = 0; r < n4;) {
    // Roots closer than 1e-9 are one root.  Two solutions can share it: the matrix then has a null space of dimension two,
    // and the products in it are the two roots of a quadratic.  Three or more, or a null space of another dimension than
    // the number of roots, is rejected.
    let e = r + 1;
    while (e < n4 && th[e] - th[e - 1] <= 1e-9) e++;
    const mult = e - r, rank = 4 - mult;
    if (mult > 2) return -1;
    const tq = mult === 2 ? 0.5 * (th[r] + th[r + 1]) : th[r], cs = Math.cos(tq / 2), sn = Math.sin(tq / 2);
    let piv0 = 0;
    for (let i = 0; i < 4; i++) { cp[i] = i; for (let j = 0; j < 4; j++) U[4 * i + j] = K0[4 * i + j] * cs + K1[4 * i + j] * sn; }
    for (let k = 0; k < rank; k++) {                                                 // complete pivoting
      let pi = k, pj = k, big = 0;
      for (let i = k; i < 4; i++) for (let j = k; j < 4; j++) if (Math.abs(U[4 * i + j]) > big) { big = Math.abs(U[4 * i + j]); pi = i; pj = j; }
      if (k === 0) piv0 = big;
      if (!(big > 1e-7 * piv0) || piv0 === 0) return -1;                             // more solutions share this angle than it has roots
      if (mult === 1 && k === 2 && !(big > splitTol * piv0)) split = true;
      if (pi !== k) for (let j = 0; j < 4; j++) { const t = U[4 * k + j]; U[4 * k + j] = U[4 * pi + j]; U[4 * pi + j] = t; }
      if (pj !== k) { for (let i = 0; i < 4; i++) { const t = U[4 * i + k]; U[4 * i + k] = U[4 * i + pj]; U[4 * i + pj] = t; } const t = cp[k]; cp[k] = cp[pj]; cp[pj] = t; }
      for (let i = k + 1; i < 4; i++) { const f = U[4 * i + k] / U[4 * k + k]; for (let j = k; j < 4; j++) U[4 * i + j] -= f * U[4 * k + j]; }
    }
    let left = 0;                                                                    // what is left vanishes at an accurate root
    for (let i = rank; i < 4; i++) for (let j = rank; j < 4; j++) left = Math.max(left, Math.abs(U[4 * i + j]));
    if (!(left < 1e-6 * piv0)) return -1;
    for (let v = 0; v < mult; v++) {                                                 // a basis of the null space
      for (let k = rank; k < 4; k++) x[k] = k - rank === v ? 1 : 0;
      for (let k = rank - 1; k >= 0; k--) { let sum = 0; for (let j = k + 1; j < 4; j++) sum += U[4 * k + j] * x[j]; x[k] = -sum / U[4 * k + k]; }
      for (let k = 0; k < 4; k++) nv[4 * v + cp[k]] = x[k];
    }
    const p0 = nv[0], p1 = nv[1], p2 = nv[2], p3 = nv[3], pp = p0 * p0 + p1 * p1 + p2 * p2 + p3 * p3, dp = p0 * p3 - p1 * p2;
    let nm = 0;
    if (mult === 1) {
      if (!(Math.abs(dp) < 1e-6 * pp)) return -1;                                    // not a product
      ms[0] = p0; ms[1] = p1; ms[2] = p2; ms[3] = p3; nm = 1;
    } else {
      // alpha p + beta q is a product:  dp alpha^2 + b alpha beta + dq beta^2 = 0
      const q0 = nv[4], q1 = nv[5], q2 = nv[6], q3 = nv[7], qq = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3, dq = q0 * q3 - q1 * q2;
      const b = p0 * q3 + q0 * p3 - p1 * q2 - q1 * p2, disc = b * b - 4 * dp * dq;
      if (Math.abs(disc) <= 1e-10 * pp * qq) return -1;                              // the two products coincide or nearly
      if (disc > 0) {
        const w = -0.5 * (b + (b >= 0 ? Math.sqrt(disc) : -Math.sqrt(disc)));
        for (let k = 0; k < 4; k++) { ms[k] = w * nv[k] + dp * nv[4 + k]; ms[4 + k] = dq * nv[k] + w * nv[4 + k]; }
        nm = 2;
      }
    }
    products += nm;
    for (let v = 0; v < nm; v++) {
      const m0 = ms[4 * v], m1 = ms[4 * v + 1], m2 = ms[4 * v + 2], m3 = ms[4 * v + 3];
      const t3 = 2 * (m0 * m0 + m2 * m2 >= m1 * m1 + m3 * m3 ? Math.atan2(m2, m0) : Math.atan2(m3, m1));   // (c3, s3) times c5 or s5
      const t5 = 2 * (m0 * m0 + m1 * m1 >= m2 * m2 + m3 * m3 ? Math.atan2(m1, m0) : Math.atan2(m3, m2));   // (c5, s5) times c3 or s3
      if (nc + 2 > 64) return -1;
      st.cont = false;
      nc = complete(c, c.Gi[5], t3, wrap(tq), t5, cand, nc);
      if (st.cont) { st.cont = false; return -1; }
    }
    r = e;
  }
  let ns = 0;
  for (let i = 0; i < nc; i++) {
    for (let j = 0; j < 6; j++) q[(c.k + j) % 6] = cand[i * 6 + j];
    const res = polish(rb, T, q);
    if (!(res < rb.tol) || st.jcond > 1e14) return -1;
    if (split && nearSingular(rb, q, 0)) return -1;                   // near a singularity and a root that may be double
    for (let j = 0; j < 6; j++) q[j] = wrap(q[j]);
    for (let u = 0; u < ns; u++) {
      let d2 = 0;
      for (let j = 0; j < 6; j++) { const d = wrap(q[j] - Qout[u * 6 + j]); d2 += d * d; }
      if (d2 < 1e-10) return -1;
    }
    if (ns >= MAXOUT) return -1;
    for (let j = 0; j < 6; j++) Qout[ns * 6 + j] = q[j];
    ns++;
  }
  st.groupRoots = n4; st.degree = atI >= 2 ? 2 : 4; st.candidates = nc;
  // No real product vector at all: the 4 x 4 problem, which loses nothing for a special group, has no real solution.
  return ns ? ns : products ? -1 : 0;
}

// ---- a skew pair: Dixon
// The loop in c with its joints 5 and 6 eliminated linearly:  g6 z1 g1 z2 g2 z3 g3 z4 g4 = lambda z6^-1 g5^-1 z5^-1.
// The right side spans four dimensions; on their complement the left side gives four equations, multilinear in the half-angle
// (cos, sin) of the joints 1 .. 4: C[16 j + 8a + 4b + 2c + d].  False if the span is not of dimension four.
// Bq, Rinv, for reading the eliminated pair back once the left side is known.  Bq[16 j + 8a + 4b + 2c + d]: the coordinates of
// the left side in an orthonormal basis of the span.  Rinv: the inverse of the 4 x 4 matrix of the coordinates of the four
// generators e'_e g5^-1 e'_f of the span (index 2e + f, e' = 1 or -k).  At a solution, with u the products of the (cos, sin)
// of the four left joints,  Rinv Bq u = lambda (c6 c5, c6 s5, s6 c5, s6 s5).
const _pc5 = f64(8), _pMv = f64(32), _pBasis = f64(64), _pN = f64(64), _pa = f64(32), _pX = f64(16), _pY = f64(16), _pZ = f64(32);
const _pW = f64(64), _pt = f64(8), _pLv = f64(8);
function pairEquations(c, C, Bq, Rinv) {
  const c5 = _pc5, Mv = _pMv, basis = _pBasis, N = _pN, a = _pa;
  dqConj(c.g[4], 0, c5, 0);
  for (let i = 0; i < 8; i++) Mv[i] = c5[i];
  dqKright(c5, 0, -1, Mv, 8); dqKleft(c5, 0, -1, Mv, 16); dqKleft(Mv, 8, -1, Mv, 24);
  if (span8(Mv, 4, basis, 1e-9) !== 4 || complement8(basis, 4, N) !== 4) return false;
  for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) {
    let v = 0;
    for (let n = 0; n < 8; n++) v += basis[8 * j + n] * Mv[8 * i + n];
    a[8 * j + i] = v; a[8 * j + 4 + i] = i === j ? 1 : 0;
  }
  for (let e = 0; e < 4; e++) {
    let p = e;
    for (let r = e + 1; r < 4; r++) if (Math.abs(a[8 * r + e]) > Math.abs(a[8 * p + e])) p = r;
    if (Math.abs(a[8 * p + e]) < 1e-300) return false;
    if (p !== e) for (let j = 0; j < 8; j++) { const t = a[8 * p + j]; a[8 * p + j] = a[8 * e + j]; a[8 * e + j] = t; }
    const inv = 1 / a[8 * e + e];
    for (let j = 0; j < 8; j++) a[8 * e + j] *= inv;
    for (let r = 0; r < 4; r++) if (r !== e) { const f = a[8 * r + e]; if (f !== 0) for (let j = 0; j < 8; j++) a[8 * r + j] -= f * a[8 * e + j]; }
  }
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) Rinv[4 * i + j] = a[8 * i + 4 + j];
  const X = _pX, Y = _pY, Z = _pZ, W = _pW, t = _pt, Lv = _pLv;
  for (let i = 0; i < 8; i++) X[i] = c.g[5][i];
  dqKright(c.g[5], 0, 1, X, 8);
  for (let e = 0; e < 2; e++) dqmul(X, 8 * e, c.g[0], 0, Y, 8 * e);
  for (let e = 0; e < 2; e++) for (let b = 0; b < 2; b++) {
    if (b) { dqKright(Y, 8 * e, 1, t, 0); dqmul(t, 0, c.g[1], 0, Z, 8 * (2 * e + b)); } else dqmul(Y, 8 * e, c.g[1], 0, Z, 8 * (2 * e + b));
  }
  for (let ab = 0; ab < 4; ab++) for (let e = 0; e < 2; e++) {
    if (e) { dqKright(Z, 8 * ab, 1, t, 0); dqmul(t, 0, c.g[2], 0, W, 8 * (2 * ab + e)); } else dqmul(Z, 8 * ab, c.g[2], 0, W, 8 * (2 * ab + e));
  }
  for (let abc = 0; abc < 8; abc++) for (let d = 0; d < 2; d++) {
    if (d) { dqKright(W, 8 * abc, 1, t, 0); dqmul(t, 0, c.g[3], 0, Lv, 0); } else dqmul(W, 8 * abc, c.g[3], 0, Lv, 0);
    for (let j = 0; j < 4; j++) {
      let v = 0, u = 0;
      for (let n = 0; n < 8; n++) { v += N[8 * j + n] * Lv[n]; u += basis[8 * j + n] * Lv[n]; }
      C[16 * j + 2 * abc + d] = v; Bq[16 * j + 2 * abc + d] = u;
    }
  }
  return true;
}

// generated: the Dixon matrix of four trilinear polynomials from the 4 x 4 minors of their 4 x 8 coefficient matrix (the same
// table as cpp/dq_dixon_table.h)
const SUB_USED = Uint8Array.of(0,1,1,1,1,1,1,1,1,0,1,1,1,1,0,1,1,1,1,1,0,1,1,1,1,1,1,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,1,1,1,1,1,1,0,1,1,1,1,1,0,1,1,1,1,0,1,1,1,1,1,1,1,1,0);
const SUB_TOP = Uint8Array.of(0,1,2,7,8,13,0,1,3,7,9,14,0,1,4,7,10,15,0,1,5,7,11,16,0,1,6,7,12,17,0,2,3,8,9,18,0,2,4,8,10,19,0,2,5,8,11,20,0,2,6,8,12,21,0,3,4,9,10,22,0,3,5,9,11,23,0,3,6,9,12,24,0,4,5,10,11,25,0,4,6,10,12,26,0,5,6,11,12,27,1,2,3,13,14,18,1,2,4,13,15,19,1,2,5,13,16,20,1,2,6,13,17,21,1,3,4,14,15,22,1,3,5,14,16,23,1,3,6,14,17,24,1,4,5,15,16,25,1,4,6,15,17,26,1,5,6,16,17,27,2,3,4,18,19,22,2,3,5,18,20,23,2,3,6,18,21,24,2,4,5,19,20,25,2,4,6,19,21,26,2,5,6,20,21,27,3,4,5,22,23,25,3,4,6,22,24,26,3,5,6,23,24,27,4,5,6,25,26,27,7,8,9,13,14,18,7,8,10,13,15,19,7,8,11,13,16,20,7,8,12,13,17,21,7,9,10,14,15,22,7,9,11,14,16,23,7,9,12,14,17,24,7,10,11,15,16,25,7,10,12,15,17,26,7,11,12,16,17,27,8,9,10,18,19,22,8,9,11,18,20,23,8,9,12,18,21,24,8,10,11,19,20,25,8,10,12,19,21,26,8,11,12,20,21,27,9,10,11,22,23,25,9,10,12,22,24,26,9,11,12,23,24,27,10,11,12,25,26,27,13,14,15,18,19,22,13,14,16,18,20,23,13,14,17,18,21,24,13,15,16,19,20,25,13,15,17,19,21,26,13,16,17,20,21,27,14,15,16,22,23,25,14,15,17,22,24,26,14,16,17,23,24,27,15,16,17,25,26,27,18,19,20,22,23,25,18,19,21,22,24,26,18,20,21,23,24,27,19,20,21,25,26,27,22,23,24,25,26,27);
const SUB_BOT = Uint8Array.of(13,8,7,2,1,0,14,9,7,3,1,0,15,10,7,4,1,0,16,11,7,5,1,0,17,12,7,6,1,0,18,9,8,3,2,0,19,10,8,4,2,0,20,11,8,5,2,0,21,12,8,6,2,0,22,10,9,4,3,0,23,11,9,5,3,0,24,12,9,6,3,0,25,11,10,5,4,0,26,12,10,6,4,0,27,12,11,6,5,0,18,14,13,3,2,1,19,15,13,4,2,1,20,16,13,5,2,1,21,17,13,6,2,1,22,15,14,4,3,1,23,16,14,5,3,1,24,17,14,6,3,1,25,16,15,5,4,1,26,17,15,6,4,1,27,17,16,6,5,1,22,19,18,4,3,2,23,20,18,5,3,2,24,21,18,6,3,2,25,20,19,5,4,2,26,21,19,6,4,2,27,21,20,6,5,2,25,23,22,5,4,3,26,24,22,6,4,3,27,24,23,6,5,3,27,26,25,6,5,4,18,14,13,9,8,7,19,15,13,10,8,7,20,16,13,11,8,7,21,17,13,12,8,7,22,15,14,10,9,7,23,16,14,11,9,7,24,17,14,12,9,7,25,16,15,11,10,7,26,17,15,12,10,7,27,17,16,12,11,7,22,19,18,10,9,8,23,20,18,11,9,8,24,21,18,12,9,8,25,20,19,11,10,8,26,21,19,12,10,8,27,21,20,12,11,8,25,23,22,11,10,9,26,24,22,12,10,9,27,24,23,12,11,9,27,26,25,12,11,10,22,19,18,15,14,13,23,20,18,16,14,13,24,21,18,17,14,13,25,20,19,16,15,13,26,21,19,17,15,13,27,21,20,17,16,13,25,23,22,16,15,14,26,24,22,17,15,14,27,24,23,17,16,14,27,26,25,17,16,15,25,23,22,20,19,18,26,24,22,21,19,18,27,24,23,21,20,18,27,26,25,21,20,19,27,26,25,24,23,22);
const NZ_E = Uint8Array.of(0,1,2,2,3,3,4,5,6,6,7,7,8,8,8,8,9,9,9,9,10,10,11,11,12,13,14,14,15,15,16,17,18,19,20,20,21,21,22,23,24,24,25,25,26,26,26,26,27,27,27,27,28,28,29,29,30,31,32,32,33,33,34,35);
const NZ_S = Uint8Array.of(1,15,10,19,21,26,31,33,2,5,16,35,11,12,25,39,23,28,41,46,32,51,34,53,6,36,13,45,43,48,52,54,3,17,22,40,24,56,61,63,4,7,18,37,23,28,41,46,30,44,57,58,62,65,64,67,8,38,29,47,50,59,66,68);
const NZ_V = Int8Array.of(1,-1,-1,1,1,-1,1,-1,1,1,-1,-1,-1,-1,1,1,1,-1,1,-1,1,1,-1,-1,1,-1,-1,1,1,-1,1,-1,1,-1,-1,1,1,-1,1,-1,1,1,-1,-1,-1,-1,1,1,1,1,-1,-1,1,1,-1,-1,1,-1,-1,1,1,-1,1,-1);
// The Dixon matrix of four polynomials that are linear in each of three unknowns, with coefficients C[16 j + 2 p + d] linear in
// the hidden unknown x (d = 0: constant part, 1: the part times x; p = 4a + 2b + c): D(x) = sum D[36 m + ..] x^m, m = 0 .. 4,
// 6 x 6.  Rows: x2^i x3^j (index 3i + j); columns: x1^i x2^j (index 2i + j).  Every entry is a sum of 4 x 4 minors of the 4 x 8
// coefficient matrix; the minors come from the 2 x 2 minors of its rows (0, 1) and (2, 3).
const _dTop = f64(84), _dBot = f64(84), _dPL = f64(350), SGN6 = Float64Array.of(1, -1, 1, 1, -1, 1);
function dixonMatrix(C, D) {
  const top = _dTop, bot = _dBot, PL = _dPL;
  let id = 0;
  for (let p = 0; p < 8; p++) for (let q = p + 1; q < 8; q++, id++)
    for (let h = 0; h < 2; h++) {
      const r0 = 32 * h, r1 = 32 * h + 16, o = h ? bot : top;
      const a0 = C[r0 + 2 * p], a1 = C[r0 + 2 * p + 1], b0 = C[r1 + 2 * q], b1 = C[r1 + 2 * q + 1];
      const c0 = C[r0 + 2 * q], c1 = C[r0 + 2 * q + 1], d0 = C[r1 + 2 * p], d1 = C[r1 + 2 * p + 1];
      o[3 * id] = a0 * b0 - c0 * d0; o[3 * id + 1] = a0 * b1 + a1 * b0 - c0 * d1 - c1 * d0; o[3 * id + 2] = a1 * b1 - c1 * d1;
    }
  for (let u = 0; u < 70; u++) {
    if (!SUB_USED[u]) continue;
    let a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0;
    for (let z = 0; z < 6; z++) {
      const t = 3 * SUB_TOP[6 * u + z], b = 3 * SUB_BOT[6 * u + z], sg = SGN6[z];
      const t0 = top[t], t1 = top[t + 1], t2 = top[t + 2], b0 = bot[b], b1 = bot[b + 1], b2 = bot[b + 2];
      a0 += sg * (t0 * b0); a1 += sg * (t0 * b1 + t1 * b0); a2 += sg * (t0 * b2 + t1 * b1 + t2 * b0);
      a3 += sg * (t1 * b2 + t2 * b1); a4 += sg * (t2 * b2);
    }
    PL[5 * u] = a0; PL[5 * u + 1] = a1; PL[5 * u + 2] = a2; PL[5 * u + 3] = a3; PL[5 * u + 4] = a4;
  }
  D.fill(0);
  for (let z = 0; z < 64; z++) {
    const v = NZ_V[z], p = 5 * NZ_S[z], e = NZ_E[z];
    for (let m = 0; m < 5; m++) D[36 * m + e] += v * PL[p + m];
  }
}
const _i6 = f64(72);
function inverse6(A, Ai) {
  const a = _i6;
  for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) { a[12 * i + j] = A[6 * i + j]; a[12 * i + 6 + j] = i === j ? 1 : 0; }
  for (let c = 0; c < 6; c++) {
    let p = c;
    for (let r = c + 1; r < 6; r++) if (Math.abs(a[12 * r + c]) > Math.abs(a[12 * p + c])) p = r;
    if (Math.abs(a[12 * p + c]) < 1e-300) return false;
    if (p !== c) for (let j = 0; j < 12; j++) { const t = a[12 * p + j]; a[12 * p + j] = a[12 * c + j]; a[12 * c + j] = t; }
    const inv = 1 / a[12 * c + c];
    for (let j = 0; j < 12; j++) a[12 * c + j] *= inv;
    for (let r = 0; r < 6; r++) if (r !== c) { const f = a[12 * r + c]; if (f !== 0) for (let j = 0; j < 12; j++) a[12 * r + j] -= f * a[12 * c + j]; }
  }
  for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) Ai[6 * i + j] = a[12 * i + 6 + j];
  return true;
}
// The real roots of the hidden angle from the Dixon matrix.  The hidden angle is turned by the one of four angles that gives
// the best conditioned leading matrix L; with X[m] = L^-1 D'[m] the roots are the eigenvalues of the companion matrix of
// x^4 + X3 x^3 + X2 x^2 + X1 x + X0.  Its eigenvalues +-i (four times each) belong to no solution; their invariant subspace is
// [y; -y], y in the null space of K = [[E, F], [F, -E]], E = I + X0 - X2, F = X1 - X3 (rank 4).  With an orthonormal basis Yp
// of the rows of K, the companion matrix restricted to the complement [[I, Yp'], [I, -Yp']] / sqrt(2) is 16 x 16.
// Returns the number of roots written to th, or -1 if the matrix is not fit for this target (limit: the condition number of
// L).  st.nreal: the number of eigenvalues that count as real, -1 if one is too close to tell (as in rootsQ4_16).
const BIN5 = [[1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [1, 2, 1, 0, 0], [1, 3, 3, 1, 0], [1, 4, 6, 4, 1]];
const _xL = f64(36), _xLi = f64(36), _xbinv = f64(36), _xX = f64(144), _xDj = f64(36), _xE = f64(36), _xF = f64(36), _xK = f64(144);
const _xyp = f64(48), _xn2 = f64(12), _xA = f64(256), _xSY = f64(48), _xpw = f64(5), _xrot = f64(5);
function dixonRoots16(D, th, limit) {
  const L = _xL, Li = _xLi, binv = _xbinv, X = _xX, Dj = _xDj, E = _xE, F = _xF, K = _xK, yp = _xyp, n2 = _xn2, A = _xA, SY = _xSY, pw = _xpw, rot = _xrot;
  let best = 1e300, bt = 0, delta = 0;
  for (let i = 0; i < 4; i++) {
    const t = Math.tan(DELTAS[i] / 2), mt = -t;
    let nl = 0, ni = 0;
    for (let e = 0; e < 36; e++) L[e] = D[144 + e] + mt * (D[108 + e] + mt * (D[72 + e] + mt * (D[36 + e] + mt * D[e])));
    if (!inverse6(L, Li)) continue;
    for (let j = 0; j < 6; j++) { let v = 0, u = 0; for (let r = 0; r < 6; r++) { v += Math.abs(L[6 * r + j]); u += Math.abs(Li[6 * r + j]); } nl = Math.max(nl, v); ni = Math.max(ni, u); }
    const cn = nl * ni;
    if (cn < best) { best = cn; bt = t; delta = DELTAS[i]; binv.set(Li); }
    if (cn < 1e3) break;
  }
  if (!(best <= limit)) return -1;
  pw[0] = 1; pw[1] = bt; pw[2] = bt * bt; pw[3] = bt * bt * bt; pw[4] = bt * bt * bt * bt;
  for (let j = 0; j < 4; j++) {
    for (let m = 0; m < 5; m++) {
      let c = 0;
      for (let i = 0; i <= m && i <= j; i++) { const l = j - i; if (l > 4 - m) continue; c += BIN5[m][i] * pw[m - i] * BIN5[4 - m][l] * ((l & 1) ? -pw[l] : pw[l]); }
      rot[m] = c;
    }
    for (let e = 0; e < 36; e++) Dj[e] = rot[0] * D[e] + rot[1] * D[36 + e] + rot[2] * D[72 + e] + rot[3] * D[108 + e] + rot[4] * D[144 + e];
    for (let r = 0; r < 6; r++) for (let c = 0; c < 6; c++) { let v = 0; for (let k = 0; k < 6; k++) v += binv[6 * r + k] * Dj[6 * k + c]; X[36 * j + 6 * r + c] = v; }
  }
  for (let e = 0; e < 36; e++) { E[e] = X[e] - X[72 + e]; F[e] = X[36 + e] - X[108 + e]; }
  for (let i = 0; i < 6; i++) E[7 * i] += 1;
  for (let r = 0; r < 6; r++) for (let c = 0; c < 6; c++) { K[12 * r + c] = E[6 * r + c]; K[12 * r + 6 + c] = F[6 * r + c]; K[12 * (6 + r) + c] = F[6 * r + c]; K[12 * (6 + r) + 6 + c] = -E[6 * r + c]; }
  // The independent rows of K, nr of them.  Four in general: the roots +-i then have four eigenvectors each.  Two, or none, on
  // an arm in which the joint between two axes can bring them onto one line: a product of three joint factors then vanishes
  // at +-i for every target, and the roots +-i have five or six eigenvectors each.  The null space of K is taken out as it
  // is, and the matrix that is left is (12 + nr) square.
  let first = 0, size2 = 1, nr = 4;
  for (let e = 0; e < 144; e++) size2 = Math.max(size2, X[e] * X[e]);
  for (let r = 0; r < 12; r++) { let v = 0; for (let c = 0; c < 12; c++) v += K[12 * r + c] * K[12 * r + c]; n2[r] = v; }
  for (let j = 0; j < 4; j++) {
    let p = 0;
    for (let r = 1; r < 12; r++) if (n2[r] > n2[p]) p = r;
    if (j === 0) { first = n2[p]; if (!(first > 1e-16 * size2)) { nr = 0; break; } }  // K vanishes against the matrices it is made of
    if (!(n2[p] > 1e-16 * first)) { nr = j; break; }
    for (let pass = 0; pass < 2; pass++) for (let i = 0; i < j; i++) {
      let d = 0;
      for (let c = 0; c < 12; c++) d += K[12 * p + c] * yp[12 * i + c];
      for (let c = 0; c < 12; c++) K[12 * p + c] -= d * yp[12 * i + c];
    }
    let v = 0;
    for (let c = 0; c < 12; c++) v += K[12 * p + c] * K[12 * p + c];
    if (!(v > 1e-16 * first)) return -1;
    const inv = 1 / Math.sqrt(v);
    for (let c = 0; c < 12; c++) yp[12 * j + c] = K[12 * p + c] * inv;
    n2[p] = 0;
    for (let r = 0; r < 12; r++) if (n2[r] > 0) {
      let d = 0, w = 0;
      for (let c = 0; c < 12; c++) d += K[12 * r + c] * yp[12 * j + c];
      for (let c = 0; c < 12; c++) { K[12 * r + c] -= d * yp[12 * j + c]; w += K[12 * r + c] * K[12 * r + c]; }
      n2[r] = w;
    }
  }
  if (nr === 4) { for (let r = 0; r < 12; r++) if (n2[r] > 1e-16 * first) return -1; }   // more than four independent rows: other roots at +-i
  else if (nr & 1) return -1;                                                        // the rows of K come in pairs
  const n = 12 + nr;                                                                 // the size of the matrix that is left
  A.fill(0);
  for (let i = 0; i < 6; i++) A[n * i + 6 + i] = 1;
  for (let r = 0; r < 6; r++) for (let c = 0; c < 6; c++) {
    A[n * (6 + r) + c] = 0.5 * ((r === c ? 1 : 0) - X[6 * r + c] - X[72 + 6 * r + c]);
    A[n * (6 + r) + 6 + c] = -0.5 * (X[36 + 6 * r + c] + X[108 + 6 * r + c]);
  }
  for (let r = 0; r < 6; r++) for (let j = 0; j < nr; j++) {
    let v = 0;
    for (let c = 0; c < 6; c++) v += E[6 * r + c] * yp[12 * j + c] + F[6 * r + c] * yp[12 * j + 6 + c];
    A[n * (6 + r) + 12 + j] = -0.5 * v;
  }
  for (let j = 0; j < nr; j++) for (let c = 0; c < 6; c++) {
    let a = 0, b = 0;
    for (let r = 0; r < 6; r++) { a += yp[12 * j + 6 + r] * ((r === c ? 1 : 0) + X[6 * r + c] + X[72 + 6 * r + c]); b += yp[12 * j + 6 + r] * (X[36 + 6 * r + c] + X[108 + 6 * r + c]); }
    A[n * (12 + j) + c] = 0.5 * a; A[n * (12 + j) + 6 + c] = 0.5 * b;
  }
  for (let r = 0; r < 6; r++) for (let j = 0; j < nr; j++) {
    SY[4 * r + j] = 2 * yp[12 * j + 6 + r];
    let v = 0;
    for (let c = 0; c < 6; c++) v += (-(r === c ? 1 : 0) + X[6 * r + c] - X[72 + 6 * r + c]) * yp[12 * j + c] + F[6 * r + c] * yp[12 * j + 6 + c];
    SY[4 * (6 + r) + j] = v;
  }
  for (let i = 0; i < nr; i++) for (let j = 0; j < nr; j++) { let v = 0; for (let r = 0; r < 12; r++) v += yp[12 * i + r] * SY[4 * r + j]; A[n * (12 + i) + 12 + j] = 0.5 * v; }
  const wr = _wr, wi = _wi;
  balanc(A, n); elmhes(A, n);
  if (!hqr(A, n, wr, wi)) return -1;
  const slack = 4 * best * Math.sqrt(Number.EPSILON);
  let k = 0, doubt = false;
  for (let i = 0; i < n; i++) {
    const im = 2 * Math.abs(wi[i]) / (1 + wr[i] * wr[i] + wi[i] * wi[i]);
    if (im <= ROOT_TOL) th[k++] = wrap(delta + 2 * Math.atan(wr[i]));
    else if (im <= ROOT_TOL + slack) doubt = true;
  }
  st.nreal = doubt ? -1 : k;
  return sortDistinct(th, k);
}
// What a loop keeps for reading the solutions at the roots of its hidden angle.  The index of C and Bq is 8a + 4b + 2c + d with
// d the hidden joint and a, b, c the three other joints of the left side in their order (alt = 0: the joints 1, 2, 3 of the
// loop and the hidden joint 4; alt = 1: the joints 2, 3, 4 and the hidden joint 1).
const dl = { alt: 0, C: f64(64), Bq: f64(64), Rinv: f64(16), D: f64(180) };
// The solutions at the root th of the hidden angle, read from the Dixon matrix there.  At a solution the row of the monomials
// x2^i x3^j is a left null vector of the matrix and the column of the monomials x1^i x2^j a right one.  At a simple root each
// is unique, and the two give the three angles.  At a root that two solutions share the matrix has rank 4: the null vectors
// of each side span two dimensions, and the two vectors of the form of the monomials in that span are the two solutions (a
// quadratic equation on each side, dixonSplit); a right and a left one belong together if they give the same angle of the
// middle joint and solve the four equations.  The left side of the loop is then known, and its coordinates in the span of
// the right side are lambda (c6 c5, c6 s5, s6 c5, s6 s5): the two eliminated angles.  Nothing is iterated.
// Returns the number of solutions read into q (six angles each, in the order of the joints of the loop): 1 or 2, or 0 if the
// matrix has neither rank at th or what is read does not solve the four equations to 1e-6: the caller then reads this root
// from the eight equations of the set.
const _rU = f64(36), _rrp = new Int32Array(6), _rcp = new Int32Array(6), _rz6 = f64(6), _rt6 = f64(6), _rv = f64(6), _rw = f64(6), _rmon = f64(16);
const _rV = f64(12), _rW = f64(12), _rVs = f64(12), _rWs = f64(12), _rang = f64(8), _rone = f64(6), _rq2 = f64(12);
function ang3(a, b, c) { return 2 * (Math.abs(a) >= Math.abs(c) ? Math.atan2(b, a) : Math.atan2(c, b)); }   // (c^2, c s, s^2) up to a factor -> the angle
// right vector v[o ..]: (1, x1, x1^2) x (1, x2), index 2i + j -> out[k], out[k + 1]: the angles of the first and of the middle joint
function dixonRight(v, o, out, k) {
  const jc = v[o + 1] * v[o + 1] + v[o + 3] * v[o + 3] + v[o + 5] * v[o + 5] > v[o] * v[o] + v[o + 2] * v[o + 2] + v[o + 4] * v[o + 4] ? 1 : 0;
  out[k] = ang3(v[o + jc], v[o + 2 + jc], v[o + 4 + jc]);
  let ir = 0, top = -1;
  for (let i = 0; i < 3; i++) { const n = v[o + 2 * i] * v[o + 2 * i] + v[o + 2 * i + 1] * v[o + 2 * i + 1]; if (n > top) { top = n; ir = i; } }
  out[k + 1] = 2 * Math.atan2(v[o + 2 * ir + 1], v[o + 2 * ir]);
}
// left vector w[o ..]: (1, x2) x (1, x3, x3^2), index 3i + j -> out[k], out[k + 1]: the angles of the middle and of the last joint
function dixonLeft(w, o, out, k) {
  let jl = 0, top = -1;
  for (let j = 0; j < 3; j++) { const n = w[o + j] * w[o + j] + w[o + 3 + j] * w[o + 3 + j]; if (n > top) { top = n; jl = j; } }
  out[k] = 2 * Math.atan2(w[o + 3 + jl], w[o + jl]);
  const il = w[o + 3] * w[o + 3] + w[o + 4] * w[o + 4] + w[o + 5] * w[o + 5] > w[o] * w[o] + w[o + 1] * w[o + 1] + w[o + 2] * w[o + 2] ? 1 : 0;
  out[k + 1] = ang3(w[o + 3 * il], w[o + 3 * il + 1], w[o + 3 * il + 2]);
}
// The three angles solve the four equations: the eliminated pair, and the six angles into q[o ..].
function dixonFinish(lp, th, ch2, sh, qa, qb, qc, q, o) {
  const mon = _rmon;
  const ua0 = Math.cos(qa / 2), ua1 = Math.sin(qa / 2), ub0 = Math.cos(qb / 2), ub1 = Math.sin(qb / 2), uc0 = Math.cos(qc / 2), uc1 = Math.sin(qc / 2);
  for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) {
    const ab = (a ? ua1 : ua0) * (b ? ub1 : ub0);
    for (let c = 0; c < 2; c++) { const abc = ab * (c ? uc1 : uc0); mon[8 * a + 4 * b + 2 * c] = abc * ch2; mon[8 * a + 4 * b + 2 * c + 1] = abc * sh; }
  }
  let res = 0, y0 = 0, y1 = 0, y2 = 0, y3 = 0;
  for (let j = 0; j < 4; j++) {
    let r = 0, u = 0;
    for (let n = 0; n < 16; n++) { r += lp.C[16 * j + n] * mon[n]; u += lp.Bq[16 * j + n] * mon[n]; }
    res = Math.max(res, Math.abs(r));
    if (j === 0) y0 = u; else if (j === 1) y1 = u; else if (j === 2) y2 = u; else y3 = u;
  }
  if (!(res < 1e-6)) return false;
  const R = lp.Rinv;
  const m0 = R[0] * y0 + R[1] * y1 + R[2] * y2 + R[3] * y3, m1 = R[4] * y0 + R[5] * y1 + R[6] * y2 + R[7] * y3;
  const m2 = R[8] * y0 + R[9] * y1 + R[10] * y2 + R[11] * y3, m3 = R[12] * y0 + R[13] * y1 + R[14] * y2 + R[15] * y3;
  const mm = m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3;
  if (!(Math.abs(m0 * m3 - m1 * m2) < 1e-4 * mm)) return false;                      // (c6, s6) x (c5, s5), index 2e + f
  const col0 = m0 * m0 + m2 * m2 >= m1 * m1 + m3 * m3, row0 = m0 * m0 + m1 * m1 >= m2 * m2 + m3 * m3;
  const q6 = 2 * Math.atan2(col0 ? m2 : m3, col0 ? m0 : m1), q5 = 2 * Math.atan2(row0 ? m1 : m3, row0 ? m0 : m2);
  if (lp.alt) { q[o] = th; q[o + 1] = qa; q[o + 2] = qb; q[o + 3] = qc; } else { q[o] = qa; q[o + 1] = qb; q[o + 2] = qc; q[o + 3] = th; }
  q[o + 4] = q5; q[o + 5] = q6;
  return true;
}
// The two vectors a p + b r that are products, in the span of the unit vectors p = x[po ..] and r = x[ro ..]; out receives the
// two (six entries each).  The entry (i, j) of the array of a vector, i the index in the factor of length three and j in the
// factor of length two, is at ls * i + ss * j.  For a product the 2 x 2 minors of the array vanish, and so does
// x1j^2 - x0j x2j  (the factor of length three is (c^2, c s, s^2)): quadratics in (a, b) with the same two roots; the one
// with the largest coefficients is solved.  False if there are no two separate products.
const _IK = [0, 1, 0, 2, 1, 2];
function dixonSplit(x, po, ro, ls, ss, out) {
  let A = 0, B = 0, C = 0, size = 0;
  for (let c = 0; c < 5; c++) {
    let a, b, d;
    if (c < 3) {
      const i = ls * _IK[2 * c], k = ls * _IK[2 * c + 1];
      a = x[po + i] * x[po + k + ss] - x[po + i + ss] * x[po + k]; d = x[ro + i] * x[ro + k + ss] - x[ro + i + ss] * x[ro + k];
      b = x[po + i] * x[ro + k + ss] + x[ro + i] * x[po + k + ss] - x[po + i + ss] * x[ro + k] - x[ro + i + ss] * x[po + k];
    } else {
      const j = ss * (c - 3);
      a = x[po + ls + j] * x[po + ls + j] - x[po + j] * x[po + 2 * ls + j]; d = x[ro + ls + j] * x[ro + ls + j] - x[ro + j] * x[ro + 2 * ls + j];
      b = 2 * x[po + ls + j] * x[ro + ls + j] - x[po + j] * x[ro + 2 * ls + j] - x[ro + j] * x[po + 2 * ls + j];
    }
    const sz = Math.max(Math.abs(a), Math.abs(b), Math.abs(d));
    if (sz > size) { size = sz; A = a; B = b; C = d; }
  }
  const disc = B * B - 4 * A * C;
  if (!(size > 1e-8) || !(disc > 1e-10 * size * size)) return false;              // no two separate products
  const w = -0.5 * (B + (B >= 0 ? Math.sqrt(disc) : -Math.sqrt(disc)));
  for (let k = 0; k < 6; k++) { out[k] = w * x[po + k] + A * x[ro + k]; out[6 + k] = C * x[po + k] + w * x[ro + k]; }
  for (let n = 0; n < 2; n++) {                                                   // each is a product by every one of the conditions
    const o = 6 * n; let xx = 0, worst = 0;
    for (let k = 0; k < 6; k++) xx += out[o + k] * out[o + k];
    for (let c = 0; c < 3; c++) {
      const i = ls * _IK[2 * c], k = ls * _IK[2 * c + 1];
      worst = Math.max(worst, Math.abs(out[o + i] * out[o + k + ss] - out[o + i + ss] * out[o + k]));
    }
    for (let j = 0; j <= ss; j += ss) worst = Math.max(worst, Math.abs(out[o + ls + j] * out[o + ls + j] - out[o + j] * out[o + 2 * ls + j]));
    if (!(worst < 1e-6 * xx)) return false;
  }
  return true;
}
function dixonRead(lp, th, q) {
  const U = _rU, rp = _rrp, cp = _rcp, z = _rz6, t = _rt6, v = _rv, w = _rw, D = lp.D, A = _rang;
  const ch2 = Math.cos(th / 2), sh = Math.sin(th / 2);
  const w0 = ch2 * ch2 * ch2 * ch2, w1 = ch2 * ch2 * ch2 * sh, w2 = ch2 * ch2 * sh * sh, w3 = ch2 * sh * sh * sh, w4 = sh * sh * sh * sh;
  for (let e = 0; e < 36; e++) U[e] = w0 * D[e] + w1 * D[36 + e] + w2 * D[72 + e] + w3 * D[108 + e] + w4 * D[144 + e];
  for (let i = 0; i < 6; i++) { rp[i] = i; cp[i] = i; }
  let piv0 = 0, piv4 = 0;
  for (let k = 0; k < 5; k++) {                                                      // elimination with complete pivoting, the factors kept
    let pi = k, pj = k, big = 0;
    for (let i = k; i < 6; i++) for (let j = k; j < 6; j++) if (Math.abs(U[6 * i + j]) > big) { big = Math.abs(U[6 * i + j]); pi = i; pj = j; }
    if (k === 0) piv0 = big;
    if (k === 4) { piv4 = big; if (!(big > 1e-9 * piv0)) break; }                      // rank 4 at most: the last step is left out
    if (!(big > 1e-9 * piv0) || piv0 === 0) return 0;
    if (pi !== k) { for (let j = 0; j < 6; j++) { const x = U[6 * k + j]; U[6 * k + j] = U[6 * pi + j]; U[6 * pi + j] = x; } const x = rp[k]; rp[k] = rp[pi]; rp[pi] = x; }
    if (pj !== k) { for (let i = 0; i < 6; i++) { const x = U[6 * i + k]; U[6 * i + k] = U[6 * i + pj]; U[6 * i + pj] = x; } const x = cp[k]; cp[k] = cp[pj]; cp[pj] = x; }
    for (let i = k + 1; i < 6; i++) { const f = U[6 * i + k] / U[6 * k + k]; U[6 * i + k] = f; for (let j = k + 1; j < 6; j++) U[6 * i + j] -= f * U[6 * k + j]; }
  }
  const simple = piv4 > 1e-9 * piv0 && Math.abs(U[35]) < 1e-4 * Math.abs(U[28]);
  if (!simple && !(piv4 < 1e-4 * Math.abs(U[21]))) return 0;                          // neither rank 5 nor rank 4
  if (simple) {
    z[5] = 1; t[5] = 1;
    for (let k = 4; k >= 0; k--) {
      let a = 0, b = 0;
      for (let j = k + 1; j < 6; j++) { a += U[6 * k + j] * z[j]; b += U[6 * j + k] * t[j]; }
      z[k] = -a / U[6 * k + k]; t[k] = -b;
    }
    for (let k = 0; k < 6; k++) { v[cp[k]] = z[k]; w[rp[k]] = t[k]; }
    dixonRight(v, 0, A, 0); dixonLeft(w, 0, A, 2);
    if (!(Math.abs(wrap(A[2] - A[1])) < 1e-3)) return 0;
    return dixonFinish(lp, th, ch2, sh, A[0], A[2], A[3], q, 0) ? 1 : 0;
  }
  // Rank 4: two null vectors on each side, from the four steps of the elimination that were made.
  const V = _rV, W = _rW, Vs = _rVs, Ws = _rWs, one = _rone;
  for (let f = 0; f < 2; f++) {
    z[4] = t[4] = f === 0 ? 1 : 0; z[5] = t[5] = f === 1 ? 1 : 0;
    for (let k = 3; k >= 0; k--) {
      let a = 0, b = 0;
      for (let j = k + 1; j < 6; j++) { a += U[6 * k + j] * z[j]; b += U[6 * j + k] * t[j]; }
      z[k] = -a / U[6 * k + k]; t[k] = -b;
    }
    let nv = 0, nw = 0;
    for (let k = 0; k < 6; k++) { nv += z[k] * z[k]; nw += t[k] * t[k]; }
    nv = 1 / Math.sqrt(nv); nw = 1 / Math.sqrt(nw);
    for (let k = 0; k < 6; k++) { V[6 * f + cp[k]] = z[k] * nv; W[6 * f + rp[k]] = t[k] * nw; }
  }
  if (!dixonSplit(V, 0, 6, 2, 1, Vs) || !dixonSplit(W, 0, 6, 1, 3, Ws)) return 0;
  for (let n = 0; n < 2; n++) { dixonRight(Vs, 6 * n, A, 2 * n); dixonLeft(Ws, 6 * n, A, 4 + 2 * n); }   // (qa, qb right), (qb, qc)
  let n = 0;
  for (let r = 0; r < 2; r++) for (let l = 0; l < 2; l++) {
    if (!(Math.abs(wrap(A[4 + 2 * l] - A[2 * r + 1])) < 1e-3) || !dixonFinish(lp, th, ch2, sh, A[2 * r], A[4 + 2 * l], A[5 + 2 * l], one, 0)) continue;
    if (n === 2) return 0;                                                            // more than two: the pairs are not told apart
    for (let k = 0; k < 6; k++) q[6 * n + k] = one[k];
    n++;
  }
  return n === 2 ? 2 : 0;
}
// How far three neighbouring joints are from a group in which the middle joint can bring the axes of the two outer joints onto
// one line (0 if it can; such a posture is singular).  ga: the link between the first two joints, gb: the link between the
// last two.  With i the imaginary unit, a joint at tan(q / 2) = +-i is the factor 1 +- i k, and (1 + i k)(1 - i k) = 0.  The
// product  (1 + i k) ga e gb (1 + s i k),  e = 1 or k, s = -1 for the same direction of the two axes and +1 for opposite
// directions, is  X - s k X k + i (k X + s X k)  with X = ga e gb.  It vanishes for a real angle of the middle joint if its
// values for e = 1 and e = k are dependent over the reals: the measure is the smaller singular value of these two vectors of
// 16 numbers.  Where it vanishes the whole left side of a loop vanishes for every target: a root that belongs to no solution.
const _fmX = f64(16), _fmT = f64(8), _fmKx = f64(8), _fmXk = f64(8), _fmKxk = f64(8), _fmP = f64(32);
function foldMeasure(ga, gb) {
  const X = _fmX, t = _fmT, kx = _fmKx, xk = _fmXk, kxk = _fmKxk, P = _fmP;
  dqmul(ga, 0, gb, 0, X, 0); dqKright(ga, 0, 1, t, 0); dqmul(t, 0, gb, 0, X, 8);
  let best = 1e300;
  for (let s = -1; s <= 1; s += 2) {
    for (let e = 0; e < 2; e++) {
      dqKleft(X, 8 * e, 1, kx, 0); dqKright(X, 8 * e, 1, xk, 0); dqKright(kx, 0, 1, kxk, 0);
      for (let c = 0; c < 8; c++) { P[16 * e + c] = X[8 * e + c] - s * kxk[c]; P[16 * e + 8 + c] = kx[c] + s * xk[c]; }
    }
    let uu = 0, vv = 0, uv = 0;
    for (let c = 0; c < 16; c++) { uu += P[c] * P[c]; vv += P[16 + c] * P[16 + c]; uv += P[c] * P[16 + c]; }
    best = Math.min(best, Math.sqrt(Math.max(0.5 * ((uu + vv) - Math.sqrt((uu - vv) * (uu - vv) + 4 * uv * uv)), 0)));
  }
  return best;
}
// Whether the pair of joints p + 1, p + 2 can be eliminated by a Dixon loop: its axes are skew and far enough from coplanar.
// For the five pairs of the arm this is the mutual moment found when the links were set.  The pair p = 5, joints 6 and 1, is
// joined by the target: cls is the class of the target, 0 for skew axes, and 4 if they are skew but closer to coplanar than
// FIT_MIN.
function pairSkew(rb, p, cls) { return p === 5 ? cls === 0 : rb._pairMu[p] >= FIT_MIN; }
// The hidden joint of set j is the fourth joint of the loop that starts as the set does (alt = 0) and the first joint of the
// loop that starts three joints later (alt = 1).  Each of the two loops eliminates its last two joints.  A Dixon matrix is
// singular for every angle if that pair is coplanar or the three unknown joints of the loop (the left joints other than the
// hidden one) are a special group, and it is badly conditioned near these cases.  The three unknown joints start at the joint
// g + 1; if the target does not enter this group (g <= 3), it must be far enough from special.  The same holds if the middle
// one of the three unknown joints can bring the axes of the two others onto one line (_foldTau).
function dixonUsable(rb, j, alt, cls) {
  const g = alt ? (j + 4) % 6 : j;
  return pairSkew(rb, ((alt ? j + 3 : j) + 4) % 6, cls) && (g > 3 || (rb._groupTau[g] >= FIT_MIN && rb._foldTau[g] >= FIT_MIN));
}
// Whether the hidden angle of set j can come from a Dixon matrix.
function dixonPossible(rb, j, cls) { return dixonUsable(rb, j, 0, cls) || dixonUsable(rb, j, 1, cls); }
// The roots of the hidden angle of set j (joint j + 4, counted from 1) by the Dixon matrix of one of its two loops, written to
// th, and in dl what the loop keeps for reading the solutions.  ch must hold the chain of set j.  Returns -1 if no loop can be
// used or the matrix is not fit for this target; the caller then solves the 16 x 16 problem of the eight equations.
const _dC = f64(64), _dBq = f64(64);
function dixonSetRoots(rb, T, j, cls, th) {
  for (let alt = 0; alt < 2; alt++) {
    if (!dixonUsable(rb, j, alt, cls)) continue;
    let c = ch;
    if (alt) { makeChain(rb, (j + 3) % 6, T, chx); c = chx; }
    if (!pairEquations(c, _dC, _dBq, dl.Rinv)) continue;
    if (alt) {                                                                       // the hidden joint first: index 8b + 4c + 2d + a
      for (let jj = 0; jj < 4; jj++) for (let m = 0; m < 16; m++) { const to = 16 * jj + (((m & 7) << 1) | (m >> 3)); dl.C[to] = _dC[16 * jj + m]; dl.Bq[to] = _dBq[16 * jj + m]; }
    } else { dl.C.set(_dC); dl.Bq.set(_dBq); }
    dl.alt = alt;
    dixonMatrix(dl.C, dl.D);
    const n = dixonRoots16(dl.D, th, DIXON_LIMIT);
    if (n >= 0) return n;
  }
  return -1;
}
// The class of a target: the axis of joint 6, which the target fixes, against the axis of joint 1.  0: skew, 1: the axes meet,
// 2: parallel, 3: on one line.  st.mu: their mutual moment, distance times the sine of their angle (lengths in units of the arm).
const _tcA = f64(16), _tcB = f64(16), _tcG = f64(16);
function targetClass(rb, T) {
  const G = _tcG;
  invRigid(T, _tcA); mul44(rb._Fu[5], _tcA, _tcB); mul44(_tcB, rb._Bu, G);          // from the frame of joint 6 to that of joint 1
  const cx = -G[6], cy = G[2], c2 = cx * cx + cy * cy;
  st.mu = 0;
  if (c2 < 1e-18) return G[3] * G[3] + G[7] * G[7] < 1e-18 ? 3 : 2;
  const d = cx * G[3] + cy * G[7], len = Math.sqrt(G[3] * G[3] + G[7] * G[7] + G[11] * G[11]);
  st.mu = Math.abs(d);
  return Math.abs(d) < 1e-9 * Math.max(1, len) ? 1 : 0;
}
// The sets in the order in which they are tried for a target of class cls: first those whose hidden angle can come from a Dixon
// matrix (if dixon is set), then the others, each part in the order KORDER.  Among the sets with a Dixon loop, those whose hidden
// joint is an outer joint of every group whose middle joint can bring its outer axes onto one line come first (_foldOk): the
// root that belongs to no solution then lies at +-i and is taken out with the others; with another hidden joint it is a root
// of the hidden angle that the count cannot certify.
function setOrder(rb, cls, dixon, ord) {
  let n = 0;
  for (let pass = 0; pass < 3; pass++)
    for (let i = 0; i < 6; i++) {
      const k = KORDER[i], rank = dixon && dixonPossible(rb, k, cls) ? (rb._foldOk[k] ? 0 : 1) : 2;
      if (rank === pass) ord[n++] = k;
    }
}

// ---------------------------------------------------------------- all solutions for one target
const _th4 = f64(24), _t3 = f64(MAXSOL + 1), _t5 = f64(MAXSOL + 1), _cand = f64(MAXC * 6), _q = f64(6);
const _rs = f64(MAXOUT);                                               // pose residual of each solution kept
const _fl = new Uint8Array(MAXOUT);                                    // whether the pose is flat around it
const _wf = new Uint8Array(MAXOUT), _wf2 = new Uint8Array(MAXOUT);     // whether the pose is weakly determined at it
const _set = f64(MAXOUT * 6);                                          // solutions of one set of retained joints
const _pool = f64(MAXOUT * 6), _pw = new Uint8Array(MAXOUT);           // solutions of the sets tried before the certified one
const _fb = new Int32Array(6), _order = new Int32Array(6), _ord = new Int32Array(6), _settleMargins = f64(MAXOUT);
// A set of retained joints qualifies unless it has failed twice or more and in more than one eighth of its counted tries.  A
// set that was never tried qualifies.
function qualifies(rb, k) { const f = rb.nf[k], n = f + rb.np[k]; return !(f >= 2 && f * 8 > n); }
// The set that is solved first: the first one in the order ord (see setOrder) that qualifies.  If none does: the one with the
// smallest share of failures, provided that share is below one half; otherwise none (-1): no set is preferred, and all six
// are tried in their order.  In the case that no set qualifies the counts are cleared now and then (solving), so that the
// sets are looked at again.
function firstSet(rb, solving, ord = KORDER) {
  let best = -1, share = 0.5;
  for (let i = 0; i < 6; i++) {
    const k = ord[i];
    if (qualifies(rb, k)) return k;
    const f = rb.nf[k] / (rb.nf[k] + rb.np[k]);
    if (f < share) { share = f; best = k; }
  }
  if (solving && ++rb.stale > 4096) { rb.np.fill(0); rb.nf.fill(0); rb.stale = 0; }
  return best;
}
// what a solve has seen of set k: counted, and old counts fade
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
// The solutions of the set kk of retained joints from the n4 roots in _th4 (chain and equations in ch and wk): the two other
// retained angles at each root, the three remaining joints, refinement, check of the pose, and removal of duplicates.
// Qout receives the solutions in no fixed order, weak whether the pose is weakly determined at each (see polish).  Returns
// their number; st.candidates is the number of candidates, st.cont tells a singular Jacobian or an undetermined angle.
// dixon: the roots came from the Dixon matrix of the loop in dl.  At each root the other angles are then read from the null
// vectors of that matrix (dixonRead: one solution, or two that share the root); a root at which this does not apply is read
// from the eight equations of the set, which are built only then (st.built).
function recover(rb, T, kk, n4, Qout, weak, dixon = false) {
  const th4 = _th4, t3 = _t3, t5 = _t5, cand = _cand, q = _q, rs = _rs;
  let nc = 0, ns = 0;
  st.cont = false;
  for (let i = 0; i < n4; i++) {
    if (dixon) {
      const nr = nc + 2 <= MAXC ? dixonRead(dl, th4[i], _rq2) : 0;
      for (let r = 0; r < nr; r++, nc++) {
        const o = 6 * nc, s = 6 * r;                                    // the order of the joints of the set
        if (dl.alt) for (let j = 0; j < 6; j++) cand[o + (j + 3) % 6] = _rq2[s + j]; else for (let j = 0; j < 6; j++) cand[o + j] = _rq2[s + j];
      }
      if (nr) continue;
      if (!st.built) { equations(rb, ch, wk); wk.path = 16; st.built = true; }
    }
    let k = fastLinear(wk, th4[i], t3, t5);
    if (!st.sure) k += rootsQ3Q5(wk, th4[i], t3, t5, k);
    for (let j = 0; j < k; j++) nc = complete(ch, wk.W, t3[j], th4[i], t5[j], cand, nc);
  }
  for (let i = 0; i < nc; i++) {
    for (let j = 0; j < 6; j++) q[(kk + j) % 6] = cand[i * 6 + j];    // back to the original numbering of the joints
    const res = polish(rb, T, q);
    if (!(res < rb.tol)) continue;                                    // not converged on the target: no solution
    if (st.jcond > 1e14) st.cont = true;                              // a solution with a singular Jacobian: the target is not regular
    const flat = st.flat ? 1 : 0, weakly = st.jcond > 1e8 ? 1 : 0;
    for (let j = 0; j < 6; j++) q[j] = wrap(q[j]);
    let same = -1;                                                    // a solution already kept that is closer than 1e-5 rad,
    for (let s = 0; s < ns && same < 0; s++) {                        // or than 1e-3 rad if the pose is flat around both
      let d2 = 0;
      for (let j = 0; j < 6; j++) { const d = wrap(q[j] - Qout[s * 6 + j]); d2 += d * d; }
      if (d2 < 1e-10 || (flat && _fl[s] && d2 < 1e-6)) same = s;
    }
    if (same >= 0) {                                                  // the more accurate of the two
      if (res < rs[same]) { for (let j = 0; j < 6; j++) Qout[same * 6 + j] = q[j]; rs[same] = res; _fl[same] = flat; weak[same] = weakly; }
    } else if (ns < MAXOUT) { for (let j = 0; j < 6; j++) Qout[ns * 6 + j] = q[j]; rs[ns] = res; _fl[ns] = flat; weak[ns] = weakly; ns++; }
  }
  st.candidates = nc;
  return ns;
}
// The rows of Q2 (n2 rows, weak flags w2) that Qout (ns rows, weak flags weak) does not have are appended to Qout.  A row is
// new if no row lies within 1e-5 rad of it, or within 1e-3 rad when the pose is weakly determined at the row (see polish):
// such a row is accurate to less than 1e-5 rad.  Returns the new number of rows; st.added tells whether a row was appended.
function mergeRows(Qout, weak, ns, Q2, w2, n2) {
  st.added = false;
  for (let i = 0; i < n2 && ns < MAXOUT; i++) {
    const radius2 = w2[i] ? 1e-6 : 1e-10;
    let found = false;
    for (let s = 0; s < ns && !found; s++) {
      let d2 = 0;
      for (let j = 0; j < 6; j++) { const d = wrap(Q2[i * 6 + j] - Qout[s * 6 + j]); d2 += d * d; }
      found = d2 < radius2;
    }
    if (!found) { for (let j = 0; j < 6; j++) Qout[ns * 6 + j] = Q2[i * 6 + j]; weak[ns] = w2[i]; ns++; st.added = true; }
  }
  return ns;
}
// The 24 x 24 path of a target: the problem of the set that is the best conditioned, which is the first good one in the order:
// the sets that qualify, then the others.  failed16: the set whose 16 x 16 try has just failed for this target and is not
// counted (-1: none); it stands in the order where it would stand with that failure counted.  Returns the number of roots, which
// are in _th4; ch and wk are those of the set used, st.kept is that set, and st.regular is false if the problems of all six
// sets fail.
function fallback24(rb, T, failed16) {
  const th4 = _th4, fb = _fb;
  let nf = 0, n4 = 0, kk = 0, reg = false;
  for (let pass = 0; pass < 2; pass++)
    for (let i = 0; i < 6; i++) {
      const k = KORDER[i];
      if ((k === failed16 ? qualifiesAfterFailure(rb, k) : qualifies(rb, k)) === (pass === 0)) fb[nf++] = k;
    }
  let bestc = Infinity, bi = 0, lasti = 0;
  for (let i = 0; i < nf; i++) {
    kk = fb[i]; makeChain(rb, kk, T, ch); equations(rb, ch, wk); wk.path = 24; n4 = rootsQ4_24(wk, th4); reg = st.regular; lasti = i;
    if (st.cond < bestc) { bestc = st.cond; bi = i; }
    if (st.cond < 1e7) break;
  }
  if (bi !== lasti) {                                                 // the best one was not the last one computed
    kk = fb[bi]; makeChain(rb, kk, T, ch); equations(rb, ch, wk); wk.path = 24; n4 = rootsQ4_24(wk, th4); reg = st.regular;
  }
  st.kept = kk; st.regular = reg;
  return n4;
}
// ---------------------------------------------------------------- paired solutions (path 8)
// For x = (c2,s2) tensor (c3,s3) tensor (c4,s4) in half angles, G x = F1 z2 F2 z3 F3 z4.
// Look for G (A2 tensor A3 tensor A4) = +/- k G with orthogonal 2 x 2 factors. Then q1 + pi
// and qj' = sign[j] qj + offset[j] (j = 2..4) give a second solution with the same q5,q6.
// The test is on all 64 coefficients, including the translation part, before any target is given.
function halfTurnMap(g) {
  const G = f64(64), X = f64(128), a = f64(8), h = f64(8);
  for (let j = 0; j < 8; j++) {
    a.set(g[0]);
    for (let k = 0; k < 3; k++) {
      if (j & (4 >> k)) dqKright(a, 0, 1, a, 0);
      if (k < 2) dqmul(a, 0, g[k + 1], 0, a, 0);
    }
    dqKleft(a, 0, 1, h, 0);
    for (let i = 0; i < 8; i++) { G[i * 8 + j] = a[i]; X[i * 16 + j] = h[i]; }
    X[j * 16 + 8 + j] = 1;
  }
  if (!(solveCond(G.slice(), 8, X, 8) < 1e8)) return null;
  // A 2 x 2 slice through the largest entry of G^-1 k G gives each factor up to scale.
  let best = 0, row = 0, col = 0;
  for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) {
    const t = Math.abs(X[i * 16 + j]);
    if (t > best) { best = t; row = i; col = j; }
  }
  const A = f64(12), offset = f64(3), sign = f64(3);
  for (let k = 0; k < 3; k++) {
    const bit = 4 >> k, i = row & ~bit, j = col & ~bit, p = 16 * i + j;
    let x = X[p], y = X[p + 16 * bit];
    const len = Math.sqrt(x * x + y * y);
    if (!(len > 1e-10)) return null;
    const s = x * X[p + 17 * bit] - y * X[p + bit] < 0 ? -1 : 1;
    x /= len; y /= len;
    A[4 * k] = x; A[4 * k + 1] = -s * y; A[4 * k + 2] = y; A[4 * k + 3] = s * x;
    sign[k] = s; offset[k] = wrap(2 * Math.atan2(y, x));
  }
  let ep = 0, em = 0;
  for (let j = 0; j < 8; j++) {
    for (let k = 0; k < 8; k++) {
      a[k] = G[8 * k + j];
      X[k] = A[2 * (k >> 2) + (j >> 2)] * A[4 + (k & 2) + ((j >> 1) & 1)] * A[8 + 2 * (k & 1) + (j & 1)];
    }
    dqKleft(a, 0, 1, h, 0);
    for (let i = 0; i < 8; i++) {
      let u = 0;
      for (let k = 0; k < 8; k++) u += G[8 * i + k] * X[k];
      ep = Math.max(ep, Math.abs(u - h[i])); em = Math.max(em, Math.abs(u + h[i]));
    }
  }
  return Math.min(ep, em) < 128 * Number.EPSILON ? { offset, sign } : null;
}

// For set k = 2, group the columns of each equation a + b cos(q1) + c sin(q1) as [b c | a].
// Pivot first on [b c] to recover two equations independent of q1. Every a must be in their span,
// which leaves six homogeneous equations in cos(q1), sin(q1).
const _octRows = f64(27 * MAXR), _octEven = f64(18);
function splitOctic(w) {
  if (w.n < 8) return false;
  const A = _octRows, R = w.R, E = _octEven;
  for (let i = 0; i < w.n * 27; i += 27) for (let j = 0; j < 9; j++) {
    A[i + 2 * j] = R[i + 3 * j + 1]; A[i + 2 * j + 1] = R[i + 3 * j + 2]; A[i + 18 + j] = R[i + 3 * j];
  }
  for (let k = 0; k < 8; k++) {
    const start = k < 6 ? 0 : 18, end = k < 6 ? 18 : 27, p = 27 * k;
    let norm = 0, pivot = 0;
    for (let i = p; i < 27 * w.n; i += 27) {
      let t = 0;
      for (let j = start; j < end; j++) t += A[i + j] * A[i + j];
      if (t > norm) { norm = t; pivot = i; }
    }
    if (!(norm > 1e-16)) return false;
    const scale = 1 / Math.sqrt(norm);
    for (let j = start; j < 27; j++) {
      const t = A[p + j]; A[p + j] = A[pivot + j]; A[pivot + j] = t; A[p + j] *= scale;
    }
    for (let i = p + 27; i < 27 * w.n; i += 27) {
      let dot = 0;
      for (let j = start; j < end; j++) dot += A[i + j] * A[p + j];
      for (let j = start; j < 27; j++) A[i + j] -= dot * A[p + j];
      if (k === 5) {
        let tail = 0;
        for (let j = 0; j < 18; j++) tail += A[i + j] * A[i + j];
        if (!(tail < 1e-24)) return false;
      }
    }
    if (k >= 6) for (let j = 0; j < 9; j++) E[(k - 6) * 9 + j] = A[p + 18 + j];
  }
  for (let i = 0; i < 27 * w.n; i += 27) {
    let a = 0, b = 0, err = 0;
    for (let j = 0; j < 9; j++) { a += E[j] * R[i + 3 * j]; b += E[9 + j] * R[i + 3 * j]; }
    for (let j = 0; j < 9; j++) { const t = R[i + 3 * j] - a * E[j] - b * E[9 + j]; err += t * t; }
    if (!(err < 1e-23)) return false;
  }
  return true;
}

// At a given q6, the two rows u0, u1 annihilate (1, cos q5, sin q5). Their cross product
// v satisfies v0^2 - v1^2 - v2^2 = 0, of degree at most eight in the tangent of the half angle.
const _octU = f64(6), _octV = f64(3), _octCos = f64(16), _octSin = f64(16);
for (let i = 0; i < 16; i++) { _octCos[i] = Math.cos(PI * i / 8); _octSin[i] = Math.sin(PI * i / 8); }
function octicCross(c, s) {
  const E = _octEven, u = _octU, v = _octV;
  for (let i = 0; i < 6; i++) u[i] = E[3 * i] + c * E[3 * i + 1] + s * E[3 * i + 2];
  v[0] = u[1] * u[5] - u[2] * u[4]; v[1] = u[2] * u[3] - u[0] * u[5]; v[2] = u[0] * u[4] - u[1] * u[3];
}

const _octQ = f64(18), _octW = f64(15), _octP = f64(9), _octH = f64(64), _octRad = f64(8);
function octicRoots(th) {
  const E = _octEven, v = _octV, Q = _octQ, W = _octW, P = _octP, H = _octH;
  let best = 0, pole = 0;
  for (let i = 0; i < 16; i++) {
    octicCross(_octCos[i], _octSin[i]);
    const score = Math.abs(v[0] * v[0] - v[1] * v[1] - v[2] * v[2]);
    if (score > best) { best = score; pole = i; }
  }
  if (!(best > 1e-16)) return -1;
  const shift = PI * pole / 8 - PI, c = -_octCos[pole], s = -_octSin[pole];
  for (let i = 0; i < 18; i += 3) {
    const a = c * E[i + 1] + s * E[i + 2];
    Q[i] = E[i] + a; Q[i + 1] = 2 * (c * E[i + 2] - s * E[i + 1]); Q[i + 2] = E[i] - a;
  }
  W.fill(0); P.fill(0);
  for (let k = 0; k < 3; k++) {
    const f = 3 * ((k + 1) % 3), g = 3 * ((k + 2) % 3);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++)
      W[5 * k + i + j] += Q[f + i] * Q[9 + g + j] - Q[g + i] * Q[9 + f + j];
  }
  for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++)
    P[i + j] += W[i] * W[j] - W[5 + i] * W[5 + j] - W[10 + i] * W[10 + j];
  if (!(Math.abs(P[8]) > 0)) return -1;
  H.fill(0);
  for (let j = 0; j < 8; j++) { H[j] = -P[7 - j] / P[8]; if (j) H[9 * j - 1] = 1; }
  balanc(H, 8);
  if (!hqr(H, 8, _wr, _wi)) return -1;
  // With distinct trial roots zj the polynomial is the characteristic polynomial, up to scale,
  // of diag(z) - w 1^T, wj = P(zj) / (P8 product_{k != j}(zj-zk)). Gershgorin disks about zj
  // of radius 8 |wj| must be disjoint. Add an allowance for evaluating P in floating point.
  let n = 0;
  for (let j = 0; j < 8; j++) {
    const x = _wr[j], y = _wi[j], absz = Math.sqrt(x * x + y * y);
    let a = P[8], b = 0, den = a * a, size = Math.abs(a);
    for (let k = 7; k >= 0; k--) {
      const u = a * x - b * y + P[k]; b = a * y + b * x; a = u; size = size * absz + Math.abs(P[k]);
      if (k !== j) { const dx = x - _wr[k], dy = y - _wi[k]; den *= dx * dx + dy * dy; }
    }
    if (!(den > 0 && Number.isFinite(den))) return -1;
    const radius = 8 * (Math.sqrt(a * a + b * b) + 64 * Number.EPSILON * size) / Math.sqrt(den);
    if (!Number.isFinite(radius)) return -1;
    _octRad[j] = radius;
    if (y !== 0) {
      if (Math.abs(y) <= radius || 2 * Math.abs(y) <= ROOT_TOL * (1 + x * x + y * y)) return -1;
    } else th[n++] = wrap(shift + 2 * Math.atan(x));
    for (let k = 0; k < j; k++) {
      const dx = x - _wr[k], dy = y - _wi[k], sum = radius + _octRad[k];
      if (!(dx * dx + dy * dy > sum * sum)) return -1;
    }
  }
  return n;
}

// Each separated real root must account for two distinct solutions before any filtering.
// Recover one by complete() and Newton, the other by the verified map. Uncertain roots,
// projections, ranks and rows too close to the near-singularity boundary use the full solve.
const _octProducts = f64(9), _octA = f64(6), _octB = f64(6);
const OCT_EPS = Math.sqrt(Number.EPSILON);
function pairedSolve(rb, T, Qout) {
  const pair = rb._halfTurn, th = _th4, A = _octRows, v = _octV, p = _octProducts, a = _octA, b = _octB, q = _q;
  makeChain(rb, 2, T, ch); equations(rb, ch, wk);
  if (!splitOctic(wk)) return -1;
  const nr = octicRoots(th);
  if (nr <= 0) return -1;   // an effectively vanishing octic cannot certify an empty result
  st.cont = false;
  let ns = 0;
  for (let i = 0; i < nr; i++) {
    const c = Math.cos(th[i]), s = Math.sin(th[i]);
    octicCross(c, s);
    if (!(Math.abs(v[0]) > OCT_EPS)) return -1;
    const x = v[1] / v[0], y = v[2] / v[0];
    if (!(Math.abs(x * x + y * y - 1) < 1e-5)) return -1;
    p[0] = 1; p[1] = c; p[2] = s; p[3] = x; p[4] = x * c; p[5] = x * s; p[6] = y; p[7] = y * c; p[8] = y * s;
    let best = 0, m = 0, n = 0;
    for (let k = 0; k < 6; k++) {
      let u = 0, w = 0;
      for (let j = 0; j < 9; j++) { u += A[27 * k + 2 * j] * p[j]; w += A[27 * k + 2 * j + 1] * p[j]; }
      a[k] = u; b[k] = w;
      const norm = u * u + w * w;
      if (norm > best) { best = norm; m = u; n = w; }
    }
    if (!(best > Number.EPSILON)) return -1;
    for (let k = 0; k < 6; k++) if (!(Math.abs(a[k] * n - m * b[k]) <= 1e-5 * best)) return -1;
    const q1 = Math.atan2(m, -n), q5 = Math.atan2(y, x);
    if (complete(ch, wk.W, q5, th[i], q1, _cand, 0) !== 1 || st.cont) return -1;
    for (let j = 0; j < 6; j++) q[(j + 2) % 6] = _cand[j];
    if (!(polish(rb, T, q) < rb.tol) || st.jcond > 1e14) return -1;
    for (let j = 0; j < 6; j++) q[j] = wrap(q[j]);
    for (let side = 0; side < 2; side++) {
      if (side) {
        q[0] = wrap(q[0] + PI);
        for (let j = 0; j < 3; j++) q[j + 1] = wrap(pair.offset[j] + pair.sign[j] * q[j + 1]);
        _frame.set(rb._Bu);
        for (let j = 0; j < 6; j++) {
          rzLeft(Math.cos(q[j]), Math.sin(q[j]), rb._Fu[j], _link);
          mul44(_frame, _link, _frame);
        }
        for (let j = 0; j < 12; j++) if (!(Math.abs(_frame[j] - T[j]) < rb.tol)) return -1;
      }
      if (Math.abs(wrap(q[5] - th[i])) > 1e-5 || Math.abs(wrap(q[4] - q5)) > 1e-5 ||
          Math.abs(wrap(q[0] - q1 - side * PI)) > 1e-5) return -1;
      if (nearSingular(rb, q, 0, 1e-3 * (1 + OCT_EPS)) && !nearSingular(rb, q, 0, 1e-3 * (1 - OCT_EPS))) return -1;
      for (let k = 0; k < ns; k++) {
        let norm = 0;
        for (let j = 0; j < 6; j++) { const t = wrap(Qout[6 * k + j] - q[j]); norm += t * t; }
        if (!(norm > 1e-10)) return -1;
      }
      Qout.set(q, 6 * ns++);
    }
  }
  return ns;
}

// force16: -2 = the set is chosen from the counts; otherwise this set is tried (-1: none), and no other one.
//
// Certificate.  Every root of the 16 x 16 problem belongs to one solution, so a set of retained joints is certified for a
// target if the number of its roots that count as real, with multiplicity, equals the number of solutions it returns: every
// such root has then given its solution.  A solution can be lost when several solutions share the hidden angle or nearly do,
// because the two other retained angles are then read at an inaccurate multiple root.  Another set has another hidden joint,
// which separates these solutions.  The sets are therefore tried in their order, the given one first, until one is
// certified, and its solutions are returned.  The target is reported as regular only if a set is certified.  If none is, the
// solutions of all sets that pass the rank test are returned together, with those of the 24 x 24 problem of the fallback if
// the given set fails the rank test, and with those of the 24 x 24 problems of all six sets if none passes it.
function solve(rb, T, Qout, force16 = -2) {                           // T: 16 numbers; Qout: MAXOUT x 6; returns the number of solutions
  const th4 = _th4, q = _q, order = _order, ord = _ord, Q2 = _set, w2 = _wf2;
  wk.path = 16; wk.n = 0;
  const free = force16 === -2;                                        // other sets may be tried
  const cls = targetClass(rb, T), dcls = cls === 0 && st.mu < FIT_MIN ? 4 : cls;     // for the Dixon loops: the pair 6-1 skew, but not far enough from coplanar
  let ns = 0, solved = 0, cert = -1, disagree = false, firstFailed = false, regular = false, reduced = false, special = false;
  let kk = 0, rows = 0, n4 = 0, nc = 0, path = 16, cont = false;      // the numbers that are reported
  if (free) {
    // Step A.  A set whose three eliminated joints are a special group: the 4 x 4 problem.  For the sets 1 .. 4 the arm alone
    // decides (found at construction); for the sets 0 and 5 the target joins the joints 6 and 1, and the group can be special
    // only if these two axes are coplanar and so are those of the other pair of the group.
    for (let i = 0; i < 6 && !reduced; i++) {
      const k = KORDER[i];
      if (k >= 1 && k <= 4 ? !rb._special[k] : (cls === 0 || rb._pairKind[k === 0 ? 0 : 4] === 0)) continue;
      makeChain(rb, k, T, ch);
      const n = groupSolve(rb, T, ch, Qout);
      if (n === -2) continue;
      special = true;
      if (n >= 0) { reduced = true; ns = n; kk = k; rows = 4; n4 = st.groupRoots; nc = st.candidates; path = st.degree; regular = true; }   // 0: certainly no solution
    }
    if (!special && rb._halfTurn) {
      const n = pairedSolve(rb, T, Qout);
      if (n > 0) { reduced = true; ns = n; kk = 2; rows = wk.n; n4 = n / 2; nc = n; path = 8; regular = true; }
    }
  }
  if (!reduced) {
    // With a special group the problem has fewer than 16 solutions.  The other roots of a Dixon matrix then belong to no
    // solution, and the count of real roots cannot certify a set: the Dixon matrix is used only where no group is special.
    const useDixon = !rb._anySpecial && !special;
    setOrder(rb, dcls, useDixon, ord);
    const k16 = force16 >= -1 ? force16 : firstSet(rb, true, ord);
    let no = 0;                                                       // the given set, those that qualify, the others
    if (k16 >= 0) order[no++] = k16;
    for (let pass = 0; pass < 2; pass++)
      for (let i = 0; i < 6; i++) { const k = ord[i]; if (k !== k16 && qualifies(rb, k) === (pass === 0)) order[no++] = k; }
    const ntry = free ? no : (k16 >= 0 ? 1 : 0);
    kk = k16 >= 0 ? k16 : 0;                                          // reported: the set that is certified, else the first one solved
    for (let i = 0; i < ntry && cert < 0; i++) {
      // The roots of the hidden angle: from the Dixon matrix of a loop that eliminates a skew pair, if there is one and its
      // matrix is fit for this target; otherwise from the 16 x 16 problem of the eight equations.  With the Dixon matrix the
      // eight equations are built only if a root has to be read from them.
      const k = order[i], possible = useDixon && dixonPossible(rb, k, dcls);
      makeChain(rb, k, T, ch); st.built = false;
      if (!possible) { equations(rb, ch, wk); st.built = true; }
      wk.path = 16;
      let m4 = possible ? dixonSetRoots(rb, T, k, dcls, th4) : -1;
      const byDixon = m4 >= 0;
      if (!byDixon) {
        if (!st.built) { equations(rb, ch, wk); wk.path = 16; st.built = true; }
        m4 = rootsQ4_16(wk, th4);
        if (!st.regular) { if (k === k16) firstFailed = true; continue; }
      }
      const nreal = st.nreal, n2 = recover(rb, T, k, m4, Q2, w2, byDixon), rowsK = st.built ? wk.n : 4;   // 4: the four equations of the loop
      solved++;
      if (n2 === nreal) {
        // Certified.  A row that an earlier set has found and this one has not is kept, and the target is then not reported
        // as regular.
        const np0 = ns;
        for (let j = 0; j < np0 * 6; j++) _pool[j] = Qout[j];
        for (let j = 0; j < np0; j++) _pw[j] = _wf[j];
        for (let j = 0; j < n2 * 6; j++) Qout[j] = Q2[j];
        for (let j = 0; j < n2; j++) _wf[j] = w2[j];
        ns = mergeRows(Qout, _wf, n2, _pool, _pw, np0); disagree = st.added;
        cert = k; kk = k; rows = rowsK; n4 = m4; nc = st.candidates; cont = st.cont;
      } else {
        ns = mergeRows(Qout, _wf, ns, Q2, w2, n2);
        if (solved === 1) { kk = k; rows = rowsK; n4 = m4; nc = st.candidates; cont = st.cont; }
      }
    }
    regular = cert >= 0 && !cont && !disagree;
    const unsolved = firstFailed || k16 < 0;                          // the given set has not been solved
    const failed16 = firstFailed ? k16 : -1;
    if (cert < 0 && free) {
      // No set is certified, and the target is not reported as regular.  If the given set fails the rank test, the 24 x 24
      // problem that the fallback chooses is solved too.  If no set has been solved, so are the 24 x 24 problems of the five
      // other sets.  All solutions are returned together.
      if (unsolved) {
        const m24 = fallback24(rb, T, failed16), k24 = st.kept, n24 = recover(rb, T, k24, m24, Q2, w2);
        const rows24 = wk.n, nc24 = st.candidates, cont24 = st.cont;
        ns = mergeRows(Qout, _wf, ns, Q2, w2, n24);
        if (solved === 0) {
          kk = k24; rows = rows24; n4 = m24; nc = nc24; path = 24; cont = cont24;
          for (let i = 0; i < no; i++) {
            const k = order[i];
            if (k === k24) continue;
            makeChain(rb, k, T, ch); equations(rb, ch, wk); wk.path = 24;
            const m4 = rootsQ4_24(wk, th4), n2 = recover(rb, T, k, m4, Q2, w2);
            ns = mergeRows(Qout, _wf, ns, Q2, w2, n2);
          }
        }
      }
    } else if (cert < 0 && solved === 0) {
      // One set only may be used, and its 16 x 16 problem fails the rank test (or none is to be tried): the 24 x 24 path.
      n4 = fallback24(rb, T, failed16); kk = st.kept;
      const reg = st.regular;
      ns = recover(rb, T, kk, n4, Qout, _wf);
      rows = wk.n; nc = st.candidates; path = 24; cont = st.cont;
      regular = reg && !cont;
    }
    // What the target says about the sets is counted only when it is clear: a pass for the set that is certified, and a
    // failure for the given one if another is certified (or, when no other may be tried, if the target is regular all the
    // same).  A degenerate target says nothing about the set that was tried.
    if (cert >= 0) {
      learn(rb, cert, true);
      if (k16 >= 0 && cert !== k16) learn(rb, k16, false);
    } else if (!free && k16 >= 0 && !cont && (path === 16 || regular)) learn(rb, k16, false);
  }
  st.cont = cont;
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
  if (force16 === -2) {                                               // settle() leaves the caller's last result intact
    const last = rb._last;
    last.inside = inside;
    last.regular = regular; last.rows = rows; last.rootsQ4 = n4; last.candidates = nc; last.path = path; last.kept = kk;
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
// joint in the frame of B, o in units of the size of the arm; J^T J - 1e-6 I has a Cholesky factor exactly when the smallest
// singular value is above 1e-3.
const _twists = f64(36), _chol = f64(36), _frame = f64(16), _link = f64(16);
function nearSingular(rb, q, offset, threshold = 1e-3) {
  const Jt = _twists, L = _chol, M = _frame;
  M.set(rb._Bu);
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
      if (i === j) s -= threshold * threshold;
      for (let k = 0; k < j; k++) s -= L[a + k] * L[b + k];
      if (i === j) {
        if (!(s > 0)) return true;
        L[a + j] = Math.sqrt(s);
      } else L[a + j] = s / L[b + j];
    }
    if (i < 5) {
      rzLeft(Math.cos(q[offset + i]), Math.sin(q[offset + i]), rb._Fu[i], _link);
      mul44(M, _link, M);
    }
  }
  return false;
}

// Near-singular rows are flagged, and removed when asked, after the solve, the counting and the ordering, so that the solutions
// and the counts do not depend on the option.  The getter info.filteredNearSingular can be read after every call.
// Even if a bound rules out all normal rows, the fallback must run to count the removed rows exactly.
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

// The target as it is solved.  A rotation part that is orthonormal to 1e-14 is taken as given.  One that differs from a rotation
// matrix by rounding (a pose read from a file, a float32 matrix) is replaced by the nearest rotation matrix, the orthogonal
// factor of its polar decomposition (Newton iteration X <- (X + X^-T) / 2); the result is written to the working array _target.
// RangeError if T is not a rigid transform: an entry is not finite, the last row is not (0, 0, 0, 1), the determinant of the
// rotation part is not positive, or an entry of R^T R - I exceeds 1e-2.
const BAD_TARGET = 'T must be a rigid transform: 16 finite numbers with last row (0, 0, 0, 1) and a rotation part that is a ' +
  'rotation matrix (an entry of R^T R - I above 1e-2, or a determinant that is not positive, is rejected).';
const _target = f64(16), _tx = f64(9), _tc = f64(9);
function cofactors(X, C) {                                             // C = det(X) X^-T; returns det(X)
  C[0] = X[4] * X[8] - X[5] * X[7]; C[1] = X[5] * X[6] - X[3] * X[8]; C[2] = X[3] * X[7] - X[4] * X[6];
  C[3] = X[2] * X[7] - X[1] * X[8]; C[4] = X[0] * X[8] - X[2] * X[6]; C[5] = X[1] * X[6] - X[0] * X[7];
  C[6] = X[1] * X[5] - X[2] * X[4]; C[7] = X[2] * X[3] - X[0] * X[5]; C[8] = X[0] * X[4] - X[1] * X[3];
  return X[0] * C[0] + X[1] * C[1] + X[2] * C[2];
}
function rigidTarget(T) {
  if (T.length !== 16) throw new RangeError(BAD_TARGET);
  for (let i = 0; i < 16; i++) if (!Number.isFinite(T[i])) throw new RangeError(BAD_TARGET);
  for (let i = 0; i < 4; i++) if (Math.abs(T[12 + i] - (i === 3 ? 1 : 0)) > 1e-8) throw new RangeError(BAD_TARGET);
  let dev = 0;
  for (let i = 0; i < 3; i++) for (let j = 0; j <= i; j++)
    dev = Math.max(dev, Math.abs(T[i] * T[j] + T[i + 4] * T[j + 4] + T[i + 8] * T[j + 8] - (i === j ? 1 : 0)));
  const X = _tx, C = _tc;
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) X[3 * i + j] = T[4 * i + j];
  if (!(dev <= 1e-2) || !(cofactors(X, C) > 0)) throw new RangeError(BAD_TARGET);
  if (dev <= 1e-14 && T[12] === 0 && T[13] === 0 && T[14] === 0 && T[15] === 1) return T;
  const P = _target;
  for (let i = 0; i < 12; i++) P[i] = T[i];
  P[12] = P[13] = P[14] = 0; P[15] = 1;
  if (dev <= 1e-14) return P;
  for (let it = 0; it < 8; it++) {
    const det = cofactors(X, C);
    let change = 0;
    for (let i = 0; i < 9; i++) { const y = 0.5 * (X[i] + C[i] / det); change = Math.max(change, Math.abs(y - X[i])); X[i] = y; }
    if (change < 1e-16) break;
  }
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) P[4 * i + j] = X[3 * i + j];
  return P;
}

// The target as it is solved, with lengths in units of the size of the arm (written to the working array _unit).
const _unit = f64(16);
function unitTarget(rb, T) {
  const P = rigidTarget(T), U = _unit;
  for (let i = 0; i < 16; i++) U[i] = P[i];
  U[3] /= rb.size; U[7] /= rb.size; U[11] /= rb.size;
  return U;
}

// ---------------------------------------------------------------- the solver
const I4 = eye4(), _settleQ = f64(MAXOUT * 6);

class UfcaIK {
  // All IK solutions of a 6R chain  FK(q) = B Rz(q1) F1 Rz(q2) F2 ... Rz(q6) F6.
  // Build it with UfcaIK.fromDH, UfcaIK.fromURDF, UfcaIK.fromElements, or from B and F1..F6
  // (4x4 rigid transforms as nested arrays or 16 numbers, row-major).  The constructor prepares the robot:
  // the left sides that do not depend on the target.  Which set of retained joints is tried for a target is decided
  // from the passes and failures counted during the solves (this.np, this.nf); settle() makes the first counts.
  // tol: largest pose residual of a returned solution, with lengths in units of the size of the arm (a candidate counts only
  // when the Newton steps have converged).
  // limits: null (or false), or six entries [lower, upper] in radians or null; they set the form and the order of the solutions.
  constructor(B, Fs, { tol = 1e-12, jointNames = null, limits = null, includeNearSingular = true } = {}) {
    this.B = toM4(B);
    this.Fs = Fs.map(toM4);
    if (this.Fs.length !== 6) throw new Error('UfcaIK needs F1..F6');
    let size = 0;                                                     // the size of the arm: the sum of the lengths of the six
    for (const F of this.Fs) size += Math.hypot(F[3], F[7], F[11]);  // link offsets, which no reach of the arm can exceed
    if (size > 50) {
      const message = 'UFCA-IK requires lengths in meters. The six link offsets total more than 50 m. Check the model and target units.';
      console.warn(message);
      throw new RangeError(message);
    }
    // Every computation is made with lengths in units of the size of the arm: the links here, each target where it enters
    // (unitTarget).  The tests then mean the same for a small and a large arm, and for any unit of length.
    this.size = size > 0 ? size : 1;
    const unit = M => { const U = Float64Array.from(M); U[3] /= this.size; U[7] /= this.size; U[11] /= this.size; return U; };
    this._Bu = unit(this.B); this._Fu = this.Fs.map(unit);
    this._Fi = this._Fu.map(inv4);
    // The geometry of the links that decides how a target is solved.  Pair p: the joints p + 1 and p + 2, p = 0 .. 4.
    // Group g: the joints g + 1, g + 2, g + 3, g = 0 .. 3.  The pair of the joints 6 and 1 and the groups that hold it depend
    // on the target.
    this._gF = this._Fu.map(F => { const g = f64(8); dqFrom44(F, g); return g; });    // the links as unit dual quaternions
    this._pairKind = new Uint8Array(5);                               // 0 skew, 1 meeting, 2 parallel, 3 on one line
    this._pairMu = f64(5);                                            // the mutual moment of the two axes: 0 if coplanar
    this._groupTau = f64(4);                                          // how far the three joints are from a special group
    for (let p = 0; p < 5; p++) { this._pairKind[p] = linkKind(this._Fu[p]); this._pairMu[p] = this._pairKind[p] ? 0 : linkMoment(this._Fu[p]); }
    for (let g = 0; g < 4; g++) this._groupTau[g] = groupMeasure(this._gF[g + 1], this._gF[g]);
    // The same joints: how far from a group whose middle joint can bring its outer axes onto one line.  Set k: its hidden joint
    // (k + 4) is an outer joint of every such group, or nearly such a group; these sets are tried first.
    this._foldTau = f64(4);
    for (let g = 0; g < 4; g++) this._foldTau[g] = foldMeasure(this._gF[g], this._gF[g + 1]);
    this._foldOk = [true, true, true, true, true, true];
    for (let k = 0; k < 6; k++) for (let g = 0; g < 4; g++) if (this._foldTau[g] < FOLD_NEAR && (k + 3) % 6 !== g && (k + 3) % 6 !== g + 2) this._foldOk[k] = false;
    // set k = 1 .. 4, whose eliminated joints k, k + 1, k + 2 the target does not enter: they are a special group
    this._special = [false, false, false, false, false, false]; this._anySpecial = false;
    for (let k = 1; k <= 4; k++) {
      this._special[k] = this._pairKind[k - 1] !== 0 && this._pairKind[k] !== 0 && groupSpecial(this._gF[k], this._gF[k - 1]);
      if (this._special[k]) this._anySpecial = true;
    }
    this._halfTurn = this._anySpecial ? null : halfTurnMap(this._gF);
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
    // passes and failures of each set of retained joints (k: joints k+3, k+4, k+5, cyclically)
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
    // The targets are solved completely, with that set alone: a pass is counted if the set is certified for the target, a
    // failure if it is not and the target is not found degenerate.  On an arm whose targets are all degenerate nothing is
    // counted, and the three targets are tried once.
    let Ts = null;
    const skipped = [0, 0, 0, 0, 0, 0];                                 // tries of a set that were not counted
    const ord = new Int32Array(6);
    setOrder(this, 0, !this._anySpecial, ord);                          // random targets: the axes of joints 6 and 1 are skew
    for (let it = 0; it < 18; it++) {
      const k = firstSet(this, false, ord);
      if (k < 0) return;
      const n = this.np[k] + this.nf[k];
      if (n >= 3) return;
      const at = n + skipped[k];
      if (at >= 3) return;                                              // the three targets are used up for this set
      if (!Ts) {
        Ts = [];
        for (let t = 0; t < 3; t++) {
          const M = Float64Array.from(this._Bu), tmp = f64(16);
          for (let j = 0; j < 6; j++) { const a = SELQ[6 * t + j]; rzLeft(Math.cos(a), Math.sin(a), this._Fu[j], tmp); mul44(M, tmp, M); }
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
    const ord = new Int32Array(6);
    setOrder(this, 0, !this._anySpecial, ord);
    const good = Array.from(ord).filter(k => qualifies(this, k));
    if (good.length) return good;
    const k = firstSet(this, false, ord);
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
    const n = solveForOutput(this, unitTarget(this, toM4(T)), options), out = new Array(n);
    for (let i = 0; i < n; i++) out[i] = Array.from(this._solutions.subarray(6 * i, 6 * i + 6));
    if (info) Object.assign(info, this.info);
    return out;
  }

  solve(T, Q, options = null) {
    // the same without allocation: T as a Float64Array(16), row-major; Q a Float64Array(192) that receives the
    // solutions, six angles each.  Returns their number; this.info describes the call.
    const n = solveForOutput(this, unitTarget(this, T), options);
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
