"""ufca_ik: unified, fast, and complete algebraic inverse kinematics for 6R manipulators.

Inverse kinematics of a 6R manipulator of any geometry. Near-singular solutions are returned and flagged.

Requires only NumPy.  The chain may be given by DH parameters (standard or modified), by a URDF file, or directly by
its transforms.  Arms with more than six revolute joints are solved with the extra joints held at given angles
(``locked``).

    FK:  T = B Rz(q1) F1 Rz(q2) F2 ... Rz(q6) F6, each joint turning about the z axis of its frame.

Lengths must be in meters and angles in radians.  A sum of the six link offset lengths above 50 m is rejected.
The computation is made with all lengths divided by the size of the arm, the sum of the lengths of its six link offsets, so
that no test depends on the unit of length or on the size of the arm.
The target T is a 4x4 rigid transform.  A rotation part that differs from a rotation matrix by rounding (a pose read from a
file, a float32 matrix) is replaced by the nearest rotation matrix, and the solutions reach that target.  A target that is
not a rigid transform raises ValueError: an entry that is not finite, a last row other than (0, 0, 0, 1), a determinant of
the rotation part that is not positive, or an entry of R^T R - I above 1e-2.
Two joint vectors closer than 1e-5 rad (norm of the six joint differences) are one solution and are returned once.
Two solutions at which the Jacobian is singular (sixth singular value below 1e-10 of the first) are one solution when
they are closer than 1e-3 rad: around such a solution the pose is flat, and postures up to that distance meet it.
The solutions come in a fixed order.  Without joint limits: by the first joint angle, then the second, and so on.  With
joint limits (read from a URDF file, or given as limits=[(lower, upper) or None, ...] in radians): every angle of a joint
with a limit is given in the turn nearest to the middle of its range, and the solutions are ordered by their margin, the
largest first.  The margin of a solution is the distance of an angle from its nearer limit, as a share of the range, for
the joint where this is smallest.  Solutions outside the limits are returned as well, after the others; info['inside'] is
the number of solutions inside the limits, and info['margin'] holds the margin of each returned solution (negative for a
solution outside the limits, infinite when there are no limits).  limits=False sets the limits of a URDF file aside.
A joint whose range is wider than a whole turn has two angles inside its range for one posture, 2 pi apart: the one nearer
to the middle of the range is given.

    ik = UfcaIK.from_dh(d, a, alpha)          # or UfcaIK.from_urdf(path), UfcaIK(B, [F1, ..., F6])
    Q = ik.ik(T)                                 # (n, 6) for the 4x4 target pose T
    Q = ik.ik(T, include_near_singular=False)     # leave near-singular solutions out

Outline
    info['path'] reports the problem used to solve the target.
    Paired solutions (path 8).  If a half turn of joint 1 can be absorbed by an orthogonal change of each of the three
       half-angle factors of joints 2, 3 and 4, the equations retaining joints 5, 6 and 1 may split into two independent
       equations without joint 1 and six homogeneous in its sine and cosine.  The first two give an octic in joint 6.
       Each isolated real root must recover two distinct solutions that meet the pose, including the ones a caller
       may then filter out.  If the check is inconclusive the usual sets below are tried.
    A. Special group (path 2 or 4).  Three neighbouring joints whose axes pass through one point or are all parallel make
       poses that fill a four-dimensional linear space (the loop is written in dual quaternions).  The three other joints
       then satisfy four linear equations: a 4 x 4 problem in the half angle of the middle one, with at most four roots
       (path is the degree found).  A problem with no real root that gives a solution has no solution, and the solve ends
       there.  Anything uncertain rejects the result, a singular solution included, and the target goes to C.  A solution
       near a singularity (sigma_min <= 1e-3, as for info['near_singular']) rejects it only if a root that is counted once
       may be one half of a double root (from 0.6.2; before, it always did).  A double root comes out of the eigenvalue
       computation as two roots about 1e-7 rad apart, each of which then gives one solution although the root carries
       two.  The sign of it is a matrix at the root whose third singular value is below 1e-5 of the first, or below the
       error bound of a double root.
    B. Skew pair (path 16, info['rows'] = 4).  Two neighbouring joints with skew axes are eliminated linearly, which leaves
       four equations in the four other joints.  One of these is hidden; the Dixon matrix of the three others is 6 x 6 of
       degree 4 in the hidden unknown, and its roots other than the eight at +-i are the eigenvalues of a 16 x 16 matrix.
       At each root the three angles are read from the null vectors of the Dixon matrix and the eliminated pair from the
       span of its poses: linear steps, no iteration.  A root that two solutions share has two null vectors on each side,
       and a quadratic equation separates the two solutions.  A root at which neither applies is read from the eight
       equations of C.  A pair is used only if the mutual moment of its axes
       (distance times sine of the angle, in units of the arm) is at least 1e-4, the three unknown joints are at least that
       far from a special group, and the leading matrix has a condition number of at most 1e5 for the target.  An arm with
       a special group is not solved this way: its problem has fewer than 16 solutions, and the other roots of the Dixon
       determinant, which belong to no posture, can be real.
       If the joint between two axes can bring these axes onto one line (a singular posture of the arm), the determinant
       has more roots at +-i for every target.  They are taken out with the others, and of the sets that can use a Dixon
       matrix those that hide one of the two joints of these axes are tried first.
    C. Otherwise the eight equations of a set of three retained joints (path 16, or 24 for the fallback), steps 0 to 5.
    The sets, the count that certifies a set, and info['regular'] (steps 6 and 7) are the same for B and C: the hidden joint
    of a set is its middle joint, and each set has two loops with a pair to eliminate and that joint hidden.
    0. The loop  Rz(q1) F1 ... Rz(q6) F6 (T^-1 B) = I  can be started at any joint.  Starting at joint k+1 gives a chain
       G1 .. G6 of the same form (the target then sits in one link transform), whose joints 3, 4, 5 are the RETAINED
       joints (original joints k+3, k+4, k+5, cyclically).  The set is chosen per target (step 5).
    1. Two arrangements of the relabelled loop retain the same three joints (W = G6^-1):
           first:   A3 A4 A5                                     = A2^-1 A1^-1 W             columns 3, 4   (right side: q1, q2)
           second:  Rz(-q5) G4^-1 Rz(-q4) G3^-1 Rz(-q3) G2^-1    = G5 Rz(q6) W^-1 Rz(q1) G1  columns 3, 4   (right side: q6, q1)
       Each gives 14 Raghavan-Roth quantities; each right side is linear in 8 products of sines and cosines, which the left
       null space N of its coefficient matrix removes: 6 equations per arrangement, 8 independent ones together, each of
       degree one in (1, cos, sin) of q3, q4 and q5.  All coefficients come from values on 3-point grids.
    2. q4 (the MIDDLE retained joint) is fixed.  Eight orthonormal combinations of the equations (a basis of their span),
       each times the four multipliers {cos, sin}(q3/2) x {cos, sin}(q5/2), are linear in 16 unknowns:  M(q4) n = 0,
       M = M0 + Mc cos q4 + Ms sin q4  (32 x 16, real).  Projected on the left null space of M(q*) at a reference angle q*,
       S(q4) = N*^T M(q4) is 16 x 16 and vanishes at q*:  S = 2 sin(psi) (cos(psi) R' - sin(psi) P),  psi = (q4 - q*) / 2.
       The candidates for q4 are the real eigenvalues tan(psi) of the pencil (R', P).  They are the eigenvalues of the
       matrix P^-1 R' when the condition number of P is at most 1e6.  Above that the entries of P^-1 R' are large and its
       eigenvalues are inaccurate, and the QZ algorithm is used, which takes them from R' and P without an inverse.
    3. Per q4 the equations are a LINEAR system in the 8 products of (1, cos q3, sin q3) x (1, cos q5, sin q5): its null
       vector gives q3 and q5.  When that vector is not accurately such a product (several solutions share q4, or the root
       is inaccurate), q3 comes from a 6 x 6 eigenvalue problem and q5 from a null vector, or with the roles of the two
       angles exchanged if that 6 x 6 problem is the better conditioned one.
    4. (q1, q2) and q6 follow in closed form, then Newton steps and a final check of the pose (so the tests that select
       candidates are permissive: a returned solution is always correct).
    5. Rank test.  For some geometries the 16 x 16 problem of a set of retained joints is rank deficient for every
       target.  Nothing is tested at construction.  A set whose problem does not pass the test for a target is left
       out for that target.  The fallback is the equations times the two multipliers {cos, sin}(q3/2) (12 unknowns, a
       24 x 24 real eigenvalue problem), for the set whose problem is well conditioned.  It is solved if the set tried
       first does not pass the test and no other set is certified (step 7).
    6. info['regular'] is True only if a set is certified for the target (step 7), no angle is left undetermined at a
       root, and the Jacobian is not singular at a returned solution (a multiple solution or a point of a continuum).
    7. Certificate.  Every root of the 16 x 16 problem belongs to one solution, so a set of retained joints is certified
       for a target if the number of its roots that count as real, with multiplicity, equals the number of solutions
       it returns: every such root has then given its solution.  A solution can be lost when several solutions share
       the hidden angle or nearly do, because the two other retained angles are then read at an inaccurate multiple
       root.  Another set has another hidden joint, which separates these solutions.  The sets are therefore tried in
       their order until one is certified, and its solutions are returned.  This is the first set for nearly all
       targets of an ordinary arm.  A set is not certified either if a complex root lies so close to the real axis that it
       may be a real one within the accuracy of the problem: two nearly equal real roots can be computed as a complex
       pair, and the count would then hold with both solutions missing.  The distance allowed for is the error of a double
       root, 4 sqrt(eps c) by the QZ algorithm and 4 c sqrt(eps) otherwise, c being the condition number of P.
       If no set is certified, the solutions of all sets that pass the rank test are
       returned together, with those of the fallback if the set tried first fails the rank test, and with those of
       the 24 x 24 problems of all six sets if none passes it.  The passes and failures of the sets are counted during
       the solves: a pass for the set that is certified, a failure for the set tried first if another one is
       certified.  The set tried first is the first one, in a fixed order, that seldom fails.  With kept=k only that
       set is used: its 16 x 16 problem, or its 24 x 24 problem if that fails the rank test, which then decides
       info['regular'].
       info['near_singular'] reports whether any solution had spatial Jacobian sigma_min <= 1e-3 before filtering, with
       lengths in units of the size of the arm.
       info['filtered_near_singular'] counts excluded rows. info['near_singular_mask'] follows the returned rows.
       When no counts or near-singular rows are requested and the target did not pass the regularity check, the
       fallback may be skipped if a bound on the whole loop shows that every solution is near singular.
"""
import functools
import itertools
import math
import warnings
import xml.etree.ElementTree as ET

import numpy as np

__all__ = ["UfcaIK", "rotation"]


# ---------------------------------------------------------------- transforms, forward kinematics, chain descriptions
def _rz(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0.0, 0.0], [s, c, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])


def _rz_b(t):
    """Rz for an array of angles: (n,) -> (n, 4, 4)"""
    t = np.asarray(t, float)
    m = np.zeros(t.shape + (4, 4))
    c, s = np.cos(t), np.sin(t)
    m[..., 0, 0], m[..., 0, 1], m[..., 1, 0], m[..., 1, 1] = c, -s, s, c
    m[..., 2, 2] = m[..., 3, 3] = 1.0
    return m


def rotation(axis, angle):
    """4x4 rotation by angle about a unit axis through the origin (Rodrigues)"""
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    M = np.eye(4)
    M[:3, :3] = np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K
    return M


def _translation(x=0.0, y=0.0, z=0.0):
    M = np.eye(4)
    M[:3, 3] = x, y, z
    return M


def _rpy(r, p, y):
    """URDF fixed-axis roll, pitch, yaw: Rz(y) Ry(p) Rx(r)"""
    return rotation([0, 0, 1], y) @ rotation([0, 1, 0], p) @ rotation([1, 0, 0], r)


def _frame_on_axis(o, h):
    h = h / np.linalg.norm(h)
    x = np.cross(h, [1.0, 0.0, 0.0] if abs(h[0]) < 0.9 else [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    G = np.eye(4)
    G[:3, 0], G[:3, 1], G[:3, 2], G[:3, 3] = x, np.cross(h, x), h, o
    return G


def _wrap(q):
    return (np.asarray(q) + np.pi) % (2 * np.pi) - np.pi


def _fk_batch(Q, Fs, B, frames=False):
    """FK of many configurations: Q (n, k) -> (n, 4, 4); frames: also world joint axes / origins"""
    Q = np.atleast_2d(Q)
    M = np.broadcast_to(B, (len(Q), 4, 4)).copy()
    k = Q.shape[1]
    if frames:
        W, O = np.empty((len(Q), k, 3)), np.empty((len(Q), k, 3))
    for j in range(k):
        if frames:
            W[:, j], O[:, j] = M[:, :3, 2], M[:, :3, 3]
        M = M @ _rz_b(Q[:, j]) @ Fs[j]
    return (M, W, O) if frames else M


def _scaled(M, s):
    """the transform M with its translation part times s"""
    M = np.array(M, float); M[..., :3, 3] *= s
    return M


def _near_singular_mask(Q, Fs, B):
    """True for each solution in Q at which the smallest singular value of the spatial Jacobian (twists in the frame of B,
    lengths as B and Fs give them) is at most 1e-3.  The solver passes B and Fs in units of the size of the arm."""
    mask = np.zeros(len(Q), dtype=bool)
    if len(Q):
        _, w, o = _fk_batch(Q, Fs, B, frames=True)
        jt = np.concatenate((np.cross(o, w), w), axis=2)
        # J J^T - 1e-6 I has a Cholesky factor exactly when sigma_min > 1e-3
        for i, a in enumerate(jt @ jt.transpose(0, 2, 1) - (1e-3)**2 * np.eye(6)):
            try:
                np.linalg.cholesky(a)
            except np.linalg.LinAlgError:
                mask[i] = True
    return mask


def _all_near(B, F, Fi, T, tol):
    """Bound sigma_min over the entire closed loop in the same units as _near_singular_mask.
    In each cyclic order A..F, projecting the directions of C, D and F onto B leaves four
    twists in a space of dimension three. The Frobenius norm of the change bounds sigma_min.
    Both arcs permitted by the projected closure must pass the bound in the same order."""
    end = T @ Fi[5]
    last_inv = np.linalg.inv(B) @ end
    g, gi = F[:5] + [np.linalg.inv(last_inv)], Fi[:5] + [last_inv]
    norm = np.linalg.norm
    eps = tol + 32 * _EPS
    span = 2 + norm(B[:3, 3]) + norm(T[:3, 3])
    ang, trans = 4 * eps, 8 * eps * span
    cap = norm(B[:3, 3]) + np.cumsum([0.] + [norm(f[:3, 3]) for f in F[:5]])
    cap[5] = min(cap[5], norm(end[:3, 3]) + trans)
    limit = (1e-3)**2
    for step in (1, -1):
        for start in range(6):
            i, j, k, l, m, n = [(start + step * h) % 6 for h in range(6)]
            A, U, C, D, E = (g[i], g[j], g[k], g[l], g[m]) if step == 1 else (gi[j], gi[k], gi[l], gi[m], gi[n])
            sB, sC = math.hypot(U[0, 2], U[1, 2]) + ang, math.hypot(C[0, 2], C[1, 2]) + ang
            d4 = sB + (abs(U[2, 2]) + ang) * sC
            fixed = (1 + cap[k]**2) * sB**2 + (1 + cap[l]**2) * d4**2
            if not fixed < limit: continue
            # The remaining direction error is the sine between Rz(a) h and Z.
            # Separate the translation along the last two axes and bound its remainder.
            M = gi[n] if step == 1 else g[i]
            h, Z, v, t = A[:3, 2], M[:3, 2], E[:3, 2], E[:3, 3]
            lam = (t[:2] @ v[:2]) / (v[:2] @ v[:2] + _EPS)
            b = t[2] - lam * v[2]
            f = t - lam * v; f[2] = 0.
            beta = norm(np.cross(f, v))
            W, V = M[:3, 3] - lam * Z, D[:3, 3] + b * D[:3, 2]
            pad = 32 * (trans + ang * span) * (1 + abs(b) + abs(lam))
            err = sB * (norm(C[:2, 3]) + norm(V)) + abs(U[2, 2]) * sC * norm(V[:2]) + abs(f @ v) + pad
            # |x cos(a) + y sin(a) - c| <= err + beta * sine. On either arc a derivative
            # bound on acos gives an upper bound for the sine at every feasible angle.
            x, y = h[:2] @ W[:2], h[0] * W[1] - h[1] * W[0]
            c = h @ A[:3, 3] + U[2, 3] + U[2, 2] * (C[2, 3] + C[2, 2] * V[2]) - h[2] * W[2]
            R2, wall = x*x + y*y, abs(c) + beta + err
            if not R2 > wall*wall: continue
            slope = norm(h[:2]) / math.sqrt(R2 - wall*wall)
            if not slope * beta < 1: continue
            H = math.sqrt(max(0., R2 - c*c))
            for root in (-H, H):
                u, w = (c*x - root*y) / R2, (c*y + root*x) / R2
                axis = [u*h[0] - w*h[1], u*h[1] + w*h[0], h[2]]
                bound = (norm(np.cross(axis, Z)) + slope * err + 2*ang + 64*_EPS) / (1 - slope * beta)
                if not fixed + (1 + cap[n]**2) * bound**2 < limit: break
            else:
                return True
    return False


def _pose_res_batch(Q, Fs, B, T):
    """12 pose residuals (position, rotation matrix entries) per configuration"""
    M = _fk_batch(Q, Fs, B)
    return np.concatenate([M[:, :3, 3] - T[:3, 3], (M[:, :3, :3] - T[:3, :3]).reshape(len(M), 9)], 1)


def _res_jac_batch(Q, Fs, B, T):
    """residuals (n, 12) and analytic Jacobians (n, 12, 6): joint k turns the rest of the chain about
    the world axis w_k through o_k, so dp/dq_k = w_k x (p - o_k) and dR/dq_k = [w_k]x R"""
    M, W, O = _fk_batch(Q, Fs, B, frames=True)
    p, Rm = M[:, :3, 3], M[:, :3, :3]
    r = np.concatenate([p - T[:3, 3], (Rm - T[:3, :3]).reshape(len(Q), 9)], 1)
    d = p[:, None, :] - O
    J = np.empty((len(Q), 12, 6))
    J[:, 0] = W[..., 1] * d[..., 2] - W[..., 2] * d[..., 1]
    J[:, 1] = W[..., 2] * d[..., 0] - W[..., 0] * d[..., 2]
    J[:, 2] = W[..., 0] * d[..., 1] - W[..., 1] * d[..., 0]
    Sk = np.zeros(W.shape[:2] + (3, 3))
    Sk[..., 0, 1], Sk[..., 0, 2], Sk[..., 1, 2] = -W[..., 2], W[..., 1], -W[..., 0]
    Sk[..., 1, 0], Sk[..., 2, 0], Sk[..., 2, 1] = W[..., 2], -W[..., 1], W[..., 0]
    J[:, 3:] = (Sk @ Rm[:, None]).reshape(len(Q), 6, 9).transpose(0, 2, 1)
    return r, J


def _polish_batch(Q, Fs, B, T, iters=6, tol=2e-15):
    """a few Newton steps on the 12 pose residuals, all configurations at once"""
    Q = np.array(Q, float)
    for _ in range(iters):
        r, J = _res_jac_batch(Q, Fs, B, T)
        act = np.abs(r).max(1) >= tol
        if not act.any():
            break
        dq = (np.linalg.pinv(J[act]) @ r[act][..., None])[..., 0]
        Q[act] -= dq
        if np.abs(dq).max() < 1e-15:
            break
    return Q


def _q14(M):
    """the 14 Raghavan-Roth quantities of a 4x4 matrix or a stack (..., 4, 4) -> (..., 14)"""
    l, p = M[..., :3, 2], M[..., :3, 3]
    pp, pl = np.sum(p * p, -1), np.sum(p * l, -1)
    px = np.stack([p[..., 1] * l[..., 2] - p[..., 2] * l[..., 1],
                   p[..., 2] * l[..., 0] - p[..., 0] * l[..., 2],
                   p[..., 0] * l[..., 1] - p[..., 1] * l[..., 0]], -1)
    return np.concatenate([l, p, pp[..., None], pl[..., None], px, pp[..., None] * l - 2 * pl[..., None] * p], -1)


def _unique(qs, res=None, tol=1e-5, flat=None, flat_tol=1e-3):
    """qs without repetitions: of the configurations closer than tol one is kept, the one with the smallest residual
    in res (the first one when res is not given), at the place of the first.  flat marks the configurations at which
    the pose is flat (see refine): two of these count as one when they are closer than flat_tol."""
    out, best, fl = [], [], []
    for i, q in enumerate(qs):
        r = 0.0 if res is None else res[i]; f = flat is not None and bool(flat[i])
        for j, u in enumerate(out):
            d = np.linalg.norm(_wrap(q - u))
            if d <= tol or (f and fl[j] and d <= flat_tol):
                if r < best[j]: out[j], best[j], fl[j] = q, r, f
                break
        else:
            out.append(q); best.append(r); fl.append(f)
    return out


_BAD_TARGET = ("T must be a rigid transform: a real 4 x 4 matrix with finite entries, last row (0, 0, 0, 1) and a rotation "
               "part that is a rotation matrix (an entry of R^T R - I above 1e-2, or a determinant that is not positive, is rejected).")


def _target(T):
    """The target as it is solved.  A rotation part that is orthonormal to 1e-14 is taken as given.  One that differs from a
    rotation matrix by rounding (a pose read from a file, a float32 matrix) is replaced by the nearest rotation matrix, the
    orthogonal factor of its polar decomposition.  ValueError if T is not a rigid transform."""
    if np.iscomplexobj(T): raise ValueError(_BAD_TARGET)
    T = np.asarray(T, float)
    if T.shape != (4, 4) or not np.isfinite(T).all() or np.abs(T[3] - (0, 0, 0, 1)).max() > 1e-8: raise ValueError(_BAD_TARGET)
    R = T[:3, :3]; dev = np.abs(R.T @ R - np.eye(3)).max()
    if dev > 1e-2 or np.linalg.det(R) <= 0: raise ValueError(_BAD_TARGET)
    if dev <= 1e-14 and (T[3] == (0, 0, 0, 1)).all(): return T
    P = np.eye(4); P[:3, 3] = T[:3, 3]
    if dev <= 1e-14: P[:3, :3] = R
    else: U, _, Vh = np.linalg.svd(R); P[:3, :3] = U @ Vh
    return P


def _reject_link_lengths():
    message = "UFCA-IK requires lengths in meters. The six link offsets total more than 50 m. Check the model and target units."
    warnings.warn(message, UserWarning, stacklevel=3)
    raise ValueError(message)


def _chain_to_BF(elems, locked):
    """elems: ('fixed', 4x4) or ('rev', axis, name) or ('rev', axis, name, (lower, upper) or None), walked at zero joint
    angles.  A joint about axis h through o turns by G Rz(q) G^-1 for a frame G at o with z = h.  Returns B, Fs, joint
    names; the limits of the free joints are left in _chain_to_BF.limits (a list of (lower, upper) or None)."""
    tf, G, names, k, lims = np.eye(4), [], [], 0, []
    for e in elems:
        if e[0] == "fixed":
            tf = tf @ e[1]
            continue
        ax, name = e[1], e[2]
        c = locked.get(k, locked.get(name)) if locked else None
        k += 1
        if c is not None:                                            # held joint: a constant rotation
            tf = tf @ rotation(ax, c)
        else:
            G.append(_frame_on_axis(tf[:3, 3].copy(), tf[:3, :3] @ np.asarray(ax, float)))
            names.append(name); lims.append(e[3] if len(e) > 3 else None)
    if len(G) != 6:
        raise ValueError(f"UfcaIK needs exactly 6 free revolute joints, got {len(G)} "
                         "(hold the extra joints with locked={index or name: angle})")
    Fs = [np.linalg.inv(G[i]) @ G[i + 1] for i in range(5)] + [np.linalg.inv(G[5]) @ tf]
    _chain_to_BF.limits = lims
    return G[0], Fs, names


def _parse_urdf(path, base_link=None, tip_link=None):
    """joints from base_link to tip_link as ('fixed', origin) / ('rev', axis, name, limits) elements; limits is (lower,
    upper) in radians for a revolute joint whose <limit> gives lower < upper, None otherwise (continuous joints)"""
    root = ET.parse(path).getroot()
    joints = {}                                                      # child link -> joint element
    for j in root.findall("joint"):
        joints[j.find("child").get("link")] = j
    parents = {j.find("parent").get("link") for j in joints.values()}
    if base_link is None:
        roots = parents - set(joints)
        if len(roots) != 1:
            raise ValueError(f"URDF: give base_link, candidates {sorted(roots)}")
        base_link = roots.pop()
    if tip_link is None:
        leaves = set(joints) - parents
        if len(leaves) != 1:
            raise ValueError(f"URDF: give tip_link, candidates {sorted(leaves)}")
        tip_link = leaves.pop()
    path_j, link = [], tip_link
    while link != base_link:
        if link not in joints:
            raise ValueError(f"URDF: no path from {base_link} to {tip_link}")
        path_j.append(joints[link])
        link = joints[link].find("parent").get("link")
    elems = []
    for j in reversed(path_j):
        o = j.find("origin")
        xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
        rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
        elems.append(("fixed", _translation(*xyz) @ _rpy(*rpy)))
        jt = j.get("type")
        if jt in ("revolute", "continuous"):
            a = j.find("axis")
            ax = [float(v) for v in (a.get("xyz") if a is not None else "1 0 0").split()]
            l = j.find("limit") if jt == "revolute" else None
            lim = (float(l.get("lower", 0)), float(l.get("upper", 0))) if l is not None else None
            elems.append(("rev", ax, j.get("name"), lim if lim is not None and lim[0] < lim[1] else None))
        elif jt != "fixed":
            raise ValueError(f"URDF: joint {j.get('name')} of type {jt} is not supported")
    return elems

def _dh_chain(d, a, alpha, theta0=None, modified=False, locked=None, base=None, tool=None):
    """DH parameters, one entry per revolute joint -> B, [F1, ..., F6].
    standard (modified=False):  A_i = Rz(q_i + theta0_i) Tz(d_i) Tx(a_i) Rx(alpha_i)
    modified (Craig):           A_i = Rx(alpha_i) Tx(a_i) Rz(q_i + theta0_i) Tz(d_i)
    locked: {joint index (0-based): angle q_i} for joints beyond six;  base, tool: 4x4 transforms
    before the first and after the last joint."""
    d, a, alpha = (np.asarray(x, float) for x in (d, a, alpha))
    theta0 = np.zeros(len(d)) if theta0 is None else np.asarray(theta0, float)
    elems = [("fixed", np.eye(4) if base is None else np.asarray(base, float))]
    for i in range(len(d)):
        if modified:
            elems += [("fixed", rotation([1, 0, 0], alpha[i]) @ _translation(x=a[i])),
                      ("rev", [0, 0, 1], i), ("fixed", _rz(theta0[i]) @ _translation(z=d[i]))]
        else:
            elems += [("rev", [0, 0, 1], i),
                      ("fixed", _rz(theta0[i]) @ _translation(z=d[i]) @ _translation(x=a[i])
                       @ rotation([1, 0, 0], alpha[i]))]
    if tool is not None:
        elems.append(("fixed", np.asarray(tool, float)))
    B, Fs, _ = _chain_to_BF(elems, locked)
    return B, Fs


def _urdf_chain(path, base_link=None, tip_link=None, locked=None):
    """URDF file; the chain from base_link to tip_link (default: the root and the single leaf) -> B, [F1, ..., F6].
    Fixed joints are merged; revolute and continuous joints are free unless held by
    locked={joint name or index among the revolute joints: angle}."""
    B, Fs, _ = _chain_to_BF(_parse_urdf(path, base_link, tip_link), locked)
    return B, Fs


def _urdf_chain_limits(path, base_link=None, tip_link=None, locked=None):
    """as _urdf_chain, with the joint limits of the six free joints: B, Fs, [(lower, upper) or None, ...]"""
    B, Fs, _ = _chain_to_BF(_parse_urdf(path, base_link, tip_link), locked)
    return B, Fs, list(_chain_to_BF.limits)


def _limits(limits):
    """joint limits as two arrays and a mask of the joints that have one (lower < upper), or None if no joint has one
    (limits is None or False)"""
    if limits is None or limits is False: return None
    if len(limits) != 6: raise ValueError("limits needs six entries, each (lower, upper) in radians or None")
    lo, hi = np.zeros(6), np.zeros(6)
    for c, l in enumerate(limits):
        if l is not None and float(l[0]) < float(l[1]): lo[c], hi[c] = float(l[0]), float(l[1])
    has = lo < hi
    return (lo, hi, has) if has.any() else None


# ---------------------------------------------------------------- the solver
_G = 2 * np.pi * np.arange(3) / 3
_D3 = np.array([np.ones(3) / 3, 2 * np.cos(_G) / 3, 2 * np.sin(_G) / 3])          # values on the grid -> (1, cos, sin) coefficients
_RZ = np.array([_rz(a) for a in _G]); _RZN = np.array([_rz(-a) for a in _G])
_PC = np.array([[1, 0, 0, 0], [.5, 0, .5, 0], [0, .5, 0, .5]])                    # (1, cos q, sin q) cos(q/2) in (C1, S1, C3, S3)
_PS = np.array([[0, 1, 0, 0], [0, -.5, 0, .5], [.5, 0, -.5, 0]])                  # (1, cos q, sin q) sin(q/2)
_DELTAS = (0.6435, 2.2143, -1.3101, -2.8274)                                      # reference angles, tried in turn
_ORDER = (0, 5, 4, 1, 3, 2)          # kept triples in order of cost: no / one / two left sides depend on the target
_GM, _G3 = {}, {}
_EPS = float(np.finfo(float).eps)


def _proj(cache, rows, cols):
    if (rows, cols) not in cache:
        cache[(rows, cols)] = np.random.default_rng(1000 * rows + cols).standard_normal((rows, cols))
    return cache[(rows, cols)]


def _row_basis(R, m=8):
    """m orthonormal rows that span the rows of R (n x 27), reshaped to (m, 3, 3, 3): Gram-Schmidt with the largest remaining
    row first, each new row orthogonalized twice.  None if the rows of R span fewer than m dimensions."""
    A = R.reshape(len(R), 27).copy(); out = np.zeros((m, 27)); top = 0.0
    for e in range(m):
        nrm = (A * A).sum(1); i = int(np.argmax(nrm))
        if e == 0: top = nrm[i]
        if nrm[i] <= 1e-20 * top: return None
        v = A[i] / math.sqrt(nrm[i]); v -= out[:e].T @ (out[:e] @ v); v /= math.sqrt(v @ v)
        out[e] = v; A -= np.outer(A @ v, v)
    return out.reshape(m, 3, 3, 3)


def _reflect(x):
    """v and beta of the reflection I - beta v v^T that maps x to a multiple of the first unit vector (beta = 0 if x = 0)"""
    s = math.sqrt(x @ x)
    if s == 0.0: return x, 0.0
    v = x.copy(); v[0] += s if x[0] >= 0 else -s
    return v, 2.0 / (v @ v)


def _qz_eigvals(A, B):
    """The eigenvalues of the real pencil A - lambda B by the QZ algorithm (Moler and Stewart), which transforms A and B by
    orthogonal matrices only and never forms B^-1 A.  Returns alpha_r, alpha_i, beta with lambda = (alpha_r + i alpha_i) /
    beta, or None if the iteration does not converge.  B must not be singular to working precision."""
    A = np.array(A, float); B = np.array(B, float); n = len(A)
    for k in range(n - 1):                                             # B to upper triangular form
        v, beta = _reflect(B[k:, k])
        if beta:
            B[k:, k:] -= beta * np.outer(v, v @ B[k:, k:]); A[k:] -= beta * np.outer(v, v @ A[k:])
        B[k + 1:, k] = 0.0
    for k in range(n - 2):                                             # A to upper Hessenberg form, B stays triangular
        for l in range(n - 1, k + 1, -1):
            a, b = A[l - 1, k], A[l, k]
            if b != 0.0:                                               # rows l-1, l: A[l, k] becomes zero
                r = math.hypot(a, b); G = np.array([[a, b], [-b, a]]) / r
                A[[l - 1, l], k:] = G @ A[[l - 1, l], k:]; B[[l - 1, l], l - 1:] = G @ B[[l - 1, l], l - 1:]; A[l, k] = 0.0
            a, b = B[l, l], B[l, l - 1]
            if b != 0.0:                                               # columns l-1, l: B[l, l-1] becomes zero
                r = math.hypot(a, b); G = np.array([[a, b], [-b, a]]) / r
                B[:l + 1, [l - 1, l]] = B[:l + 1, [l - 1, l]] @ G; A[:, [l - 1, l]] = A[:, [l - 1, l]] @ G; B[l, l - 1] = 0.0
    # QZ steps with two shifts on the active block [l, en]: only that block is updated, which is enough for the eigenvalues
    epsa, epsb = _EPS * np.abs(A).sum(1).max(), _EPS * np.abs(B).sum(1).max()
    safe = lambda b: b if abs(b) >= epsb else (epsb if b >= 0 else -epsb)
    en = n - 1; its = total = 0
    while en >= 0:
        l = en
        while l > 0 and abs(A[l, l - 1]) > epsa: l -= 1
        if l > 0: A[l, l - 1] = 0.0
        if l >= en - 1:                                                # a block of order 1 or 2 has split off
            en = l - 1; its = 0; continue
        if total == 30 * n: return None
        its += 1; total += 1
        b11, b22, b33, b44 = safe(B[l, l]), safe(B[l + 1, l + 1]), safe(B[en - 1, en - 1]), safe(B[en, en])
        a11, a12, a21, a22 = A[l, l] / b11, A[l, l + 1] / b22, A[l + 1, l] / b11, A[l + 1, l + 1] / b22
        a33, a34, a43, a44 = A[en - 1, en - 1] / b33, A[en - 1, en] / b44, A[en, en - 1] / b33, A[en, en] / b44
        b12, b34 = B[l, l + 1] / b22, B[en - 1, en] / b44
        # the shifts are the eigenvalues of the trailing block of order 2 of A B^-1: their sum and their product
        ssum, sprod = a33 + a44 - a43 * b34, a33 * a44 - a34 * a43
        if its % 10 == 0:
            # exceptional shifts: a pair next to the last diagonal entry, at a distance of the size of the entries below the
            # diagonal, so that the progress made so far is kept
            e = abs(a43) + abs(A[en - 1, en - 2] / safe(B[en - 2, en - 2]))
            ssum, sprod = 2 * a44 + 1.5 * e, a44 * a44 + 1.5 * e * a44 + e * e
        # first column of (A B^-1 - s1)(A B^-1 - s2), divided by a21
        x = np.array([(a11 * a11 - ssum * a11 + sprod) / a21 + a12 - a11 * b12, a11 + a22 - a21 * b12 - ssum, A[l + 2, l + 1] / b22])
        for k in range(l, en):
            m = min(3, en - k + 1); c0 = max(k - 1, l); r1 = min(k + 3, en) + 1          # m rows and columns: 3, and 2 in the last step
            v, beta = _reflect(x[:m])                                  # rows k .. k+m-1: the entries below A[k, k-1] become zero
            if beta:
                A[k:k + m, c0:en + 1] -= beta * np.outer(v, v @ A[k:k + m, c0:en + 1])
                B[k:k + m, k:en + 1] -= beta * np.outer(v, v @ B[k:k + m, k:en + 1])
            if k > l: A[k + 1:k + m, k - 1] = 0.0
            for j in range(m, 1, -1):                                  # columns k .. k+j-1: B[k+j-1, k .. k+j-2] becomes zero
                v, beta = _reflect(B[k + j - 1, k:k + j][::-1])
                if beta:
                    v = v[::-1]
                    A[l:r1, k:k + j] -= beta * np.outer(A[l:r1, k:k + j] @ v, v)
                    B[l:k + j, k:k + j] -= beta * np.outer(B[l:k + j, k:k + j] @ v, v)
                B[k + j - 1, k:k + j - 1] = 0.0
            x = A[k + 1:min(k + 4, en + 1), k].copy()
    ar, ai, be = np.zeros(n), np.zeros(n), np.zeros(n); i = 0          # the eigenvalues of the diagonal blocks of order 1 and 2
    while i < n:
        if i == n - 1 or A[i + 1, i] == 0.0:
            ar[i], be[i] = A[i, i], B[i, i]; i += 1; continue
        p2 = B[i, i] * B[i + 1, i + 1]                                 # p2 lambda^2 + p1 lambda + p0 = 0
        p1 = -(A[i, i] * B[i + 1, i + 1] + A[i + 1, i + 1] * B[i, i] - A[i + 1, i] * B[i, i + 1])
        p0 = A[i, i] * A[i + 1, i + 1] - A[i, i + 1] * A[i + 1, i]
        disc = p1 * p1 - 4 * p2 * p0
        if disc >= 0:                                                  # two real eigenvalues, q / p2 and p0 / q
            q = -0.5 * (p1 + (math.sqrt(disc) if p1 >= 0 else -math.sqrt(disc)))
            ar[i], be[i] = q, p2
            ar[i + 1], be[i + 1] = (p0, q) if q != 0 else (0.0, 1.0)
        else:
            ar[i] = ar[i + 1] = -0.5 * p1; ai[i] = 0.5 * math.sqrt(-disc); ai[i + 1] = -ai[i]; be[i] = be[i + 1] = p2
        i += 2
    return ar, ai, be


def _mobius_roots(K0, Kc, Ks, deltas=_DELTAS, root_tol=2e-3):
    """real angles t with det(K0 + Kc cos t + Ks sin t) = 0 (square real matrices).  t = delta + phi, mu = cot(phi/2):
    (K0 + Kc') mu^2 + 2 Ks' mu + (K0 - Kc') = 0; real eigenvalues of the companion matrix.  Returns angles, regular?,
    and the condition number of the leading matrix"""
    n = len(K0); best = None
    for d in deltas:
        cd, sd = np.cos(d), np.sin(d); Kc1, Ks1 = Kc * cd + Ks * sd, Ks * cd - Kc * sd
        Q0 = K0 + Kc1; c = np.linalg.cond(Q0)
        if best is None or c < best[0]: best = (c, d, Q0, Kc1, Ks1)
        if c < 1e7: break
    c, d, Q0, Kc1, Ks1 = best
    if not np.isfinite(c) or c > 1e13: return np.zeros(0), False, np.inf
    X = np.linalg.solve(Q0, np.hstack([K0 - Kc1, 2 * Ks1]))
    Cm = np.zeros((2 * n, 2 * n)); Cm[:n, n:] = np.eye(n); Cm[n:, :n] = -X[:, :n]; Cm[n:, n:] = -X[:, n:]
    mu = np.linalg.eigvals(Cm)
    mu = mu[np.abs(mu.imag) <= root_tol * (1 + mu.real ** 2) / 2].real
    return _wrap(d + 2 * np.arctan2(1.0, mu)), True, c


def _left_A(G):
    L = _q14(np.einsum('aij,jk,bkl,lm,cmn,no->abcio', _RZ, G[2], _RZ, G[3], _RZ, G[4]))
    return np.einsum('xa,yb,zc,abck->xyzk', _D3, _D3, _D3, L)


def _left_B(Gi):
    L = _q14(np.einsum('cij,jk,bkl,lm,amn,no->abcio', _RZN, Gi[3], _RZN, Gi[2], _RZN, Gi[1]))
    return np.einsum('xa,yb,zc,abck->xyzk', _D3, _D3, _D3, L)


# ---------------------------------------------------------------- the loop in dual quaternions (steps A and B)
# A rigid transform as a unit dual quaternion: 8 numbers, the real part (w, x, y, z) for the rotation and the dual part for
# the translation.  A joint that turns by q about its z axis is cos(q/2) + sin(q/2) k.
_FIT_MIN = 1e-4          # a pair is eliminated by a Dixon loop only if the mutual moment of its axes is at least this, and the
                         # three unknown joints of the loop are at least this far from a special group
_DIXON_LIMIT = 1e5       # largest condition number of the leading matrix for which the roots of a Dixon matrix are used
_FOLD_NEAR = 1e-3        # a group counts as nearly one whose middle joint can bring its outer axes onto one line below this
_ONE8 = np.array([1.0, 0, 0, 0, 0, 0, 0, 0]); _K8 = np.array([0.0, 0, 0, 1, 0, 0, 0, 0])
_CONJ8 = np.array([1.0, -1, -1, -1, 1, -1, -1, -1])                              # times this: the inverse of a unit dual quaternion


def _qmul(a, b):
    return np.array([a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
                     a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]])


def _dqmul(a, b):
    return np.concatenate([_qmul(a[:4], b[:4]), _qmul(a[:4], b[4:]) + _qmul(a[4:], b[:4])])


def _dq_right(b):
    """the 8 x 8 matrix of  x -> x b"""
    def q(v): return np.array([[v[0], -v[1], -v[2], -v[3]], [v[1], v[0], v[3], -v[2]], [v[2], -v[3], v[0], v[1]], [v[3], v[2], -v[1], v[0]]])
    M = np.zeros((8, 8)); M[:4, :4] = M[4:, 4:] = q(b[:4]); M[4:, :4] = q(b[4:]); return M


def _dq_left(a):
    """the 8 x 8 matrix of  x -> a x"""
    def q(v): return np.array([[v[0], -v[1], -v[2], -v[3]], [v[1], v[0], -v[3], v[2]], [v[2], v[3], v[0], -v[1]], [v[3], -v[2], v[1], v[0]]])
    M = np.zeros((8, 8)); M[:4, :4] = M[4:, 4:] = q(a[:4]); M[4:, :4] = q(a[4:]); return M


_RK, _LK = _dq_right(_K8), _dq_left(_K8)                                         # x -> x k  and  x -> k x


def _half_turn(g):
    """Factor the action of a half turn of joint 1 on the half angles of joints 2 .. 4.
    Every column of G is F1 z2 F2 z3 F3 z4 with each z in (1, k).  The three 2 x 2 orthogonal
    factors give angle changes q -> sign*q + offset.  Accept only an identity of all coefficients."""
    G = g[0][:, None]
    for i in range(3):
        if i: G = _dq_right(g[i]) @ G
        G = np.stack([G, _RK @ G], axis=-1).reshape(8, -1)
    try:
        if not np.linalg.cond(G, 1) < 1e8: return None
        L = np.linalg.solve(G, _LK @ G)
    except np.linalg.LinAlgError:
        return None
    # At the largest entry all three factors are nonzero. Vary one pair of indices at a time.
    r, c = divmod(int(np.abs(L).argmax()), 8)
    K, signs, offsets = np.ones((1, 1)), [], []
    for bit in (4, 2, 1):
        M = L[np.ix_([r & ~bit, r | bit], [c & ~bit, c | bit])]
        x, y = M[:, 0]; length = math.hypot(x, y)
        if not length > 1e-10: return None
        sign = math.copysign(1.0, x * M[1, 1] - y * M[0, 1])
        signs.append(sign); offsets.append(2 * math.atan2(y, x))
        K = np.kron(K, np.array([[x, -sign * y], [y, sign * x]]) / length)
    A, B = G @ K, _LK @ G
    if min(np.abs(A - B).max(), np.abs(A + B).max()) < 128 * _EPS:
        return np.array(signs), _wrap(offsets)
    return None


def _right_space(Y):
    """Remove the eight nonconstant products on the right of one system of 14 equations."""
    c = np.einsum('xa,yb,abk->xyk', _D3, _D3, Y).reshape(9, 14)
    U, s, _ = np.linalg.svd(c[1:].T)
    return c[0], U[:, int((s > 1e-9 * s[0]).sum()):].T


def _paired_operators(F, Fi):
    """For k=2 the closing link enters only the left sides. Cache both right spaces and
    evaluate the left sides as products on the 3 x 3 x 3 grid, batched over the grid indices."""
    A = _q14((Fi[3] @ _RZN @ Fi[2])[None] @ (_RZN @ Fi[1])[:, None])
    B = _q14((F[0] @ _RZ @ F[1])[None] @ (_RZ @ F[2])[:, None])
    return ((_RZ @ F[4])[:, None] @ _RZ[None], _RZ @ F[0], _right_space(A),
            _RZN, (_RZN @ Fi[4])[None] @ (_RZN @ Fi[3])[:, None], _right_space(B))


_GRID3 = np.kron(np.kron(_D3, _D3), _D3)


def _paired_rows(R):
    """R retains q5, q6, q1. Only when the ranks add to eight may the independent constant
    rows and homogeneous rows in cos(q1), sin(q1) be used separately."""
    if len(R) < 8: return None
    _, se, e = np.linalg.svd(R[..., 0].reshape(len(R), 9), full_matrices=False)
    _, so, o = np.linalg.svd(R[..., 1:].reshape(len(R), 18), full_matrices=False)
    if not (min(se[1], so[5]) > 1e-8 and max(se[2], so[6]) < 1e-12): return None
    if not np.linalg.svd(R.reshape(len(R), 27), compute_uv=False)[7] > 1e-8: return None
    return e[:2].reshape(2, 3, 3), o[:6].reshape(6, 9, 2)


_POLES = np.arange(16) * (np.pi / 8)
_POLE_PHI = np.array([np.ones(16), np.cos(_POLES), np.sin(_POLES)])


def _paired_roots(E, root_tol=2e-3):
    """The two rows u(q6) annihilate (1, cos q5, sin q5). Their cross product v satisfies
    v0^2 - v1^2 - v2^2 = 0. Choose a pole away from the roots before the half-angle substitution."""
    a, b = E @ _POLE_PHI
    v = np.cross(a.T, b.T).T
    score = np.abs(v[0]**2 - v[1]**2 - v[2]**2)
    i = int(score.argmax())
    if not score[i] > 1e-16: return None
    c, s = -_POLE_PHI[1:, i]
    a, b = E @ np.array([[1., 0., 1.], [c, -2*s, -c], [s, 2*c, -s]])
    v = [np.convolve(a[j], b[k]) - np.convolve(a[k], b[j]) for j, k in ((1, 2), (2, 0), (0, 1))]
    u, w, z = [np.convolve(t, t) for t in v]
    P = (u - w - z)[::-1]
    if not abs(P[0]) > 1e-16: return None
    roots = np.roots(P)
    # For distinct nodes z_i the matrix diag(z) - weights * ones^T has characteristic polynomial
    # P/P[0], with weights_i = P(z_i)/(P[0] prod_{j != i}(z_i - z_j)). Enlarge its Gershgorin
    # disks to centers z_i, including a polynomial evaluation margin. Each must isolate one root.
    dist = np.abs(roots[:, None] - roots)
    den = abs(P[0]) * np.prod(dist + np.eye(8), axis=1)
    if not (den > 0).all(): return None
    radius = 8 * (np.abs(np.polyval(P, roots)) + 64 * _EPS * np.polyval(np.abs(P), np.abs(roots))) / den
    np.fill_diagonal(dist, np.inf)
    if not (dist > radius[:, None] + radius).all(): return None
    im = np.abs(roots.imag)
    if ((im > 0) & ((im <= radius) | (2 * im <= root_tol * (1 + np.abs(roots)**2)))).any(): return None
    return _wrap(_POLES[i] - np.pi + 2 * np.arctan(roots.real[im == 0]))


def _dq(T):
    """the unit dual quaternion of a rigid transform"""
    R = T; tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        v = math.sqrt(tr + 1.0) * 2; q = [0.25 * v, (R[2, 1] - R[1, 2]) / v, (R[0, 2] - R[2, 0]) / v, (R[1, 0] - R[0, 1]) / v]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        v = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2; q = [(R[2, 1] - R[1, 2]) / v, 0.25 * v, (R[0, 1] + R[1, 0]) / v, (R[0, 2] + R[2, 0]) / v]
    elif R[1, 1] > R[2, 2]:
        v = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2; q = [(R[0, 2] - R[2, 0]) / v, (R[0, 1] + R[1, 0]) / v, 0.25 * v, (R[1, 2] + R[2, 1]) / v]
    else:
        v = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2; q = [(R[1, 0] - R[0, 1]) / v, (R[0, 2] + R[2, 0]) / v, (R[1, 2] + R[2, 1]) / v, 0.25 * v]
    q = np.array(q); return np.concatenate([q, 0.5 * _qmul(np.array([0.0, T[0, 3], T[1, 3], T[2, 3]]), q)])


def _link_kind(G):
    """the axes of two neighbouring joints, the z axis before the link G and the z axis after it: 0 skew, 1 meeting,
    2 parallel, 3 on one line"""
    cx, cy = -G[1, 2], G[0, 2]
    if cx * cx + cy * cy < 1e-18: return 3 if G[0, 3] ** 2 + G[1, 3] ** 2 < 1e-18 else 2
    d = cx * G[0, 3] + cy * G[1, 3]; ln = math.sqrt(G[0, 3] ** 2 + G[1, 3] ** 2 + G[2, 3] ** 2)
    return 1 if abs(d) < 1e-9 * max(1.0, ln) else 0


def _link_moment(G):
    """the mutual moment of the two axes that the link G joins: their distance times the sine of their angle"""
    return abs(-G[1, 2] * G[0, 3] + G[0, 2] * G[1, 3])


def _pivots(A, steps):
    """the first pivots of an elimination with complete pivoting, in absolute value (0 for those after a vanishing one)"""
    U = np.array(A, float); n = len(U); out = [0.0] * steps
    for k in range(steps):
        i, j = divmod(int(np.abs(U[k:, k:]).argmax()), n - k); i += k; j += k; out[k] = abs(U[i, j])
        if out[k] == 0: break
        U[[k, i]] = U[[i, k]]; U[:, [k, j]] = U[:, [j, k]]
        U[k + 1:, k:] -= np.outer(U[k + 1:, k] / U[k, k], U[k, k:])
    return out


def _span(V, tol=1e-9):
    """orthonormal rows that span the rows of V: Gram-Schmidt with the largest remaining row first, each new row
    orthogonalized twice.  Their number is the rank of V within the relative tolerance tol."""
    A = np.array(V, float); n = A.shape[1]; n2 = (A * A).sum(1); out = np.zeros((0, n)); top = 0.0
    while len(out) < n:
        p = int(np.argmax(n2))
        if len(out) == 0: top = n2[p]
        if top == 0 or not n2[p] > tol * tol * top: break
        b = A[p].copy()
        for _ in range(2): b -= out.T @ (out @ b)
        v = b @ b; n2[p] = 0.0
        if not v > tol * tol * top: continue
        b /= math.sqrt(v); out = np.vstack([out, b])
        live = n2 > 0; A[live] -= np.outer(A[live] @ b, b); n2[live] = (A[live] * A[live]).sum(1)
    return out


def _complement(basis):
    """orthonormal rows orthogonal to the orthonormal rows of basis"""
    E = np.eye(basis.shape[1])
    for _ in range(2): E -= (E @ basis.T) @ basis
    return _span(E, 1e-6)


def _group_poses(g1, g6):
    """The eight dual quaternions  e'_d g1* e'_e g6* e'_f  (row 4d + 2e + f, e' = 1 or -k): what three neighbouring joints
    can make, g6 being the link between the first two of them and g1 the link between the last two."""
    v = np.array([g6 * _CONJ8, -(_RK @ (g6 * _CONJ8))])                           # g6* e'_f
    v = np.stack([v, -(v @ _LK.T)])                                              # e'_e g6* e'_f           [e, f]
    v = v @ _dq_left(g1 * _CONJ8).T                                              # g1* e'_e g6* e'_f
    return np.stack([v, -(v @ _LK.T)]).reshape(8, 8)                             # e'_d ...                [d, e, f]


def _group_measure(g1, g6):
    """How far three neighbouring joints are from a special group: the size of the fifth direction of their eight poses
    relative to the first (0 for a special group, whose poses span four dimensions)."""
    A = _group_poses(g1, g6); n2 = (A * A).sum(1); top = 0.0
    for r in range(4):
        p = int(np.argmax(n2))
        if r == 0: top = n2[p]
        if not n2[p] > 0: return 0.0
        b = A[p] / math.sqrt(n2[p]); n2[p] = -1.0
        live = n2 >= 0; A[live] -= np.outer(A[live] @ b, b); n2[live] = (A[live] * A[live]).sum(1)
    return math.sqrt(max(float(n2.max()), 0.0) / top)


def _group_special(g1, g6):
    """whether three neighbouring joints are a special group: their eight poses span exactly four dimensions (the three axes
    pass through one point, or are all parallel)"""
    return len(_span(_group_poses(g1, g6))) == 4


def _fold_measure(ga, gb):
    """How far three neighbouring joints are from a group in which the middle joint can bring the axes of the two outer
    joints onto one line (0 if it can; such a posture is singular).  ga: the link between the first two joints, gb: the
    link between the last two.  With i the imaginary unit, a joint at tan(q / 2) = +-i is the factor 1 +- i k, and
    (1 + i k)(1 - i k) = 0.  The product  (1 + i k) ga e gb (1 + s i k),  e = 1 or k, s = -1 for the same direction of the
    two axes and +1 for opposite directions, is  X - s k X k + i (k X + s X k)  with X = ga e gb.  It vanishes for a real
    angle of the middle joint if its values for e = 1 and e = k are dependent over the reals: the measure is the smaller
    singular value of these two vectors of 16 numbers.  Where it vanishes the whole left side of a loop vanishes for every
    target: a root that belongs to no solution."""
    X = (_dqmul(ga, gb), _dqmul(_RK @ ga, gb)); best = math.inf
    for s in (-1.0, 1.0):
        P = [np.concatenate([x - s * (_RK @ (_LK @ x)), _LK @ x + s * (_RK @ x)]) for x in X]
        uu, vv, uv = float(P[0] @ P[0]), float(P[1] @ P[1]), float(P[0] @ P[1])
        best = min(best, math.sqrt(max(0.5 * ((uu + vv) - math.sqrt((uu - vv) ** 2 + 4 * uv * uv)), 0.0)))
    return best


def _pair_equations(g):
    """The loop with the links g (dual quaternions) and its joints 5 and 6 eliminated linearly:
        g6 z1 g1 z2 g2 z3 g3 z4 g4 = lambda z6^-1 g5^-1 z5^-1.
    The right side spans four dimensions; on their complement the left side gives four equations, multilinear in the
    half-angle (cos, sin) of the joints 1 .. 4.  Returns C[j, a, b, c, d], the four equations; Bq[j, a, b, c, d], the
    coordinates of the left side in an orthonormal basis of the span; and Rinv, the inverse of the 4 x 4 matrix of the
    coordinates of the four generators e'_e g5^-1 e'_f of the span (index 2e + f, e' = 1 or -k).  At a solution, with u the
    products of the (cos, sin) of the four left joints, Rinv Bq u = lambda (c6 c5, c6 s5, s6 c5, s6 s5).  None if the span
    is not of dimension four."""
    c5 = g[4] * _CONJ8; Mv = np.array([c5, -(_RK @ c5), -(_LK @ c5), _LK @ (_RK @ c5)])
    basis = _span(Mv)
    if len(basis) != 4: return None
    N = _complement(basis)
    if len(N) != 4: return None
    v = np.array([g[5], _RK @ g[5]])                                             # g6 e_a, e = 1 or k
    for link in g[:3]:
        v = v @ _dq_right(link).T; v = np.stack([v, v @ _RK.T], axis=-2)         # ... g e_b
    L = v @ _dq_right(g[3]).T                                                    # [a, b, c, d, 8]
    try: Rinv = np.linalg.inv(basis @ Mv.T)
    except np.linalg.LinAlgError: return None
    return np.einsum('jn,abcdn->jabcd', N, L), np.einsum('jn,abcdn->jabcd', basis, L), Rinv


def _sign(p):
    s = 1
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]: s = -s
    return s


def _dixon_table():
    """TAB[row, col, subset]: the entry (row, col) of the Dixon matrix of four polynomials that are linear in each of three
    unknowns x1, x2, x3 is  sum TAB * (4 x 4 minor of their 4 x 8 coefficient matrix, columns in the subset).
    Rows: x2^i x3^j (index 3i + j, i <= 1, j <= 2); columns: x1^i x2^j (index 2i + j, i <= 2, j <= 1).  The Dixon polynomial is
        det [ P1(x2, x3), P2(a1, x3), P3(a1, a2), P0(a1, a2) ],
    P1 = coefficient of x1, P2 = coefficient of x2 at x1 = a1, P3 = coefficient of x3 at (a1, a2), P0 the value at
    (a1, a2, 0); it vanishes when (x1, x2, x3) or (a1, a2, a3) is a common root."""
    subsets = list(itertools.combinations(range(8), 4)); where = {t: i for i, t in enumerate(subsets)}; full = {}
    for b, c, a1, c1, a2, b2, a3, b3 in itertools.product((0, 1), repeat=8):
        vec = (4 + 2 * b + c, 4 * a1 + 2 + c1, 4 * a2 + 2 * b2 + 1, 4 * a3 + 2 * b3)
        if len(set(vec)) < 4: continue
        key = (b, c + c1, a1 + a2 + a3, b2 + b3, where[tuple(sorted(vec))]); full[key] = full.get(key, 0) + _sign(vec)
    TAB = np.zeros((6, 6, len(subsets)))
    for (i2, i3, j1, j2, t), v in full.items():
        if v: TAB[3 * i2 + i3, 2 * j1 + j2, t] = v
    return np.array(subsets), TAB


_SUB, _TAB = _dixon_table()
_PICK = np.array(list(itertools.product((0, 1), repeat=4))); _DEG = _PICK.sum(1)   # 16 x 4: each column taken from the constant or the linear part


def _dixon(C, hidden):
    """D[m], m = 0 .. 4: the 6 x 6 Dixon matrix is  sum D[m] x^m,  x = tan(q / 2) of the hidden joint (0 or 3 among the four
    left joints); the three other joints, in their order, are the unknowns x1, x2, x3 of the table."""
    Cp = np.moveaxis(C, 1 + hidden, -1).reshape(4, 8, 2)                         # [equation, 4a + 2b + c, power of x]
    mats = Cp[:, _SUB, :][:, :, np.arange(4)[None, :], _PICK].transpose(1, 2, 0, 3)          # 70 x 16 x 4 x 4
    dets = np.linalg.det(mats); PI = np.stack([dets[:, _DEG == m].sum(1) for m in range(5)], 1)
    return np.einsum('rcs,sm->mrc', _TAB, PI)


def _dixon_roots(D, root_tol=2e-3):
    """The real roots of the hidden angle from the Dixon matrix D.  The hidden angle is turned by the one of four angles
    that gives the best conditioned leading matrix; with X[m] = L^-1 D'[m] the roots are the eigenvalues of the companion
    matrix of  x^4 + X3 x^3 + X2 x^2 + X1 x + X0.  Its eigenvalues +-i (four times each) belong to no solution; their
    invariant subspace is [y; -y], y in the null space of K = [[E, F], [F, -E]], E = I + X0 - X2, F = X1 - X3 (rank 4).
    With an orthonormal basis Yp of the rows of K, the companion matrix restricted to the complement
    [[I, Yp'], [I, -Yp']] / sqrt(2) is 16 x 16.  On an arm in which the joint between two axes can bring them onto one line,
    a product of three joint factors vanishes at +-i for every target, and the roots +-i have five or six eigenvectors
    each: K then has rank 2 or 0, its null space is taken out as it is, and the matrix that is left is 14 x 14 or 12 x 12.
    Returns the angles (roots closer than 1e-9 once) and the number of
    eigenvalues that count as real, -1 if one is too close to tell (as in roots_q4_16); None if the matrix is not fit for
    this target (condition number above the limit, or the roots +-i cannot be removed)."""
    best = None
    for d in _DELTAS:
        t = math.tan(d / 2); L = D[4] - t * (D[3] - t * (D[2] - t * (D[1] - t * D[0])))
        try: Li = np.linalg.inv(L)
        except np.linalg.LinAlgError: continue
        cn = np.abs(L).sum(0).max() * np.abs(Li).sum(0).max()
        if best is None or cn < best[0]: best = (cn, t, d, Li)
        if cn < 1e3: break
    if best is None or not best[0] <= _DIXON_LIMIT: return None
    cn, t, d, Li = best; P = np.polynomial.polynomial; Dr = np.zeros((5, 6, 6))
    for m in range(5):                                                           # D((x' + t) / (1 - t x')) (1 - t x')^4
        c = P.polymul(P.polypow([t, 1.0], m), P.polypow([1.0, -t], 4 - m))
        for j in range(len(c)): Dr[j] += c[j] * D[m]
    X0, X1, X2, X3 = (Li @ Dr[j] for j in range(4)); I6, O6 = np.eye(6), np.zeros((6, 6))
    E, F = I6 + X0 - X2, X1 - X3; G = np.hstack([E, F])
    sv, Vh = np.linalg.svd(np.vstack([G, np.hstack([F, -E])]))[1:]
    size = max(1.0, max(float(np.abs(M).max()) for M in (X0, X1, X2, X3)))
    nr = int((sv > 1e-8 * sv[0]).sum()) if sv[0] > 1e-8 * size else 0             # the independent rows of K; none if K vanishes
    if nr > 4 or nr % 2: return None                                             # more than four: other roots at +-i
    Yp = Vh[:nr].T
    S1 = np.block([[O6, 2 * I6], [I6 - X0 - X2, -X1 - X3]]); S3 = np.block([[O6, O6], [I6 + X0 + X2, X1 + X3]])
    S4 = np.block([[O6, 2 * I6], [-I6 + X0 - X2, X1 - X3]])
    A = 0.5 * np.vstack([np.hstack([S1, np.vstack([np.zeros((6, nr)), -G @ Yp])]), np.hstack([Yp.T @ S3, Yp.T @ S4 @ Yp])])
    z = np.linalg.eigvals(A); x, y = z.real, z.imag; im = 2 * np.abs(y) / (1 + x * x + y * y)
    slack = 4 * cn * math.sqrt(_EPS); real = im <= root_tol
    nreal = -1 if ((im > root_tol) & (im <= root_tol + slack)).any() else int(real.sum())
    th = np.sort(_wrap(d + 2 * np.arctan(x[real])))
    return (th[np.r_[True, np.diff(th) > 1e-9]] if len(th) else th), nreal


def _split(P, R):
    """The two arrays a P + b R that are products, for 3 x 2 arrays P and R of unit norm (rows: the factor of length three,
    (c^2, c s, s^2) of one joint; columns: the factor of length two, (c, s) of another).  For a product the 2 x 2 minors
    vanish, and so does  x1j^2 - x0j x2j  in each column: quadratics in (a, b) with the same two roots; the one with the
    largest coefficients is solved.  None if there are no two separate products."""
    quad = []
    for i, k in ((0, 1), (0, 2), (1, 2)):
        quad.append((P[i, 0] * P[k, 1] - P[i, 1] * P[k, 0], P[i, 0] * R[k, 1] + R[i, 0] * P[k, 1] - P[i, 1] * R[k, 0] - R[i, 1] * P[k, 0],
                     R[i, 0] * R[k, 1] - R[i, 1] * R[k, 0]))
    for j in (0, 1):
        quad.append((P[1, j] ** 2 - P[0, j] * P[2, j], 2 * P[1, j] * R[1, j] - P[0, j] * R[2, j] - R[0, j] * P[2, j], R[1, j] ** 2 - R[0, j] * R[2, j]))
    A, B, C = max(quad, key=lambda c: max(abs(c[0]), abs(c[1]), abs(c[2]))); size = max(abs(A), abs(B), abs(C)); disc = B * B - 4 * A * C
    if not (size > 1e-8 and disc > 1e-10 * size * size): return None
    w = -0.5 * (B + (math.sqrt(disc) if B >= 0 else -math.sqrt(disc))); out = [w * P + A * R, C * P + w * R]
    for X in out:                                                               # each is a product by every one of the conditions
        worst = max([abs(X[i, 0] * X[k, 1] - X[i, 1] * X[k, 0]) for i, k in ((0, 1), (0, 2), (1, 2))] + [abs(X[1, j] ** 2 - X[0, j] * X[2, j]) for j in (0, 1)])
        if not worst < 1e-6 * (X * X).sum(): return None
    return out


def _dixon_read(lp, ths, tol=1e-6):
    """The solutions at the roots ths of the hidden angle, read from the Dixon matrix there (lp: what _dixon_loop keeps).  At
    a solution the monomials x2^i x3^j are a left null vector of the matrix and the monomials x1^i x2^j a right one.  At a
    simple root each is unique, and the two give the three angles.  At a root that two solutions share the matrix has rank
    4: the null vectors of each side span two dimensions, and the two vectors of the form of the monomials in that span
    are the two solutions (_split); a right and a left one belong together if they give the same angle of the middle joint
    and solve the four equations.  The left side of the loop is then known, and its coordinates in the span of the right
    side are lambda (c6 c5, c6 s5, s6 c5, s6 s5): the two eliminated angles.  The matrices of all roots are decomposed
    in one call.  Returns, for each root, the list of the solutions read (six angles in the order of the joints of the
    loop): one, two, or none if the matrix has neither rank there or what is read does not solve the four equations to tol."""
    ths = np.atleast_1d(np.asarray(ths, float)); ch, sh = np.cos(ths / 2), np.sin(ths / 2); D = lp['D']
    pw = np.stack([ch ** 4, ch ** 3 * sh, ch * ch * sh * sh, ch * sh ** 3, sh ** 4])
    Us, svs, Vhs = np.linalg.svd(np.einsum('mn,mij->nij', pw, D))
    a3 = lambda r: 2 * (math.atan2(r[1], r[0]) if abs(r[0]) >= abs(r[2]) else math.atan2(r[2], r[1]))    # (c^2, c s, s^2) up to a factor

    def angles(X):                                                              # 3 x 2: the joint of the rows, the joint of the columns
        i = int(np.argmax((X * X).sum(1))); return a3(X[:, int(np.argmax((X * X).sum(0)))]), 2 * math.atan2(X[i, 1], X[i, 0])

    def finish(th, qa, qb, qc):
        q = [qa, qb, qc]; q.insert(lp['hidden'], th); u = [np.array([math.cos(x / 2), math.sin(x / 2)]) for x in q]
        if not np.abs(np.einsum('jabcd,a,b,c,d->j', lp['C'], *u)).max() < tol: return None
        m = lp['Rinv'] @ np.einsum('jabcd,a,b,c,d->j', lp['Bq'], *u)              # (c6, s6) x (c5, s5), index 2e + f
        if not abs(m[0] * m[3] - m[1] * m[2]) < 1e-4 * (m @ m): return None
        q6 = 2 * (math.atan2(m[2], m[0]) if m[0] ** 2 + m[2] ** 2 >= m[1] ** 2 + m[3] ** 2 else math.atan2(m[3], m[1]))
        q5 = 2 * (math.atan2(m[1], m[0]) if m[0] ** 2 + m[1] ** 2 >= m[2] ** 2 + m[3] ** 2 else math.atan2(m[3], m[2]))
        return q + [q5, q6]

    out = []
    for th, U, sv, Vh in zip(ths, Us, svs, Vhs):
        got = []
        if sv[4] > 1e-9 * sv[0] and sv[5] < 1e-4 * sv[4]:                          # rank 5: one solution
            qa, qb2 = angles(Vh[5].reshape(3, 2)); qc, qb = angles(U[:, 5].reshape(2, 3).T)
            if abs(_wrap(qb - qb2)) < 1e-3:
                q = finish(th, qa, qb, qc)
                if q is not None: got = [q]
        elif sv[3] > 1e-9 * sv[0] and sv[4] < 1e-4 * sv[3]:                        # rank 4: two solutions share the root
            vs = _split(Vh[4].reshape(3, 2), Vh[5].reshape(3, 2)); ws = _split(U[:, 4].reshape(2, 3).T, U[:, 5].reshape(2, 3).T)
            if vs is not None and ws is not None:
                R = [angles(X) for X in vs]; Lf = [angles(X) for X in ws]
                for qa, qb2 in R:
                    for qc, qb in Lf:
                        q = finish(th, qa, qb, qc) if abs(_wrap(qb - qb2)) < 1e-3 else None
                        if q is not None: got.append(q)
                if len(got) != 2: got = []                                          # the pairs are not told apart
        out.append(got)
    return out


class UfcaIK:
    def __init__(self, B, Fs, tol=1e-12, kept=None, seed=0, limits=None, *, include_near_singular=True):
        """kept: None (choose automatically) or the index k of a kept triple, joints (k+3, k+4, k+5) counted cyclically;
        tol: largest pose residual of a returned solution, with lengths in units of the size of the arm (a candidate counts
        only when the Newton steps have converged);
        limits: None (or False) or six entries (lower, upper) in radians or None: they set the form and the order of the
        solutions"""
        self.include_near_singular = bool(include_near_singular)
        self._lim = _limits(limits)
        self.B, self.Fs, self.tol = np.array(B, float), [np.array(F, float) for F in Fs], tol
        size = sum(np.linalg.norm(F[:3, 3]) for F in self.Fs)          # the size of the arm: the sum of the lengths of the six
        if size > 50:                                                  # link offsets, which no reach of the arm can exceed
            _reject_link_lengths()
        # Every computation is made with lengths in units of the size of the arm: the links here, each target where it enters
        # (_unit).  The tests then mean the same for a small and a large arm, and for any unit of length.
        self._size = size if size > 0 else 1.0
        self._Bu, self._Fu = _scaled(self.B, 1 / self._size), [_scaled(F, 1 / self._size) for F in self.Fs]
        self._Fi = [np.linalg.inv(x) for x in self._Fu]; self._L = {}
        for k in range(6):                                             # left sides that do not depend on the target
            G = self._Fu[k:5] + [None] + self._Fu[:k]; Gi = self._Fi[k:5] + [None] + self._Fi[:k]
            self._L[k] = (_left_A(G) if k not in (1, 2, 3) else None, _left_B(Gi) if k not in (2, 3, 4) else None)
        self._kept, self._free, self._seed = kept, kept is None, seed  # free: the set of retained joints is chosen per target
        self._np, self._nf, self._stale = [0] * 6, [0] * 6, 0           # passes and failures of each set
        # The geometry of the links that decides how a target is solved.  Pair p: the joints p + 1 and p + 2, p = 0 .. 4.
        # Group g: the joints g + 1, g + 2, g + 3, g = 0 .. 3.  The pair of the joints 6 and 1 and the groups that hold it
        # depend on the target.
        self._gF = [_dq(F) for F in self._Fu]
        self._pair_kind = [_link_kind(F) for F in self._Fu[:5]]         # 0 skew, 1 meeting, 2 parallel, 3 on one line
        self._pair_mu = [0.0 if kd else _link_moment(F) for kd, F in zip(self._pair_kind, self._Fu[:5])]
        self._group_tau = [_group_measure(self._gF[g + 1], self._gF[g]) for g in range(4)]
        # The same joints: how far from a group whose middle joint can bring its outer axes onto one line.  Set k: its hidden
        # joint (k + 4) is an outer joint of every such group, or nearly such a group; these sets are tried first.
        self._fold_tau = [_fold_measure(self._gF[g], self._gF[g + 1]) for g in range(4)]
        self._fold_ok = [all(not self._fold_tau[g] < _FOLD_NEAR or (k + 3) % 6 in (g, g + 2) for g in range(4)) for k in range(6)]
        # set k = 1 .. 4, whose eliminated joints k, k + 1, k + 2 the target does not enter: they are a special group
        self._special = [False] + [bool(self._pair_kind[k - 1] and self._pair_kind[k] and _group_special(self._gF[k], self._gF[k - 1]))
                                   for k in range(1, 5)] + [False]
        self._any_special = any(self._special)
        self._half_turn = _half_turn(self._gF) if self._free and not self._any_special else None
        if self._half_turn is not None: self._paired_ops = _paired_operators(self._Fu, self._Fi)

    @classmethod
    def from_dh(cls, *a, limits=None, include_near_singular=True, **k):
        return cls(*_dh_chain(*a, **k), limits=limits, include_near_singular=include_near_singular)

    @classmethod
    def from_urdf(cls, *a, limits=None, include_near_singular=True, **k):
        """the joint limits are read from the file; limits=[...] replaces them, limits=False sets them aside"""
        B, Fs, lim = _urdf_chain_limits(*a, **k)
        return cls(B, Fs, limits=lim if limits is None else limits, include_near_singular=include_near_singular)

    @property
    def limits(self):
        """the joint limits in use: six entries (lower, upper) or None; None if no joint has one"""
        if self._lim is None: return None
        lo, hi, has = self._lim; return [(float(lo[c]), float(hi[c])) if has[c] else None for c in range(6)]

    def _order(self, S):
        """the solutions S in their fixed order, how many lie inside the joint limits (all of them without limits), and the
        margin of each (infinite without limits)"""
        m = None
        if self._lim is not None and len(S):
            lo, hi, h = self._lim; S = S.copy()
            S[:, h] += 2 * np.pi * np.round((0.5 * (lo[h] + hi[h]) - S[:, h]) / (2 * np.pi))    # the turn nearest to the middle of the range
            m = (np.minimum(S[:, h] - lo[h], hi[h] - S[:, h]) / (hi[h] - lo[h])).min(1)
        rows = S.tolist()

        def before(i, j):
            if m is not None and abs(m[i] - m[j]) > 1e-12: return -1 if m[i] > m[j] else 1
            return next((-1 if rows[i][c] < rows[j][c] else 1 for c in range(6) if abs(rows[i][c] - rows[j][c]) > 1e-9), 0)
        idx = sorted(range(len(rows)), key=functools.cmp_to_key(before))
        return S[idx], (len(S) if m is None else int((m >= 0).sum())), (np.full(len(S), np.inf) if m is None else m[idx])

    def fk(self, q):
        q = np.asarray(q, float); M = _fk_batch(np.atleast_2d(q), self.Fs, self.B); return M[0] if q.ndim == 1 else M

    # ------------------------------------------------------------------ step 0 / 5: the kept triple
    def _unit(self, T):
        """the target T with its lengths in units of the size of the arm"""
        return T if self._size == 1.0 else _scaled(T, 1 / self._size)

    def chain(self, k, T):
        """the loop started at joint k + 1: link transforms G1 .. G6, with lengths in units of the size of the arm; the
        target sits in G[5 - k]"""
        return self._Fu[k:5] + [self._Fu[5] @ np.linalg.inv(self._unit(T)) @ self._Bu] + self._Fu[:k]

    # If neither the paired solve nor a special group settles the target, one set of retained joints is solved
    # first, from a Dixon loop if one of its two can be used (step B) and from its eight equations otherwise; the other
    # sets follow only if that set is not certified (step 7).  Which set is tried first is decided from the passes and
    # failures that the solves have counted (old counts fade), so a set that keeps failing gives way to the next one.  A pass
    # is counted for the set that is certified, a failure for the set tried first if another one is certified.  A target for
    # which no set is certified, one with a continuum of solutions for example, is not counted: it can make the problem of a
    # set fail that passes for the regular targets of the arm.  The counts only decide the order of the tries, never whether
    # a solution is found.
    def _qualifies(self, k):
        """a set qualifies unless it has failed twice or more and in more than one eighth of its counted tries"""
        f, n = self._nf[k], self._nf[k] + self._np[k]; return not (f >= 2 and f * 8 > n)

    def _first_set(self, solving=False, order=_ORDER):
        """the set that is solved first: the first one in the order (see _set_order) that qualifies; if none does, the one
        with the smallest share of failures if that share is below one half, else None (no set is preferred: all six are
        tried in their order)"""
        best, share = None, 0.5
        for k in order:
            if self._qualifies(k): return k
            f = self._nf[k] / (self._nf[k] + self._np[k])
            if f < share: best, share = k, f
        if solving:
            self._stale += 1
            if self._stale > 4096: self._np, self._nf, self._stale = [0] * 6, [0] * 6, 0      # look at the sets again
        return best

    def _learn(self, k, passed):
        if passed: self._np[k] += 1
        else: self._nf[k] += 1
        if self._np[k] + self._nf[k] >= 64: self._np[k] //= 2; self._nf[k] //= 2              # old counts fade

    def _qualifies_after_failure(self, k):
        """whether set k would qualify with one more failure counted (the counts are left as they are)"""
        a, b = self._np[k], self._nf[k] + 1
        if a + b >= 64: a //= 2; b //= 2
        return not (b >= 2 and b * 8 > a + b)

    def settle(self):
        """the first counts, from three random targets of the arm itself: the set that a solve would try is tried on them
        until it has three counted tries.  Optional: the choice of the first solves then does not rest on the caller's targets.
        The targets are solved completely, with that set alone: a pass is counted if the set is certified for the target, a
        failure if it is not and the target is not found degenerate.  On an arm whose targets are all degenerate nothing is
        counted, and the three targets are tried once."""
        if not self._free: return
        Ts = None; skipped = [0] * 6                                    # tries of a set that were not counted
        order = self._set_order(0, not self._any_special)               # random targets: the axes of joints 6 and 1 are skew
        for _ in range(18):
            k = self._first_set(False, order)
            if k is None: return
            n = self._np[k] + self._nf[k]
            if n >= 3: return
            at = n + skipped[k]
            if at >= 3: return                                          # the three targets are used up for this set
            if Ts is None: Ts = _fk_batch(np.random.default_rng(self._seed).uniform(-np.pi, np.pi, (3, 6)), self.Fs, self.B)
            self._solve(Ts[at], None, k, _others=False)
            if self._np[k] + self._nf[k] == n: skipped[k] += 1

    @property
    def triples(self):
        """the sets of retained joints that qualify at present, in the order in which they would be tried (the first one is
        tried by the next solve); makes the first counts if there are none"""
        if not self._free: return [self._kept]
        self.settle(); order = self._set_order(0, not self._any_special); good = [k for k in order if self._qualifies(k)]
        return good if good else ([self._first_set(False, order)] if self._first_set(False, order) is not None else [])

    @property
    def counts(self):
        """passes and failures of each of the six sets, as counted so far"""
        return list(self._np), list(self._nf)

    # ------------------------------------------------------------------ steps A and B: special groups, skew pairs
    def _target_class(self, T):
        """The axis of joint 6, which the target fixes, against the axis of joint 1: 0 skew, 1 the axes meet, 2 parallel,
        3 on one line; and their mutual moment (distance times the sine of their angle, lengths in units of the arm)."""
        G = self._Fu[5] @ np.linalg.inv(self._unit(T)) @ self._Bu; cx, cy = -G[1, 2], G[0, 2]
        if cx * cx + cy * cy < 1e-18: return (3 if G[0, 3] ** 2 + G[1, 3] ** 2 < 1e-18 else 2), 0.0
        d = cx * G[0, 3] + cy * G[1, 3]; ln = math.sqrt(G[0, 3] ** 2 + G[1, 3] ** 2 + G[2, 3] ** 2)
        return (1 if abs(d) < 1e-9 * max(1.0, ln) else 0), abs(d)

    def _dixon_usable(self, j, alt, cls):
        """Whether the hidden angle of set j can come from the Dixon matrix of its loop alt.  The hidden joint of set j is
        the fourth joint of the loop that starts as the set does (alt = 0) and the first joint of the loop that starts
        three joints later (alt = 1); each loop eliminates its last two joints.  A Dixon matrix is singular for every
        angle if that pair is coplanar or the three unknown joints of the loop (the left joints other than the hidden one)
        are a special group, and badly conditioned near these cases: the pair must have a mutual moment of at least
        _FIT_MIN, and the three unknown joints, if the target does not enter them, must be at least that far from a
        special group.  The same holds if the middle one of the three unknown joints can bring the axes of the two others
        onto one line (_fold_tau).  The pair of the joints 6 and 1 is joined by the target: cls is the class of the target,
        0 for skew axes, and 4 if they are skew but closer to coplanar than _FIT_MIN."""
        p = ((j + 3 if alt else j) + 4) % 6; g = (j + 4) % 6 if alt else j
        skew = cls == 0 if p == 5 else self._pair_mu[p] >= _FIT_MIN
        return skew and (g > 3 or (self._group_tau[g] >= _FIT_MIN and self._fold_tau[g] >= _FIT_MIN))

    def _dixon_possible(self, j, cls):
        return self._dixon_usable(j, 0, cls) or self._dixon_usable(j, 1, cls)

    def _set_order(self, cls, dixon):
        """the sets in the order in which they are tried for a target of class cls: first those whose hidden angle can come
        from a Dixon matrix (if dixon is set), then the others, each part in the order _ORDER.  Among the sets with a Dixon
        loop, those whose hidden joint is an outer joint of every group whose middle joint can bring its outer axes onto
        one line come first (_fold_ok): the root that belongs to no solution then lies at +-i and is taken out with the
        others; with another hidden joint it is a root of the hidden angle that the count cannot certify."""
        first = [k for k in _ORDER if dixon and self._dixon_possible(k, cls)]
        first = [k for k in first if self._fold_ok[k]] + [k for k in first if not self._fold_ok[k]]
        return first + [k for k in _ORDER if k not in first]

    def _paired_solve(self, T):
        """Path 8. Every isolated real root must account for one distinct pair before any filtering."""
        G = self.chain(2, T)
        X, Y, A, U, V, B = self._paired_ops
        W = self._Fi[1]
        # For k=2 the grid dimensions are q5, q6, q1, respectively. G[3] closes the loop.
        L = (X @ G[3])[:, :, None] @ Y
        H = (U @ np.linalg.inv(G[3]))[None, None] @ V[:, :, None]

        def left(M, space):
            c, N = space
            z = _GRID3 @ _q14(M).reshape(27, 14)
            z[0] -= c
            E = N @ z.T
            return E / np.abs(E).max()

        R = np.vstack([left(L, A), left(H, B)]).reshape(-1, 3, 3, 3)
        rows = _paired_rows(R)
        if rows is None: return None
        E, O = rows
        q6 = _paired_roots(E)
        if q6 is None or not len(q6): return None  # a nearly vanishing octic cannot certify an empty result
        # Two independent lines must give a unique q5. The six remaining rows must fix q1 modulo pi.
        d = math.sqrt(_EPS)
        phi6 = np.array([np.ones(len(q6)), np.cos(q6), np.sin(q6)])
        a, b = E @ phi6
        v = np.cross(a.T, b.T)
        if not (np.abs(v[:, 0]) > d).all(): return None
        phi5 = v / v[:, :1]
        if not (np.abs((phi5[:, 1:]**2).sum(1) - 1.) < 1e-5).all(): return None
        q5 = np.arctan2(phi5[:, 2], phi5[:, 1])
        p = (phi5[:, :, None] * phi6.T[:, None]).reshape(len(q6), 9)
        C = np.einsum('ij,kjl->ikl', p, O)
        strength = (C*C).sum(2)
        m, n = C[np.arange(len(q6)), strength.argmax(1)].T
        best = strength.max(1)
        if not (best > _EPS).all(): return None
        if not (np.abs(C[..., 0] * n[:, None] - C[..., 1] * m[:, None]) <= 1e-5 * best[:, None]).all(): return None
        q1 = np.arctan2(m, -n)
        cand = []
        for t5, t6, t1 in zip(q5, q6, q1):
            branch = self.complete(G, W, t5, t6, t1)
            if len(branch) != 1 or self._continuum: return None
            cand.append(branch[0])
        # k=2 means (q3,q4,q5,q6,q1,q2) in the relabelled chain. Check the association after Newton.
        Q = self.refine(np.roll(cand, 2, axis=1), T)
        if self._continuum or len(Q) != len(q6): return None
        if not (np.abs(_wrap(Q[:, [0, 4, 5]] - np.column_stack([q1, q5, q6]))) <= 1e-5).all(): return None
        sign, offset = self._half_turn
        mate = Q.copy()
        mate[:, 0] = _wrap(Q[:, 0] + np.pi)
        mate[:, 1:4] = _wrap(Q[:, 1:4] * sign + offset)
        S = np.vstack([Q, mate])
        M, w, o = _fk_batch(S, self._Fu, self._Bu, frames=True)
        if not np.abs(M[:, :3] - self._unit(T)[:3]).max() < self.tol: return None
        i, j = np.triu_indices(len(S), 1)
        if not (np.linalg.norm(_wrap(S[i] - S[j]), axis=1) > 1e-5).all(): return None
        # Return to the original solve if rounding may affect a near-singular label.
        sv = np.linalg.svd(np.concatenate([np.cross(o, w), w], axis=2), compute_uv=False)
        if not (np.abs(sv[:, -1] - 1e-3) > 1e-3 * d).all(): return None
        return S, len(R)

    def _group_solve(self, T, k):
        """Step A.  The set k if its three eliminated joints are a special group.  With N the complement of the span of
        the group and the kept joints 3, 4, 5,
            N ( g2 z3 g3 z4 g4 z5 g5 ) = 0 :   four equations, linear in (cos, sin) of half of each kept angle.
        With the middle angle hidden,  K(q4) m = 0,  K = K0 cos(q4/2) + K1 sin(q4/2)  4 x 4,  m = (c3 c5, c3 s5, s3 c5, s3 s5).
        The roots are at most four; the outer angles come from the null vector, which is a product (two solutions that
        share the hidden angle are the two products in a null space of dimension two), and the eliminated joints from
        complete().  Anything uncertain rejects the result.  Returns None if the group is not special, False if the result
        is rejected, else a dictionary: S (the solutions; none if the problem certainly has no solution), k, roots, degree."""
        G = self.chain(k, T); g = [_dq(x) for x in G]
        basis = _span(_group_poses(g[0], g[5]))
        if len(basis) != 4: return None
        N = _complement(basis)
        if len(N) != 4: return None
        v = np.array([g[1], _RK @ g[1]]) @ _dq_right(g[2]).T                               # g2 e_a g3, e = 1 or k   [a]
        v = np.stack([v, v @ _RK.T], axis=1) @ _dq_right(g[3]).T                           # ... e_b g4              [a, b]
        v = np.stack([v, v @ _RK.T], axis=2) @ _dq_right(g[4]).T                           # ... e_c g5              [a, b, c]
        K = np.einsum('jn,abcn->bjac', N, v).reshape(2, 4, 4)                              # K0, K1; columns 2a + c
        # K(q* + 2 psi) = A cos(psi) + B sin(psi),  A = K(q*),  B = K(q* + pi):  tan(psi) = -eig(B^-1 A)
        best = None
        for d in _DELTAS:
            c, sn = math.cos(d / 2), math.sin(d / 2); Bm = -K[0] * sn + K[1] * c
            try: Bi = np.linalg.inv(Bm)
            except np.linalg.LinAlgError: continue
            cn = np.abs(Bm).sum(0).max() * np.abs(Bi).sum(0).max()
            if best is None or cn < best[0]: best = (cn, d, -Bi @ (K[0] * c + K[1] * sn))
            if cn < 1e3: break
        if best is None or not best[0] <= 1e7: return False
        cn, d, Mx = best; lam = np.linalg.eigvals(Mx); x, y = lam.real, lam.imag
        im = 2 * np.abs(y) / (1 + x * x + y * y)
        if ((im > 2e-3) & (im <= 2e-3 + 4 * cn * math.sqrt(_EPS))).any(): return False     # real or not: undecided
        degree = 2 if ((np.abs(x) < 1e-6) & (np.abs(np.abs(y) - 1) < 1e-6)).sum() >= 2 else 4   # two roots at +-i: no solution there
        th = np.sort(_wrap(d + 2 * np.arctan(x[im <= 2e-3])))
        if len(th) > 1 and th[0] + 2 * np.pi - th[-1] <= 1e-9: th = np.r_[th[-1] - 2 * np.pi, th[:-1]]   # two roots across the cut at pi
        cand = []; W = np.linalg.inv(G[5]); r = 0; products = 0     # products: real product vectors found
        split = False; split_tol = max(1e-5, 4 * cn * math.sqrt(_EPS))   # split: a root counted once may be half of a double root
        while r < len(th):
            # Roots closer than 1e-9 are one root.  Two solutions can share it: the matrix then has a null space of dimension
            # two, and the products in it are the two roots of a quadratic.
            e = r + 1
            while e < len(th) and th[e] - th[e - 1] <= 1e-9: e += 1
            mult = e - r
            if mult > 2: return False
            tq = 0.5 * (th[r] + th[r + 1]) if mult == 2 else th[r]
            Kq = K[0] * math.cos(tq / 2) + K[1] * math.sin(tq / 2); _, sv, Vh = np.linalg.svd(Kq)
            if not sv[3 - mult] > 1e-7 * sv[0]: return False            # more solutions share this angle than it has roots
            if mult == 1:
                pv = _pivots(Kq, 3)                                     # the third pivot, as the compiled core tests it
                if not pv[2] > split_tol * pv[0]: split = True
            if not sv[4 - mult] < 1e-6 * sv[0]: return False            # the root is not accurate
            p = Vh[3]; ms = []
            if mult == 1:
                if not abs(p[0] * p[3] - p[1] * p[2]) < 1e-6 * (p @ p): return False       # not a product
                ms = [p]
            else:                                                       # alpha p + beta q is a product
                q = Vh[2]; dp, dq = p[0] * p[3] - p[1] * p[2], q[0] * q[3] - q[1] * q[2]
                b = p[0] * q[3] + q[0] * p[3] - p[1] * q[2] - q[1] * p[2]; disc = b * b - 4 * dp * dq
                if abs(disc) <= 1e-10 * (p @ p) * (q @ q): return False                   # the two products coincide or nearly
                if disc > 0:
                    w = -0.5 * (b + (math.sqrt(disc) if b >= 0 else -math.sqrt(disc))); ms = [w * p + dp * q, dq * p + w * q]
            products += len(ms)
            for m in ms:
                t3 = 2 * (math.atan2(m[2], m[0]) if m[0] ** 2 + m[2] ** 2 >= m[1] ** 2 + m[3] ** 2 else math.atan2(m[3], m[1]))
                t5 = 2 * (math.atan2(m[1], m[0]) if m[0] ** 2 + m[1] ** 2 >= m[2] ** 2 + m[3] ** 2 else math.atan2(m[3], m[2]))
                if len(cand) + 2 > 64: return False
                self._continuum = False; cand += self.complete(G, W, t3, float(_wrap(tq)), t5)
                if self._continuum:
                    self._continuum = False; return False
            r = e
        if not cand:
            # No real product vector at all: the 4 x 4 problem, which loses nothing for a special group, has no real solution.
            return False if products else dict(S=np.zeros((0, 6)), k=k, roots=len(th), degree=degree)
        if len(cand) > 32: return False
        Q = np.empty((len(cand), 6)); Q[:, list(range(k, 6)) + list(range(k))] = np.array(cand)
        Fs, B, Tu = self._Fu, self._Bu, self._unit(T)
        Q = _polish_batch(Q, Fs, B, Tu); res = np.abs(_pose_res_batch(Q, Fs, B, Tu)).max(1); slow = res >= 1e-12
        if slow.any():
            Q[slow] = _polish_batch(Q[slow], Fs, B, Tu, iters=24); res = np.abs(_pose_res_batch(Q, Fs, B, Tu)).max(1)
        if not (res < self.tol).all(): return False
        sv = np.linalg.svd(_res_jac_batch(Q, Fs, B, Tu)[1], compute_uv=False)
        if (sv[:, -1] < 1e-7 * sv[:, 0]).any(): return False
        if split and _near_singular_mask(Q, Fs, B).any(): return False   # near a singularity and a root that may be double
        Q = _wrap(Q)
        for i in range(1, len(Q)):
            if ((_wrap(Q[:i] - Q[i]) ** 2).sum(1) < 1e-10).any(): return False
        return dict(S=Q, k=k, roots=len(th), degree=degree)

    def _dixon_loop(self, T, j, cls):
        """the roots of the hidden angle of set j by the Dixon matrix of one of its two loops, the number of eigenvalues
        that count as real, and what the loop keeps for reading the solutions; None if no loop can be used or the matrix
        is not fit for this target"""
        for alt in (0, 1):
            if not self._dixon_usable(j, alt, cls): continue
            L = (j + 3) % 6 if alt else j; hidden = 0 if alt else 3
            pe = _pair_equations([_dq(x) for x in self.chain(L, T)])
            if pe is None: continue
            D = _dixon(pe[0], hidden); r = _dixon_roots(D)
            if r is not None: return r[0], r[1], dict(L=L, hidden=hidden, C=pe[0], Bq=pe[1], Rinv=pe[2], D=D)
        return None

    def _set_dixon(self, T, j, cls):
        """Step B.  The set j solved from a Dixon loop: a dictionary as that of _set16 (rows is 4, the four equations of the
        loop, unless a root had to be read from the eight equations), or None if no loop can be used for this target.  At
        each root the other angles are read from the null vectors of the Dixon matrix (one solution, or two that share
        the root); a root at which this does not apply is read from the eight equations of the set, built only then."""
        r = self._dixon_loop(T, j, cls)
        if r is None: return None
        th4, nreal, lp = r; self._continuum = False; G = R = W = None; cand = []
        for t4, read in zip(th4, _dixon_read(lp, th4)):
            for ql in read:
                q = np.empty(6); q[(lp['L'] + np.arange(6)) % 6] = ql; cand.append(q)
            if read: continue
            if R is None:
                G = self.chain(j, T); R, W = self.equations(G, j)
            for t3, t5 in self.read_q3q5(R, t4):
                for c in self.complete(G, W, t3, t4, t5):
                    q = np.empty(6); q[(j + np.arange(6)) % 6] = c; cand.append(q)
        S = self.refine(np.array(cand), T) if cand else np.zeros((0, 6))
        return dict(k=j, R=R, rows=4 if R is None else len(R), th4=th4, S=S, certified=len(S) == nreal, continuum=self._continuum)

    # ------------------------------------------------------------------ step 1: the merged equations
    def equations(self, G, k=None):
        """R[row, a3, a4, a5]: every row is an equation  sum R phi(q3) phi(q4) phi(q5) = 0,  phi = (1, cos, sin)"""
        Gi = [np.linalg.inv(x) for x in G]; W, Wi = Gi[5], G[5]; rows = []
        LA, LB = self._L[k] if k is not None else (None, None)
        if LA is None: LA = _left_A(G)
        if LB is None: LB = _left_B(Gi)
        YA = _q14(np.einsum('ij,bjk,kl,alm,mn->abin', Gi[1], _RZN, Gi[0], _RZN, W))          # [q1, q2, 14]
        YB = _q14(np.einsum('ij,bjk,kl,alm,mn->abin', G[4], _RZ, Wi, _RZ, G[0]))             # [q1, q6, 14]
        for Y, L in ((YA, LA), (YB, LB)):
            c, N = _right_space(Y)
            Lc = L.copy(); Lc[0, 0, 0] -= c
            E = np.einsum('rk,xyzk->rxyz', N, Lc); rows.append(E / np.abs(E).max())
        return np.concatenate(rows), W

    # ------------------------------------------------------------------ step 2: the hidden angle q4
    def roots_q4_16(self, R, root_tol=2e-3):
        """main path: the real eigenvalues of a 16 x 16 problem.  Returns the angles, regular?, and the number of
        eigenvalues that count as real, with multiplicity (roots closer than 1e-9 are returned once).  That number is -1
        if a complex eigenvalue lies so close to the real band that it may be a real one (step 7)."""
        R8 = _row_basis(R)                                              # 8 orthonormal equations
        if R8 is None: return np.zeros(0), False, 0
        M = [np.concatenate([np.einsum('rag,ak,gl->rkl', R8[:, :, b, :], P, Pp).reshape(8, 16) for P in (_PC, _PS) for Pp in (_PC, _PS)])
             for b in range(3)]                                                             # 32 x 16 each
        best = None
        for d in _DELTAS:
            ts = d + np.pi; cs, sn = np.cos(ts), np.sin(ts)
            Qf, Rf = np.linalg.qr(M[0] + M[1] * cs + M[2] * sn, mode='complete'); dg = np.abs(np.diag(Rf))
            if dg.min() <= 1e-10 * dg.max(): continue                                       # q* is a root, or the 32 rows are dependent
            Sc, Ss = Qf[:, 16:].T @ M[1], Qf[:, 16:].T @ M[2]
            P, Rp = Sc * cs + Ss * sn, Ss * cs - Sc * sn; c = np.linalg.cond(P, 1)          # in the 1-norm, as in the C++ code
            if best is None or c < best[0]: best = (c, ts, P, Rp)
            if c < 1e6: break
        if best is None or best[0] > 1e7: return np.zeros(0), False, 0
        c, ts, P, Rp = best
        # The eigenvalues tan(psi) = x / w (+ i y / w).  P^-1 R' has entries of the size of cond(P), and its eigenvalues are
        # found with an error that grows with these entries.  Above 1e6 the eigenvalues are therefore taken from the
        # pencil (R', P) itself.  slack: the error of a double root, in radians.
        z = _qz_eigvals(Rp, P) if c > 1e6 else None
        if z is None:
            lam = np.linalg.eigvals(np.linalg.solve(P, Rp)); x, y, w = lam.real, lam.imag, np.ones(len(lam))
            slack = 4 * c * math.sqrt(_EPS)
        else:
            x, y, w = z; slack = 4 * math.sqrt(_EPS * c)
        im = 2 * np.abs(y * w) / (w * w + x * x)                        # imaginary part of the angle, to first order
        real = im <= root_tol
        nreal = -1 if ((im > root_tol) & (im <= root_tol + slack)).any() else int(real.sum())
        th = np.sort(_wrap(ts + 2 * np.arctan2(x[real], w[real])))
        return (th[np.r_[True, np.diff(th) > 1e-9]] if len(th) else th), True, nreal

    def roots_q4_24(self, R):
        """last resort: two multipliers, 12 unknowns, real eigenvalues of a 24 x 24 matrix"""
        return self.roots_q4_24c(R)[:2]

    def roots_q4_24c(self, R):
        """roots_q4_24 and the condition number of the leading matrix of its quadratic problem"""
        n = len(R); G = _proj(_GM, 12, 2 * n)
        S = [G @ np.concatenate([np.einsum('rag,ak->rkg', R[:, :, b, :], P).reshape(n, 12) for P in (_PC, _PS)]) for b in range(3)]
        th, ok, cn = _mobius_roots(*S)
        if len(th):
            th = np.sort(th); th = th[np.r_[True, np.diff(th) > 1e-9]]
        return th, ok, cn

    # ------------------------------------------------------------------ step 3: q3, q5 for one q4
    def linear_q3q5(self, R, t4, *, _kernels=None):
        """the equations as a linear system in the 8 products.  Returns [(q3, q5)] or [], and whether that is conclusive:
        if not (rank < 8, or the null vector is not accurately a product because the root q4 is inaccurate), the general
        path is consulted too.  Every candidate is refined and its pose is checked, so the tests here are permissive."""
        H = np.einsum('rabg,b->rag', R, [1.0, np.cos(t4), np.sin(t4)]).reshape(len(R), 9); _, s, Vh = np.linalg.svd(H)
        if s[8] > 1e-2 * s[0]: return [], True                         # rank 9: no solution at this q4
        if s[7] <= 1e-7 * s[0]:                                       # rank < 8: several solutions share this q4
            if _kernels is not None:
                rank = int((s > 1e-7 * s[0]).sum())
                if 0 < rank <= 6:
                    _kernels.append((t4, Vh[:rank].reshape(rank, 3, 3)))
            return [], False
        m = Vh[8]
        if abs(m[0]) < 1e-9 * np.abs(m).max(): return [], False
        m = m / m[0]; c5, s5, c3, s3 = m[1], m[2], m[3], m[6]
        dev = max(abs(c3 * c3 + s3 * s3 - 1), abs(c5 * c5 + s5 * s5 - 1), abs(m[4] - c3 * c5), abs(m[5] - c3 * s5), abs(m[7] - s3 * c5), abs(m[8] - s3 * s5))
        return ([(np.arctan2(s3, c3), np.arctan2(s5, c5))] if dev < 0.3 else []), dev < 1e-6

    def roots_q3q5(self, R, t4, sing_tol=1e-3):
        """general path: q3 from a 6 x 6 eigenvalue problem, q5 from a null vector (a conic when it is two-dimensional);
        with the roles of q3 and q5 exchanged if that 6 x 6 problem is the better conditioned one"""
        n = len(R); K = np.einsum('rabg,b->rag', R, [1.0, np.cos(t4), np.sin(t4)])        # K[row, a3, a5]
        G3 = _proj(_G3, 3, n); out = []; best = None
        for swap in (False, True):
            Kx = K.transpose(0, 2, 1) if swap else K
            th3, ok, cnd = _mobius_roots(G3 @ Kx[:, 0], G3 @ Kx[:, 1], G3 @ Kx[:, 2])
            if best is None or cnd < best[0]: best = (cnd, Kx, th3, ok, swap)
            if cnd < 1e6: break
        _, K, th3, ok, swap = best
        if not ok: self._continuum = True                                                # the angle is not determined at this q4
        J = np.diag([1.0, -1.0, -1.0]); scale = np.linalg.norm(K)
        for t3 in th3:
            Kz = K[:, 0] + K[:, 1] * np.cos(t3) + K[:, 2] * np.sin(t3)                     # n x 3, times (1, cos q5, sin q5)
            _, s, Vh = np.linalg.svd(Kz)
            if s[0] <= 1e-7 * scale:                                                       # K vanishes: every value of the other angle
                self._continuum = True; continue                                           # solves the equations here, a continuum
            if s[2] > sing_tol * s[0]: continue                                            # a root of the projection only
            if s[1] > sing_tol * s[0]:
                v = Vh[2]
                if abs(v[0]) > 1e-9 and abs(np.hypot(v[1], v[2]) / abs(v[0]) - 1) < 0.1: out.append((t3, np.arctan2(v[2] / v[0], v[1] / v[0])))
            else:                                                                          # two-dimensional null space: a conic
                Nn = Vh[1:].T; Q2 = Nn.T @ J @ Nn; a, b, c = Q2[0, 0], Q2[0, 1], Q2[1, 1]
                cands = []
                if abs(c) > 1e-12 * max(abs(a), abs(b), 1e-300):
                    disc = b * b - a * c
                    if disc >= -1e-12 * (b * b + abs(a * c)):
                        rt = np.sqrt(max(disc, 0.0)); cands = [np.array([1.0, (-b + rt) / c]), np.array([1.0, (-b - rt) / c])]
                else: cands = [np.array([0.0, 1.0])] + ([np.array([1.0, -a / (2 * b)])] if abs(b) > 1e-300 else [])
                for x in cands:
                    v = Nn @ x
                    if abs(v[0]) > 1e-9: out.append((t3, np.arctan2(v[2] / v[0], v[1] / v[0])))
        return [(b, a) for (a, b) in out] if swap else out

    def read_q3q5(self, R, t4, *, _kernels=None):
        pairs, sure = self.linear_q3q5(R, t4) if _kernels is None else self.linear_q3q5(R, t4, _kernels=_kernels)
        return pairs if sure else pairs + self.roots_q3q5(R, t4)

    # ------------------------------------------------------------------ step 4: q1, q2, q6 in closed form
    def complete(self, G, W, t3, t4, t5):
        """angles of the relabelled chain: the line of joint 6, seen from frame 2 and through G1, G2 from the first frame"""
        X = _rz(t3) @ G[2] @ _rz(t4) @ G[3] @ _rz(t5) @ G[4]
        V = G[1] @ X; vu, vp = V[:3, 2], V[:3, 3]; wu, wp = W[:3, 2], W[:3, 3]
        R1, t1 = G[0][:3, :3], G[0][:3, 3]; f3 = R1[2]; g = t1 @ R1
        row = lambda h, v: [h[0] * v[0] + h[1] * v[1], h[1] * v[0] - h[0] * v[1]]          # h . Rz(q2) v = row . (cos q2, sin q2) + h_z v_z
        A = np.array([row(f3, vu), row(f3, vp), row(2 * g, vp), row(g, vu)])
        b = np.array([wu[2] - f3[2] * vu[2], wp[2] - t1[2] - f3[2] * vp[2],
                      wp @ wp - vp @ vp - t1 @ t1 - 2 * g[2] * vp[2], wp @ wu - vp @ vu - g[2] * vu[2]])
        U, s, Vh = np.linalg.svd(A); q2s = []
        if s[0] < 1e-12:                                                                   # q2 is not determined: a continuum
            self._continuum = True; return []
        if s[1] > 1e-7 * s[0]:
            x = np.linalg.lstsq(A, b, rcond=None)[0]; q2s = [np.arctan2(x[1], x[0])]
        else:                                                                              # one independent equation: two values of q2
            x0 = Vh[0] * (U[:, 0] @ b) / s[0]; h = 1 - x0 @ x0
            if h >= -1e-9: q2s = [np.arctan2(*(x0 + sg * np.sqrt(max(h, 0)) * Vh[1])[::-1]) for sg in (1, -1)]
        out = []
        for q2 in q2s:
            Y = G[0] @ _rz(q2) @ V; yu, yp = Y[:3, 2], Y[:3, 3]                            # Rz(q1) (yu, yp) = (wu, wp)
            q1 = np.arctan2(yu[0] * wu[1] - yu[1] * wu[0] + yp[0] * wp[1] - yp[1] * wp[0], yu[0] * wu[0] + yu[1] * wu[1] + yp[0] * wp[0] + yp[1] * wp[1])
            R6 = (_rz(q1) @ Y)[:3, :3].T @ W[:3, :3]
            out.append([q1, q2, t3, t4, t5, np.arctan2(R6[1, 0], R6[0, 0])])
        return out

    # ------------------------------------------------------------------ refinement, check of the pose, all solutions
    def refine(self, Q, T, *, _curves=None):
        """Newton steps on the candidates Q for the target T; those that converge are the solutions"""
        Fs, B, T = self._Fu, self._Bu, self._unit(T)
        Q = _polish_batch(Q, Fs, B, T); res = np.abs(_pose_res_batch(Q, Fs, B, T)).max(1)
        slow = res >= 1e-12                                             # inaccurate candidates (nearly multiple roots): more steps
        if slow.any():
            Q[slow] = _polish_batch(Q[slow], Fs, B, T, iters=24); res[slow] = np.abs(_pose_res_batch(Q[slow], Fs, B, T)).max(1)
        keep = res < self.tol; Q, res = Q[keep], res[keep]              # not converged on the target: no solution
        flat = None
        if len(Q):                                                      # a solution with a singular Jacobian (a multiple solution
            sv = np.linalg.svd(_res_jac_batch(Q, Fs, B, T)[1], compute_uv=False)                  # or a point of a continuum):
            if (sv[:, -1] < 1e-7 * sv[:, 0]).any(): self._continuum = True                           # the target is not regular
            # Where the sixth singular value is below 1e-10 of the first, the pose is flat: postures up to 1e-4 or 1e-3 rad
            # away meet it within the tolerance, and several candidates can converge to different ones of them.  Two such
            # solutions closer than 1e-3 rad are one solution.
            flat = sv[:, -1] <= 1e-10 * sv[:, 0]
            if _curves is not None:
                # For spatial twist (v,w), the squared residual velocity is
                # |v+w x p|² + 2|w|² <= (3+|p|²)(|v|²+|w|²). The FK position
                # differs from T by at most sqrt(3)*tol. A conservative upper
                # bound on the norm ratio lets the existing SVD clear all
                # accepted rows. Ambiguous cases keep the spatial check.
                bound = 2. + np.linalg.norm(T[:3, 3]) + 2.*self.tol
                _curves['clear_points'] = sv[:, -1].min() > 1.e-3*bound
        return np.array(_unique([_wrap(q) for q in Q], res, flat=flat)).reshape(-1, 6)

    def ik(self, T, info=None, *, include_near_singular=None):
        """include_near_singular: True or False for this target; None takes the value given at construction."""
        include = self.include_near_singular if include_near_singular is None else include_near_singular
        return self._solve(_target(T), info, None if self._free else self._kept, include, _pick=self._free)

    def ik_with_curves(self, T, *, step=0.06, whole=True, info=None, include_near_singular=None):
        """Q, curves: the solutions of a target that may have infinitely many.

        Q is an (n, 6) array of the isolated solutions.  For a target without a curve it is what ik(T) returns: the same
        rows in the same order.  curves is a list with one (m, 6) array for each curve of solutions.  The rows of an
        array follow the curve, every row is a solution, and neighbouring rows are at most step radians apart (norm of
        the six angle differences, each taken in (-pi, pi]).  A whole curve is closed: after its last row comes its first
        one again, which is not repeated.  A solution that lies on a curve is not in Q.

        whole=False keeps only the rows of Q and the stretches of the curves that lie inside the joint limits.
        info receives regular, path, inside, margin, near_singular, near_singular_mask and filtered_near_singular for the
        rows of Q, as in ik, and closed: for each array, whether it is a whole closed curve.
        include_near_singular=False leaves the near-singular rows of Q out; the curves are not changed.

        The target is first solved as ik solves it.  If that solve certifies the target as regular and none of its rows
        is near singular, the target has no curve.  Otherwise the curves are searched for: the target is solved again by
        the eight equations, whose elimination the search observes.  Unless the search finds a curve, an undecided
        posture or a solution that ik has not, Q and the entries of info are those of ik.

        The search for the curves is numerical.  A curve is returned when the target is degenerate to rounding (about
        1e-13), and it is not guaranteed that every curve is found.  This implementation follows each curve step by step.
        """
        if __package__:
            from ._curve_numpy import solve
            from ._curves import TRACE_STEP, as_ik, covered, finish, validate
        else:  # used directly from a source checkout
            from _curve_numpy import solve
            from _curves import TRACE_STEP, as_ik, covered, finish, validate
        T, step = validate(T, step)
        plain = {}
        Q = self._solve(T, plain, None if self._free else self._kept, _pick=self._free)
        if not plain['regular'] or plain['near_singular']:
            points, curves, undecided, regular, path = solve(self, T, step * TRACE_STEP)
            if curves or len(undecided) or not covered(points, Q):
                return finish(self, T, points, curves, undecided, step, whole, info, include_near_singular, regular, path,
                              self.limits, self._order)
        return as_ik(Q, plain, whole, self.include_near_singular if include_near_singular is None else include_near_singular, info)

    def _set16(self, T, k, _curves=None):
        """The 16 x 16 problem of the set k of retained joints alone.  None if it fails the rank test.  Otherwise a
        dictionary: S, the solutions (refined, free of duplicates, in no fixed order); certified, whether every root
        of the hidden angle that counts as real has given a solution (step 7); continuum, the flag of a degenerate
        target; and k, R, th4 for info."""
        G = self.chain(k, T); R, W = self.equations(G, k); th4, ok, nreal = self.roots_q4_16(R)
        if not ok: return None
        self._continuum = False
        if _curves is not None:
            _curves.update(k=k, G=G, W=W, R=R, regular_pencil=True, kernels=[], clear_points=False)
        cand = []
        for t4 in th4:
            pairs = self.read_q3q5(R, t4) if _curves is None else self.read_q3q5(R, t4, _kernels=_curves['kernels'])
            cand += [q for (t3, t5) in pairs for q in self.complete(G, W, t3, t4, t5)]
        S = np.zeros((0, 6))
        if cand:
            Q = np.empty((len(cand), 6)); Q[:, list(range(k, 6)) + list(range(k))] = np.array(cand)  # back to the original numbering
            S = self.refine(Q, T) if _curves is None else self.refine(Q, T, _curves=_curves)
        return dict(k=k, R=R, rows=len(R), th4=th4, S=S, certified=len(S) == nreal, continuum=self._continuum)

    def _set24(self, T, k, _curves=None):
        """The 24 x 24 problem of the set k alone: a dictionary as that of _set16, with ok (the problem passes its test)
        in place of certified.  The roots of this problem include some that belong to no solution, so it cannot be
        certified by a count."""
        G = self.chain(k, T); R, W = self.equations(G, k); th4, ok, _ = self.roots_q4_24c(R)
        self._continuum = False
        if _curves is not None:
            _curves.update(k=k, G=G, W=W, R=R, regular_pencil=ok, kernels=[], clear_points=False)
        cand = []
        for t4 in th4:
            pairs = self.read_q3q5(R, t4) if _curves is None else self.read_q3q5(R, t4, _kernels=_curves['kernels'])
            cand += [q for (t3, t5) in pairs for q in self.complete(G, W, t3, t4, t5)]
        S = np.zeros((0, 6))
        if cand:
            Q = np.empty((len(cand), 6)); Q[:, list(range(k, 6)) + list(range(k))] = np.array(cand)
            S = self.refine(Q, T) if _curves is None else self.refine(Q, T, _curves=_curves)
        return dict(k=k, R=R, rows=len(R), th4=th4, S=S, ok=ok, continuum=self._continuum)

    def _merge(self, S, more, T):
        """S with the rows of more that it does not have, and whether a row was added.  A row is new if no row of S
        lies within 1e-5 rad of it, or within 1e-3 rad when the pose is weakly determined at the row (sixth singular
        value of the Jacobian below 1e-4 of the first): such a row is accurate to less than 1e-5 rad."""
        added = False
        for q in more:
            if len(S):
                d = np.linalg.norm(_wrap(S - q), axis=1).min()
                if d <= 1e-5: continue
                if d <= 1e-3:
                    sv = np.linalg.svd(_res_jac_batch(q[None], self._Fu, self._Bu, self._unit(T))[1][0], compute_uv=False)
                    if sv[-1] <= 1e-4 * sv[0]: continue
            S = np.vstack([S, q]); added = True
        return S, added

    def _best24(self, T, k, failed):
        """The set whose 24 x 24 problem the fallback uses: the first one in the order whose problem is well conditioned,
        else the best conditioned one.  The order: the sets that qualify, then the others; the set k, if its 16 x 16
        problem has just failed, stands where it would stand with that failure counted.  With kept=k: that set."""
        if not self._free: return self._kept
        good = [j for j in _ORDER if (self._qualifies_after_failure(j) if failed and j == k else self._qualifies(j))]
        best = None
        for kk in good + [j for j in _ORDER if j not in good]:
            cn = self.roots_q4_24c(self.equations(self.chain(kk, T), kk)[0])[2]
            if best is None or cn < best[0]: best = (cn, kk)
            if cn < 1e7: break
        return best[1]

    def _solve(self, T, info, k, include=True, *, _curves=None, _others=True, _pick=False):
        """T: the target; k: the set that is solved first (None: no set is given).  _pick: an ordinary solve that leaves
        the choice to the solver: try pairing and special groups, then choose the set here from the counts.
        _others=False: no other set is tried (settle).  _curves: the curve search observes one problem of the solve, the
        16 x 16 problem of the given set, or the 24 x 24 problem of the fallback if the given set fails the rank test; it
        reads the eight equations only, so pairing and steps A and B are left out for it."""
        self._continuum = False; free = self._free and _others; plain = _curves is None
        cls, mu = self._target_class(T)
        dcls = 4 if cls == 0 and mu < _FIT_MIN else cls                 # for the Dixon loops: the pair 6-1 skew, but not far enough from coplanar
        group = paired = None; special = False
        if _pick and plain:
            # Step A.  For the sets 1 .. 4 the arm alone decides whether the eliminated joints are a special group (found
            # at construction); for the sets 0 and 5 the target joins the joints 6 and 1, and the group can be special only
            # if these two axes are coplanar and so are those of the other pair of the group.
            for j in _ORDER:
                if 1 <= j <= 4:
                    if not self._special[j]: continue
                elif cls == 0 or self._pair_kind[0 if j == 0 else 4] == 0: continue
                r = self._group_solve(T, j)
                if r is None: continue
                special = True
                if r:                                                   # a result, which may be "certainly no solution"
                    group = r; break
        if _pick and plain and free and not special and self._half_turn is not None:
            try:
                with np.errstate(over='raise', divide='raise', invalid='raise'):
                    paired = self._paired_solve(T)
            except (np.linalg.LinAlgError, FloatingPointError):
                paired = None
            self._continuum = False
        if paired is not None:
            S, rows = paired
            kk, nroots, path, regular = 2, len(S) // 2, 8, True
        elif group is not None:
            S, kk, rows, nroots, path, regular = group['S'], group['k'], 4, group['roots'], group['degree'], True
        else:
            # With a special group the problem has fewer than 16 solutions.  The other roots of a Dixon matrix then belong
            # to no solution, and the count of real roots cannot certify a set: step B is used only where no group is special.
            use_dixon = plain and not self._any_special and not special
            order = self._set_order(dcls, use_dixon)
            if _pick: k = self._first_set(True, order)
            first = cert = None; pool = np.zeros((0, 6)); failed = False; solved = 0
            good = [j for j in order if j != k and self._qualifies(j)]
            rest = good + [j for j in order if j != k and j not in good]
            # Step 7.  The sets are tried in their order, the given one first, until one is certified.  The hidden angle of a
            # set comes from a Dixon loop if one can be used and its matrix is fit for this target (step B), otherwise from
            # the 16 x 16 problem of its eight equations.
            for j in ([k] if k is not None else []) + (rest if free else []):
                r = self._set_dixon(T, j, dcls) if use_dixon and self._dixon_possible(j, dcls) else None
                if r is None: r = self._set16(T, j, _curves if j == k else None)
                if r is None:
                    if j == k: failed = True
                    continue
                solved += 1
                if first is None: first = r
                if r['certified']:
                    cert = r; break
                pool, _ = self._merge(pool, r['S'], T)
            unsolved = failed or k is None                              # the given set has not been solved
            if cert is not None:
                # A row that an earlier set has found and the certified set has not is kept, and the target is then not
                # reported as regular.
                S, disagree = self._merge(cert['S'], pool, T)
                kk, rows, nroots, path = cert['k'], cert['rows'], len(cert['th4']), 16
                continuum = cert['continuum']; regular = not continuum and not disagree
                if _curves is not None and free and unsolved:
                    self._set24(T, self._best24(T, k, failed), _curves); solved += 1     # observed only: its solutions are not used
            elif free:
                # No set is certified, and the target is not reported as regular.  If the given set fails the rank test, the
                # 24 x 24 problem that the fallback chooses is solved too.  If no set has been solved, so are the 24 x 24
                # problems of the five other sets.  All solutions are returned together.
                path = 16
                if unsolved:
                    # The fallback can add rows, but cannot certify this target. Only skip it
                    # when none of the requested rows can exist and no exact count is needed.
                    if (_pick and plain and not include and info is None
                            and _all_near(self._Bu, self._Fu, self._Fi, self._unit(T), self.tol)
                            and (not len(pool) or _near_singular_mask(pool, self._Fu, self._Bu).all())):
                        return np.empty((0, 6))
                    r = self._set24(T, self._best24(T, k, failed), _curves); solved += 1
                    pool, _ = self._merge(pool, r['S'], T)
                    if first is None:
                        path, first = 24, r
                        for j in ([k] if k is not None else []) + rest:
                            if j != r['k']:
                                pool, _ = self._merge(pool, self._set24(T, j)['S'], T); solved += 1
                S, kk, rows, nroots, regular, continuum = pool, first['k'], first['rows'], len(first['th4']), False, first['continuum']
            elif first is not None:
                # One set only may be used (kept=k, or settle), and it is not certified.
                S, kk, rows, nroots, path, regular, continuum = pool, first['k'], first['rows'], len(first['th4']), 16, False, first['continuum']
            else:
                # One set only may be used, and its 16 x 16 problem fails the rank test: the 24 x 24 path.
                r = self._set24(T, self._best24(T, k, failed), _curves); solved += 1
                S, kk, rows, nroots, path, continuum = r['S'], r['k'], r['rows'], len(r['th4']), 24, r['continuum']
                regular = r['ok'] and not continuum
            self._continuum = continuum
            if _curves is not None and solved > 1:
                _curves['clear_points'] = False                         # the rows are not those of the observed problem alone
            # What the target says about the sets is counted only when it is clear: a pass for the set that is certified, a
            # failure for the given set if another one is certified (or, when no other set may be tried, if the target is
            # regular by the 24 x 24 path).  A degenerate target says nothing about the set that was tried.
            if self._free:
                if cert is not None:
                    self._learn(cert['k'], True)
                    if k is not None and cert['k'] != k: self._learn(k, False)
                elif not free and k is not None and not self._continuum and (path == 16 or regular): self._learn(k, False)
        inside = 0; margin = np.zeros(0)
        if len(S): S, inside, margin = self._order(S)                    # a fixed order, whichever way the target was solved
        if not include or info is not None:
            if _curves is not None and _curves['clear_points']:
                mask = np.zeros(len(S), dtype=bool)
            else:
                mask = _near_singular_mask(S, self._Fu, self._Bu)
            near = bool(mask.any())
            filtered = 0
            if near and not include:
                filtered = int(mask.sum())
                S, margin = S[~mask], margin[~mask]
                inside = int((margin >= 0).sum())
                mask = np.zeros(len(S), dtype=bool)
        if info is not None:
            info.update(regular=bool(regular), rows=rows, roots_q4=nroots, path=path, kept=kk,
                        inside=inside, margin=margin, near_singular=near, near_singular_mask=mask,
                        filtered_near_singular=filtered)
        return S

    def residual(self, q, T):
        """largest of the 12 pose residuals of each configuration in q (one configuration or a stack)"""
        return np.abs(_pose_res_batch(np.atleast_2d(np.asarray(q, float)), self.Fs, self.B, np.asarray(T, float))).max(1)
