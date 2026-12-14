"""ufca_ik: unified, fast, and complete algebraic inverse kinematics for 6R manipulators.

All inverse kinematics solutions of a 6R manipulator of any geometry.

Requires only NumPy.  The chain may be given by DH parameters (standard or modified), by a URDF file, or directly by
its transforms.  Arms with more than six revolute joints are solved with the extra joints held at given angles
(``locked``).

    FK:  T = B Rz(q1) F1 Rz(q2) F2 ... Rz(q6) F6, each joint turning about the z axis of its frame.

Lengths are in meters and angles in radians.  An arm whose six link offsets add up to more than 50 is taken to be given in
millimeters: the arm and every target are then converted to meters inside (fk and residual keep the unit of the arm).
Two joint vectors closer than 1e-5 rad (norm of the six joint differences) are one solution and are returned once.

    ik = UfcaIK.from_dh(d, a, alpha)          # or UfcaIK.from_urdf(path), UfcaIK(B, [F1, ..., F6])
    Q = ik.ik(T)                                 # (n, 6): all solutions for the 4x4 target pose T

Outline
    0. The loop  Rz(q1) F1 ... Rz(q6) F6 (T^-1 B) = I  can be started at any joint.  Starting at joint k+1 gives a chain
       G1 .. G6 of the same form (the target then sits in one link transform), whose joints 3, 4, 5 are the RETAINED
       joints (original joints k+3, k+4, k+5, cyclically).  The sets are ordered once per robot and chosen per target (step 5).
    1. Two arrangements of the relabelled loop retain the same three joints (W = G6^-1):
           first:   A3 A4 A5                                     = A2^-1 A1^-1 W             columns 3, 4   (right side: q1, q2)
           second:  Rz(-q5) G4^-1 Rz(-q4) G3^-1 Rz(-q3) G2^-1    = G5 Rz(q6) W^-1 Rz(q1) G1  columns 3, 4   (right side: q6, q1)
       Each gives 14 Raghavan-Roth quantities; each right side is linear in 8 products of sines and cosines, which the left
       null space N of its coefficient matrix removes: 6 equations per arrangement, 8 independent ones together, each of
       degree one in (1, cos, sin) of q3, q4 and q5.  All coefficients come from values on 3-point grids.
    2. q4 (the MIDDLE retained joint) is fixed.  Eight combinations of the equations, each times the four
       multipliers {cos, sin}(q3/2) x {cos, sin}(q5/2), are linear in 16 unknowns:  M(q4) n = 0,  M = M0 + Mc cos q4 + Ms sin q4
       (32 x 16, real).  Projected on the left null space of M(q*) at a reference angle q*, S(q4) = N*^T M(q4) is 16 x 16
       and vanishes at q*:  S = 2 sin(psi) (cos(psi) R' - sin(psi) P),  psi = (q4 - q*) / 2.  The candidates for q4 are the
       real eigenvalues tan(psi) of the 16 x 16 matrix P^-1 R'.
    3. Per q4 the equations are a LINEAR system in the 8 products of (1, cos q3, sin q3) x (1, cos q5, sin q5): its null
       vector gives q3 and q5.  When that vector is not accurately such a product (several solutions share q4, or the root
       is inaccurate), q3 comes from a 6 x 6 eigenvalue problem and q5 from a null vector, or with the roles of the two
       angles exchanged if that 6 x 6 problem is the better conditioned one.
    4. (q1, q2) and q6 follow in closed form, then Newton steps and a final check of the pose (so the tests that select
       candidates are permissive: a returned solution is always correct).
    5. Rank test.  For some geometries the 16 x 16 problem of a set of retained joints is rank deficient for every
       target.  At construction the sets are tested on a few random targets and ordered; per target the first set that
       passes the test is used, then the other sets.  If no set passes, the fallback is used: the equations times the two
       multipliers {cos, sin}(q3/2) (12 unknowns, a 24 x 24 real eigenvalue problem).
    6. info['regular'] is False when the target is reported as degenerate: no set passes the rank test and the fallback
       fails its test, an angle is not determined at a root, or the Jacobian is singular at a returned solution (a
       multiple solution or a point of a continuum).
"""
import math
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


def _unique(qs, res=None, tol=1e-5):
    """qs without repetitions: of the configurations closer than tol one is kept, the one with the smallest residual
    in res (the first one when res is not given), at the place of the first"""
    out, best = [], []
    for i, q in enumerate(qs):
        r = 0.0 if res is None else res[i]
        for j, u in enumerate(out):
            if np.linalg.norm(_wrap(q - u)) <= tol:
                if r < best[j]: out[j], best[j] = q, r
                break
        else:
            out.append(q); best.append(r)
    return out


def _in_meters(M, unit):
    M = np.array(M, float); M[..., :3, 3] *= unit; return M


def _chain_to_BF(elems, locked):
    """elems: ('fixed', 4x4) or ('rev', axis, name), walked at zero joint angles.  A joint about axis
    h through o turns by G Rz(q) G^-1 for a frame G at o with z = h.  Returns B, Fs, joint names."""
    tf, G, names, k = np.eye(4), [], [], 0
    for e in elems:
        if e[0] == "fixed":
            tf = tf @ e[1]
            continue
        _, ax, name = e
        c = locked.get(k, locked.get(name)) if locked else None
        k += 1
        if c is not None:                                            # held joint: a constant rotation
            tf = tf @ rotation(ax, c)
        else:
            G.append(_frame_on_axis(tf[:3, 3].copy(), tf[:3, :3] @ np.asarray(ax, float)))
            names.append(name)
    if len(G) != 6:
        raise ValueError(f"UfcaIK needs exactly 6 free revolute joints, got {len(G)} "
                         "(hold the extra joints with locked={index or name: angle})")
    Fs = [np.linalg.inv(G[i]) @ G[i + 1] for i in range(5)] + [np.linalg.inv(G[5]) @ tf]
    return G[0], Fs, names


def _parse_urdf(path, base_link=None, tip_link=None):
    """joints from base_link to tip_link as ('fixed', origin) / ('rev', axis, name) elements"""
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
            elems.append(("rev", ax, j.get("name")))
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


# ---------------------------------------------------------------- the solver
_G = 2 * np.pi * np.arange(3) / 3
_D3 = np.array([np.ones(3) / 3, 2 * np.cos(_G) / 3, 2 * np.sin(_G) / 3])          # values on the grid -> (1, cos, sin) coefficients
_RZ = np.array([_rz(a) for a in _G]); _RZN = np.array([_rz(-a) for a in _G])
_PC = np.array([[1, 0, 0, 0], [.5, 0, .5, 0], [0, .5, 0, .5]])                    # (1, cos q, sin q) cos(q/2) in (C1, S1, C3, S3)
_PS = np.array([[0, 1, 0, 0], [0, -.5, 0, .5], [.5, 0, -.5, 0]])                  # (1, cos q, sin q) sin(q/2)
_DELTAS = (0.6435, 2.2143, -1.3101, -2.8274)                                      # reference angles, tried in turn
_ORDER = (0, 5, 4, 1, 3, 2)          # kept triples in order of cost: no / one / two left sides depend on the target
_GM, _G3, _G8 = {}, {}, {}


def _proj(cache, rows, cols):
    if (rows, cols) not in cache:
        cache[(rows, cols)] = np.random.default_rng(1000 * rows + cols).standard_normal((rows, cols))
    return cache[(rows, cols)]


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


class UfcaIK:
    def __init__(self, B, Fs, tol=1e-12, kept=None, seed=0):
        """kept: None (choose automatically) or the index k of a kept triple, joints (k+3, k+4, k+5) counted cyclically;
        tol: largest pose residual of a returned solution (a candidate counts only when the Newton steps have converged)"""
        self.B, self.Fs, self.tol = np.asarray(B, float), [np.asarray(F, float) for F in Fs], tol
        size = sum(np.linalg.norm(F[:3, 3]) for F in self.Fs)          # sum of the lengths of the six link offsets
        self.unit = 1e-3 if size > 50 else 1.0                          # no arm is 50 m long: the lengths are in millimeters
        self._Bm, self._Fm = _in_meters(self.B, self.unit), [_in_meters(F, self.unit) for F in self.Fs]
        self.Fi = [np.linalg.inv(x) for x in self._Fm]; self._L = {}
        for k in range(6):                                             # left sides that do not depend on the target
            G = self._Fm[k:5] + [None] + self._Fm[:k]; Gi = self.Fi[k:5] + [None] + self.Fi[:k]
            self._L[k] = (_left_A(G) if k not in (1, 2, 3) else None, _left_B(Gi) if k not in (2, 3, 4) else None)
        self.triples = list(_ORDER) if kept is None else [kept]
        self._free = kept is None                                       # the 24 x 24 path may choose among the six triples
        if kept is None: self._select(seed)

    @classmethod
    def from_dh(cls, *a, **k):
        return cls(*_dh_chain(*a, **k))

    @classmethod
    def from_urdf(cls, *a, **k):
        return cls(*_urdf_chain(*a, **k))

    def fk(self, q):
        q = np.asarray(q, float); M = _fk_batch(np.atleast_2d(q), self.Fs, self.B); return M[0] if q.ndim == 1 else M

    # ------------------------------------------------------------------ step 0 / 5: the kept triple
    def chain(self, k, T):
        """the loop started at joint k + 1: link transforms G1 .. G6; the target (in meters) sits in G[5 - k]"""
        return self._Fm[k:5] + [self._Fm[5] @ np.linalg.inv(T) @ self._Bm] + self._Fm[:k]

    def _select(self, seed, trials=3):
        """order the kept triples: those whose 16 x 16 pencil is regular on random targets first (cheapest first)"""
        rng = np.random.default_rng(seed); Ts = _fk_batch(rng.uniform(-np.pi, np.pi, (trials, 6)), self._Fm, self._Bm); good = []
        for k in _ORDER:
            if all(self.roots_q4_16(self.equations(self.chain(k, T), k)[0])[1] for T in Ts): good.append(k)
        self.triples = good                                            # may be empty: then only the 24 x 24 path is used
        self.kept = good[0] if good else 0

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
            c = np.einsum('xa,yb,abk->xyk', _D3, _D3, Y).reshape(9, 14)                        # row 0: constants
            U, s, _ = np.linalg.svd(c[1:].T); r = int((s > 1e-9 * s[0]).sum()); N = U[:, r:].T
            Lc = L.copy(); Lc[0, 0, 0] -= c[0]
            E = np.einsum('rk,xyzk->rxyz', N, Lc); rows.append(E / np.abs(E).max())
        return np.concatenate(rows), W

    # ------------------------------------------------------------------ step 2: the hidden angle q4
    def roots_q4_16(self, R, root_tol=2e-3):
        """main path: real eigenvalues of a 16 x 16 matrix.  Returns angles, regular?"""
        n = len(R); R8 = np.einsum('er,rabc->eabc', _proj(_G8, 8, n), R)
        M = [np.concatenate([np.einsum('rag,ak,gl->rkl', R8[:, :, b, :], P, Pp).reshape(8, 16) for P in (_PC, _PS) for Pp in (_PC, _PS)])
             for b in range(3)]                                                             # 32 x 16 each
        best = None
        for d in _DELTAS:
            ts = d + np.pi; cs, sn = np.cos(ts), np.sin(ts)
            Qf, Rf = np.linalg.qr(M[0] + M[1] * cs + M[2] * sn, mode='complete'); dg = np.abs(np.diag(Rf))
            if dg.min() <= 1e-10 * dg.max(): continue                                       # q* is a root, or the 32 rows are dependent
            Sc, Ss = Qf[:, 16:].T @ M[1], Qf[:, 16:].T @ M[2]
            P, Rp = Sc * cs + Ss * sn, Ss * cs - Sc * sn; c = np.linalg.cond(P)
            if best is None or c < best[0]: best = (c, ts, P, Rp)
            if c < 1e6: break
        if best is None or best[0] > 1e7: return np.zeros(0), False
        c, ts, P, Rp = best; lam = np.linalg.eigvals(np.linalg.solve(P, Rp))
        lam = lam[np.abs(lam.imag) <= root_tol * (1 + lam.real ** 2) / 2].real
        th = np.sort(_wrap(ts + 2 * np.arctan(lam)))
        return (th[np.r_[True, np.diff(th) > 1e-9]] if len(th) else th), True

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
    def linear_q3q5(self, R, t4):
        """the equations as a linear system in the 8 products.  Returns [(q3, q5)] or [], and whether that is conclusive:
        if not (rank < 8, or the null vector is not accurately a product because the root q4 is inaccurate), the general
        path is consulted too.  Every candidate is refined and its pose is checked, so the tests here are permissive."""
        H = np.einsum('rabg,b->rag', R, [1.0, np.cos(t4), np.sin(t4)]).reshape(len(R), 9); _, s, Vh = np.linalg.svd(H)
        if s[8] > 1e-2 * s[0]: return [], True                         # rank 9: no solution at this q4
        if s[7] <= 1e-7 * s[0]: return [], False                       # rank < 8: several solutions share this q4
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

    def read_q3q5(self, R, t4):
        pairs, sure = self.linear_q3q5(R, t4)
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
    def refine(self, Q, T):
        """Newton steps on the candidates Q for the target T (in meters); those that converge are the solutions"""
        Fs, B = self._Fm, self._Bm
        Q = _polish_batch(Q, Fs, B, T); res = np.abs(_pose_res_batch(Q, Fs, B, T)).max(1)
        slow = res >= 1e-12                                             # inaccurate candidates (nearly multiple roots): more steps
        if slow.any():
            Q[slow] = _polish_batch(Q[slow], Fs, B, T, iters=24); res[slow] = np.abs(_pose_res_batch(Q[slow], Fs, B, T)).max(1)
        keep = res < self.tol; Q, res = Q[keep], res[keep]              # not converged on the target: no solution
        if len(Q):                                                      # a solution with a singular Jacobian (a multiple solution
            sv = np.linalg.svd(_res_jac_batch(Q, Fs, B, T)[1], compute_uv=False)                  # or a point of a continuum):
            if (sv[:, -1] < 1e-7 * sv[:, 0]).any(): self._continuum = True                           # the target is not regular
        return np.array(_unique([_wrap(q) for q in Q], res)).reshape(-1, 6)

    def ik(self, T, info=None):
        T = _in_meters(T, self.unit); path = 16; ok = False; th4 = np.zeros(0); self._continuum = False
        tries = self.triples + ([j for j in _ORDER if j not in self.triples] if self._free else [])
        for k in tries:                                                 # the first triple with a regular 16 x 16 pencil: the
            G = self.chain(k, T); R, W = self.equations(G, k); th4, ok = self.roots_q4_16(R)   # kept ones, then the others
            if ok: break
        if not ok:                                                      # none: the 24 x 24 path, on the triple whose problem is
            path = 24; best = None                                      # the best conditioned (the first good one in the order)
            cands = self.triples + [j for j in _ORDER if j not in self.triples] if self._free else (self.triples or [0])
            for k in cands:
                G = self.chain(k, T); R, W = self.equations(G, k); th4, ok, cn = self.roots_q4_24c(R)
                if best is None or cn < best[0]: best = (cn, k)
                if cn < 1e7: break
            if best[1] != k:                                            # the best one was not the last one computed
                k = best[1]; G = self.chain(k, T); R, W = self.equations(G, k); th4, ok, cn = self.roots_q4_24c(R)
        cand = []
        for t4 in th4:
            cand += [q for (t3, t5) in self.read_q3q5(R, t4) for q in self.complete(G, W, t3, t4, t5)]
        S = np.zeros((0, 6))
        if cand:
            Q = np.empty((len(cand), 6)); Q[:, list(range(k, 6)) + list(range(k))] = np.array(cand)  # back to the original numbering
            S = self.refine(Q, T)
        if info is not None: info.update(regular=ok and not self._continuum, rows=len(R), roots_q4=len(th4), path=path, kept=k)
        return S

    def residual(self, q, T):
        """largest of the 12 pose residuals of each configuration in q (one configuration or a stack)"""
        return np.abs(_pose_res_batch(np.atleast_2d(np.asarray(q, float)), self.Fs, self.B, np.asarray(T, float))).max(1)
