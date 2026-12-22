"""The output of ik_with_curves, shared by both IK engines: the curves as arrays of rows, the joint limits, and the list Q."""
import numpy as np

if __package__:
    from .ufca_ik import _fk_batch, _limits, _near_singular_mask, _scaled, _target
else:
    from ufca_ik import _fk_batch, _limits, _near_singular_mask, _scaled, _target

_TAU = 2 * np.pi


def validate(T, step):
    """The target as ik solves it (rotation part made orthonormal) and the step."""
    return np.ascontiguousarray(_target(T)), _step(step)


# A curve that is followed step by step is followed with steps of this share of the step asked for. A corrected
# posture lies up to a fifth of a step from the predicted one, and the last posture up to one and a half steps from
# the first one, so that neighbouring rows are then at most the step asked for apart.
TRACE_STEP = 2./3.


def _represent(Q, lim):
    """Every angle of a joint with a limit in the turn nearest to the middle of its range, and whether each row lies
    inside the limits."""
    lo, hi, has = lim
    out = Q.copy()
    out[..., has] += _TAU * np.rint(((lo[has] + hi[has]) * .5 - out[..., has]) / _TAU)
    valid = ((out[..., has] >= lo[has] - 1e-10) & (out[..., has] <= hi[has] + 1e-10)).all(axis=-1)
    return out, valid


def _wrap(q):
    return (q + np.pi) % _TAU - np.pi


def _step(value):
    value = float(value)
    if not 0 < value <= .3:
        raise ValueError("step must be in (0, 0.3] radians")
    return value


def _add_extrema(curve, u, q, axes, lo, hi):
    """Insert turning points near limits before bracketing crossings.

    A short feasible arc can have both crossings inside one sampling
    interval. Use the periodic chord directions on the two sides of each
    candidate extremum, then evaluate the original curve within the bracket.
    """
    if curve._line is not None:
        return u, q
    d = _wrap(np.roll(q, -1, axis=0) - q)[:, axes]
    prev = np.roll(d, 1, axis=0)
    scale = np.maximum(abs(d), abs(prev))
    near = np.minimum(abs(_wrap(q[:, axes]-lo[axes])), abs(_wrap(q[:, axes]-hi[axes])))
    i, a = np.nonzero((d*prev <= 0.) & (scale > 1.e-12) & (near <= 2.*scale+1.e-11))
    if not len(i):
        return u, q
    j = axes[a]
    sign = np.sign(prev[i, a]-d[i, a])
    origin = q[i, j]
    left = np.r_[u[-1]-1., u][i]
    right = np.r_[u[1:], u[0]+1.][i]
    def objective(x):
        z = curve._at_many(x % 1.)
        return sign*_wrap(z[np.arange(len(j)), j]-origin)
    ratio = .5*(np.sqrt(5.)-1.)
    x = right-ratio*(right-left)
    y = left+ratio*(right-left)
    f, g = objective(x), objective(y)
    for _ in range(36):
        mask = f > g
        left, right = np.where(mask, left, x), np.where(mask, y, right)
        z = np.where(mask, right-ratio*(right-left), left+ratio*(right-left))
        h = objective(z)
        x, y = np.where(mask, z, y), np.where(mask, x, z)
        f, g = np.where(mask, h, g), np.where(mask, f, h)
    extra = (.5*(left+right)) % 1.
    v = np.r_[u, extra]
    p = np.vstack([q, curve._at_many(extra)])
    ids = np.argsort(v)
    ids = ids[np.r_[True, np.diff(v[ids]) > 1.e-13]]
    return v[ids], p[ids]


class _Trace:
    """A closed curve given by traced samples. A posture between two samples is corrected on the FK equations of the
    target."""
    def __init__(self, arm, T, rows):
        self.B = np.array(arm.B, copy=True)
        self.Fs = np.array(arm.Fs, copy=True)
        self.T = T.copy()
        self.rows = np.asarray(rows, float)
        self.chords = _wrap(np.roll(rows, -1, axis=0) - rows)

    def __call__(self, u):
        x = u*len(self.rows)
        idx = x.astype(np.intp)
        v = (x - idx)[:, None]
        idx %= len(self.rows)
        tangent = self.chords[idx]
        start = self.rows[idx] + tangent*v
        q = start.copy()
        active = np.flatnonzero((v[:, 0] > 1.e-12) & (v[:, 0] < 1.-1.e-12))
        for it in range(9):
            if not len(active):
                return _wrap(q)
            M, w, o = _fk_batch(q[active], self.Fs, self.B, frames=True)
            bad = np.max(abs(M - self.T), axis=(1, 2)) > 2.e-13
            active = active[bad]
            if not len(active):
                return _wrap(q)
            M, w, o = M[bad], w[bad], o[bad]
            t = tangent[active]
            t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1.e-16)
            J = np.concatenate((np.cross(w, M[:, None, :3, 3]-o), w), axis=2).transpose(0, 2, 1)
            A = np.concatenate((J, t[:, None]), axis=1)
            R = self.T[:3, :3] @ M[:, :3, :3].transpose(0, 2, 1)
            skew = (R - R.transpose(0, 2, 1))*.5
            rhs = np.column_stack((self.T[:3, 3]-M[:, :3, 3], skew[:, 2, 1],
                                   skew[:, 0, 2], skew[:, 1, 0],
                                   np.sum(t*(start[active]-q[active]), axis=1)))
            dq = (np.linalg.pinv(A, rcond=1.e-12) @ rhs[..., None])[..., 0]
            if it == 8 or np.any(~np.isfinite(dq)) or np.any(np.linalg.norm(dq, axis=1) > .15):
                raise ArithmeticError("Could not evaluate a traced IK curve at this parameter.")
            q[active] += dq


class Curve:
    """One closed curve of solutions, or one stretch of it between two joint limits (internal).

    source gives postures for parameters in [0, 1), the curve being periodic with period one. A stretch covers the
    parameters from lo to hi. With limits, every angle of a joint with a limit is given in the turn nearest to the
    middle of its range, and inside tells that the postures must lie inside the limits.
    """
    def __init__(self, source, step, *, closed=True, lo=0., hi=1., limits=None, inside=False,
                 line=None, method="formula", samples=None):
        self._source = source
        self._step = step
        self._lo, self._span = lo, hi-lo
        self._limits = limits
        self._inside = inside
        self._line = line
        self._samples = samples
        self._mesh = None
        self.closed = closed
        self.method = method

    def turned(self, limits):
        """The same whole curve with its angles in the turns of the joint limits."""
        return Curve(self._source, self._step, limits=limits, line=self._line, method=self.method,
                     samples=self._samples)

    def _at_many(self, u):
        u = np.asarray(u, dtype=float)
        v = (self._lo + self._span*u) % 1.
        if self._line is None:
            q = self._source(v)
        else:
            base, slope = self._line
            q = _wrap(base + (u % 1. if self.closed else u)[:, None]*slope)
        if self._limits is not None:
            q, valid = _represent(q, self._limits)
            if self._inside and not valid.all():
                raise ArithmeticError("The evaluated IK pose lies outside the clipped arc.")
        return q

    def _grid(self, step):
        # Refine periodic chords using independent evaluations of the curve.
        # Include the seam for gap checking, then omit it from closed output.
        if self._line is not None:
            n = max(1, int(np.ceil(np.linalg.norm(self._line[1])/step)))
        else:
            n = 64 if self.closed else 16
        if n > 1000000:
            raise ValueError("Too many samples requested")
        u = np.linspace(0., 1., n+1)
        q = self._at_many(u)
        for _ in range(24):
            gap = np.linalg.norm(_wrap(np.diff(q, axis=0)), axis=1)
            ix = np.flatnonzero(gap > step*(1.+1.e-10))
            if not len(ix):
                return (u[:-1], q[:-1]) if self.closed else (u, q)
            parts = np.minimum(64, np.ceil(gap[ix]/step)).astype(int)
            extra = parts-1
            count = int(extra.sum())
            if len(u)+count > 1000001:
                raise ValueError("Too many samples requested")
            ids = np.repeat(ix, extra)
            pos = np.arange(1, count+1) - np.repeat(extra.cumsum()-extra, extra)
            mid = u[ids] + (u[ids+1]-u[ids]) * (pos/np.repeat(parts, extra))
            v = self._at_many(mid)
            u = np.insert(u, ids+1, mid)
            q = np.insert(q, ids+1, v, axis=0)
        raise ArithmeticError("Could not bound the joint-space step on this curve.")

    def mesh(self):
        """Parameters and postures along the curve, neighbouring postures at most the step apart."""
        if self._mesh is None:
            q = self._samples
            if q is None:
                self._mesh = self._grid(self._step)
            else:
                # Traced samples are taken as they are. They are followed with steps of two thirds of the step
                # (TRACE_STEP), so that they are at most the step apart. A posture between two samples would have
                # to be corrected, which can fail next to a point where the Jacobian loses a second rank.
                self._mesh = (np.arange(len(q))/len(q), _represent(q, self._limits)[0] if self._limits is not None else q)
                if np.linalg.norm(_wrap(np.roll(q, -1, axis=0) - q), axis=1).max() > self._step*(1.+1.e-10):
                    try:
                        self._mesh = self._grid(self._step)
                    except ArithmeticError:
                        pass
        return self._mesh

    def rows(self):
        """The postures along the curve as an (m, 6) array: neighbouring rows at most the step apart (norm of the six
        angle differences, each taken in (-pi, pi]). A closed curve is given without its first row repeated."""
        return np.array(self.mesh()[1])

    def distance(self, q):
        """Distance from the posture q to this whole closed curve: the norm of the six angle differences, each taken
        in (-pi, pi], at the nearest point of the curve. The nearest row is refined between its two neighbours."""
        u, rows = self.mesh()
        d = np.linalg.norm(_wrap(rows - q), axis=1)
        j = int(np.argmin(d))
        best = d[j]
        a = u[j-1] if j else u[-1]-1.
        b = u[j+1] if j+1 < len(u) else u[0]+1.
        for _ in range(4):
            x = np.linspace(a, b, 17)
            try:
                dx = np.linalg.norm(_wrap(self._at_many(x % 1.) - q), axis=1)
            except ArithmeticError:
                break
            k = int(np.argmin(dx))
            best = min(best, dx[k])
            a, b = x[max(k-1, 0)], x[min(k+1, 16)]
        return best


def _clip(curve, lim):
    """Split a periodic evaluator at joint-limit crossings in parameter space."""
    lo, hi, has = lim
    axes = np.flatnonzero(has & (hi-lo < _TAU))
    def arc(a, b, closed):
        line = curve._line
        if line is not None:
            base, slope = line
            line = (base+a*slope, (b-a)*slope)
        return Curve(curve._source, curve._step, closed=closed, lo=a, hi=b,
                     limits=lim, inside=True, line=line, method=curve.method)

    if not len(axes):
        return [arc(0., 1., True)]
    # Trace samples are already available. On algebraic loops, refine long
    # chords before searching. Check both limit planes even if neither end
    # of a chord is feasible (a very narrow window).
    if curve.method == 'trace':
        q = curve._source.rows
        u = np.arange(len(q))/len(q)
    else:
        u, q = curve._grid(min(curve._step, .06))
    u, q = _add_extrema(curve, u, q, axes, lo, hi)
    delta = _wrap(np.roll(q, -1, axis=0)-q)
    right = np.r_[u[1:], 1.]
    cuts = []
    for j in axes:
        for boundary in (lo[j], hi[j]):
            d = _wrap(boundary-q[:, j])
            cuts.extend(u[np.abs(d) < 1.e-12])
            x = np.divide(d, delta[:, j], out=np.zeros_like(d), where=abs(delta[:, j]) > 1.e-14)
            ix = np.flatnonzero((x > 0.) & (x < 1.))
            if not len(ix):
                continue
            a, b = u[ix], right[ix]
            if curve._line is not None:
                cuts.extend(a+(b-a)*x[ix])
                continue
            sign = np.sign(delta[ix, j])
            # A bracketed root stays on this exact evaluator, including
            # arcs across ±pi. Never return a chord-interpolated endpoint.
            for _ in range(48):
                mid = .5*(a+b)
                f = sign * _wrap(curve._at_many(mid)[:, j]-boundary)
                a, b = np.where(f < 0., mid, a), np.where(f < 0., b, mid)
                if np.max(b-a) < 3.e-15:
                    break
            cuts.extend(.5*(a+b))
    breaks = np.sort(np.r_[0., cuts, 1.])
    breaks = breaks[np.r_[True, np.diff(breaks)>1.e-13]]
    breaks[-1] = 1.
    ok = _represent(curve._at_many((breaks[1:]+breaks[:-1])*.5), lim)[1]
    if ok.all():
        return [arc(0., 1., True)]
    if not ok.any():
        return []
    starts = np.flatnonzero(ok & ~np.roll(ok, 1))
    ends = np.flatnonzero(~ok & np.roll(ok, 1))
    out = []
    for start in starts:
        candidates = ends[ends>start]
        stop = breaks[candidates[0]] if len(candidates) else breaks[ends[0]]+1.
        out.append(arc(breaks[start], stop, False))
    return out


def _on_curves(arm, rows, curves):
    """True for each posture of rows that is counted as a point of one of the whole curves: its Jacobian is singular
    (sixth singular value at most 1e-10 of the first), and it lies within 1e-3 rad of the curve.

    At a point of a curve where the Jacobian loses a second rank, the pose changes only in the third or fourth order
    around that point. Postures up to 1e-4 or 1e-3 rad from the curve then meet the pose within the tolerance of a
    solution, and the solver returns some of them as solutions of their own. The posture at such a point itself can
    be found before its curve and left undecided.
    """
    on = np.zeros(len(rows), dtype=bool)
    if not len(rows) or not curves:
        return on
    M, w, o = _fk_batch(rows, arm.Fs, arm.B, frames=True)
    J = np.concatenate((np.cross(w, M[:, None, :3, 3]-o), w), axis=2)
    s = np.linalg.svd(J, compute_uv=False)
    for i in np.flatnonzero(s[:, -1] <= 1.e-10*s[:, 0]):
        on[i] = any(c.distance(rows[i]) <= 1.e-3 for c in curves)
    return on


class _Unit:
    """The links of an arm and a target with lengths in units of the size of the arm (the sum of the lengths of its six
    link offsets), as the solver computes: the tests on the pose and on the Jacobian then do not depend on the unit."""
    def __init__(self, arm, T):
        size = sum(np.linalg.norm(np.asarray(F)[:3, 3]) for F in arm.Fs)
        s = 1. / size if size > 0 else 1.
        self.B, self.Fs, self.T = _scaled(arm.B, s), np.array([_scaled(F, s) for F in arm.Fs]), _scaled(T, s)
        self.include_near_singular = arm.include_near_singular


def covered(points, Q, tol=1e-5):
    """True if every posture of points lies within tol rad of a row of Q in every joint (angles modulo a turn): the
    search for the curves has then found no solution that ik has not."""
    points = np.asarray(points, float).reshape(-1, 6)
    if not len(points):
        return True
    if not len(Q):
        return False
    return bool((np.abs(_wrap(points[:, None] - np.asarray(Q)[None])).max(axis=2).min(axis=1) < tol).all())


def as_ik(Q, entries, whole, include, info):
    """What ik_with_curves returns for a target on which the search has found no curve, no undecided posture and no
    solution that ik has not: the rows Q of ik (all of them, in its order) and the entries of its info, cut to the rows
    inside the joint limits if whole is not set and without the near-singular rows if include is not set, as finish
    does it.  Writes the entries of info."""
    inside, margin, mask = entries['inside'], entries['margin'], entries['near_singular_mask']
    if not whole:
        Q, margin, mask = Q[:inside], margin[:inside], mask[:inside]
    near = bool(mask.any())
    filtered = 0
    if near and not include:
        filtered = int(mask.sum())
        Q, margin = Q[~mask], margin[~mask]
        inside = int((margin >= 0).sum())
        mask = np.zeros(len(Q), dtype=bool)
    if info is not None:
        info.update(regular=bool(entries['regular']), path=entries['path'], inside=inside, margin=margin,
                    near_singular=near, near_singular_mask=mask, filtered_near_singular=filtered, closed=[])
    return Q, []


def finish(arm, T, points, curves, undecided, step, whole, info, include_near_singular, regular, path, limits, order):
    """What ik_with_curves returns: Q, and the list of arrays of the curves. Writes the entries of info.

    points: the isolated solutions; undecided: solutions with a singular Jacobian at which the search could decide
    neither that the solution is isolated nor that a curve passes through it; both on the whole angle torus.
    curves: Curve objects, or arrays of traced samples of whole closed curves.
    regular, path: the entries of the solve that gave the points.
    limits: the joint limits of the arm as ik uses them; order(S): S in the form and order of ik, the number of rows
    inside the limits, and the margins.
    """
    arm = _Unit(arm, T); T = arm.T
    points = np.asarray(points, float).reshape(-1, 6)
    undecided = np.asarray(undecided, float).reshape(-1, 6)
    lim = _limits(limits)
    made = []
    for c in curves:
        if not isinstance(c, Curve):
            trace = _Trace(arm, T, c)
            c = Curve(trace, step, method="trace", samples=trace.rows)
        made.append(c)
    degenerate = bool(made) or len(undecided) > 0
    if lim is not None and whole:
        made = [c.turned(lim) for c in made]
    on = _on_curves(arm, np.vstack((points, undecided)), made)
    points, undecided = points[~on[:len(points)]], undecided[~on[len(points):]]
    if lim is not None and not whole:
        made = [part for c in made for part in _clip(c, lim)]
    arrays = [c.rows() for c in made]
    # An undecided posture is a solution of the target: it is returned with the points and flagged as near singular.
    Q, inside, margin = order(np.vstack((points, undecided)))
    if not whole:
        Q, margin = Q[:inside], margin[:inside]
    mask = _near_singular_mask(Q, arm.Fs, arm.B)
    near = bool(mask.any())
    filtered = 0
    if near and not (arm.include_near_singular if include_near_singular is None else include_near_singular):
        filtered = int(mask.sum())
        Q, margin = Q[~mask], margin[~mask]
        inside = int((margin >= 0).sum())
        mask = np.zeros(len(Q), dtype=bool)
    if info is not None:
        info.update(regular=bool(regular) and not degenerate, path=path, inside=inside, margin=margin,
                    near_singular=near, near_singular_mask=mask, filtered_near_singular=filtered,
                    closed=[c.closed for c in made])
    return Q, arrays
