"""NumPy backend for the opt-in six-joint solution-curve search."""
from copy import copy
from itertools import chain

import numpy as np

if __package__:
    from .ufca_ik import _rz, _unique, _wrap
else:
    from ufca_ik import _rz, _unique, _wrap


# Two general values, a quarter turn apart, for an angle that may be chosen
# freely. Zero is not used: a posture with a joint at zero is often a special
# one of the arm, at which the Jacobian loses more rank than along the curve,
# and from such a posture the curve cannot be followed.
_FREE = (1., 1.+.5*np.pi)


def _circle(A):
    """Intersect the kernel of a stack of rows with (1, cos t, sin t)."""
    _, s, V = np.linalg.svd(A, full_matrices=len(A) < 3)
    s = np.r_[s, np.zeros(3-len(s))]  # one or two rows: the missing singular values are zero
    if s[0] < 1.e-14:
        return list(_FREE)  # free angle
    if s[1] > 1.e-7*s[0]:
        u = V[-1]
        if s[2] > 1.e-7*s[0] or abs(2*u[0]**2 - 1.) > 1.e-6:
            return []
        return [np.arctan2(u[2]/u[0], u[1]/u[0])]
    a, b, c = V[0]
    d = b*b+c*c-a*a
    if d < -1.e-12:
        return []
    # A tangency can split by the square root of the discriminant error.
    h = np.sqrt(d) if d > 64*np.finfo(float).eps else 0.
    return [np.arctan2(-a*c+t*b, -a*b-t*c) for t in ((h, -h) if h else (0.,))]


def _maxima(M):
    """Stationary maxima of D(x)=B(x)^2+C(x)^2-A(x)^2, a second harmonic."""
    G = (M * [-1., 1., 1.]) @ M.T
    a, b, c, d = 2*G[0, 2], -2*G[0, 1], 2*G[1, 2], G[2, 2]-G[1, 1]
    scale = max(abs(a), abs(b), abs(c), abs(d))
    if scale < 1.e-14:
        return list(_FREE)  # the discriminant is constant: any angle
    shifts = np.arange(8)*(np.pi/4)
    # Rotate the half-angle chart away from a root at infinity.
    A = a*np.cos(shifts) + b*np.sin(shifts)
    C = c*np.cos(2*shifts) + d*np.sin(2*shifts)
    i = np.argmax(abs(C-A))
    shift, A, C = shifts[i], A[i], C[i]
    B = b*np.cos(shift) - a*np.sin(shift)
    D = d*np.cos(2*shift) - c*np.sin(2*shift)
    z = np.roots([C-A, 2*B-4*D, -6*C, 2*B+4*D, A+C])
    x = shift + 2*np.arctan(z.real[abs(z.imag) < 1.e-6])
    slope = -a*np.sin(x)+b*np.cos(x)-2*c*np.sin(2*x)+2*d*np.cos(2*x)
    return x[slope <= 1.e-10*scale]


def _correct_held(R, held, x, t, y):
    """Gauss-Newton steps on the merged equations with one outer angle held
    (the first one, x, if held is 1, else the second one, y): the hidden angle
    t and the other outer angle are corrected.

    At a multiple root the hidden angle and the angle read from the kernel are
    not accurate, and a target can be degenerate without being exactly of the
    kind "one angle fixed, the other free": the other joints then cannot be
    completed from the uncorrected angles. Returns the three angles, or None
    if the steps do not settle or the two unknowns are not determined.
    """
    last = 1.
    for _ in range(6):
        if last <= 1.e-14:
            break
        a = np.array([1., np.cos(x), np.sin(x)])
        h = np.array([1., np.cos(t), np.sin(t)])
        b = np.array([1., np.cos(y), np.sin(y)])
        da, dh, db = (np.array([0., -v[2], v[1]]) for v in (a, h, b))
        f = np.einsum('rijk,i,j,k->r', R, a, h, b)
        u = np.einsum('rijk,i,j,k->r', R, a, dh, b)
        v = np.einsum('rijk,i,j,k->r', R, a, h, db) if held == 1 else np.einsum('rijk,i,j,k->r', R, da, h, b)
        uu, uv, vv = u @ u, u @ v, v @ v
        det = uu*vv-uv*uv
        if not det > 1.e-12*(uu+vv)**2:
            return None
        dt, other = (vv*(u @ f)-uv*(v @ f))/det, (uu*(v @ f)-uv*(u @ f))/det
        last = max(abs(dt), abs(other))
        if not last < 1.e-2:  # the angles of the kernel are close to the solution
            return None
        t -= dt
        if held == 1:
            y -= other
        else:
            x -= other
    return (x, t, y) if last <= 1.e-10 else None


def _pairs(rows):
    """The two outer angles at a root of the hidden angle with a kernel of
    dimension two or more, and which of them was chosen freely (1: the first,
    2: the second, 0: neither)."""
    # Independent rows from the SVD already performed by linear_q3q5.
    # An arbitrary vector in ker H need not be a product of two unit circles.
    if len(rows) == 1:
        M = rows[0]
        for x in _maxima(M):
            for y in _circle(np.array([[1., np.cos(x), np.sin(x)]]) @ M):
                yield x, y, 0
    else:
        # One angle is fixed by all the equations and the other one is free:
        # an entry is made at each of two general values of the free angle.
        for y in _circle(rows.reshape(-1, 3)):
            for x in _FREE:
                yield x, y, 1
        for x in _circle(rows.transpose(0, 2, 1).reshape(-1, 3)):
            for y in _FREE:
                yield x, y, 2
        # A common curve of two or more of these equations on which both
        # angles move gives one second angle for every first angle: the null
        # vector of the equations at that first angle.
        for x in _FREE:
            for y in _circle(np.einsum('j,rjk->rk', [1., np.cos(x), np.sin(x)], rows)):
                yield x, y, 1


def _rank_one(R, t, rows):
    """Correct the middle angle once using the vanishing minors of H(t)."""
    c, s = np.cos(t), np.sin(t)
    H, dH = np.einsum('rijk,aj->arik', R, [[1., c, s], [0., -s, c]]).reshape(2, -1, 9)
    i, j = np.unravel_index(np.argmax(abs(H)), H.shape)
    p = H[i, j]
    residual = p*H - np.outer(H[:, j], H[i])
    slope = (p*dH + dH[i, j]*H - np.outer(dH[:, j], H[i]) - np.outer(H[:, j], dH[i]))
    rr = np.sum(residual*residual)
    rd = np.sum(residual*slope)
    dd = np.sum(slope*slope)
    # Reject large changes and steps that would remove less than half of
    # the squared residual, including a rank loss with no usable derivative.
    if abs(rd) < 1.e-6*dd and rd*rd > .5*rr*dd:
        x = t-rd/dd
        row = np.einsum('ijk,j->ik', R[i], [1., np.cos(x), np.sin(x)])
        if abs(row.flat[j]) > .5*abs(p):
            return x, (row/row.flat[j])[None]
    return t, rows


def _seeds(arm, data):
    R, G, W, k = data['R'], data['G'], data['W'], data['k']
    for t, rows in data['kernels']:
        if len(rows) == 1:
            t, rows = _rank_one(R, t, rows)
        for x, y, held in _pairs(rows):
            # With a freely chosen angle: from the angles corrected with that
            # angle held, and from the uncorrected ones.
            corrected = _correct_held(R, held, x, t, y) if held else None
            for a, hidden, b in ([corrected] if corrected else []) + [(x, t, y)]:
                for q in arm.complete(G, W, a, hidden, b):
                    yield np.roll(q, k)
    if data['regular_pencil']:
        return
    # If no regular hidden-angle pencil was available, choose two opposite
    # phases from the first harmonic of the squared Frobenius norm of H.
    u = np.einsum('rik,rijk->j', R[:, :, 0, :], R)
    phase = np.arctan2(u[2], u[1])
    for t in (phase, phase+np.pi):
        H = np.einsum('rijk,j->rik', R, [1., np.cos(t), np.sin(t)])
        for x, y in arm.roots_q3q5(R, t):
            a = np.array([1., np.cos(x), np.sin(x)])
            b = np.array([1., np.cos(y), np.sin(y)])
            left, right = a @ H, H @ b
            J = np.column_stack((right @ [0., -a[2], a[1]], left @ [0., -b[2], b[1]]))
            dx, dy = np.linalg.lstsq(J, left @ b, rcond=1.e-10)[0]
            for q in arm.complete(G, W, x-dx, t, y-dy):
                yield np.roll(q, k)


def _state(arm, T, q):
    M = arm.B
    w, p = np.empty((6, 3)), np.empty((6, 3))
    for j, F in enumerate(arm.Fs):
        w[j], p[j] = M[:3, 2], M[:3, 3]
        M = M @ _rz(q[j]) @ F
    J = np.vstack((np.cross(w, M[:3, 3]-p).T, w.T))
    D = T[:3, :3] @ M[:3, :3].T
    e = np.empty(6)
    e[:3] = T[:3, 3]-M[:3, 3]
    e[3:] = .5*np.array([D[2, 1]-D[1, 2], D[0, 2]-D[2, 0], D[1, 0]-D[0, 1]])
    return J, e, np.max(abs(T[:3]-M[:3]))


def _polish(arm, T, q):
    """Correct five independent directions, then check all pose components."""
    for _ in range(5):
        J, e, error = _state(arm, T, q)
        if not error < 1.e-5:
            break
        U, s, V = np.linalg.svd(J)
        if error < 5.e-14 and s[-1] < 1.e-10*s[0]:
            return _wrap(q)
        if s[-2] < 1.e-7*s[0] or s[-1] > 1.e-4*s[0]:
            break
        delta = V[:5].T @ ((U[:, :5].T @ e)/s[:5])
        if np.max(abs(delta)) > .001:
            break
        q = q+delta
    return None


def _blocked(J, U, V, rank):
    """A definite combination of normal accelerations excludes any local motion."""
    def projected(t):
        b, w = J[:3].T*t[:, None], J[3:].T*t[:, None]
        P, W = b.cumsum(0), w.cumsum(0)
        a = (np.cross(W, b)+np.cross(P, w)).sum(0)+np.cross(W[-1], P[-1])
        return np.r_[a, np.cross(W, w).sum(0)] @ U[:, rank:]

    N = V[rank:]
    H = np.empty((len(N),)*3)
    for i, t in enumerate(N):
        H[i, i] = projected(t)
        for j in range(i):
            H[i, j] = H[j, i] = .5*(projected(t+N[j])-H[i, i]-H[j, j])
    v = H.trace(axis1=0, axis2=1)
    size = np.linalg.norm(v)
    return size > 1.e-6 and np.linalg.eigvalsh(H @ (v/size))[0] > 1.e-6


def _correct(arm, T, q, p, t, tol=1.e-13):
    """Pseudo-arclength correction. The transverse plane fixes the drift."""
    A, b = np.empty((7, 6)), np.empty(7)
    A[-1] = t
    for it in range(9):
        J, e, error = _state(arm, T, q)
        gap = t @ (p-q)
        if error < tol and abs(gap) < 1.e-12:
            return q, J
        if error > .5 or it == 8:
            break
        A[:6], b[:6], b[6] = J, e, gap
        dq = np.linalg.lstsq(A, b, rcond=1.e-12)[0]
        if np.linalg.norm(dq) > .15:
            break
        q = q+dq
    return None


def _verify(arm, T, samples):
    """Check eight sections spread over the loop: the pose within the
    tolerance of the corrector and a Jacobian of rank five (sixth singular
    value at most 1e-11 of the first). A target that is degenerate only to
    rounding, one made by forward kinematics for example, has a pose error of
    about 1e-14 along its curve and cannot pass a tighter test.
    """
    good = 0
    for k in range(8):
        j = (2*k+1)*len(samples)//16
        t = _wrap(samples[(j+1) % len(samples)] - samples[j-1])
        length = np.linalg.norm(t)
        if length:
            checked = _correct(arm, T, samples[j], samples[j], t/length)
            if checked is not None:
                s = np.linalg.svd(checked[1], compute_uv=False)
                good += int(s[-1] <= 1.e-11*s[0] < s[-2])
        if k+1-good > 2:
            return False
    return good >= 6


def _trace(arm, T, start, initial, step):
    q, samples, t = start, [start], initial
    for _ in range(int(min(200000., max(2048., 128./step)))):
        h = step
        for _ in range(21):
            p = q+h*t
            result = _correct(arm, T, p, p, t)
            if result is not None and np.linalg.norm(result[0]-p) <= .2*h:
                end, J = result
                _, s, V = np.linalg.svd(J)
                cosine = V[-1] @ t
                if s[-1] <= 1.e-8*s[0] < s[-2] and abs(cosine) >= .95:
                    direction = V[-1] if cosine > 0 else -V[-1]
                    break
            h *= .5
        else:
            return None
        old, new = _wrap(q-start), _wrap(end-start)
        if (len(samples) > 10 and direction @ initial > .9 and old @ initial <= 0. < new @ initial
                and max(np.linalg.norm(old), np.linalg.norm(new)) < 1.5*h):
            guess = start+old-(old @ initial)*initial
            crossing = _correct(arm, T, guess, start, initial)
            if crossing is not None and np.linalg.norm(crossing[0]-start) < 1.e-8:
                return np.asarray(samples) if _verify(arm, T, samples) else None
        q, t = _wrap(end), direction
        samples.append(q)
    return None


def _covered(arm, T, q, curves, step):
    for loop in curves:
        delta = _wrap(loop-q)
        d = np.linalg.norm(delta, axis=1)
        j = np.argmin(d)
        if d[j] < 1.e-9:
            return True
        if d[j] <= step:
            # Check the same transverse plane when two curves are nearby.
            t = _wrap(loop[(j+1) % len(loop)]-loop[j-1])
            length = np.linalg.norm(t)
            if not length:
                continue
            t /= length
            cross = _correct(arm, T, q+delta[j]-(t @ delta[j])*t, q, t)
            if cross is not None and np.linalg.norm(cross[0]-q) < 1.e-7:
                return True
    return False


def _array(rows):
    return np.asarray(rows, dtype=float).reshape(-1, 6)


def solve(robot, T, step):
    """One unrestricted IK solve. Reuse its retained equations and SVD rows.

    Returns the isolated solutions, the traced samples of each curve, the
    undecided postures, and the entries regular and path of the solve.
    """
    arm = copy(robot)
    arm._lim = None
    arm._np, arm._nf = robot._np.copy(), robot._nf.copy()
    # The search is made with lengths in units of the size of the arm, as the solver computes.
    arm.B, arm.Fs, arm._size = robot._Bu, robot._Fu, 1.0
    T = robot._unit(T)
    context, info = {}, {}
    k = arm._first_set(True) if arm._free else arm._kept
    original = arm._solve(T, info, k, _curves=context)
    isolated, curves, pending, entries = [], [], [], []
    # A moving pair can also be hidden in the final back substitution. Such
    # a witness may be present only in the list of ordinary IK solutions.
    near = original[info['near_singular_mask']]
    for q in chain(_seeds(arm, context), near):
        z = _polish(arm, T, q)
        if z is not None:
            entries.append(z)
    # A regular point list alone says nothing about other components.
    # Only reuse it after processing *all* low-rank back substitutions.
    if info['regular'] and not context['kernels'] and not entries and not len(near):
        # refine() already removed duplicates. If a replacement by a
        # lower-residual point brought two rows within tolerance, retain
        # the original second pass for those potentially overlapping rows.
        if len(original) > 1:
            d = _wrap(original[:, None] - original)
            if np.count_nonzero((abs(d) <= 1.e-5).all(axis=-1)) > len(original):
                original = _array(_unique(original))
        return original, [], np.empty((0, 6)), True, info['path']
    entries = _unique(entries, tol=1.e-8)
    # Preserve the ordinary point list until successful tracing or an
    # unresolved rank defect has been established at the same configuration.
    for q in _unique(entries + list(near), tol=1.e-8):
        if _covered(arm, T, q, curves, step):
            continue
        J, _, err = _state(arm, T, q)
        if err >= 1.e-12:
            continue
        U, s, V = np.linalg.svd(J)
        rank = int((s > 1.e-10*s[0]).sum())
        if rank == 6:
            continue
        if _blocked(J, U, V, rank):
            isolated.append(q)
            continue
        if rank == 5:
            loop = _trace(arm, T, q, V[-1], step)
            if loop is not None:
                curves.append(loop)
                continue
        if s[-1] <= 64*np.finfo(float).eps*s[0]:
            pending.append(q)
    unresolved = _unique([q for q in pending if not _covered(arm, T, q, curves, step)])
    points = [q for q in _unique(list(original)+isolated)
              if not any(np.linalg.norm(_wrap(q-u)) <= 1.e-5 for u in unresolved)
              and not _covered(arm, T, q, curves, step)]
    return _array(points), curves, _array(unresolved), info['regular'], info['path']
