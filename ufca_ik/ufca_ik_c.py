"""ctypes wrapper of cpp/ufca_ik.cpp (build with MinGW:  g++ -O3 -march=native -ffp-contract=off -Wa,-muse-unaligned-vector-move -std=c++17
-shared -static -o cpp/ufca_ik.dll cpp/ufca_ik.cpp;  on Linux or macOS:  g++ -O3 -march=native -ffp-contract=off -std=c++17 -shared -fPIC
-o cpp/libufca_ik.so cpp/ufca_ik.cpp)

    ik = UfcaIKC(B, Fs)            # or UfcaIKC.from_dh(...), .from_urdf(...)
    Q = ik.ik(T)                     # (n, 6): all solutions found
    Q = ik.ik(T, include_near_singular=False)  # leave near-singular ones out for this target
    Q, checked = ik.ik_normal(T)     # also check the count of the normal solutions
    sec, nsol = ik.bench(Ts, reps)   # time of reps * len(Ts) solves, measured inside the library

No test poses are needed at construction.  The solver tries a 4 x 4 problem for a special group of three joints.
When the coefficients admit a half-turn symmetry, it can solve a degree-eight polynomial and verify both solutions
of each real root.  Uncertain results go through the general elimination using a Dixon matrix or three retained joints.
When near-singular rows and their count are both omitted, a bound on the smallest singular value can rule out all
requested rows before the 24 x 24 fallback.  Since 0.6.4 the sets of retained joints are tried in a fixed order, so that
the time of a solve does not depend on the targets that the object has solved before: nothing is counted, and
ik.settle() is kept for earlier code and does nothing.  ik.relink(B, Fs) gives the object new links and recomputes
the symmetry.  The solutions
come in a fixed order: by the margin to the joint limits when these are known (from a URDF file, or limits=...), otherwise by
the joint angles; see ufca_ik.py.
Lengths in meters.  A manipulator whose six link offsets add up to more than 50 m is rejected, and the object returns no
solutions until it is given valid links with relink.
The target: a rotation part that differs from a rotation matrix by rounding is replaced by the nearest rotation matrix inside
the library; a target that is not a rigid transform raises ValueError (see ufca_ik.py).
"""
import ctypes
import os
import weakref
import numpy as np
try:
    from . import ufca_ik as _u               # installed as a package
except ImportError:
    import ufca_ik as _u                      # used as a file next to ufca_ik.py
if __package__:
    from ._curves import TRACE_STEP, Curve, _step, as_ik, covered, finish
else:
    from _curves import TRACE_STEP, Curve, _step, as_ik, covered, finish

_lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cpp", "ufca_ik.dll" if os.name == "nt" else "libufca_ik.so"))
_dp = ctypes.POINTER(ctypes.c_double)
_lib.ufcaik_robot_size.restype = ctypes.c_int
_lib.ufcaik_try_init.restype = ctypes.c_int
_lib.ufcaik_try_relink.restype = ctypes.c_int
_lib.ufcaik_solve.restype = ctypes.c_int
if not hasattr(_lib, "ufcaik_solve_ex"):
    raise ImportError("Rebuild the UFCA-IK shared library from cpp/ufca_ik.cpp to enable near-singular filtering.")
if not hasattr(_lib, "ufcaik_target"):
    raise ImportError("Rebuild the UFCA-IK shared library from cpp/ufca_ik.cpp: this version checks the target inside the library.")
_lib.ufcaik_target.argtypes = [_dp, _dp]
_lib.ufcaik_target.restype = ctypes.c_int
_lib.ufcaik_near_singular.argtypes = [ctypes.c_void_p, _dp, ctypes.c_int, ctypes.c_void_p]
_lib.ufcaik_solve_ex.restype = ctypes.c_int
_solve_normal = getattr(_lib, "ufcaik_solve_normal", None)
if _solve_normal is not None:
    _solve_normal.argtypes = [ctypes.c_void_p, _dp, _dp, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    _solve_normal.restype = ctypes.c_int
_lib.ufcaik_bench_ex.restype = ctypes.c_double
_lib.ufcaik_solve_batch_ex.restype = ctypes.c_double
_lib.ufcaik_bench.restype = ctypes.c_double
_lib.ufcaik_solve_batch.restype = ctypes.c_double
_lib.ufcaik_eigvals.restype = ctypes.c_int
_lib.ufcaik_triples.restype = ctypes.c_int
_p = lambda a: a.ctypes.data_as(_dp)
_lib.ufcaik_order.argtypes = [ctypes.c_void_p, _dp, ctypes.c_int]
_lib.ufcaik_order.restype = ctypes.c_int

# The functions of the curves are in the library only if it was built with the headers of cpp/ next to ufca_ik.cpp.
_ip = ctypes.POINTER(ctypes.c_int)
_handle = ctypes.c_void_p
_query = getattr(_lib, "ufcaik_family_query", None)
_has_curves = _query is not None and hasattr(_lib, "ufcaik_curves") and hasattr(_lib, "ufcaik_family_regular")
if _has_curves:
    _query.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, _ip, ctypes.c_int]
    _query.restype = _handle
    _lib.ufcaik_curves.argtypes = [ctypes.c_void_p, _dp, ctypes.c_double, _ip]
    _lib.ufcaik_curves.restype = _handle
    _lib.ufcaik_curves_copy.argtypes = [_handle, _dp, _dp, _ip, _dp]
    _lib.ufcaik_curves_copy.restype = None
    _lib.ufcaik_curves_free.argtypes = [_handle]
    _lib.ufcaik_curves_free.restype = None
    for _name, _args, _result in (
        ("copy", [_handle, _dp, _dp, _dp], None),
        ("many", [_handle, ctypes.c_int, _dp, ctypes.c_int, _dp], ctypes.c_int),
        ("singular_pencil", [_handle], ctypes.c_int),
        ("regular", [_handle], ctypes.c_int),
        ("free", [_handle], None),
    ):
        _func = getattr(_lib, "ufcaik_family_" + _name)
        _func.argtypes, _func.restype = _args, _result


class _Family:
    """The formulas of the curves of one target, held in the library. They are released when the last curve that
    uses them is gone."""
    def __init__(self, handle, counts):
        self.counts = counts
        self.handle = handle
        weakref.finalize(self, _lib.ufcaik_family_free, self.handle)

    def evaluator(self, j):
        def evaluate(u):
            u = np.ascontiguousarray(u, dtype=float)
            q = np.empty((len(u), 6))
            if not _lib.ufcaik_family_many(self.handle, j, _p(u), len(u), _p(q)):
                raise ArithmeticError("Could not determine a unique IK curve lift at this parameter.")
            return q
        return evaluate

    def read(self, step, curve_type):
        n, k, m = self.counts[:3]
        points = np.empty((n, 6))
        unresolved = np.empty((m, 6))
        forms = np.empty((k, 26))
        _lib.ufcaik_family_copy(self.handle, _p(points), _p(unresolved), _p(forms))
        curves = []
        for j, row in enumerate(forms):
            line = None
            if row[0] == 0:
                line = (row[5:11]-np.pi*row[11:17], 2*np.pi*row[11:17])
            curves.append(curve_type(self.evaluator(j), step, line=line))
        return points, curves, unresolved


class UfcaIKC:
    def __init__(self, B, Fs, limits=None, *, include_near_singular=True):
        """limits: None (or False) or six entries (lower, upper) in radians or None: they set the form and the order of the
        solutions"""
        self.include_near_singular = bool(include_near_singular)
        self.B = np.ascontiguousarray(B, float); self.Fs = np.ascontiguousarray(np.array(Fs, float))
        self._rb = ctypes.create_string_buffer(_lib.ufcaik_robot_size())
        if not _lib.ufcaik_try_init(_p(self.B), _p(self.Fs), self._rb):
            _u._reject_link_lengths()
        self._Q = np.zeros((32, 6)); self._info = (ctypes.c_int * 8)()
        self._mask = np.empty(32, dtype=bool)
        self._mask_ptr = self._mask.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte))
        self._filtered = ctypes.c_int()
        self._normal_checked = ctypes.c_int()
        lim = _u._limits(limits); self.limits = None
        if lim is not None:
            lo, hi, has = lim; self.limits = [(float(lo[c]), float(hi[c])) if has[c] else None for c in range(6)]
            _lib.ufcaik_set_limits(self._rb, _p(np.ascontiguousarray(lo)), _p(np.ascontiguousarray(hi)))
        self._configured_limits = tuple(self.limits) if self.limits is not None else None

    def settle(self):
        """does nothing since 0.6.4, in which the sets of retained joints are tried in a fixed order; kept for code written
        for earlier versions, where it made the first counts of the sets from three random targets of the arm"""
        _lib.ufcaik_settle(self._rb)

    def relink(self, B, Fs):
        """new links for this object.  For arms that differ in
        the shape of a link only and are solved once each (one joint of a longer chain held at different angles)."""
        self.B = np.ascontiguousarray(B, float); self.Fs = np.ascontiguousarray(np.array(Fs, float))
        if not _lib.ufcaik_try_relink(_p(self.B), _p(self.Fs), self._rb):
            _u._reject_link_lengths()

    @property
    def triples(self):
        """The sets of retained joints in the order in which they are tried for a target that leaves the axes of joints 6
        and 1 skew.  The order is fixed since 0.6.4.  The 4 x 4 problem of a special group can use another set, reported
        in info["kept"]."""
        _lib.ufcaik_settle(self._rb); ks = (ctypes.c_int * 6)(); return [ks[i] for i in range(_lib.ufcaik_triples(self._rb, ks))]

    @property
    def counts(self):
        """passes and failures of each of the six sets of retained joints; all zero since 0.6.4, in which nothing is counted"""
        c = (ctypes.c_int * 12)(); _lib.ufcaik_counts(self._rb, c); return list(c[:6]), list(c[6:])

    @classmethod
    def from_dh(cls, *a, limits=None, include_near_singular=True, **k):
        return cls(*_u._dh_chain(*a, **k), limits=limits, include_near_singular=include_near_singular)

    @classmethod
    def from_urdf(cls, *a, limits=None, include_near_singular=True, **k):
        """the joint limits are read from the file; limits=[...] replaces them, limits=False sets them aside"""
        B, Fs, lim = _u._urdf_chain_limits(*a, **k)
        return cls(B, Fs, limits=lim if limits is None else limits, include_near_singular=include_near_singular)

    def _include(self, override):
        return int(self.include_near_singular if override is None else bool(override))

    def ik(self, T, info=None, *, include_near_singular=None):
        """None uses the near-singular setting given at construction. When info is supplied, info["path"] reports 2 or 4
        for the 4 x 4 problem of a special group (its degree), 8 for verified pairs, 16 for a 16 x 16 problem and
        24 for the fallback. On path 8, kept is 2 and the legacy roots_q4 field counts real roots for joint 6.
        info["rows"] is 4 when the 16 x 16 problem came from the Dixon matrix of an eliminated pair.
        Passing info requests an exact filtered count. Use ik_normal for the faster normal-only count check."""
        if np.iscomplexobj(T): raise ValueError(_u._BAD_TARGET)
        T = np.ascontiguousarray(T, float)
        if T.shape != (4, 4): raise ValueError(_u._BAD_TARGET)
        n = _lib.ufcaik_solve_ex(self._rb, _p(T), _p(self._Q), self._info, self._include(include_near_singular),
                                 self._mask_ptr if info is not None else None,
                                 ctypes.byref(self._filtered) if info is not None else None)
        if n < 0: raise ValueError(_u._BAD_TARGET)                  # T is not a rigid transform
        if info is not None:
            m = np.zeros(n); _lib.ufcaik_margins(self._rb, _p(self._Q), n, _p(m))
            mask = self._mask[:n].copy()
            filtered = self._filtered.value
            info.update(regular=bool(self._info[0]), rows=self._info[1], roots_q4=self._info[2],
                        candidates=self._info[3], path=self._info[4], kept=self._info[5], inside=self._info[6],
                        margin=m, near_singular=bool(filtered or mask.any()), near_singular_mask=mask,
                        filtered_near_singular=filtered)
        return self._Q[:n].copy()

    def ik_normal(self, T):
        """Return (Q, checked) for normal solutions only, regardless of the constructor's inclusion flag.

        checked is True if the numerical root count accounts for all normal solutions. False means that
        the returned rows are unconfirmed. No count of near-singular rows is requested. For that count
        or the full regular flag use ik(T, info, include_near_singular=False).
        """
        if _solve_normal is None:
            raise ImportError("Rebuild the UFCA-IK shared library from cpp/ufca_ik.cpp to use ik_normal.")
        if np.iscomplexobj(T): raise ValueError(_u._BAD_TARGET)
        T = np.ascontiguousarray(T, float)
        if T.shape != (4, 4): raise ValueError(_u._BAD_TARGET)
        n = _solve_normal(self._rb, _p(T), _p(self._Q), None, ctypes.byref(self._normal_checked))
        if n < 0: raise ValueError(_u._BAD_TARGET)
        return self._Q[:n].copy(), bool(self._normal_checked.value)

    def _order(self, S):
        """S in the form and order of ik, the number of rows inside the joint limits, and the margin of each row"""
        S = np.ascontiguousarray(S, float).reshape(-1, 6).copy(); n = len(S); m = np.zeros(n)
        inside = _lib.ufcaik_order(self._rb, _p(S), n) if n else 0
        if n: _lib.ufcaik_margins(self._rb, _p(S), n, _p(m))
        return S, inside, m

    def ik_with_curves(self, T, *, step=0.06, whole=True, info=None, include_near_singular=None):
        """Q, curves: the solutions of a target that may have infinitely many (see UfcaIK.ik_with_curves in ufca_ik.py).

        Q is an (n, 6) array of the isolated solutions; for a target without a curve it is what ik(T) returns.  curves is a
        list with one (m, 6) array for each curve of solutions, with neighbouring rows at most step radians apart.
        whole=False keeps only what lies inside the joint limits.  info receives regular, path, inside, margin,
        near_singular, near_singular_mask, filtered_near_singular and closed.  The target is first solved as ik solves
        it; if that solve certifies it as regular and no row is near singular, there is no curve.  Otherwise the curves are
        searched for: the target is solved again by the eight equations, and this implementation builds a formula of each
        curve where it can and follows the curve step by step where it cannot.  Unless the search finds a curve, an
        undecided posture or a solution that ik has not, Q and the entries of info are those of ik.
        """
        if not _has_curves:
            raise ImportError("ik_with_curves needs a library that was built with the headers of cpp/ next to ufca_ik.cpp.")
        # The target as ik solves it: the rotation part made orthonormal.  The curves are followed on this target.
        given = np.asarray(T)
        if given.shape != (4, 4) or given.dtype.kind == 'c': raise ValueError(_u._BAD_TARGET)
        given = np.ascontiguousarray(given, dtype=float); T = np.empty((4, 4))
        if not _lib.ufcaik_target(_p(given), _p(T)): raise ValueError(_u._BAD_TARGET)
        step = _step(step)
        # An ordinary solve, as ik makes it, into buffers of this call, so that calls do not share one.
        rows = np.empty((32, 6)); entries = (ctypes.c_int * 8)(); near = np.empty(32, dtype=bool); filtered = ctypes.c_int()
        n = _lib.ufcaik_solve_ex(self._rb, _p(given), _p(rows), entries, 1, near.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
                                 ctypes.byref(filtered))
        if n < 0: raise ValueError(_u._BAD_TARGET)
        Q = rows[:n].copy(); margin = np.zeros(n)
        if n: _lib.ufcaik_margins(self._rb, _p(Q), n, _p(margin))
        plain = dict(regular=bool(entries[0]), path=entries[4], inside=entries[6], margin=margin, near_singular_mask=near[:n].copy())
        include = self.include_near_singular if include_near_singular is None else bool(include_near_singular)
        if plain['regular'] and not plain['near_singular_mask'].any():
            return as_ik(Q, plain, whole, include, info)
        counts = (ctypes.c_int * 9)()
        handle = _query(self._rb, T.ctypes.data, rows.ctypes.data, counts, int(not whole))
        if not handle:
            n = counts[0]
            if n == -2: raise ValueError(_u._BAD_TARGET)
            if n < 0: raise RuntimeError("The curves could not be built in the compiled library.")
            # The eight equations find the target regular and without a curve; rows holds their solutions in the order of ik.
            if covered(rows[:n], Q): return as_ik(Q, plain, whole, include, info)
            Q = rows[:n].copy()
            if info is not None:
                m = np.zeros(n)
                if n: _lib.ufcaik_margins(self._rb, _p(Q), n, _p(m))
                info.update(regular=True, path=counts[3], inside=counts[1], margin=m, near_singular=False,
                            near_singular_mask=np.zeros(n, dtype=bool), filtered_near_singular=0, closed=[])
            return Q, []
        family = _Family(handle, counts)
        regular = bool(_lib.ufcaik_family_regular(family.handle))
        points, curves, undecided = family.read(step, Curve)
        path = family.counts[3]
        if not curves and (len(undecided) or _lib.ufcaik_family_singular_pencil(family.handle)):
            # No formula was built although the target is degenerate: the curves are followed step by step.
            counts = (ctypes.c_int * 6)()
            handle = _lib.ufcaik_curves(self._rb, _p(T), step * TRACE_STEP, counts)
            if not handle:
                raise RuntimeError("The curves could not be followed in the compiled library.")
            try:
                n, k, m, pending, entries, path = counts
                points = np.empty((n, 6)); samples = np.empty((m, 6))
                offsets = np.empty(k + 1, dtype=np.intc); undecided = np.empty((pending, 6))
                _lib.ufcaik_curves_copy(handle, _p(points), _p(samples), offsets.ctypes.data_as(_ip), _p(undecided))
            finally:
                _lib.ufcaik_curves_free(handle)
            curves = [samples[i:j] for i, j in zip(offsets[:-1], offsets[1:])]
        if not curves and not len(undecided) and covered(points, Q):
            return as_ik(Q, plain, whole, include, info)
        return finish(self, T, points, curves, undecided, step, whole, info, include_near_singular, regular, path,
                      self._configured_limits, self._order)

    def bench(self, Ts, reps=1, *, include_near_singular=None):
        Ts = np.ascontiguousarray(Ts, float); ns = ctypes.c_longlong(0)
        sec = _lib.ufcaik_bench_ex(self._rb, _p(Ts), len(Ts), reps, ctypes.byref(ns), self._include(include_near_singular))
        return sec, ns.value

    def ik_batch(self, Ts, nthreads=1, *, include_near_singular=None):
        """A list of (n_i, 6) arrays, one per target, and the seconds spent inside the library; include_near_singular as in ik."""
        if np.iscomplexobj(Ts): raise ValueError(_u._BAD_TARGET)
        Ts = np.ascontiguousarray(Ts, float); n = len(Ts); Q = np.zeros((n, 32, 6)); cnt = np.zeros(n, np.int32)
        if Ts.shape != (n, 4, 4): raise ValueError(_u._BAD_TARGET)
        sec = _lib.ufcaik_solve_batch_ex(self._rb, _p(Ts), n, _p(Q), cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                                         nthreads, self._include(include_near_singular))
        if (cnt < 0).any():                                         # targets that are not rigid transforms
            raise ValueError("Targets %s: %s" % (np.flatnonzero(cnt < 0).tolist(), _u._BAD_TARGET))
        return [Q[i, :cnt[i]] for i in range(n)], sec


def eigvals(A):
    A = np.ascontiguousarray(A, float); n = len(A); wr, wi = np.zeros(n), np.zeros(n)
    ok = _lib.ufcaik_eigvals(_p(A), n, _p(wr), _p(wi)); return (wr + 1j * wi) if ok else None


def qz_eigvals(A, B):
    """alpha_r, alpha_i, beta of the eigenvalues of the pencil A - lambda B (order at most 16) by the QZ routine of the
    library, or None if it does not converge; for tests"""
    A = np.ascontiguousarray(A, float); B = np.ascontiguousarray(B, float); n = len(A)
    ar, ai, be = np.zeros(n), np.zeros(n), np.zeros(n)
    ok = _lib.ufcaik_qz_eigvals(_p(A), _p(B), n, _p(ar), _p(ai), _p(be)); return (ar, ai, be) if ok else None
