"""ctypes wrapper of cpp/ufca_ik.cpp (build:  g++ -O3 -march=native -std=c++17 -shared -static -o cpp/ufca_ik.dll cpp/ufca_ik.cpp;  on Linux or macOS: g++ -O3 -march=native -std=c++17 -shared -fPIC -o cpp/libufca_ik.so cpp/ufca_ik.cpp)

    ik = UfcaIKC(B, Fs)            # or UfcaIKC.from_dh(...), .from_urdf(...)
    Q = ik.ik(T)                     # (n, 6): all solutions found
    Q = ik.ik(T, include_near_singular=False)  # leave near-singular ones out for this target
    sec, nsol = ik.bench(Ts, reps)   # time of reps * len(Ts) solves, measured inside the library

Since version 0.2.0 nothing is tested at construction.  Which set of retained joints is tried for a target is decided from
the passes and failures that the solves have counted, and it changes when a set keeps failing.  ik.settle() makes the first
counts with random targets of the arm; ik.relink(B, Fs) gives the same object new links and keeps the counts.  The solutions
come in a fixed order: by the margin to the joint limits when these are known (from a URDF file, or limits=...), otherwise by
the joint angles; see ufca_ik.py.
Lengths in meters.  A manipulator whose six link offsets add up to more than 50 m is rejected, and the object returns no
solutions until it is given valid links with relink.
"""
import ctypes
import os
import numpy as np
try:
    from . import ufca_ik as _u               # installed as a package
except ImportError:
    import ufca_ik as _u                      # used as a file next to ufca_ik.py

_lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cpp", "ufca_ik.dll" if os.name == "nt" else "libufca_ik.so"))
_dp = ctypes.POINTER(ctypes.c_double)
_lib.ufcaik_robot_size.restype = ctypes.c_int
_lib.ufcaik_try_init.restype = ctypes.c_int
_lib.ufcaik_try_relink.restype = ctypes.c_int
_lib.ufcaik_solve.restype = ctypes.c_int
if not hasattr(_lib, "ufcaik_solve_ex"):
    raise ImportError("Rebuild the UFCA-IK shared library from cpp/ufca_ik.cpp to enable near-singular filtering.")
_lib.ufcaik_near_singular.argtypes = [ctypes.c_void_p, _dp, ctypes.c_int, ctypes.c_void_p]
_lib.ufcaik_solve_ex.restype = ctypes.c_int
_lib.ufcaik_bench_ex.restype = ctypes.c_double
_lib.ufcaik_solve_batch_ex.restype = ctypes.c_double
_lib.ufcaik_bench.restype = ctypes.c_double
_lib.ufcaik_solve_batch.restype = ctypes.c_double
_lib.ufcaik_eigvals.restype = ctypes.c_int
_lib.ufcaik_triples.restype = ctypes.c_int
_p = lambda a: a.ctypes.data_as(_dp)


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
        lim = _u._limits(limits); self.limits = None
        if lim is not None:
            lo, hi, has = lim; self.limits = [(float(lo[c]), float(hi[c])) if has[c] else None for c in range(6)]
            _lib.ufcaik_set_limits(self._rb, _p(np.ascontiguousarray(lo)), _p(np.ascontiguousarray(hi)))

    def settle(self):
        """the first counts for the choice of the set of retained joints, from three random targets of the arm itself, so
        that the choice of the first solves does not rest on the targets of the caller (optional)"""
        _lib.ufcaik_settle(self._rb)

    def relink(self, B, Fs):
        """new links for this object; the counts of the sets of retained joints are kept.  For arms that differ in
        the shape of a link only and are solved once each (one joint of a longer chain held at different angles)."""
        self.B = np.ascontiguousarray(B, float); self.Fs = np.ascontiguousarray(np.array(Fs, float))
        if not _lib.ufcaik_try_relink(_p(self.B), _p(self.Fs), self._rb):
            _u._reject_link_lengths()

    @property
    def triples(self):
        """the kept triples that qualify at present, in the order in which they would be tried: the first one is tried by the
        next solve.  Empty if only the 24 x 24 path is used.  Makes the first counts if there are none (settle)."""
        _lib.ufcaik_settle(self._rb); ks = (ctypes.c_int * 6)(); return [ks[i] for i in range(_lib.ufcaik_triples(self._rb, ks))]

    @property
    def counts(self):
        """passes and failures of the 16 x 16 problem of each of the six kept triples, as counted so far (old counts fade)"""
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
        """include_near_singular: True or False for this target; None takes the value given at construction."""
        T = np.ascontiguousarray(T, float)
        n = _lib.ufcaik_solve_ex(self._rb, _p(T), _p(self._Q), self._info, self._include(include_near_singular),
                                 self._mask_ptr if info is not None else None,
                                 ctypes.byref(self._filtered) if info is not None else None)
        if info is not None:
            m = np.zeros(n); _lib.ufcaik_margins(self._rb, _p(self._Q), n, _p(m))
            mask = self._mask[:n].copy()
            filtered = self._filtered.value
            info.update(regular=bool(self._info[0]), rows=self._info[1], roots_q4=self._info[2],
                        candidates=self._info[3], path=self._info[4], kept=self._info[5], inside=self._info[6],
                        margin=m, near_singular=bool(filtered or mask.any()), near_singular_mask=mask,
                        filtered_near_singular=filtered)
        return self._Q[:n].copy()

    def bench(self, Ts, reps=1, *, include_near_singular=None):
        Ts = np.ascontiguousarray(Ts, float); ns = ctypes.c_longlong(0)
        sec = _lib.ufcaik_bench_ex(self._rb, _p(Ts), len(Ts), reps, ctypes.byref(ns), self._include(include_near_singular))
        return sec, ns.value

    def ik_batch(self, Ts, nthreads=1, *, include_near_singular=None):
        """A list of (n_i, 6) arrays, one per target, and the seconds spent inside the library; include_near_singular as in ik."""
        Ts = np.ascontiguousarray(Ts, float); n = len(Ts); Q = np.zeros((n, 32, 6)); cnt = np.zeros(n, np.int32)
        sec = _lib.ufcaik_solve_batch_ex(self._rb, _p(Ts), n, _p(Q), cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                                         nthreads, self._include(include_near_singular))
        return [Q[i, :cnt[i]] for i in range(n)], sec


def eigvals(A):
    A = np.ascontiguousarray(A, float); n = len(A); wr, wi = np.zeros(n), np.zeros(n)
    ok = _lib.ufcaik_eigvals(_p(A), n, _p(wr), _p(wi)); return (wr + 1j * wi) if ok else None
