"""ctypes wrapper of cpp/ufc_ik.cpp (build:  g++ -O3 -march=native -std=c++17 -shared -static -o cpp/ufc_ik.dll cpp/ufc_ik.cpp;  on Linux or macOS: g++ -O3 -march=native -std=c++17 -shared -fPIC -o cpp/libufc_ik.so cpp/ufc_ik.cpp)

    ik = UfcIKC(B, Fs)            # or UfcIKC.from_dh(...), .from_urdf(...)
    Q = ik.ik(T)                     # (n, 6) all solutions
    sec, nsol = ik.bench(Ts, reps)   # time of reps * len(Ts) solves, measured inside the library
"""
import ctypes
import os
import numpy as np
import ufc_ik as _u

_lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cpp", "ufc_ik.dll" if os.name == "nt" else "libufc_ik.so"))
_dp = ctypes.POINTER(ctypes.c_double)
_lib.ufcik_robot_size.restype = ctypes.c_int
_lib.ufcik_solve.restype = ctypes.c_int
_lib.ufcik_bench.restype = ctypes.c_double
_lib.ufcik_solve_batch.restype = ctypes.c_double
_lib.ufcik_eigvals.restype = ctypes.c_int
_lib.ufcik_triples.restype = ctypes.c_int
_p = lambda a: a.ctypes.data_as(_dp)


class UfcIKC:
    def __init__(self, B, Fs):
        self.B = np.ascontiguousarray(B, float); self.Fs = np.ascontiguousarray(np.array(Fs, float))
        self._rb = ctypes.create_string_buffer(_lib.ufcik_robot_size())
        _lib.ufcik_init(_p(self.B), _p(self.Fs), self._rb)
        self._Q = np.zeros((32, 6)); self._info = (ctypes.c_int * 8)()
        ks = (ctypes.c_int * 6)(); self.triples = [ks[i] for i in range(_lib.ufcik_triples(self._rb, ks))]   # kept triples in use

    @classmethod
    def from_dh(cls, *a, **k):
        return cls(*_u._dh_chain(*a, **k))

    @classmethod
    def from_urdf(cls, *a, **k):
        return cls(*_u._urdf_chain(*a, **k))

    def ik(self, T, info=None):
        T = np.ascontiguousarray(T, float); n = _lib.ufcik_solve(self._rb, _p(T), _p(self._Q), self._info)
        if info is not None: info.update(regular=bool(self._info[0]), rows=self._info[1], roots_q4=self._info[2], candidates=self._info[3], path=self._info[4], kept=self._info[5])
        return self._Q[:n].copy()

    def bench(self, Ts, reps=1):
        Ts = np.ascontiguousarray(Ts, float); ns = ctypes.c_longlong(0)
        return _lib.ufcik_bench(self._rb, _p(Ts), len(Ts), reps, ctypes.byref(ns)), ns.value


    def ik_batch(self, Ts, nthreads=1):
        """all solutions for many targets: list of (n_i, 6) arrays and the seconds spent inside the library"""
        Ts = np.ascontiguousarray(Ts, float); n = len(Ts); Q = np.zeros((n, 32, 6)); cnt = np.zeros(n, np.int32)
        sec = _lib.ufcik_solve_batch(self._rb, _p(Ts), n, _p(Q), cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nthreads)
        return [Q[i, :cnt[i]] for i in range(n)], sec


def eigvals(A):
    A = np.ascontiguousarray(A, float); n = len(A); wr, wi = np.zeros(n), np.zeros(n)
    ok = _lib.ufcik_eigvals(_p(A), n, _p(wr), _p(wi)); return (wr + 1j * wi) if ok else None
