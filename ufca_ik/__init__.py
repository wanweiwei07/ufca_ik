"""Unified, fast, and complete algebraic inverse kinematics for 6R manipulators.

    from ufca_ik import UfcaIK
    ik = UfcaIK.from_dh(d, a, alpha)      # or UfcaIK.from_urdf(path), UfcaIK(B, [F1, ..., F6])
    Q = ik.ik(T)                          # all solutions found, near-singular ones included
    Q = ik.ik(T, include_near_singular=False)  # leave near-singular ones out for this target
    Q, curves = ik.ik_with_curves(T)      # for a target that may have infinitely many solutions: the isolated solutions,
                                          # and one array of postures for each curve of solutions

UfcaIKC is the same solver through the compiled C++ implementation (cpp/ufca_ik.cpp; the README gives the build command).
"""
from .ufca_ik import UfcaIK, rotation

__version__ = "0.6.0"
__all__ = ["UfcaIK", "UfcaIKC", "rotation"]


def __getattr__(name):                    # UfcaIKC loads the compiled library, so it is imported only when it is asked for
    if name == "UfcaIKC":
        try:
            from .ufca_ik_c import UfcaIKC
        except OSError as e:
            raise ImportError("UfcaIKC needs the compiled C++ implementation. Build it from cpp/ufca_ik.cpp in the "
                              "folder of this package, as the README describes (%s)." % e) from None
        return UfcaIKC
    raise AttributeError("module 'ufca_ik' has no attribute %r" % name)
