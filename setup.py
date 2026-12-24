"""Build script of the package ufca-ik.  The metadata of the package is in pyproject.toml.

This file adds the compiled C++ core to the wheel.  The source ufca_ik/cpp/ufca_ik.cpp with its curve headers is compiled into a
shared library, which ufca_ik_c.py loads with ctypes.  The library does not use the Python C API, so one wheel per
platform serves every Python version (tag py3-none-<platform>).  The compiler flags are portable (-O3 without
-march=native), so the wheel runs on every processor of its platform.

    UFCA_IK_PURE=1          do not compile: a pure Python wheel (py3-none-any), in which only the NumPy solver works
    UFCA_IK_REQUIRE_LIB=1   fail if the library cannot be compiled (set when the wheels of a release are built)
    CXX                     the C++ compiler (default: g++, or c++ on macOS)

Without these variables the library is compiled if a compiler is found, and a pure Python wheel is built otherwise.
"""
import os
import shutil
import subprocess
import sys

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py
from setuptools.dist import Distribution

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "ufca_ik", "cpp", "ufca_ik.cpp")
NAME = "ufca_ik.dll" if os.name == "nt" else "libufca_ik.so"
_state = {}


def compile_lib():
    """compiles the library once into build/ufca_ik_lib/ and returns its path, or None if there is no library"""
    if "lib" in _state:
        return _state["lib"]
    _state["lib"] = None
    if os.environ.get("UFCA_IK_PURE"):
        return None
    out_dir = os.path.join(HERE, "build", "ufca_ik_lib")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, NAME)
    flags = ["-O3", "-ffp-contract=off", "-std=c++17", "-shared"]      # no fused multiply-add: the same results on every processor
    if os.name == "nt":                                  # MinGW-w64; -static leaves no dependency on its runtime DLLs
        compilers = ["g++", r"C:\mingw64\bin\g++.exe", r"C:\msys64\ucrt64\bin\g++.exe", r"C:\msys64\mingw64\bin\g++.exe"]
        # Since 0.6.4 the core has functions that use AVX2 where the processor offers it.  MinGW does not align the stack
        # to 32 bytes, so every aligned vector move is assembled as an unaligned one.
        flags += ["-static", "-Wa,-muse-unaligned-vector-move"]
    elif sys.platform == "darwin":
        compilers = ["c++", "clang++"]
        # The AVX2 functions of the core are left out on macOS: the wheels for Intel are tested without AVX2 there.
        flags += ["-fPIC", "-DUFCA_NO_AVX2"] + os.environ.get("ARCHFLAGS", "").split()
    else:
        compilers = ["g++", "c++"]
        flags += ["-fPIC", "-pthread", "-static-libstdc++", "-static-libgcc"]
    if os.environ.get("CXX"):
        compilers.insert(0, os.environ["CXX"])
    error = "no C++ compiler was found"
    for cxx in compilers:
        path = shutil.which(cxx) or (cxx if os.path.isfile(cxx) else None)
        if not path:
            continue
        env = dict(os.environ, PATH=os.path.dirname(os.path.abspath(path)) + os.pathsep + os.environ.get("PATH", ""))
        r = subprocess.run([path] + flags + ["-o", out, SOURCE], capture_output=True, text=True, env=env)
        if r.returncode == 0 and os.path.isfile(out):
            print("ufca_ik: compiled the C++ core with %s %s" % (path, " ".join(flags)))
            _state["lib"] = out
            return out
        error = "%s failed:\n%s" % (path, (r.stderr or r.stdout)[-3000:])
    if os.environ.get("UFCA_IK_REQUIRE_LIB"):
        raise RuntimeError("ufca_ik: the C++ core could not be compiled (%s)" % error)
    print("ufca_ik: the C++ core was not compiled (%s). The wheel contains the NumPy solver only." % error)
    return None


class LibDistribution(Distribution):
    def has_ext_modules(self):                           # a wheel with the library is specific to its platform
        return compile_lib() is not None


class build_py_lib(build_py):
    def run(self):
        super().run()
        lib = compile_lib()
        if lib:
            target = os.path.join(self.build_lib, "ufca_ik", "cpp")
            os.makedirs(target, exist_ok=True)
            shutil.copy(lib, os.path.join(target, NAME))


class bdist_wheel_lib(bdist_wheel):
    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = compile_lib() is None

    def get_tag(self):
        python, abi, platform = super().get_tag()
        return (python, abi, platform) if compile_lib() is None else ("py3", "none", platform)


setup(distclass=LibDistribution, cmdclass={"build_py": build_py_lib, "bdist_wheel": bdist_wheel_lib})
