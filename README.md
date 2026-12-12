# Unified, fast, and complete algebraic inverse kinematics

Code, paper, and project page for *Unified, fast, and complete algebraic inverse kinematics for 6R manipulators*
by Weiwei Wan and Kensuke Harada.

The solver returns **all** inverse kinematics solutions of a six-revolute (6R) manipulator of **any** geometry.

- **Unified.** Every 6R geometry is treated by the same computation, with no classification of the robot, no
  symbolic derivation, and no generated code. A seven-axis arm is solved with one joint held at any angle.
- **Fast.** The C++ implementation computes all solutions in 23 microseconds for general geometry and in 27 to 42
  microseconds for commercial six-axis arms. The Python implementation, which uses only NumPy, takes 1.5
  milliseconds for general geometry and 1.8 to 2.5 milliseconds for commercial six-axis arms.
- **Complete.** In experiments on 2,000 random manipulators, 1,375 manipulators with special geometry, and 15
  commercial arms, the solver finds every solution of a multistart numerical reference.

Paper: [ufca_ik.pdf](https://wanweiwei07.github.io/ufca_ik/ufca_ik.pdf)

Project page with live 3-D views of all solutions for fifteen commercial arms: https://wanweiwei07.github.io/ufca_ik/

## Quick start

```
pip install ufca-ik
```

The package contains the Python implementation, which needs only NumPy, and the compiled C++ implementation for
Windows, Linux, and macOS. The solver also has a JavaScript implementation. Each implementation is a single file,
which can be copied into a project instead of installing the package.

Python (NumPy only):

```python
import numpy as np
from ufca_ik import UfcaIK

ik = UfcaIK.from_urdf("robots/crx5ia.urdf")                # or UfcaIK.from_dh(d, a, alpha), UfcaIK(B, [F1, ..., F6])
T = ik.fk(np.random.default_rng(0).uniform(-np.pi, np.pi, 6))
Q = ik.ik(T)                                              # (n, 6): all solutions, angles in [-pi, pi)
print(len(Q), ik.residual(Q, T).max())

ik7 = UfcaIK.from_urdf("robots/fr3.urdf", locked={"joint3": 0.4})   # 7-axis arm, joint 3 held
```

The files in `robots/` are in the folder `ufca_ik/` of this repository. Run `python example.py` in that folder for
three complete examples.

C++ (standard library only), called from Python with the same interface:

```python
from ufca_ik import UfcaIKC
ik = UfcaIKC.from_urdf("robots/ur3e.urdf")
Q = ik.ik(T)
```

The installed package contains the compiled library. It is built with portable compiler flags, so that it runs on
every processor. A build for the processor at hand is a few percent faster. It is also the way to use the C++
implementation from the files of this repository without installing the package:

```
cd ufca_ik
g++ -O3 -march=native -std=c++17 -shared -static -o cpp/ufca_ik.dll cpp/ufca_ik.cpp          # Windows (MinGW)
g++ -O3 -march=native -std=c++17 -shared -fPIC -o cpp/libufca_ik.so cpp/ufca_ik.cpp          # Linux, macOS
```

```python
from ufca_ik_c import UfcaIKC                             # in the folder ufca_ik of this repository
```

The C interface is listed at the top of `cpp/ufca_ik.cpp` (`ufcaik_init`, `ufcaik_solve`, `ufcaik_solve_batch`).

JavaScript (ES module, browser or Node, no dependencies):

```js
import { UfcaIK } from './ufca_ik.js';

const H = Math.PI / 2;
const ik = UfcaIK.fromDH({ d: [0, 0, 0, 0.5, 0, 0], a: [0, 0.6, 0, 0, 0.13, 0], alpha: [H, 0, -H, H, H, 0] });
const T = ik.fk([0.1, -0.5, 0.3, -1.2, 0.4, 0.9]);
const Q = ik.ik(T);                                       // array of 6-vectors
```

## Files

| Path | Content |
|---|---|
| `ufca_ik/ufca_ik.py` | Python implementation (class `UfcaIK`) |
| `ufca_ik/cpp/ufca_ik.cpp` | C++ implementation, no dependencies beyond the standard library |
| `ufca_ik/ufca_ik_c.py` | Python wrapper of the compiled C++ implementation (class `UfcaIKC`) |
| `ufca_ik/ufca_ik.js` | JavaScript implementation (class `UfcaIK`) |
| `ufca_ik/example.py` | A DH robot, a URDF robot, and a seven-axis arm with one joint held |
| `ufca_ik/robots/` | Kinematics-only URDF files of commercial arms used in the experiments |
| `benchmark/` | Benchmark sets A, B1, and B2 with all solutions, and the script that scores a solver |
| `ufca_ik.pdf` | The paper |
| `index.html`, `assets/`, `data/`, `img/` | The project page |
| `pyproject.toml`, `setup.py`, `package.json` | Descriptions of the package for pip and npm |
| `CITATION.cff`, `llms.txt` | Citation data, and a summary of the project for language models |

## Benchmark sets

The manipulators and targets of sets A and B of the paper are provided as benchmark sets for solvers that return
all IK solutions. Each package contains the DH parameters and a URDF file of every manipulator, the target poses,
and all known solutions of every target.

| Package | Manipulators | Targets | Solutions |
|---|---|---|---|
| [set_A.zip](https://wanweiwei07.github.io/ufca_ik/benchmark/set_A.zip) | 2,000 random manipulators without special geometry | 20,000 | 71,096 |
| [set_B1.zip](https://wanweiwei07.github.io/ufca_ik/benchmark/set_B1.zip) | 635 manipulators that cover skew, intersecting, and parallel adjacent axes | 4,045 | 19,384 |
| [set_B2.zip](https://wanweiwei07.github.io/ufca_ik/benchmark/set_B2.zip) | 740 manipulators with special parameter values | 740 | 2,938 |

The script `benchmark/evaluate.py` scores a solver on a package.

```
python benchmark/evaluate.py benchmark/set_A.zip                 # the solver of this repository
python benchmark/evaluate.py benchmark/set_A.zip results.json    # the output of any other solver
```

The formats and the counting rule are described in [benchmark/README.md](https://github.com/wanweiwei07/ufca_ik/blob/main/benchmark/README.md).

## Comparison with public solvers

Three public solvers were run on the benchmark sets. The table gives the number of solutions that each solver
finds, counted as returned, and the median time per query on a single core. The paper reports the versions, the
settings, and the details.

| Solver | Set A | Set B1 | Set B2 | Time per query | First query for a new manipulator |
|---|---|---|---|---|---|
| This solver, C++ | 71,096 | 19,384 | 2,938 | 26 to 29 µs | 0.36 to 0.38 ms |
| [EAIK](https://github.com/OstermD/EAIK) 1.2.2 | accepts no manipulator | 3,452 of the 3,698 solutions of the 756 targets that it accepts | 344 of the 370 solutions of the 89 targets that it accepts | 12 to 15 µs | 0.09 ms |
| [IK-Geo](https://github.com/rpiRobotics/ik-geo), Rust implementation | 2,236 | 6,441 | 964 | 0.3 to 8 ms | none |
| [ssik](https://github.com/personalrobotics/ssik) 9.1.0, compiled solvers | 71,095 | 14,987 | 2,554 | 0.20 to 0.35 ms | 46 to 75 s without a closed form |
| [ssik](https://github.com/personalrobotics/ssik) 9.1.0, solvers in Python | 71,095 | 18,530 | 2,830 | 0.9 to 3.0 ms | 46 to 75 s without a closed form |

The nondegenerate targets have 71,096 solutions in set A, 19,384 in set B1, and 2,938 in set B2. A time range
gives the medians of the three sets. The times include the call from Python, except for IK-Geo, which is timed
inside a compiled program. The closed-form families of IK-Geo take about 3 µs.

[IKFast](https://github.com/rdiankov/openrave) was not run. It derives a closed-form solver for each manipulator symbolically and generates its C++ code
offline, which requires a geometry that admits a closed form. It is therefore not called for an arbitrary manipulator in
the way of the solvers above.

## Conventions

- Forward kinematics: `T = B Rz(q1) F1 Rz(q2) F2 ... Rz(q6) F6`, each joint turning about the z axis of its frame.
- `from_dh(d, a, alpha, theta0=None, modified=False, locked=None, base=None, tool=None)` takes standard DH
  parameters (`A_i = Rz(q_i + theta0_i) Tz(d_i) Tx(a_i) Rx(alpha_i)`) or modified DH parameters (Craig).
- `from_urdf(path, base_link=None, tip_link=None, locked=None)` reads the chain from `base_link` to `tip_link`.
  Fixed joints are merged. Revolute joints beyond six are held with `locked={joint name or index: angle}`.
- `ik(T, info=None)` returns an `(n, 6)` array. Joint limits are not applied.
- If a dictionary is passed as `info`, it receives `regular`, `kept`, `path`, and `roots_q4`. The entry `regular`
  is `False` when the solver reports the target as degenerate, for example when the target has a continuum of
  solutions. The entry `kept` is the index `k` of the set of retained joints that was used, which are the joints
  `k+3`, `k+4`, and `k+5` of the chain, counted cyclically. The entry `path` is 16 for the merged system and 24
  for the fallback.

## Method in brief

1. The matrices of the elimination hold coefficients of trigonometric polynomials. Values of the forward kinematics
   at a few equally spaced angles give these coefficients exactly, so nothing is derived symbolically.
2. The loop-closure equation is arranged in two ways that retain the same three joint angles. Each arrangement
   yields six equations, and together they provide eight independent ones.
3. When the angle of the middle retained joint is fixed, the eight equations form an 8x8 linear system for the
   eight products of the sines and cosines of the other two angles. No equation is created by multiplication,
   which is the step that fails in the classical elimination for intersecting and parallel axes.
4. A rank test decides for each target whether the retained joints can be used. If not, three other consecutive
   joints are retained. If all six sets are rejected, a fallback with one multiplication is used.

Targets with a continuum of solutions are outside the scope of the solver, and it does not enumerate them.

## Citation

```bibtex
@misc{wan2026ufcaik,
  author       = {Wan, Weiwei and Harada, Kensuke},
  title        = {Unified, fast, and complete algebraic inverse kinematics for {6R} manipulators},
  year         = {2026},
  howpublished = {\url{https://github.com/wanweiwei07/ufca_ik}},
  note         = {Preprint}
}
```

## License

The code is released under the MIT License. The paper (`ufca_ik.pdf`) is not covered by the MIT License. It is
copyright of its authors, and all rights are reserved. Robot meshes in `data/` are the vendors' visual models and
remain the property of their respective vendors.
