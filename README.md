# Unified, fast, and complete algebraic inverse kinematics

Code, paper, and project page for *Unified, fast, and complete algebraic inverse kinematics for 6R manipulators*
by Weiwei Wan and Kensuke Harada.

The solver returns all inverse kinematics solutions of a six-revolute (6R) manipulator of **any** geometry.
Solutions close to a singular configuration are flagged, and `include_near_singular=False` leaves them out.
For a target with infinitely many solutions, `ik_with_curves` also returns the curves that these solutions form, as
described under [Continuous families of solutions](#continuous-families-of-solutions).

- **Unified.** Every 6R geometry is treated by the same computation, with no classification of the robot, no
  symbolic derivation, and no generated code. A seven-axis arm is solved with one joint held at any angle.
- **Fast.** The C++ implementation computes all solutions in 18 microseconds for general geometry and in 20 to 27
  microseconds for commercial six-axis arms. The Python implementation, which uses only NumPy, takes 1.2
  milliseconds for general geometry and 1.4 to 1.8 milliseconds for commercial six-axis arms. An arm with three
  neighbouring joints whose axes pass through one point or are all parallel has a smaller problem. The C++
  implementation takes 13 to 17 microseconds for the UR3e, the Lite 6, and the RS007L.
- **Complete.** The method is complete in exact arithmetic: it yields every isolated solution of a target. The
  implementation uses floating-point arithmetic. In experiments on 2,000 random manipulators, 1,375 manipulators
  with special geometry, and 15 commercial arms, it finds every solution of a multistart numerical reference.
  Close to a singular configuration it may miss a solution or return two nearly equal ones, as explained under
  [Does it find all solutions?](#does-it-find-all-solutions). The search for the curves of a target with infinitely
  many solutions is numerical, and it does not guarantee that every curve is found.

Paper: [arXiv:2612.20644](https://arxiv.org/abs/2612.20644). The paper describes version 0.1.0 of the code. The
versions up to 0.5.0 keep the method of the paper and improve the implementation. Version 0.5.0 adds the curves of
solutions of degenerate targets. Version 0.6.0 introduced two reductions in addition to the method of the paper.
The current solver also checks for a half-turn symmetry in the elimination coefficients.
The versions are listed under [Versions](#versions).

Project page with live 3-D views of all solutions for fifteen commercial arms: https://wanweiwei07.github.io/ufca_ik/

## Quick start

```
pip install ufca-ik
```

The package contains the Python implementation, which needs only NumPy, and the compiled C++ implementation for
Windows, Linux, and macOS. The solver also has a JavaScript implementation. For `ik`, each implementation is a
single file, which can be copied into a project instead of installing the package. The curves need the other files
of the package, as listed under [Continuous families of solutions](#continuous-families-of-solutions).

Python (NumPy only):

```python
import numpy as np
from ufca_ik import UfcaIK

ik = UfcaIK.from_urdf("robots/crx5ia.urdf")                # or UfcaIK.from_dh(d, a, alpha), UfcaIK(B, [F1, ..., F6])
T = ik.fk(np.random.default_rng(0).uniform(-np.pi, np.pi, 6))
Q = ik.ik(T)                                              # (n, 6): all solutions found
Q_far = ik.ik(T, include_near_singular=False)             # without the near-singular ones
print(len(Q), len(Q_far))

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
g++ -O3 -march=native -ffp-contract=off -Wa,-muse-unaligned-vector-move -std=c++17 -shared -static -o cpp/ufca_ik.dll cpp/ufca_ik.cpp   # Windows (MinGW)
g++ -O3 -march=native -ffp-contract=off -std=c++17 -shared -fPIC -o cpp/libufca_ik.so cpp/ufca_ik.cpp                                   # Linux, macOS
```

The option `-ffp-contract=off` keeps the compiler from merging a multiplication and an addition into one instruction.
The results then do not depend on the processor, and the build is not slower. The wheels are built with it.

On Windows the option `-Wa,-muse-unaligned-vector-move` is required together with `-march=native`. MinGW does not
align the stack as the AVX instructions expect, and a library built without the option can stop with an access
violation in `ik_with_curves`. The compiled library of the installed package is not affected.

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
const far = ik.ik(T, null, { includeNearSingular: false });
```

## MoveIt 2 plugin

The solver is also available as a kinematics plugin for MoveIt 2, in the repository
[ufca_ik_moveit](https://github.com/wanweiwei07/ufca_ik_moveit). The plugin reads the kinematic chain of a planning group from the robot model when MoveIt
starts, so no code is generated for a robot. It is selected with one line in `kinematics.yaml`.

```yaml
arm:
  kinematics_solver: ufca_ik_kinematics_plugin/UfcaIKKinematicsPlugin
```

The table compares it with KDL, the default kinematics plugin of MoveIt, on 300 random reachable poses with random
seeds and a timeout of 5 ms.

| Arm | This plugin, poses solved | This plugin, median time | KDL, poses solved | KDL, median time |
|---|---|---|---|---|
| FANUC CRX-5iA | 300 | 37 µs | 273 | 582 µs |
| Universal Robots UR3e | 300 | 33 µs | 269 | 591 µs |
| Franka Research 3, seven axes | 300 | 53 µs | 274 | 417 µs |

The times of the plugin in the table were measured with version 0.2 of the solver. With version 0.6.0 the median time of
a single call of the plugin is 23 µs for the CRX-5iA, 13 µs for the UR3e, and 23 µs for the Franka Research 3.

## Files

| Path | Content |
|---|---|
| `ufca_ik/ufca_ik.py` | Python implementation (class `UfcaIK`) |
| `ufca_ik/cpp/ufca_ik.cpp` | C++ implementation, no dependencies beyond the standard library |
| `ufca_ik/ufca_ik_c.py` | Python wrapper of the compiled C++ implementation (class `UfcaIKC`) |
| `ufca_ik/_curves.py`, `ufca_ik/_curve_numpy.py`, `ufca_ik/cpp/*.h` | Curves of solutions for `ik_with_curves`, in Python and in C++ |
| `ufca_ik/ufca_ik.js` | JavaScript implementation (class `UfcaIK`) |
| `ufca_ik/example.py` | A DH robot, a URDF robot, and a seven-axis arm with one joint held |
| `ufca_ik/robots/` | Kinematics-only URDF files of commercial arms used in the experiments |
| `benchmark/` | Benchmark sets A, B1, and B2 with all solutions, the script that scores a solver, and a check of the curves |
| `ufca_ik.pdf` | The paper, the same text as arXiv:2612.20644. It describes version 0.1.0 of the code |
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
settings, and the details. The rows of the versions 0.2 and 0.6 were measured after the paper, in the same way and on the
same machine. Since version 0.2, nothing is tested when a solver object is made, which shortens the first query for a new
manipulator.

| Solver | Set A | Set B1 | Set B2 | Time per query | First query for a new manipulator |
|---|---|---|---|---|---|
| This solver 0.1.0, C++ (as in the paper) | 71,096 | 19,384 | 2,938 | 26 to 29 µs | 0.36 to 0.38 ms |
| This solver 0.2, C++ | 71,096 | 19,384 | 2,938 | 28 to 30 µs | 0.03 to 0.04 ms |
| This solver 0.6, C++ | 71,096 | 19,384 | 2,938 | 21 to 24 µs | 0.03 ms |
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
- Use meters for all lengths, including base, tool and target translations, and radians for angles.
  Convert millimeter inputs to meters before constructing the solver or calling `ik`.
- The solver warns and rejects a model if the sum of the six link offset lengths exceeds 50 m.
  Exactly 50 m is allowed. Python raises `ValueError` and JavaScript throws `RangeError`.
  The C functions `ufcaik_init` and `ufcaik_relink` warn on stderr. Their checked variants
  `ufcaik_try_init` and `ufcaik_try_relink` return 1 for success and 0 for rejection.
  After a rejected initialization or relink, the C++ implementation returns no solutions until a valid model is supplied.
- The solver computes with all lengths divided by the size of the arm, which is the sum of the lengths of its six
  link offsets. No test of the computation therefore depends on the unit of length or on the size of the arm. The
  model, the targets, and `fk` keep their unit.
- The target `T` is a 4x4 rigid transform. Its rotation part may be inexact, as in a pose that was read from a
  file with a few decimals or in a float32 matrix. The solver replaces such a rotation part by the nearest rotation
  matrix, and the solutions reach that target. A matrix that is not a rigid transform is rejected: an entry that
  is not finite, a last row other than `(0, 0, 0, 1)`, a rotation part with a determinant that is not positive, or
  an entry of `R^T R - I` above 1e-2. Python raises `ValueError`, JavaScript throws `RangeError`, and the C function
  `ufcaik_solve` returns -1. The C function `ufcaik_target(T, P)` gives the target `P` that is solved.
- Two joint vectors that are closer than 1e-5 rad are treated as one solution and are returned once. Two solutions
  at which the Jacobian is singular are treated as one solution when they are closer than 1e-3 rad. Around such a
  solution the pose is flat, so that postures up to that distance meet it within the tolerance of a solution, and
  several of them could otherwise be returned. The Jacobian counts as singular here when its sixth singular value is
  below 1e-10 of the first.
- `from_dh(d, a, alpha, theta0=None, modified=False, locked=None, base=None, tool=None)` takes standard DH
  parameters (`A_i = Rz(q_i + theta0_i) Tz(d_i) Tx(a_i) Rx(alpha_i)`) or modified DH parameters (Craig).
- `from_urdf(path, base_link=None, tip_link=None, locked=None)` reads the chain from `base_link` to `tip_link`.
  Fixed joints are merged. Revolute joints beyond six are held with `locked={joint name or index: angle}`.
- `ik(T, info=None, include_near_singular=None)` returns an `(n, 6)` array with one solution per row, including
  rows outside the joint limits and near-singular rows. `include_near_singular=False` leaves the near-singular rows
  out for this call. With this option and no `info`, C++ and NumPy can skip the 24x24 fallback if an upper bound
  on the smallest singular value rules out every non-near-singular solution. This shortcut cannot certify the full
  solution list. Passing `info` keeps the exact count of filtered rows. JavaScript always provides this count.
  See [Near-singular solutions](#how-can-i-leave-near-singular-solutions-out).
- Joint limits are read from a URDF file. With DH parameters or transforms, they are given as
  `limits=[(lower, upper), ...]` in radians, with `None` for a joint without a limit. They set the form and the
  order of the solutions as follows.
  - Each angle is given in the turn that lies nearest to the middle of its range. An angle can therefore exceed pi
    when the range does.
  - The solutions inside the limits come first, and `info["inside"]` is their number.
  - The solutions are ordered by their margin, the largest first. The margin of a solution is the distance of an
    angle from its nearer limit, divided by the width of the range, for the joint where this is smallest. The first
    solution is thus the one whose tightest joint is farthest from its limit.
  - `info["margin"]` holds the margin of each returned solution, in the order of the rows. It is positive for a
    solution inside the limits and negative for one outside. Without joint limits it is infinite.
- Without joint limits, the angles lie in [-pi, pi), and the solutions are ordered by the first joint angle, then the
  second, and so on. `limits=False` gives this for a URDF file as well, by setting the limits of the file aside. This is
  useful when the limits in the file are not the ones in use, when another program expects angles in [-pi, pi), or when
  results are compared with those of another solver.
- A joint whose range is wider than a full turn has two angles inside its range for one posture, 2 pi apart. The solver
  gives the one nearer to the middle of the range. The other one follows by adding or subtracting 2 pi.
- If a dictionary is passed as `info`, it receives `regular`, `kept`, `path`, `roots_q4`, `inside`, and `margin`. The entry `regular`
  is `True` when the list of solutions is certified, as the next item explains. It is `False` when the solver
  reports the target as degenerate, for example when the target has a continuum of solutions, and when the list
  could not be certified. The entry `kept` is the index `k` of the set of retained joints that was used, which are the joints
  `k+3`, `k+4`, and `k+5` of the chain, counted cyclically. The entry `path` tells which computation gave the
  solutions. It is 16 for a 16x16 eigenvalue problem, 24 for the fallback, 2 or 4 for a special group and 8 for
  a verified set of paired solutions.
- On path 8, `kept=2` retains joints 5, 6 and 1. The legacy field `roots_q4` counts the real roots for joint 6.
  Each root must give two distinct solutions related by a half turn of joint 1. The solver checks the roots and
  both configurations of every pair before filtering. An empty root list, an ambiguous root or a failed check
  sends the target back to the general solver. As with path 16, `regular` reports a numerical check.
- The solver certifies the list of solutions of a target by a count. Every root of the 16x16 problem that counts as
  real belongs to one solution. A set of retained joints is therefore certified for a target when the number of
  these roots equals the number of solutions that the set returns. Close to a singular configuration a solution can
  be lost at a multiple root of the eliminated angle, and the count then does not hold. Two nearly equal real roots
  can also be computed as a pair of complex roots, and the count would then hold with both solutions missing. A set
  is therefore not certified either when a complex root lies as close to the real axis as the error of a double
  root. The solver then tries the
  next set, which eliminates another joint angle and separates such solutions. It returns the solutions of the
  first set that is certified, and `info["regular"]` is `True` only in this case. If no set is certified, it returns
  the solutions of all sets together, and `info["regular"]` is `False`. For an arm of general geometry the first
  set is certified for more than 99 percent of random targets, so the count does not change the time of a query.
- If three neighbouring joints of the arm have axes that pass through one point or are all parallel, the angle of
  the middle one of the three other joints is a root of a 4x4 problem. `path` is then the degree of that problem,
  2 or 4, which is not the number of solutions. If this computation is uncertain for a target, including when
  a near-singular solution may come from a split double root, the solver tries a 16x16 problem.

## Method in brief

These are the steps of the paper. They also provide the general fallback when a reduction cannot certify a result.

1. The matrices of the elimination hold coefficients of trigonometric polynomials. Values of the forward kinematics
   at a few equally spaced angles give these coefficients exactly, so nothing is derived symbolically.
2. The loop-closure equation is arranged in two ways that retain the same three joint angles. Each arrangement
   yields six equations, and together they provide eight independent ones.
3. When the angle of the middle retained joint is fixed, the eight equations form an 8x8 linear system for the
   eight products of the sines and cosines of the other two angles. No equation is created by multiplication,
   which is the step that fails in the classical elimination for intersecting and parallel axes.
4. Three consecutive joints are retained, and there are six such sets. A rank test decides for each target whether
   a set can be used. The solver tries the sets in turn until one is certified for the target, as described under
   [Conventions](#conventions). A fallback with one multiplication selects among the six sets by the conditioning
   of its problem. It is solved as well when the first set fails the rank test and no other set is certified.
5. Nothing is tested when a solver object is made. The solver counts for each set how often it was certified and
   how often another set had to take its place, and it tries first the set that seldom fails. A set that keeps
   failing therefore gives way to the next one. A target for which no set is certified is not counted, because a
   degenerate target can make a good set fail. These counts decide only the order in which the sets are tried.
   They never decide whether a solution is found. Since version 0.6.4 the C++ implementation does not count. It
   tries the sets in a fixed order, so that the time of a query depends on the target alone and not on the
   targets that the solver object has solved before. The NumPy and JavaScript implementations count as described.

## Continuous families of solutions

A target can have infinitely many solutions. An example is a wrist singularity at which two wrist axes lie on one
line: the two joints can turn against each other while the tool stays at the target. The solutions then form a
curve in the space of the six joint angles. `ik_with_curves` returns these curves together with the isolated
solutions.

```python
from pathlib import Path
import numpy as np
import ufca_ik

model = Path(ufca_ik.__file__).parent / "robots" / "ur3e.urdf"
arm = ufca_ik.UfcaIKC.from_urdf(model)                    # or ufca_ik.UfcaIK for the NumPy implementation
T = ufca_ik.UfcaIK.from_urdf(model).fk([0, 0, np.pi / 2, 0, 0, 0])
Q, curves = arm.ik_with_curves(T)
print(Q.shape, [c.shape for c in curves])                 # (4, 6) [(199, 6), (199, 6)]
```

- `Q` is an `(n, 6)` array of the isolated solutions. For a target without a curve it is what `ik(T)` returns:
  the same rows in the same order. A solution that lies on a curve is not in `Q`. A posture with a singular
  Jacobian that lies within 1e-3 rad of a curve is counted as a point of that curve. Such postures occur around a
  point of a curve at which the Jacobian loses a second rank: the pose is so flat there that they meet it within
  the tolerance of a solution.
- `curves` is a list with one array for each curve. An array has the shape `(m, 6)`, and a row is one posture: the
  six joint angles in radians. The rows follow the curve, and every row is a solution of the target.
- Neighboring rows are at most `step` radians apart. The distance is the norm of the six angle differences, each
  taken in (-pi, pi]. The default is `step=0.06`, and a smaller value gives more rows.
- A curve of solutions is closed. After the last row of its array comes the first row again, which is not repeated.
- With joint limits, `ik_with_curves(T, whole=False)` returns only what lies inside the limits: the rows of `Q`
  inside the limits, and the stretches of the curves between two limits. The first and the last row of a stretch
  are postures at which a joint is at one of its limits.
- If a dictionary is passed as `info`, it receives `regular`, `path`, `inside`, `margin`, `near_singular`,
  `near_singular_mask`, and `filtered_near_singular` for the rows of `Q`, with the meaning that they have in `ik`.
  It also receives `closed`, a list with one entry for each array: `True` for a whole closed curve and `False` for
  a stretch.
- `include_near_singular=False` leaves the near-singular rows of `Q` out. It does not change the curves.

The arrays are plain NumPy arrays. The following lines pick the solution nearest to the present posture among
the isolated solutions and the rows of the curves.

```python
q_now = np.array([0.1, -0.4, 1.0, -0.5, 0.1, 0.2])
wrap = lambda d: (d + np.pi) % (2 * np.pi) - np.pi
rows = np.vstack([Q] + curves)
q_next = rows[np.argmin(np.linalg.norm(wrap(rows - q_now), axis=1))]
```

**When a curve is returned.** A curve is returned only when the target is degenerate to rounding, which means to
about 1e-13. A target that is computed in double precision from an exactly singular posture meets this condition.
A target that is only close to a degenerate one does not. For example, a pose that was rounded to a few decimals
or stored as float32 has isolated solutions only. They are returned in `Q`, and the ones close to a singular
configuration are flagged. The search for the curves is numerical. It does not guarantee that every curve of a
target is found, and an empty list does not prove that the target has no curve.

**Implementations.** The C++ implementation builds a formula of each curve from the equations of the solver and
takes the rows from it. If it cannot build a formula, it follows the curve step by step. A target with a curve
takes 0.3 to 1 millisecond, and up to 3 milliseconds when the curve passes through a point at which the Jacobian
loses a second rank. The NumPy implementation always follows the curve step by step and takes 13 to 300
milliseconds. For a target without a curve, `ik_with_curves` costs about as much as `ik` in both implementations.
The JavaScript implementation has no `ik_with_curves`.

**Files.** The curves need the files `_curves.py` and `_curve_numpy.py` next to the Python modules. The C++
library must be built with the header files of `cpp/` next to `ufca_ik.cpp`. Since version 0.6.4 the files
`dq_dixon_table.h`, `opp_bound.h`, `wrench_bound.h`, `orbit.h`, `plane_bound.h`, `cross.h`, `bivar.h` and `axes.h`
are always needed. The files `dq_cases.h`, `normal_roots.h` and `normal_checks.h` are no longer read, because their
code is now part of `ufca_ik.cpp`. Without the remaining headers the library supports point queries only. The C functions of the curves are listed at the top of `cpp/ufca_ik.cpp`. The command
`python benchmark/check_curves.py --cpp` checks both implementations of an installed package.

## Questions and answers

### Which manipulators does the solver handle?

It handles every serial manipulator with six revolute joints (6R), whatever its geometry. The arm does not need a
spherical wrist, parallel axes, or intersecting axes. A seven-axis arm is solved with one joint held at a given angle.
The manipulator is given by its DH parameters, by a URDF file, or by its link transforms.

### Does it work for arms without a spherical wrist, such as the FANUC CRX and the Universal Robots arms?

Yes. The solver uses the same computation for every 6R arm, so the wrist does not have to be spherical. The Universal
Robots arms have three parallel axes instead of a spherical wrist. The FANUC CRX has neither a spherical wrist nor
three parallel axes, so the classical closed-form solutions do not cover it. The solver returns all inverse kinematics
solutions of the UR3e in 13 µs and of the CRX-5iA, which has up to 16 solutions for one target, in 24 µs.

### How does it differ from IKFast, IK-Geo, EAIK, and ssik?

These solvers prepare each manipulator before the first query. IKFast derives a closed-form solver symbolically and
generates C++ code for it. EAIK and IK-Geo classify the manipulator and solve it by geometric subproblems, and IK-Geo
searches over one or two joint angles if no closed form exists. ssik classifies the manipulator and generates code.
This solver does not classify the manipulator, derives nothing symbolically, and generates no code, so the first query
for a new manipulator takes about 0.04 ms. Before version 0.2, it took about 0.4 ms.

On the benchmark sets, this solver finds every known solution of every manipulator, which none of EAIK, IK-Geo, and
ssik does. For a manipulator with a closed form, a closed-form solver can be faster. EAIK takes 12 to 15 µs on the
manipulators that it accepts, and this solver takes 26 to 30 µs. The details are given under [Differences from
existing solvers](https://wanweiwei07.github.io/ufca_ik/#families) and [Comparison with public
solvers](#comparison-with-public-solvers).

### How do I solve a robot from a URDF file?

Install the package with `pip install ufca-ik`. The solver reads the chain of revolute joints from the file and merges
the fixed joints.

```python
from ufca_ik import UfcaIKC                  # compiled C++.  UfcaIK is the NumPy implementation with the same calls

ik = UfcaIKC.from_urdf("my_robot.urdf")      # the chain from the root link to the last link
Q = ik.ik(T)                                 # T: 4 x 4 target pose of the last link.  Q: (n, 6)
```

If the file holds more than one chain, the two ends of the chain are named with the arguments `base_link` and
`tip_link`.

### How do I solve a seven-axis arm?

Hold one joint at a chosen angle. The other six joints then form a 6R arm.
Any of the seven joints can be held. Repeating the query for several angles of the held joint covers the redundancy of
the arm.

```python
ik7 = UfcaIKC.from_urdf("my_arm7.urdf", locked={"joint3": 0.4})      # joint3 is held at 0.4 rad
Q = ik7.ik(T)                                                       # (n, 6): the angles of the six free joints
```

### Can I use it in MoveIt?

Yes. The repository [ufca_ik_moveit](https://github.com/wanweiwei07/ufca_ik_moveit) holds a kinematics plugin for MoveIt 2. It is selected with one line in
`kinematics.yaml`, and no code is generated for a robot.

```yaml
arm:
  kinematics_solver: ufca_ik_kinematics_plugin/UfcaIKKinematicsPlugin
```

The plugin applies the joint limits, returns the solution closest to the seed, and solves a seven-axis arm with one
joint held. It is built and tested on ROS 2 Humble, Jazzy, and Kilted. The section [MoveIt 2 plugin](#moveit-2-plugin)
compares it with the KDL plugin, which is the default of MoveIt.

### Does the solver apply joint limits?

No. It returns the solutions of the kinematic equations, with each angle in [-pi, pi). The solutions outside the
limits of a robot are removed afterwards. For a joint whose range is larger than one turn, the same angle plus or
minus one turn is a further solution.

```python
Q = Q[((Q >= lower) & (Q <= upper)).all(axis=1)]      # lower, upper: the limits of the six joints in radians
```

### How fast is it?

The C++ implementation returns all solutions of a target in 18 µs for general geometry and in 20 to 27 µs for
commercial six-axis arms, on one core of an Intel Core Ultra 9 285K processor. The first query for a new manipulator
takes about 0.03 ms, because nothing is derived or compiled for it. Before version 0.2, it took about 0.4 ms.
The Python implementation, which needs only NumPy, takes 1.2 to 1.8 ms.

### Does it find all solutions?

The word complete has two meanings here, and they should be kept apart.

The method is complete in exact arithmetic. A 6R manipulator has at most 16 isolated solutions for one target, and
the equations of the paper yield every one of them. The paper conjectures that the fallback of the solver fails only
for targets with infinitely many solutions. No exception was found in the experiments.

The implementation computes in floating-point arithmetic, so it is checked by experiment. It finds every solution of a multistart numerical reference on 2,000 random
manipulators, on 1,375 manipulators with special geometry, and on 15 commercial arms. Close to a singular
configuration, two solutions can lie very near each other. There the computed roots lose accuracy. The solver may
then miss one of the two, or return two rows that differ by little more than the duplicate radius of 1e-5 rad.
Since version 0.5.0 the solver certifies the list of solutions by a count, as described under
[Conventions](#conventions), and it reports a target as regular only if the count holds. On 4,705 test targets
from 15 arms, version 0.6.3 of the C++ solver matched all 33,007 reference solutions above the near-singularity
threshold. Near-singular reference rows remained unmatched on 20 targets. All 20 had `regular=False`.
Version 0.6.4 matches the same 33,007 reference solutions.
The count is a numerical check. Near-singular rows are
flagged, as described under [Near-singular solutions](#how-can-i-leave-near-singular-solutions-out). In our tests no
solution away from singular configurations was missed.

### What happens at a singular target?

At a singular target a solution has a singular Jacobian. Such a solution can be isolated, or it can lie on a curve
of solutions. An example of a curve is the wrist singularity of an arm with a spherical wrist, at which two wrist
axes coincide and only a combination of their two angles is determined. `ik` reports a degenerate target in the
entry `regular` of a dictionary and returns the isolated solutions that it finds. `ik_with_curves` also returns
the curves, as described under [Continuous families of solutions](#continuous-families-of-solutions).

```python
info = {}
Q = ik.ik(T, info)
print(info["regular"])        # False if the target was reported as degenerate
Q, curves = ik.ik_with_curves(T)
```

### How can I leave near-singular solutions out?

All solutions found are returned, and the near-singular ones are flagged. Pass `include_near_singular=False` to
leave them out. The other solutions of the same target keep their order.

```python
info = {}
Q = ik.ik(T, info)
near = Q[info["near_singular_mask"]]                       # the near-singular rows
Q_far = ik.ik(T, info, include_near_singular=False)
print(info["filtered_near_singular"], "solutions left out")
```

Set `include_near_singular=False` on the constructor, `from_dh` or `from_urdf` to leave those rows out on every
call. The compiled wrapper's `ik_batch` and `bench` take the same option.

`info["near_singular"]` tells whether any solution found is near singular. The mask, the margins, and the count
inside the joint limits refer to the returned rows. An empty array with a positive `filtered_near_singular` count
means that all solutions found were left out. Filtering preserves `regular`. When you request only the rows
away from singularities and omit `info`, C++ and NumPy may skip the 24x24 fallback if a bound excludes every
requested row. Passing `info` always requests the exact number of filtered rows.

For the compiled solver, use `Q, checked = ik.ik_normal(T)` to obtain only normal rows and a numerical
check of their completeness. This uses the same path as `ik.ik(T, include_near_singular=False)` without
`info`. A false flag means that the solver could not confirm the count. It still returns the normal rows
it found. A true flag can include a check that the remaining roots are non-real or confined to near-singular
neighborhoods. It does not establish how many near-singular rows are real.

The C++ solver can recover candidates from a low-rank product matrix using the two unit-circle constraints
and four product identities. It checks the polished rows against the original roots with multiplicities.
For a Dixon polynomial, it can also check that a conjugate pair lies off the real axis. A small imaginary
part alone never suffices to remove a root. If these checks fail, ordinary recovery and retries are available.

When a normal-only query retries with another hidden joint, the compiled solver projects the previously
polished solutions onto that joint. It skips back substitution only if it can account for the entire
root list, including multiplicities. If any root remains unresolved, the solver performs ordinary
recovery for the whole group. A retry can confirm all normal solutions (`checked`) while leaving
the full solution set unconfirmed (`regular` is false). Requests for all solutions or for an exact
filtered count bypass this shortcut.

Each flag tests whether the smallest singular value of the spatial Jacobian is at most `1e-3`. The columns are
`[origin × axis, axis]` in the reference frame of `B`, with lengths in units of the size of the arm, as defined
under [Conventions](#conventions). The flags therefore do not depend on the unit of length or on the size of the
arm. The threshold is a heuristic, and it depends on the reference origin. A Cholesky test on the shifted Gram matrix avoids
computing the singular values. Some reductions also check this threshold internally to decide whether to
accept a result or fall back to a general solve.

JavaScript accepts `{ includeNearSingular: false }` on construction or as the third argument of `ik` or `solve`.
The corresponding fields are `nearSingular`, `nearSingularMask` and `filteredNearSingular`.

In C and C++, `ufcaik_solve` returns all rows. `ufcaik_solve_ex(robot, T, Q, info, 0, mask, &filtered)` leaves the
near-singular rows out, and 1 as the fifth argument keeps them. The last two outputs are optional, with a buffer of
32 unsigned bytes for the row flags and an integer for the number left out.
`ufcaik_solve_normal(robot, T, Q, info, &checked)` writes the normal-only check to a separate integer.
Both `info` and the check pointer can be null. The seven entries of `info` retain their layout and
`info[0]` refers to the full regularity check. To request full recovery when filtering, pass a non-null
`filtered` pointer to `ufcaik_solve_ex`.
`ufcaik_solve_batch_ex` and `ufcaik_bench_ex` take the inclusion flag as the last argument.

## Versions

The paper describes version 0.1.0 (tag `v0.1.0`). The versions up to 0.5.0 keep the method of the paper: the same
equations, the same 16x16 eigenvalue problem, and the same fallback. They change how the set of retained joints is
selected, how fast a solver object is made, and in which form and order the solutions are returned. Version 0.5.0
adds two parts that are not in the paper. Version 0.6.0 solves most targets in a shorter way and keeps the method of
the paper for the others.

Version 0.6.4 changes the C++ implementation only. The functions are called as before. On 44,490 test targets
the solutions away from singularities are the same as in version 0.6.3, and so is the flag `regular` of a query
for all solutions. These are the targets of the three benchmark sets, the 4,705 test targets of the 15 commercial
arms, and 15,000 further targets of these arms, of which 3,000 lie close to singular configurations.

- The sets of retained joints are tried in a fixed order. Up to version 0.6.3 the solver counted the passes and
  failures of each set and tried first the set that seldom failed. The time of a query therefore depended on the
  targets that the solver object had solved before. Now it depends on the target alone, and a new solver object
  is as fast as a used one. `ik.settle()` does nothing, and `ik.counts` returns zeros.
- A query for the solutions away from singularities does less work on roots that can only give near-singular
  solutions. This is the query `ik_normal(T)`, or `ik(T, include_near_singular=False)` without `info`. Before a
  back substitution, the solver bounds the smallest singular value of the Jacobian over a whole range of a
  joint angle. It skips a range whose bound lies below the threshold. When several solutions have nearly the
  same angle of the hidden joint, it reads them from another joint. Every root must still be accounted for.
  Otherwise the solve continues as in version 0.6.3.
- On the 4,705 test targets of the 15 commercial arms, the longest time of this query falls from 3.1 ms to
  0.11 ms, and the 99th percentile falls from 138 µs to 40 µs, with the call from Python. The check of
  `ik_normal` holds on all 4,705 targets, against 4,556 in version 0.6.3.
- After such a query without `info`, the internal flag for `regular` can be false for a regular target, because
  the query ends when the solutions away from singularities are accounted for. A query with `info` reports
  `regular` as before.
- The back substitution of the 4x4 problem keeps both intersections of a line with the unit circle. On arms
  with nearly parallel or nearly meeting axes, version 0.6.3 could miss a solution there and still confirm the
  count.

The NumPy and JavaScript implementations are those of version 0.6.3. They still count the passes and failures.

Version 0.6.3 adds two shortcuts. The calling conventions and the default inclusion of near-singular solutions
are unchanged.

- C++, NumPy and JavaScript detect a half-turn symmetry from the elimination coefficients. On `path=8` they
  solve a degree-eight polynomial for joint 6 and check two distinct configurations per real root. An
  inconclusive check or an empty real-root list returns the target to the general solver.
- When only solutions away from singularities are requested and no filtered count is needed, C++ and NumPy
  can use a bound on the smallest singular value to skip the 24x24 fallback. This leaves `regular=False`.

Version 0.6.0 solves a target in one of three ways, which the geometry of the arm and of the target selects. `ik`
and `ik_with_curves` are called as before and return the same solutions. The C++ implementation is about one third
faster.

- **Three neighbouring joints form a special group.** Their axes pass through one point or are all parallel. The
  three other joints then satisfy four linear equations, and the angle of the middle one is a root of a 4x4 problem
  with at most four roots. For `ik` this replaces the shorter computation of version 0.5.0.
- **A pair of neighbouring joints has skew axes.** The pair is eliminated linearly, which leaves four equations in
  the four other joints. One of these is hidden, and the Dixon matrix of the three others is a 6x6 matrix of degree
  four in the hidden unknown. Its roots are the eigenvalues of a 16x16 matrix. At each root the other angles are read
  from the null vectors of the Dixon matrix, without iteration. A root that two solutions share has two null vectors
  on each side, and a quadratic equation separates the two solutions. The pair of the joints 6 and 1, which the
  target joins, can be used as well.
- **Otherwise the eight equations of the paper are used.** This is the case when the axes of every pair are
  coplanar, for example for most commercial arms when the tool axis is parallel to the axis of joint 1. It is also
  the fallback when one of the two other ways gives an uncertain result.
- Whether a pair or a group can be used is decided from the links when the solver object is made. The numbers used
  are the mutual moment of the two axes of a pair and a measure of how far three joints are from a special group. No
  test target is solved.
- The count of version 0.5.0 certifies the result in all three ways.
- The times of the C++ implementation on one core of an Intel Core Ultra 9 285K processor are 18 microseconds for
  general geometry (27 in version 0.5.0), 24 for the fifteen commercial arms (37), and 10 for arms with a special
  group (16). The Python implementation takes 1.2 milliseconds for general geometry (1.6), and the JavaScript
  implementation 31 microseconds (59).
- `info["path"]` is 2 or 4 for the 4x4 problem, 16 for a 16x16 problem of either kind, and 24 for the fallback.
  `info["rows"]` is 4 when the equations of the paper were not needed.
- `ik_with_curves` first solves the target as `ik` does. If the target is certified as regular and no solution is
  near singular, it returns that result. The search for curves, which uses the eight equations, is made only for
  the other targets.
- The C++ file needs the header files `dq_cases.h` and `dq_dixon_table.h` next to it. The build commands of this
  page contain the option `-ffp-contract=off`, and the wheels are built with it.
- The version was compared with version 0.5.0 on the 13,090 targets of the test sets and on 74,200 new random
  targets. Neither version reports a target as regular with a solution missing. The lists of solutions differ on
  13 targets, and neither version reports one of these as regular.

Version 0.5.0 adds a shorter computation for some arms, the curves of solutions of degenerate targets, a check of
the target, and a certificate of the list of solutions. `ik` is called as before. There is no version 0.4.0.

- For some arms the equations of a target reduce to a quadratic or a quartic equation in one joint angle. The C++
  implementation solves this shorter equation and falls back to the 16x16 problem when the result is uncertain. It
  takes about 20 microseconds instead of 30 for the UR3e, and about 22 instead of 46 for the Lite 6 and the RS007L.
  The time for general geometry is unchanged. `info["path"]` is 2 or 4 for a target that was solved in this way.
  The Python and JavaScript implementations do not have this part.
- `ik_with_curves(T)` returns `Q, curves` for a target that may have infinitely many solutions, as described under
  [Continuous families of solutions](#continuous-families-of-solutions). It is available in the Python and C++
  implementations.
- The rotation part of a target may be inexact. A target whose rotation part differs from a rotation matrix by
  rounding is solved for the nearest rotation matrix. Earlier versions returned no solution for such a target,
  for example for a pose with ten decimals or a float32 matrix, and gave no message. A matrix that is not a rigid
  transform is now rejected: Python raises `ValueError`, JavaScript throws `RangeError`, and `ufcaik_solve`
  returns -1.
- Two solutions with a singular Jacobian that are closer than 1e-3 rad are returned once, as described under
  [Conventions](#conventions). On a set of 4,705 targets, most of them close to singular configurations, this
  removes about a quarter of the pairs of nearly equal solutions. The remaining pairs are mostly two different
  solutions that lie close to each other.
- The list of solutions of a target is certified by a count, as described under [Conventions](#conventions), and
  `info["regular"]` is `True` only for a certified list. On a set of 4,705 targets, most of them close to singular
  configurations, earlier versions lost a solution and still reported the target as regular on 1 target in the
  C++ implementation and on 6 targets in the Python implementation. With the count this happens on none. On the
  benchmark sets of arms with special geometry, 14 of 4,785 targets are now reported as not regular although no
  solution is missing. On the 19,998 targets of general geometry there is none. In a further test each set of
  retained joints solved each of the 4,705 targets alone, and no set passed the count with a solution missing.
- The roots of the 16x16 problem are computed more accurately where the problem is ill conditioned. Its eight
  equations are now an orthonormal basis of the span of the equations of a target. When the condition number of
  the leading matrix of the problem exceeds 1e6, the roots are computed by the QZ algorithm, which does not invert
  that matrix. Earlier versions lost several more digits in that case, and two nearly equal real roots could come
  out as a pair of complex roots. On 1,705 targets close to singular configurations, the fallback is now needed for
  21 targets instead of 125, and the mean time of a query fell from 0.20 to 0.10 ms. The time for ordinary targets
  is unchanged. The solutions were refined to full accuracy before and are not affected.
- All lengths are divided by the size of the arm before the computation, as described under
  [Conventions](#conventions). Earlier versions computed in meters, and their near-singular flags and their entry
  `regular` changed when an arm and its targets were given in another unit. The near-singular flags of an arm are
  now those of an arm of size one. For the 15 commercial arms, which have sizes of 0.7 to 2.1 m, 0.59 percent of
  the solutions of random targets are flagged, against 0.48 percent before.
- The JavaScript implementation refines a solution with the QR step that the C++ implementation has used since
  version 0.3.0. Close to singular configurations it now returns nearly the same rows as the C++ implementation.
- The C++ and JavaScript implementations test for a singular Jacobian at the solution itself. They used the
  Jacobian of the last iterate before it, which could miss a singular solution.
- The build command for Windows has the additional option `-Wa,-muse-unaligned-vector-move`, which is required
  together with `-march=native`.

Version 0.3.0 changes the units of the input. This change is not compatible with earlier versions.

- All lengths are in meters. Version 0.2.2 took a manipulator whose six link offsets add up to more than 50 to be given
  in millimeters and converted it. Version 0.3.0 rejects such a manipulator. Python raises `ValueError`, JavaScript
  throws `RangeError`, and the C++ implementation warns on stderr and returns no solutions. Convert millimeters to
  meters before the solver is made.
- Each solution close to a singular configuration is flagged in `info["near_singular_mask"]`. A solution is flagged
  when the smallest singular value of its spatial Jacobian is at most 1e-3. All solutions are returned as before.
  `include_near_singular=False` leaves the flagged ones out.
- The C++ implementation refines a solution by Gauss-Newton steps solved with a QR decomposition of the Jacobian.
  Earlier versions solved the normal equations, which square the condition number of the Jacobian. Near singular
  configurations the C++ implementation therefore returns fewer pairs of nearly equal rows. On 4,705 targets of
  15 arms, many of them near singular configurations, such rows dropped from 405 to 214. The NumPy implementation
  already gave 220. Away from singular configurations the solutions are the same as in version 0.2.2.
- One query of the C++ implementation takes up to 5 % longer.

Version 0.2.2 returns the same solutions as version 0.2.1. It changes when a failure of the rank test is counted
against a set of retained joints. A failure is now counted at the end of the solve, and only if the target is
reported as regular. A target with infinitely many solutions can make the test fail for a set that passes on the
regular targets of the manipulator, so such a failure says nothing about the set. In version 0.2.1, a few degenerate
targets in a row could move the solver to a slower set, or to the fallback for the next 4,096 targets. On the
Universal Robots UR3e, a regular query after thirteen such targets took 48 microseconds with version 0.2.1 and
takes 29 microseconds now, which is its normal time.

Version 0.2.1 adds `limits=False`, which sets the joint limits of a URDF file aside.

Version 0.2.0 returns the same solutions as version 0.1.1 on the three benchmark sets. It changes how the set of
retained joints is selected, in the following points.

- A solver object is made without any test. Version 0.1.1 tested the six sets of retained joints on three random
  targets, which took about 0.3 ms in the C++ implementation. Making an object now takes about 5 microseconds there.
  This matters when many manipulators are solved once each, for example a seven-axis arm with one joint held at
  many angles.
- For each target, the 16x16 problem of one set is tried. If it fails the rank test, the fallback is used at once.
  Version 0.1.1 tried the other sets first. The fallback finds the same solutions and takes about twice as long.
- The set that is tried is selected from the passes and failures that the solver has counted, as described under
  [Method in brief](#method-in-brief). The selection therefore adapts to the manipulator and to the targets.
- The solutions are returned in a fixed order, so that the same target gives the same list whichever set has
  solved it. If the joint limits are known, the solutions inside the limits come first, ordered by their margin to
  the limits, and each angle is given in the turn of its range. Otherwise the solutions are ordered by the joint
  angles. [Conventions](#conventions) gives the details. Version 0.1.1 did not read joint limits.
- `UfcaIKC` has two new functions. `ik.settle()` makes the first counts with three random targets of the manipulator.
  This is optional. `ik.relink(B, Fs)` gives the object new link transforms and keeps the counts.
- `ik_batch` learns from its first 64 targets, which it solves one after the other. It then tries the same set for
  all remaining targets, so that the result does not depend on the number of threads.
- The attribute `triples` now lists the sets that the solver would currently try, in order.

Version 0.1.1 returns the same solutions as version 0.1.0 on the three benchmark sets in the same time. It differs
from version 0.1.0 in five points.

- A candidate is accepted if its pose error is below 1e-12. The threshold was 1e-8, and a few returned solutions
  had a pose error between the two values.
- If two candidates converge to the same solution, the more accurate one is returned.
- The C++ and JavaScript implementations store up to 640 candidates per target instead of 64. With 64, a solution
  was missed at rare targets.
- Version 0.1.1 introduced automatic conversion of suspected millimeter inputs. The current
  [unit requirements](#conventions) supersede that behavior.
- Two joint vectors closer than 1e-5 rad are returned as one solution. The distance was 1e-4 rad, which merged two
  distinct solutions at rare targets.

## Citation

```bibtex
@article{wan2026ufcaik,
  author  = {Wan, Weiwei and Harada, Kensuke},
  title   = {Unified, fast, and complete algebraic inverse kinematics for {6R} manipulators},
  journal = {arXiv preprint arXiv:2612.20644},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.20644}
}
```

## License

The code is released under the MIT License. The paper (`ufca_ik.pdf`) is not covered by the MIT License. It is
copyright of its authors, and all rights are reserved. Robot meshes in `data/` are the vendors' visual models and
remain the property of their respective vendors.
