# Unified, fast, and complete algebraic inverse kinematics

Code, paper, and project page for *Unified, fast, and complete algebraic inverse kinematics for 6R manipulators*
by Weiwei Wan and Kensuke Harada.

The solver returns all inverse kinematics solutions of a six-revolute (6R) manipulator of **any** geometry.
Solutions close to a singular configuration are flagged, and `include_near_singular=False` leaves them out.

- **Unified.** Every 6R geometry is treated by the same computation, with no classification of the robot, no
  symbolic derivation, and no generated code. A seven-axis arm is solved with one joint held at any angle.
- **Fast.** The C++ implementation computes all solutions in 23 microseconds for general geometry and in 28 to 44
  microseconds for commercial six-axis arms. The Python implementation, which uses only NumPy, takes 1.5
  milliseconds for general geometry and 1.8 to 2.5 milliseconds for commercial six-axis arms.
- **Complete.** The method is complete in exact arithmetic: it yields every isolated solution of a target. The
  implementation uses floating-point arithmetic. In experiments on 2,000 random manipulators, 1,375 manipulators
  with special geometry, and 15 commercial arms, it finds every solution of a multistart numerical reference.
  Close to a singular configuration it may miss a solution or return two nearly equal ones, as explained under
  [Does it find all solutions?](#does-it-find-all-solutions).

Paper: [arXiv:2612.20644](https://arxiv.org/abs/2612.20644). The paper describes version 0.1.0 of the code. Later
versions use the same mathematics and improve the implementation, as listed under [Versions](#versions).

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
settings, and the details. The row of version 0.2 was measured after the paper, in the same way and on the same
machine. Since version 0.2, nothing is tested when a solver object is made, which shortens the first query for a new
manipulator.

| Solver | Set A | Set B1 | Set B2 | Time per query | First query for a new manipulator |
|---|---|---|---|---|---|
| This solver 0.1.0, C++ (as in the paper) | 71,096 | 19,384 | 2,938 | 26 to 29 µs | 0.36 to 0.38 ms |
| This solver 0.2, C++ | 71,096 | 19,384 | 2,938 | 28 to 30 µs | 0.03 to 0.04 ms |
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
  After a rejected initialization or relink, the native solver returns no solutions until a valid model is supplied.
- Two joint vectors that are closer than 1e-5 rad are treated as one solution and are returned once.
- `from_dh(d, a, alpha, theta0=None, modified=False, locked=None, base=None, tool=None)` takes standard DH
  parameters (`A_i = Rz(q_i + theta0_i) Tz(d_i) Tx(a_i) Rx(alpha_i)`) or modified DH parameters (Craig).
- `from_urdf(path, base_link=None, tip_link=None, locked=None)` reads the chain from `base_link` to `tip_link`.
  Fixed joints are merged. Revolute joints beyond six are held with `locked={joint name or index: angle}`.
- `ik(T, info=None, include_near_singular=None)` returns an `(n, 6)` array with one solution per row, including
  rows outside the joint limits and near-singular rows. `include_near_singular=False` leaves the near-singular rows
  out for this call. See [Near-singular solutions](#how-can-i-leave-near-singular-solutions-out).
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
4. Three consecutive joints are retained, and there are six such sets. A rank test decides for each target whether
   the set that is tried can be used. If not, a fallback with one multiplication is used, which selects among the
   six sets by the conditioning of its problem.
5. Nothing is tested when a solver object is made. The solver counts how often the rank test passes and fails for
   each set, and it tries the first set that seldom fails. A set that keeps failing therefore gives way to the next
   one. A failure is counted only if the target is then reported as regular, because a degenerate target can make
   the test of a good set fail. These counts decide only which set is tried first. They never decide whether a
   solution is found.

Targets with a continuum of solutions are outside the scope of the solver, and it does not enumerate them.

## Questions and answers

### Which manipulators does the solver handle?

It handles every serial manipulator with six revolute joints (6R), whatever its geometry. The arm does not need a
spherical wrist, parallel axes, or intersecting axes. A seven-axis arm is solved with one joint held at a given angle.
The manipulator is given by its DH parameters, by a URDF file, or by its link transforms.

### Does it work for arms without a spherical wrist, such as the FANUC CRX and the Universal Robots arms?

Yes. The solver uses the same computation for every 6R arm, so the wrist does not have to be spherical. The Universal
Robots arms have three parallel axes instead of a spherical wrist. The FANUC CRX has neither a spherical wrist nor
three parallel axes, so the classical closed-form solutions do not cover it. The solver returns all inverse kinematics
solutions of the UR3e in 27 µs and of the CRX-5iA, which has up to 16 solutions for one target, in 31 µs.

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

The C++ implementation returns all solutions of a target in 23 µs for general geometry and in 28 to 44 µs for
commercial six-axis arms, on one core of an Intel Core Ultra 9 285K processor. The first query for a new manipulator
takes about 0.04 ms, because nothing is derived or compiled for it. Before version 0.2, it took about 0.4 ms. The
Python implementation, which needs only NumPy, takes 1.5 to 2.5 ms.

### Does it find all solutions?

The word complete has two meanings here, and they should be kept apart.

The method is complete in exact arithmetic. A 6R manipulator has at most 16 isolated solutions for one target, and
the equations of the paper yield every one of them. The paper conjectures that the fallback of the solver fails only
for targets with infinitely many solutions. No exception was found in the experiments.

The implementation computes in floating-point arithmetic, so it is checked by experiment. It finds every solution of a multistart numerical reference on 2,000 random
manipulators, on 1,375 manipulators with special geometry, and on 15 commercial arms. Close to a singular
configuration, two solutions can lie very near each other. There the computed roots lose accuracy. The solver may
then miss one of the two, or return two rows that differ by little more than the duplicate radius of 1e-5 rad. This
can happen even when the target is reported as regular. Such rows are flagged, as described under
[Near-singular solutions](#how-can-i-leave-near-singular-solutions-out). In our tests no solution away from singular
configurations was missed.

### What happens at a singular target?

A target with infinitely many solutions is reported as degenerate, and its solutions are not enumerated. An example is
the wrist singularity of an arm with a spherical wrist, at which two wrist axes coincide and only a combination of
their two angles is determined. The solver reports such a target in the entry `regular` of a dictionary.

```python
info = {}
Q = ik.ik(T, info)
print(info["regular"])        # False if the target was reported as degenerate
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
means that all solutions found were left out. The option does not change `regular`, the counts of the retained
joints, or the use of the fallback. A flag does not tell whether a solution was missed.

Each flag tests whether the smallest singular value of the spatial Jacobian is at most `1e-3`. The columns are
`[origin × axis, axis]` in the reference frame of `B`, with lengths in meters. This threshold is a heuristic
that depends on the arm dimensions and the reference origin. A Cholesky test on the shifted Gram matrix avoids
computing the singular values. Requesting all rows without diagnostics skips this check.

JavaScript accepts `{ includeNearSingular: false }` on construction or as the third argument of `ik` or `solve`.
The corresponding fields are `nearSingular`, `nearSingularMask` and `filteredNearSingular`.

In C and C++, `ufcaik_solve` returns all rows. `ufcaik_solve_ex(robot, T, Q, info, 0, mask, &filtered)` leaves the
near-singular rows out, and 1 as the fifth argument keeps them. The last two outputs are optional, with a buffer of
32 unsigned bytes for the row flags and an integer for the number left out.
`ufcaik_solve_batch_ex` and `ufcaik_bench_ex` take the inclusion flag as the last argument.

## Versions

The paper describes version 0.1.0 (tag `v0.1.0`). The later versions use the mathematics of the paper without change:
the same equations, the same 16x16 eigenvalue problem, and the same fallback. They change how the set of retained joints
is selected, how fast a solver object is made, and in which form and order the solutions are returned.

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
