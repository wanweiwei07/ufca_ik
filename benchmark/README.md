# Benchmark sets for solvers that return all IK solutions of a 6R manipulator

The three packages hold the manipulators and targets of sets A and B of the paper *Unified, fast, and complete
algebraic inverse kinematics for 6R manipulators*, together with all known solutions of every target.

| Package | Manipulators | Targets | Solutions |
|---|---|---|---|
| `set_A.zip` | 2,000 random manipulators without special geometry | 20,000 | 71,096 |
| `set_B1.zip` | 635 manipulators that cover skew, intersecting, and parallel adjacent axes | 4,045 | 19,384 |
| `set_B2.zip` | 740 manipulators with special parameter values | 740 | 2,938 |

Set A shows whether a solver handles general geometry. Sets B1 and B2 show whether it also handles special
geometry, which a random manipulator practically never has and a real manipulator almost always has.

## Content of a package

- `README.md` describes the set.
- `robots.json` holds the DH parameters `d`, `a`, `alpha` of every manipulator, in meters and radians.
- `urdf/<manipulator>.urdf` holds the same manipulators as URDF files with the kinematics only. The links are
  `base_link`, `link1` to `link6`, and `tool`.
- `targets.json` is a list of targets. Each target has an `id`, the name of its `robot`, its `kind`, the target pose
  `T` (4 x 4, pose of `tool` in `base_link`), the flag `nondegenerate`, and `solutions`, the list of all its known
  solutions (six joint angles each, in radians, in the interval [-pi, pi)).

The parameters are standard DH parameters with zero joint offsets:

    T(q) = A1(q1) A2(q2) A3(q3) A4(q4) A5(q5) A6(q6),      Ai(qi) = Rz(qi) Tz(d_i) Tx(a_i) Rx(alpha_i).

## Counting rule

A solution of the list counts as found by a solver if the solver returns a joint vector that satisfies two
conditions. Its pose error is below 1e-6, where the pose error is the largest absolute entry of the difference between
the upper 3 x 4 parts of its pose and of `T`. It differs from the listed solution by less than 1e-5 rad in every
joint, with the angles compared modulo 2 pi. Only nondegenerate targets are counted. A target is nondegenerate if it
has between 1 and 40 solutions and the smallest singular value of the Jacobian is at least 1e-5 at each of them.

The solutions were collected from a numerical reference (a Gauss-Newton iteration from 6,000 random starts per
target) and from all solvers compared in the paper, and they were polished to a pose error below 1e-12. The list may
still be incomplete in rare cases. A solver that returns a valid solution outside the list has found a further
solution.

## Scoring a solver

`evaluate.py` needs only NumPy. To score every reference branch it runs UFCA-IK with
`include_near_singular=True`, which is also the default of the solver.

    python evaluate.py set_A.zip                 # runs the solver of this repository (NumPy) and scores it
    python evaluate.py set_A.zip --cpp           # the same with the compiled C++ core
    python evaluate.py set_A.zip results.json    # scores the output of any other solver

`results.json` maps the id of a target to the joint vectors that the solver returned for it:

    {"A0000_t0": [[q1, q2, q3, q4, q5, q6], ...], "A0000_t1": [...], ...}

A minimal loop for another solver reads a package with `evaluate.load`:

```python
import json
import numpy as np
import evaluate

robots, targets = evaluate.load("set_B1.zip")
results = {}
for t in targets:
    dh = robots[t["robot"]]                      # dh["d"], dh["a"], dh["alpha"]; or the file urdf/<robot>.urdf of the package
    T = np.array(t["T"])
    results[t["id"]] = my_solver(dh, T)          # a list of joint vectors
json.dump(results, open("results.json", "w"))
print(evaluate.score(robots, targets, results))
```
