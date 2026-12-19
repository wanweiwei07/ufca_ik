"""Score an inverse kinematics solver on a benchmark set (set_A.zip, set_B1.zip, set_B2.zip).

    python evaluate.py set_A.zip                 run the solver of this repository (NumPy) on the set and score it
    python evaluate.py set_A.zip --cpp           the same with the compiled C++ core (built as the README of the repository says)
    python evaluate.py set_A.zip results.json    score the output of any other solver
    python evaluate.py set_A.zip --limit 500     only the first 500 targets
    python evaluate.py set_A.zip --check         exit code 1 unless every solution is found (for automatic tests)

results.json maps the id of a target to the joint vectors that the solver returned for it, in radians:

    {"A0000_t0": [[q1, q2, q3, q4, q5, q6], ...], "A0000_t1": [...], ...}

A target that is missing in the file counts as a target for which nothing was returned.

Counting rule.  A listed solution is found if a returned joint vector (1) has a pose error below 1e-6, the pose error
being the largest absolute entry of the difference between the upper 3 x 4 parts of its pose and of the target, and
(2) differs from the listed solution by less than 1e-5 rad in every joint, modulo 2 pi.  Only nondegenerate targets are
counted.  Needs NumPy only.
"""
import json
import os
import sys
import time
import zipfile

import numpy as np

TOL_POSE, TOL_JOINT = 1e-6, 1e-5


def load(path):
    """robots {name: {d, a, alpha}} and the list of targets of a package"""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        get = lambda end: json.loads(z.read(next(n for n in names if n.endswith(end))).decode("utf-8"))
        return get("robots.json")["robots"], get("targets.json")


def fk(robot, Q):
    """poses (n, 4, 4) of the joint vectors Q (n, 6):  T = prod_i Rz(q_i) Tz(d_i) Tx(a_i) Rx(alpha_i)"""
    Q = np.asarray(Q, float).reshape(-1, 6)
    T = np.tile(np.eye(4), (len(Q), 1, 1))
    for i in range(6):
        c, s = np.cos(Q[:, i]), np.sin(Q[:, i])
        ca, sa = np.cos(robot["alpha"][i]), np.sin(robot["alpha"][i])
        A = np.zeros((len(Q), 4, 4))
        A[:, 0, 0] = c; A[:, 0, 1] = -s * ca; A[:, 0, 2] = s * sa; A[:, 0, 3] = robot["a"][i] * c
        A[:, 1, 0] = s; A[:, 1, 1] = c * ca; A[:, 1, 2] = -c * sa; A[:, 1, 3] = robot["a"][i] * s
        A[:, 2, 1] = sa; A[:, 2, 2] = ca; A[:, 2, 3] = robot["d"][i]; A[:, 3, 3] = 1
        T = T @ A
    return T


def wrap(x):
    return (np.asarray(x, float) + np.pi) % (2 * np.pi) - np.pi


def score(robots, targets, results):
    """counts of the counting rule for the dictionary results {target id: joint vectors}"""
    s = dict(targets=0, solutions=0, found=0, targets_with_a_miss=0, nothing_returned=0, returned=0, not_valid=0, outside_the_list=0)
    for t in targets:
        if not t["nondegenerate"]:
            continue
        P = np.array(t["solutions"], float).reshape(-1, 6); T = np.array(t["T"], float)
        S = np.array(results.get(t["id"], []), float).reshape(-1, 6)
        S = wrap(S[np.isfinite(S).all(1)])
        ok = np.abs(fk(robots[t["robot"]], S)[:, :3, :] - T[:3, :]).reshape(len(S), -1).max(1) < TOL_POSE if len(S) else np.zeros(0, bool)
        V = S[ok]
        D = np.abs(wrap(P[:, None, :] - V[None, :, :])).max(2) if len(V) else np.full((len(P), 1), np.inf)
        found = int((D.min(1) < TOL_JOINT).sum())
        s["targets"] += 1; s["solutions"] += len(P); s["found"] += found; s["targets_with_a_miss"] += found < len(P)
        s["nothing_returned"] += len(S) == 0; s["returned"] += len(S); s["not_valid"] += int((~ok).sum())
        s["outside_the_list"] += int((D.min(0) > 1e-3).sum()) if len(V) else 0
    return s


def run_ufca_ik(robots, targets, cpp=False):
    """all solutions of every target with the solver of this repository; returns results and the times per query"""
    try:
        import ufca_ik                                   # the installed package
    except ImportError:                                  # or the folder ufca_ik of the repository, next to this folder
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        import ufca_ik
    cls = ufca_ik.UfcaIKC if cpp else ufca_ik.UfcaIK
    solvers, results, times = {}, {}, []
    for t in targets:
        r = robots[t["robot"]]
        if t["robot"] not in solvers:
            # The benchmark compares every isolated branch, including near-singular ones.
            solvers[t["robot"]] = cls.from_dh(r["d"], r["a"], r["alpha"], include_near_singular=True)
        T = np.array(t["T"], float)
        t0 = time.perf_counter(); Q = solvers[t["robot"]].ik(T); times.append(time.perf_counter() - t0)
        results[t["id"]] = np.asarray(Q, float).reshape(-1, 6).tolist()
    return results, np.array(times)


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    if not args:
        print(__doc__); return 1
    robots, targets = load(args[0])
    if "--limit" in argv:
        targets = targets[:int(argv[argv.index("--limit") + 1])]
        args = [a for a in args if a != argv[argv.index("--limit") + 1]]
    if len(args) > 1:
        results = json.load(open(args[1])); times = None; who = args[1]
    else:
        results, times = run_ufca_ik(robots, targets, "--cpp" in argv)
        who = "ufca_ik (%s, include_near_singular=True)" % ("C++ core" if "--cpp" in argv else "NumPy")
    s = score(robots, targets, results)
    print("%s on %s" % (who, os.path.basename(args[0])))
    print("   nondegenerate targets        %d" % s["targets"])
    print("   solutions found              %d of %d (%.3f %%)" % (s["found"], s["solutions"], 100.0 * s["found"] / max(s["solutions"], 1)))
    print("   targets with a missed one    %d" % s["targets_with_a_miss"])
    print("   targets, nothing returned    %d" % s["nothing_returned"])
    print("   returned vectors, not valid  %d of %d" % (s["not_valid"], s["returned"]))
    print("   valid, outside the list      %d" % s["outside_the_list"])
    if times is not None:
        print("   time per query, with the call from Python: median %.1f us, 99th percentile %.1f us"
              % (1e6 * np.median(times), 1e6 * np.percentile(times, 99)))
    if "--check" in argv and (s["found"] < s["solutions"] or s["solutions"] == 0):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
