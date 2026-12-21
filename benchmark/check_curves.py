"""Check of ik_with_curves on the installed package: python benchmark/check_curves.py [--cpp]

Without --cpp only the NumPy implementation is checked; with --cpp the compiled C++ implementation as well.
"""
from pathlib import Path
import sys
import numpy as np
import ufca_ik

robots = Path(ufca_ik.__file__).resolve().parent / 'robots'
engines = [ufca_ik.UfcaIK]
if '--cpp' in sys.argv:
    engines.append(ufca_ik.UfcaIKC)


def wrap(d):
    return (d + np.pi) % (2*np.pi) - np.pi


def check_curves(robot, T, curves, closed, step):
    """Every array is a plain (m, 6) array of solutions whose neighbouring rows are at most step apart."""
    assert len(closed) == len(curves)
    for c, whole in zip(curves, closed):
        assert type(c) is np.ndarray and c.ndim == 2 and c.shape[1] == 6 and len(c) > 1
        assert abs(robot.fk(c) - T).max() < 1.e-9
        gap = np.linalg.norm(wrap(np.diff(np.vstack((c, c[:1])) if whole else c, axis=0)), axis=1)
        assert 0. < gap.min() and gap.max() <= step*(1. + 1.e-9)


for cls in engines:
    # The fifth joint at zero: two wrist axes lie on one line and turn together.
    for name, expected in [('lite6', 1), ('rs007l', 2), ('ur3e', 2)]:
        robot = ufca_ik.UfcaIK.from_urdf(robots/(name+'.urdf'), limits=False)
        solver = cls(robot.B, robot.Fs)
        q = np.array([.24, .56, -.86, 1.12, 0., -.42])
        T = robot.fk(q)
        info = {}
        Q, curves = solver.ik_with_curves(T, info=info)
        assert type(Q) is np.ndarray and Q.ndim == 2 and Q.shape[1] == 6
        assert len(curves) == expected and info['closed'] == [True]*expected and info['regular'] is False
        assert len(info['margin']) == len(info['near_singular_mask']) == info['inside'] == len(Q)
        assert not len(Q) or abs(robot.fk(Q) - T).max() < 1.e-9
        check_curves(robot, T, curves, info['closed'], .06)
        # The posture that made the target lies on a curve: a row is at most half a step away.
        assert min(np.linalg.norm(wrap(c - q), axis=1).min() for c in curves) <= .031
        fine = solver.ik_with_curves(T, step=.02)[1]
        check_curves(robot, T, fine, [True]*expected, .02)
        assert sum(map(len, fine)) > 2*sum(map(len, curves))
        # A target that is not degenerate to rounding has no curve.
        for eps in (1.e-9, 1.e-7, 1.e-5, .001):
            q[4] = eps
            assert not solver.ik_with_curves(robot.fk(q))[1]
        if name == 'lite6':
            # With joint limits and whole=False only the stretch inside the limits is returned. It ends on the limits.
            limited = cls(robot.B, robot.Fs, limits=[None]*3+[(1.111, 1.112), None, None])
            meta = {}
            arc = limited.ik_with_curves(T, whole=False, info=meta)[1]
            assert meta['closed'] == [False]
            np.testing.assert_allclose(np.sort(arc[0][[0, -1], 3]), [1.111, 1.112], atol=1.e-9)
            limited.ik_with_curves(T, info=meta)
            assert meta['closed'] == [True]
        if name == 'ur3e':
            # A regular target: no curve, and Q is what ik returns, with the same entries of info.
            target = robot.fk([.3, -.8, 1.1, -.7, .6, .4])
            meta, plain = {}, {}
            Q, curves = solver.ik_with_curves(target, info=meta)
            expected_q = solver.ik(target, plain)
            assert curves == [] and meta['closed'] == [] and meta['regular'] is True
            np.testing.assert_allclose(Q, expected_q, atol=1.e-9, rtol=0.)
            for key in ('path', 'inside', 'margin', 'near_singular', 'near_singular_mask', 'filtered_near_singular'):
                np.testing.assert_array_equal(meta[key], plain[key])
            # Four isolated solutions next to two curves.
            Q, curves = solver.ik_with_curves(robot.fk([0., 0., np.pi/2, 0., 0., 0.]))
            assert len(Q) == 4 and len(curves) == 2
            # One singular solution and no curve.
            Q, curves = cls(robot.B, robot.Fs).ik_with_curves(robot.fk([0., 0., 0., -np.pi/2, 0., 0.]))
            assert len(Q) == 1 and not curves
        print(cls.__name__, name, "passed")

    # Targets with a curve of another kind: the axes of joints i and i + 2 lie on one line when the joint between them
    # is at the given angle. The other five angles are random. A seven-axis arm has one joint held.
    rng = np.random.default_rng(3)
    cases = [('lite6', None, 4, -np.pi), ('rs007l', None, 4, -np.pi),
             ('fr3', {0: .3}, 2, 0.), ('fr3', {6: .3}, 1, -np.pi), ('fr3', {6: .3}, 3, 0.)]
    for name, locked, joint, angle in cases:
        robot = ufca_ik.UfcaIK.from_urdf(robots/(name+'.urdf'), limits=False, locked=locked)
        solver = cls(robot.B, robot.Fs)
        for _ in range(3):
            q = rng.uniform(-2.5, 2.5, 6)
            q[joint] = angle
            T = robot.fk(q)
            info = {}
            Q, curves = solver.ik_with_curves(T, info=info)
            assert curves and not info['near_singular_mask'].any(), (name, locked, q)
            assert not len(Q) or abs(robot.fk(Q) - T).max() < 1.e-9
            check_curves(robot, T, curves, info['closed'], .06)
            assert min(np.linalg.norm(wrap(c - q), axis=1).min() for c in curves) <= .031
        print(cls.__name__, name, 'held joint' if locked else '', "axes on one line passed")
