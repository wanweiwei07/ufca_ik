// ufca_ik in C++: all inverse kinematics solutions of a general 6R manipulator.
// No dependencies beyond the C++ standard library.
//
//   FK:  T = B Rz(q1) F1 Rz(q2) F2 ... Rz(q6) F6        4x4 matrices, row-major double[16]
//
//   ufcaik_init(B, Fs, robot)                 once per robot
//   ufcaik_solve(robot, T, Q, info)           all solutions found; returns their number, Q[i*6 + j]; -1 if T is not a rigid transform
//   ufcaik_solve_ex(robot, T, Q, info, include_near_singular, mask, filtered)   0 leaves near-singular rows out
//   ufcaik_solve_normal(robot, T, Q, info, checked)   normal rows and a separate check of their root count
//   ufcaik_target(T, P)                       the target as it is solved: T with its rotation part made orthonormal; 0 if T is rejected
//   ufcaik_near_singular(robot, Q, n, mask)   optional check of the n returned configurations, one byte per row
//   ufcaik_order(robot, Q, n)                 n joint vectors put into the form and order of ufcaik_solve; returns how many lie inside the limits
//   ufcaik_bench(robot, Ts, n, reps, nsol)    seconds for reps * n solves (timed inside)
//   ufcaik_solve_batch(robot, Ts, n, Q, cnt, nthreads)   many targets on several threads
//   ufcaik_curves(robot, T, step, counts)      optional, separately owned point/curve result (see below)
//   ufcaik_family_build(robot, T, counts)     unrestricted algebraic family handle, counts[9]
//   ufcaik_family_query(robot,T,Q,counts,clip)  direct regular points or a family handle
//   ufcaik_family_copy(h, points, pending, forms)   copy points and formula descriptors
//   ufcaik_family_many(h, j, params, n, output)    evaluate loop j at n phases in [0,1)
//   ufcaik_family_singular_pencil(h)          query the elimination status
//   ufcaik_family_regular(h)                  whether the solve behind the family reported the target as regular
//   The points of a family can include postures with a singular Jacobian that lie within 1e-3 rad of one of its curves
//   (around a point of the curve at which the Jacobian loses a second rank).  ik_with_curves of the Python wrapper
//   counts them as points of the curve; a caller of the C functions gets them as points.
//   ufcaik_family_free(h)                     release the family handle
//   ufcaik_settle(robot)                      does nothing since 0.6.4 (the sets are tried in a fixed order, see below)
//   ufcaik_relink(B, Fs, robot)               new links for a robot that was initialized
//
// The loop  z1 g1 z2 g2 ... z6 g6 = 1  is written in dual quaternions: z is the rotation of a joint about its z axis, g a
// constant link, and the target sits in the link between the joints 6 and 1.  info[4] identifies the elimination used.
//   Paired solutions (info[4] = 8).  If the link coefficients admit a half-turn symmetry and the target equations split
//   into two even and six odd equations, one octic gives q6. Each real root must give two distinct solutions before
//   filtering. Uncertain roots and failed checks fall through to the other methods (dq_cases.h).
//   1. Special group (info[4] = 2 or 4).  Three neighbouring joints whose axes pass through one point or are all parallel make
//      poses that fill a four-dimensional linear space.  The three other joints then satisfy four linear equations: a 4 x 4
//      problem in the half angle of the middle one, with at most four roots (info[4] is the degree found).  Anything uncertain
//      rejects the result, a singular or near-singular solution included, and the target goes to 3.
//   2. Skew pair (info[4] = 16, info[1] = 4).  Two neighbouring joints with skew axes are eliminated linearly, which leaves
//      four equations in the four other joints.  One of these is hidden; the Dixon matrix of the three others is 6 x 6 of
//      degree 4 in the hidden unknown, and its roots other than the eight at +-i are the eigenvalues of a 16 x 16 matrix.  At
//      each root the three angles are read from the null vectors of the Dixon matrix and the eliminated pair from the span
//      of its poses: linear steps, no iteration.  A root that two solutions share has two null vectors on each side, and a
//      quadratic equation separates the two solutions.  A root at which neither applies is read from the eight equations
//      of 3.  A pair is used only if the mutual moment of its axes (distance
//      times sine of the angle, in units of the arm) is at least 1e-4, the three unknown joints are at least that far from a
//      special group, and the leading matrix has a condition number of at most 1e5 for the target.  The pair of the joints
//      6 and 1 is joined by the target, so its moment is that of the target.  An arm with a special group is not solved this
//      way: its problem has fewer than 16 solutions, and the other roots of the Dixon determinant, which belong to no posture,
//      can be real.
//   3. Eight equations (info[4] = 16, or 24 for the fallback).  Three neighbouring joints are retained, and the pose of the
//      three others gives eight equations of degree one in (1, cos, sin) of each retained angle.  The middle angle is hidden:
//      a 16 x 16 problem.  The two outer angles are read from a linear system or, if that does not decide them, from a 6 x 6
//      problem, and the three other angles follow in closed form.
// Every solution is refined by Gauss-Newton steps on the pose, and its pose is checked.  No roots or coefficients are reused
// across targets.
//
// Sets and certification (2 and 3).  There are six sets of retained joints (kept triples); the hidden joint of a set is its
// middle joint, and each set has two loops with a pair to eliminate and that joint hidden.  Nothing is tested at construction
// beyond the geometry of the links.  For a target, ONE set is solved first, by a Dixon loop if one of its two can be used and
// by its eight equations otherwise.  That set is certified for the target if the number of its roots that count as real, with
// multiplicity, equals the number of solutions it returns: every such root has then given its solution.  Its solutions are
// returned, and info[0] (regular) is 1.  This is the case for nearly all targets of an ordinary arm, and nothing more is
// computed.  Otherwise the other sets are tried in turn until one is certified.  A solution can be lost where several
// solutions share the hidden angle or nearly do, and another set, which has another hidden joint, separates them.  If no set
// is certified, the solutions of all sets that were solved are returned together, with those of the 24 x 24 fallback if the
// eight equations of the first set fail their rank test (those of the 24 x 24 problems of all six sets if none passes it),
// and info[0] is 0.  A solution close to a singular configuration is therefore not lost without a sign.  A set is not
// certified either if a complex root lies so close to the real axis that it may be a real one within the accuracy of the
// problem: two nearly equal real roots can be computed as a complex pair, and the count would then hold with both solutions
// missing.  The distance allowed for is the error of a double root, 4 sqrt(eps c) by the QZ algorithm and 4 c sqrt(eps)
// otherwise, c being the condition number of the leading matrix.
// The 16 x 16 problem of the eight equations.  Its roots are the eigenvalues of the pencil (R', P): those of the matrix
// P^-1 R' when the condition number of P is at most 1e6; above that the entries of P^-1 R' are large and its eigenvalues are
// inaccurate, and the QZ algorithm takes them from R' and P without an inverse.
// The curve functions read the equations of 3 in the form of two write-ups of the loop, with their reduction to a quadratic
// or quartic where an arm allows it.
// Which set is tried first is decided from what the solves have seen: the passes and the failures of each set are counted,
// and old counts fade.  A pass is counted for the set that is certified, and a failure for the set tried first if another one
// is certified.  The set tried first is the first one, in a fixed order, that seldom fails (the sets with a Dixon loop that can
// be used for the target stand first in that order); a set that keeps failing gives way to the next one, and when the targets
// change, the choice follows.  A target for which no set is certified, one with a
// continuum of solutions for example, says nothing about the sets and is not counted.  The counts only decide the order of
// the tries. A normal-only solve that excludes a non-real pair after checking the Dixon polynomial records a failure
// for the original real-root count. The solutions are returned in a fixed order, so that the same target gives the same list whichever set has
// solved it.
//
// Order of the solutions and joint limits.  Without joint limits (ufcaik_set_limits not called) the solutions are ordered by the
// first joint angle, then the second, and so on.  With joint limits, every angle of a joint that has a limit is given in the
// turn that lies nearest to the middle of its range; the margin of a solution is the distance of its angle from the nearer
// limit, as a share of the range, for the joint where this is smallest; the solutions are ordered by this margin, the largest
// first.  Solutions outside the limits have a negative margin: they are returned as well, after the others.  info[6] is the
// number of solutions inside the limits, and ufcaik_margins gives the margin of each returned solution.
// Order of the sets.  Until 0.6.3 a robot counted for each set of retained joints how often its 16 x 16 problem had passed,
// and the counts decided which set the next solve tried first, so that the time of a solve depended on the targets solved
// before.  Since 0.6.4 nothing is counted: the sets are tried in the built-in order of the class of the target, and the work
// of a solve depends on the target alone.  ufcaik_settle does nothing, ufcaik_counts returns zeros, and the result of
// ufcaik_solve_batch does not depend on the number of threads or on their timing.  A robot may be shared between threads.
//
// Lengths must be in meters and angles in radians.  The computation is made with all lengths divided by the size of the arm,
// the sum of the lengths of its six link offsets, so that no test depends on the unit of length or on the size of the arm
// (the near-singular flag included: its Jacobian has lengths in units of the size of the arm).
// A sum of the six link offset lengths above 50 m disables
// the robot until a valid init or relink. The void functions warn on stderr. The corresponding ufcaik_try_init
// and ufcaik_try_relink return 1 on success or 0 for callers that report errors themselves. Two joint vectors closer than
// 1e-5 rad (norm of the six joint differences) are one solution and are returned once.  Two solutions at which the Jacobian
// is singular (sixth singular value below about 1e-10 of the first) are one solution when they are closer than 1e-3 rad:
// around such a solution the pose is flat, and postures up to that distance meet it.
//
// The target.  A rotation part that is orthonormal to 1e-14 is used as given.  One that differs from a rotation matrix by
// rounding (a pose read from a file, a float32 matrix) is replaced by the nearest rotation matrix, and the solutions reach
// that target.  A target that is not a rigid transform is rejected: an entry that is not finite, a last row other than
// (0, 0, 0, 1), a determinant of the rotation part that is not positive, or an entry of R^T R - I above 1e-2.
//
// Build (MinGW):  g++ -O3 -march=native -ffp-contract=off -Wa,-muse-unaligned-vector-move -std=c++17 -shared -static -o ufca_ik.dll ufca_ik.cpp
// MinGW does not align the stack to 32 bytes, which the aligned vector moves of AVX need.  With -march=native and without the
// assembler option above, the curve functions can end in an access violation.  The wheels are built with -O3 and, on Windows,
// with the same assembler option, because the functions below that use AVX2 are compiled for AVX2 in every build.
// -ffp-contract=off: a product and a sum are not merged into one fused operation.  The results are then the same for every
// build, that of the wheels included, and they do not change when the compiler arranges the code differently.  Merging gives no
// measurable gain in speed here, and on targets close to a singular configuration it moves the solutions in their last digits.
#if defined(__GNUC__) && defined(__x86_64__) && !defined(UFCA_NO_AVX2)
#include <immintrin.h>
#endif
#include <cmath>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <algorithm>
#include <array>
#include <atomic>
#include <limits>
#include <new>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef UFCA_IK_EMBEDDED
// Keep the private solver in a host library separate from the standalone C ABI.
namespace ufca_ik_embedded {
#define API [[maybe_unused]] static
#elif defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

namespace {
const double PI = 3.14159265358979323846;
const int MAXR = 28;                       // rows of the merged system (12 in general, more when a right side loses rank)
const int MAXSOL = 64;                     // pairs (q3, q5) read at one root q4
const int MAXC = 640;                      // candidates of one target: 24 roots q4 x 13 pairs x 2 values of q2 at most
const double DELTAS[4] = {0.6435, 2.2143, -1.3101, -2.8274};
const double ROOT_TOL = 2e-3, SING_TOL = 1e-3;   // loose: every candidate is refined and its pose is checked
// Internal definitions included by ufca_ik.cpp in its anonymous namespace.

// Save the eigenvalues before projection, sorting or duplicate removal. The
// original code uses a generous window to count borderline complex pairs.
struct RootSpectrum {
    static double wrap(double a) { return std::remainder(a, 2 * PI); }
    double offset = 0, slack = 0, wr[16], wi[16], wb[16];
    void put(int k, double ro, double in, double b, double angle, double err) {
        offset = angle;
        slack = err;
        wr[k] = ro;
        wi[k] = in;
        wb[k] = b;
    }
    // One-to-one assignment, with two slots for each locally verified fold.
    static bool augment(int i, const unsigned* edge, int* owner, unsigned& seen) {
        for (unsigned available = edge[i] & ~seen; available; available &= available - 1) {
            int v = 0;
            for (unsigned bit = available; !(bit & 1u); bit >>= 1) ++v;
            if ((seen >> v) & 1u) continue;
            seen |= 1u << v;
            if (owner[v] < 0 || augment(owner[v], edge, owner, seen)) {
                owner[v] = i;
                return true;
            }
        }
        return false;
    }
    bool covers(const double* Q, int n, int count, int hid, const double* radius, const double* simple=nullptr) const {
        if (count < 1 || count > 16 || n < 1 || n > count || !(slack >= 0 && std::isfinite(slack))) return false;
        double angles[16], height[16];
        for (int j = 0; j < count; j++) {
            const double x = wr[j], y = wi[j], b = wb[j];
            double scale = x * x + y * y + b * b;
            if (!(scale > 0 && std::isfinite(scale))) return false;
            double h = 2 * std::fabs(b * y) / scale;
            if (!(h <= ROOT_TOL)) return false;
            angles[j] = wrap(offset + std::atan2(2 * x * b, b * b - x * x - y * y));
            height[j] = std::atanh(h);
        }
        unsigned edge[16];
        int owner[16], k = 0;
        for (int i = 0; i < n; i++) {
            // Projection 2 atan(z/2) over the small 6D neighborhood.
            const double r = radius[i] > 0 ? radius[i] : simple ? std::max(1.e-7,simple[i]) : 1e-7;
            const double width = r / (1 - r * r * .25) + std::min(slack, ROOT_TOL);
            if (!(r > 0 && r < ROOT_TOL)) return false;
            unsigned mask = 0;
            for (int j = 0; j < count; j++) {
                const double dif = wrap(angles[j] - Q[6 * i + hid]);
                if (dif * dif + height[j] * height[j] <= width * width) mask |= 1u << j;
            }
            if (!mask || k >= count) return false;
            edge[k++] = mask;
            if (radius[i] > 0) {
                if (k >= count) return false;
                edge[k++] = mask;
            }
        }
        if (k != count) return false;
        std::fill_n(owner, count, -1);
        for (int i = 0; i < count; i++) {
            unsigned seen = 0;
            if (!augment(i, edge, owner, seen)) return false;
        }
        return true;
    }
};

// Low-rank seed for one hidden angle. Each column of V spans part of the
// right null space of the partially eliminated product matrix H. This is only a candidate generator; the caller
// must rerun unrestricted recovery if the root census fails.
namespace ranklift {
template <int D> inline int single(const double* H, const int* cp, double* t3, double* t5) {
    constexpr int k = 9 - D, P = D * (D + 1) / 2;
    double V[9][D];
    for (int b = 0; b < D; b++) {
        for (int i = 0; i < D; i++) V[cp[k + i]][b] = (b == i);
        for (int i = k - 1; i >= 0; i--) {
            double u = H[9 * i + k + b];
            for (int j = i + 1; j < k; j++) u += H[9 * i + j] * V[cp[j]][b];
            V[cp[i]][b] = -u / H[9 * i + i];
        }
    }
    // X_ij = phi_i(q3) phi_j(q5) with phi = (1,cos,sin).
    // Four minors using the pivot X00 != 0 and both circle constraints.
    double R[6][P];
    int col = 0;
    for (int a = 0; a < D; a++)
        for (int b = a; b < D; b++, col++) {
            auto ab = [&](int i, int j) { return V[i][a] * V[j][b] + V[i][b] * V[j][a]; };
            R[0][col] = ab(0, 4) - ab(1, 3);
            R[1][col] = ab(0, 5) - ab(2, 3);
            R[2][col] = ab(0, 7) - ab(1, 6);
            R[3][col] = ab(0, 8) - ab(2, 6);
            R[4][col] = ab(1, 1) + ab(2, 2) - ab(0, 0);
            R[5][col] = ab(3, 3) + ab(6, 6) - ab(0, 0);
        }
    int order[P];
    for (int i = 0; i < P; i++) order[i] = i;
    double lead = 0;
    for (int i = 0; i < P - 1; i++) {
        int pi = i, pj = i;
        double amp = 0;
        for (int r = i; r < 6; r++)
            for (int c = i; c < P; c++) {
                const double x = std::abs(R[r][c]);
                if (x > amp) {
                    amp = x;
                    pi = r;
                    pj = c;
                }
            }
        if (!i) lead = amp;
        if (!(amp > 1e-5 * lead)) return -1;
        if (pi != i)
            for (int c = i; c < P; c++) std::swap(R[i][c], R[pi][c]);
        if (pj != i) {
            std::swap(order[i], order[pj]);
            for (int r = 0; r < 6; r++) std::swap(R[r][i], R[r][pj]);
        }
        const double inv = 1. / R[i][i];
        for (int c = i + 1; c < P; c++) R[i][c] *= inv;
        for (int r = i + 1; r < 6; r++) {
            const double f = R[r][i];
            for (int c = i + 1; c < P; c++) R[r][c] -= f * R[i][c];
        }
    }
    double small = 0;
    for (int r = P - 1; r < 6; r++) small = std::max(small, std::abs(R[r][P - 1]));
    if (!(small < 1e-4 * lead)) return -1;
    double m[P];
    m[order[P - 1]] = 1;
    for (int i = P - 2; i >= 0; i--) {
        double w = 0;
        for (int c = i + 1; c < P; c++) w += R[i][c] * m[order[c]];
        m[order[i]] = -w;
    }
    // 'ab' includes two copies on the diagonal. Unpack the symmetric
    // matrix and pick the strongest diagonal column as a projective z.
    double L[D][D];
    int u = 0, r = 0;
    for (int i = 0; i < D; i++) {
        for (int j = i; j < D; j++) L[i][j] = L[j][i] = m[u++] * (i == j ? 2 : 1);
        if (std::abs(L[i][i]) > std::abs(L[r][r])) r = i;
    }
    double x[9];
    for (int j = 0; j < 9; j++) {
        double w = 0;
        for (int i = 0; i < D; i++) w += V[j][i] * L[r][i];
        x[j] = w;
    }
    if (!(std::abs(x[0]) > 1e-8)) return -1;
    const double v = 1 / x[0], c = x[3] * v, s = x[6] * v, C = x[1] * v, S = x[2] * v;
    if (!(std::abs(c * c + s * s - 1) < 1e-3 && std::abs(C * C + S * S - 1) < 1e-3 && std::abs(c * C - x[4] * v) < 1e-3 &&
          std::abs(c * S - x[5] * v) < 1e-3 && std::abs(s * C - x[7] * v) < 1e-3 && std::abs(s * S - x[8] * v) < 1e-3))
        return -1;
    t3[0] = std::atan2(s, c);
    t5[0] = std::atan2(S, C);
    return 1;
}
inline int recover(int k, const double* H, const int* cp, double* t3, double* t5) {
    if (k == 7) return single<2>(H, cp, t3, t5);
    if (k == 6) return single<3>(H, cp, t3, t5);
    return -1;
}
} // namespace ranklift

int g_stage = 99;                         // for profiling: stop after this step
int g_fast = 1;                            // (q3, q5) from the linear system where it applies
int g_path = 16;                           // 16: projected 16 x 16 problem first, 24 x 24 as the fallback;  24: always 24 x 24
int g_keep_red = 0;                        // 1: a relink keeps what is known about the reduction (for experiments)
const double DIXON_LIMIT = 1e5;            // largest condition number of the leading matrix for which the roots of a Dixon matrix are used
const double FOLD_NEAR = 1e-3;             // a group counts as nearly one whose middle joint can bring the outer axes onto one line below this
const double FIT_MIN = 1e-4;               // a pair is eliminated by a Dixon loop only if the mutual moment of its axes is at least this, and
                                           // the three unknown joints of the loop are at least this far from a special group
const int RED_PROBE = 3;
int g_kept = -1;                           // -1: kept triples as chosen at init;  0..5: this triple only (for experiments)
const int KORDER[6] = {0, 5, 4, 1, 3, 2};  // kept triples in order of cost: no / one / two left sides depend on the target
inline bool constA(int k) { return k == 0 || k == 4 || k == 5; }
inline bool constB(int k) { return k == 0 || k == 1 || k == 5; }

struct Robot {
    double size;                           // the size of the arm: the sum of the lengths of its six link offsets
    double B[16], Bi[16], F[6][16], Fi[6][16];   // the links, with lengths in units of the size of the arm
    mutable std::atomic<int> np[6], nf[6];     // passes and failures of the 16 x 16 problem of each kept triple, as counted so far
    mutable std::atomic<int> stale;            // solves for which no triple qualified, since the counts were last cleared
    mutable std::atomic<int> reduced_order;    // last successful cyclic ordering (-1 if none), independent of 16x16 counts
    mutable std::atomic<int> red_miss[4];      // per class of target (axes of joints 6 and 1 skew, meeting, parallel, on one line):
                                               // -1: the reduction has worked; else the solves on which it was tried without success
    double G[12 * 2 * MAXR], G3[3 * MAXR]; // fixed generic matrices for the compression to square
    double CG[3], SG[3], D3[9];
    double gF[6][8];                       // the unit dual quaternions of the links F
    unsigned char pair_kind[5];            // the axes of the joints p + 1 and p + 2, p = 0 .. 4: 0 skew, 1 meeting, 2 parallel, 3 on one line
    double pair_mu[5];                     // their mutual moment (distance times the sine of the angle), in units of the size of the arm: 0 if coplanar
    double group_tau[4];                   // the joints g + 1, g + 2, g + 3, g = 0 .. 3: how far they are from a special group (0 if they are one)
    double fold_tau[4];                    // the same joints: how far from a group whose middle joint can bring the outer axes onto one line
    bool fold_ok[6];                       // set k: its hidden joint is an outer joint of every such group, or nearly such a group: tried first
    bool special[6];                       // set k = 1 .. 4, whose eliminated joints the target does not enter: they are a special group
    bool any_special;                      // one of these four groups is special
    double tol;                            // largest pose residual of a returned solution
    double lo[6], hi[6]; int nlim;         // joint limits [rad]; joint c has one if lo[c] < hi[c]; nlim: how many joints have one
    bool valid;                            // false after a rejected init or relink
    bool paired;                           // coefficient identity for a half turn of q1, recomputed on every relink
    double pair_inv[64];
    double pair_sign[3], pair_offset[3];   // partner angles of q2..4 are sign*q + offset (mod 2 pi)
};

// ---------------------------------------------------------------- 4x4 helpers
inline void mul44(const double* a, const double* b, double* c) {
    double t[16];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++)
        t[i * 4 + j] = a[i * 4] * b[j] + a[i * 4 + 1] * b[4 + j] + a[i * 4 + 2] * b[8 + j] + a[i * 4 + 3] * b[12 + j];
    std::memcpy(c, t, sizeof t);
}
inline void inv_rigid(const double* a, double* o) {
    double t[16] = {a[0], a[4], a[8], 0, a[1], a[5], a[9], 0, a[2], a[6], a[10], 0, 0, 0, 0, 1};
    for (int i = 0; i < 3; i++) t[i * 4 + 3] = -(t[i * 4] * a[3] + t[i * 4 + 1] * a[7] + t[i * 4 + 2] * a[11]);
    std::memcpy(o, t, sizeof t);
}
inline void rz_left(double c, double s, const double* m, double* o) {      // o = Rz * m
    for (int j = 0; j < 4; j++) { double x = m[j], y = m[4 + j]; o[j] = c * x - s * y; o[4 + j] = s * x + c * y; o[8 + j] = m[8 + j]; o[12 + j] = m[12 + j]; }
}
inline void q14(const double* m, double* o) {                                // the 14 quantities of columns 3 and 4
    double u0 = m[2], u1 = m[6], u2 = m[10], p0 = m[3], p1 = m[7], p2 = m[11];
    double pp = p0 * p0 + p1 * p1 + p2 * p2, pu = p0 * u0 + p1 * u1 + p2 * u2;
    o[0] = u0; o[1] = u1; o[2] = u2; o[3] = p0; o[4] = p1; o[5] = p2; o[6] = pp; o[7] = pu;
    o[8] = p1 * u2 - p2 * u1; o[9] = p2 * u0 - p0 * u2; o[10] = p0 * u1 - p1 * u0;
    o[11] = pp * u0 - 2 * pu * p0; o[12] = pp * u1 - 2 * pu * p1; o[13] = pp * u2 - 2 * pu * p2;
}
inline double wrap(double a) { 
    // Single-turn reduction is exact in [2*pi,4*pi) by Sterbenz's lemma.
    double x = a + PI;
    if (x >= 2*PI && x < 4*PI) x -= 2*PI;
    else if (!(x > -2*PI && x < 2*PI)) x = std::fmod(x, 2*PI);
    if (x < 0) x += 2*PI;
    return x - PI;
 }

// ---------------------------------------------------------------- dual quaternions: real part (w, x, y, z), dual part
inline void qmul(const double* a, const double* b, double* c) {
    c[0] = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
    c[1] = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
    c[2] = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1];
    c[3] = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0];
}
inline void dqmul(const double* a, const double* b, double* c) {
    double t1[4], t2[4]; qmul(a, b, c); qmul(a, b + 4, t1); qmul(a + 4, b, t2);
    for (int i = 0; i < 4; i++) c[4 + i] = t1[i] + t2[i];
}
inline void dq_kright(const double* a, double sg, double* c) {                 // sg * a * k
    for (int h = 0; h < 8; h += 4) { c[h] = -sg * a[h + 3]; c[h + 1] = sg * a[h + 2]; c[h + 2] = -sg * a[h + 1]; c[h + 3] = sg * a[h]; }
}
inline void dq_kleft(const double* a, double sg, double* c) {                  // sg * k * a
    for (int h = 0; h < 8; h += 4) { c[h] = -sg * a[h + 3]; c[h + 1] = -sg * a[h + 2]; c[h + 2] = sg * a[h + 1]; c[h + 3] = sg * a[h]; }
}
inline void dq_conj(const double* a, double* c) {                              // the inverse of a unit dual quaternion
    for (int h = 0; h < 8; h += 4) { c[h] = a[h]; c[h + 1] = -a[h + 1]; c[h + 2] = -a[h + 2]; c[h + 3] = -a[h + 3]; }
}
inline void dq_from44(const double* R, double* g) {                            // the unit dual quaternion of a rigid transform
    double q[4]; const double tr = R[0] + R[5] + R[10];
    if (tr > 0) { const double s = std::sqrt(tr + 1.0) * 2; q[0] = 0.25 * s; q[1] = (R[9] - R[6]) / s; q[2] = (R[2] - R[8]) / s; q[3] = (R[4] - R[1]) / s; }
    else if (R[0] > R[5] && R[0] > R[10]) { const double s = std::sqrt(1.0 + R[0] - R[5] - R[10]) * 2; q[0] = (R[9] - R[6]) / s; q[1] = 0.25 * s; q[2] = (R[1] + R[4]) / s; q[3] = (R[2] + R[8]) / s; }
    else if (R[5] > R[10]) { const double s = std::sqrt(1.0 + R[5] - R[0] - R[10]) * 2; q[0] = (R[2] - R[8]) / s; q[1] = (R[1] + R[4]) / s; q[2] = 0.25 * s; q[3] = (R[6] + R[9]) / s; }
    else { const double s = std::sqrt(1.0 + R[10] - R[0] - R[5]) * 2; q[0] = (R[4] - R[1]) / s; q[1] = (R[2] + R[8]) / s; q[2] = (R[6] + R[9]) / s; q[3] = 0.25 * s; }
    const double t[4] = {0, R[3], R[7], R[11]}; double d[4]; qmul(t, q, d);
    for (int i = 0; i < 4; i++) { g[i] = q[i]; g[4 + i] = 0.5 * d[i]; }
}

// ---------------------------------------------------------------- eigenvalues of a real matrix (EISPACK balanc, elmhes, hqr)
#define A_(i, j) a[((i) - 1) * n + ((j) - 1)]
void balanc(double* a, int n) {
    const double RADIX = 2.0, sqrdx = 4.0; bool last = false;
    while (!last) {
        last = true;
        for (int i = 1; i <= n; i++) {
            double r = 0, c = 0;
            const double saved = A_(i,i);
            A_(i,i) = 0;
            for (int j = 1; j <= n; j++) { c += std::fabs(A_(j, i)); r += std::fabs(A_(i, j)); }
            A_(i,i) = saved;
            if (c != 0 && r != 0) {
                double g = r / RADIX, f = 1, s = c + r;
                while (c < g) { f *= RADIX; c *= sqrdx; }
                g = r * RADIX;
                while (c > g) { f /= RADIX; c /= sqrdx; }
                if ((c + r) / f < 0.95 * s) {
                    last = false; g = 1 / f;
                    for (int j = 1; j <= n; j++) A_(i, j) *= g;
                    for (int j = 1; j <= n; j++) A_(j, i) *= f;
                }
            }
        }
    }
}
void elmhes(double* a, int n) {
    for (int m = 2; m < n; m++) {
        double x = 0; int i = m;
        for (int j = m; j <= n; j++) if (std::fabs(A_(j, m - 1)) > std::fabs(x)) { x = A_(j, m - 1); i = j; }
        if (i != m) {
            for (int j = m - 1; j <= n; j++) std::swap(A_(i, j), A_(m, j));
            for (int j = 1; j <= n; j++) std::swap(A_(j, i), A_(j, m));
        }
        if (x != 0) {
            for (i = m + 1; i <= n; i++) {
                double y = A_(i, m - 1);
                if (y != 0) {
                    y /= x; A_(i, m - 1) = y;
                    for (int j = m; j <= n; j++) A_(i, j) -= y * A_(m, j);
                    for (int j = 1; j <= n; j++) A_(j, m) += y * A_(j, i);
                }
            }
        }
    }
    for (int i = 3; i <= n; i++) for (int j = 1; j <= i - 2; j++) A_(i, j) = 0;
}
inline double sign_(double a, double b) { return b >= 0 ? std::fabs(a) : -std::fabs(a); }
template<int S> bool qr_sizes(double* a, int dim, double* wr, double* wi) {                           // wr, wi 0-based; false if no convergence
    const int n=S?S:dim;
    int nn = n, l, m, its; double z = 0, y, x, w, v, u, t = 0, s, r = 0, q = 0, p = 0, anorm = 0;
    for (int i = 1; i <= n; i++) for (int j = std::max(i - 1, 1); j <= n; j++) anorm += std::fabs(A_(i, j));
    while (nn >= 1) {
        its = 0;
        do {
            for (l = nn; l >= 2; l--) {
                s = std::fabs(A_(l - 1, l - 1)) + std::fabs(A_(l, l));
                if (s == 0) s = anorm;
                if (std::fabs(A_(l, l - 1)) + s == s) { A_(l, l - 1) = 0; break; }
            }
            x = A_(nn, nn);
            if (l == nn) { wr[nn - 1] = x + t; wi[nn - 1] = 0; nn--; }
            else {
                y = A_(nn - 1, nn - 1); w = A_(nn, nn - 1) * A_(nn - 1, nn);
                if (l == nn - 1) {
                    p = 0.5 * (y - x); q = p * p + w; z = std::sqrt(std::fabs(q)); x += t;
                    if (q >= 0) {
                        z = p + sign_(z, p); wr[nn - 2] = wr[nn - 1] = x + z;
                        if (z != 0) wr[nn - 1] = x - w / z;
                        wi[nn - 2] = wi[nn - 1] = 0;
                    } else { wr[nn - 2] = wr[nn - 1] = x + p; wi[nn - 1] = z; wi[nn - 2] = -z; }
                    nn -= 2;
                } else {
                    if (its == 30 * n) return false;                    // LAPACK allows 30 n iterations in total
                    if (its > 0 && its % 10 == 0) {                         // exceptional shift
                        t += x;
                        for (int i = 1; i <= nn; i++) A_(i, i) -= x;
                        s = std::fabs(A_(nn, nn - 1)) + std::fabs(A_(nn - 1, nn - 2));
                        y = x = 0.75 * s; w = -0.4375 * s * s;
                    }
                    ++its;
                    for (m = nn - 2; m >= l; m--) {
                        z = A_(m, m); r = x - z; s = y - z;
                        p = (r * s - w) / A_(m + 1, m) + A_(m, m + 1);
                        q = A_(m + 1, m + 1) - z - r - s;
                        r = A_(m + 2, m + 1);
                        s = std::fabs(p) + std::fabs(q) + std::fabs(r);
                        // A strict, unscaled lower bound rules out deflation.
                        // Leave the limiting case to the original ratio test.
                        if (m != l && s > 1e-100 && s < 1e100) {
                            double d = std::fabs(A_(m-1,m-1))+std::fabs(z)+std::fabs(A_(m+1,m+1));
                            if (std::fabs(A_(m,m-1))*(std::fabs(q)+std::fabs(r)) > 1e-13*s*(1+d))
                                continue;
                        }
                        p /= s; q /= s; r /= s;
                        if (m == l) break;
                        u = std::fabs(A_(m, m - 1)) * (std::fabs(q) + std::fabs(r));
                        v = std::fabs(p) * (std::fabs(A_(m - 1, m - 1)) + std::fabs(z) + std::fabs(A_(m + 1, m + 1)));
                        if (u + v == v) break;
                    }
                    for (int i = m + 2; i <= nn; i++) { A_(i, i - 2) = 0; if (i != m + 2) A_(i, i - 3) = 0; }
                    for (int k = m; k <= nn - 1; k++) {
                        if (k != m) {
                            p = A_(k, k - 1); q = A_(k + 1, k - 1); r = 0;
                            if (k != nn - 1) r = A_(k + 2, k - 1);
                            if ((x = std::fabs(p) + std::fabs(q) + std::fabs(r)) != 0) { p /= x; q /= x; r /= x; }
                        }
                        if ((s = sign_(std::sqrt(p * p + q * q + r * r), p)) != 0) {
                            if (k == m) { if (l != m) A_(k, k - 1) = -A_(k, k - 1); }
                            else A_(k, k - 1) = -s * x;
                            p += s; x = p / s; y = q / s; z = r / s; q /= p; r /= p;
                            // The next column only depends on rows k+1..k+3.
                            // Process the three-column bulge before its trailing
                            // updates, keeping each element's scalar ordering.
                            if (k < nn - 1) {
                                double* row0 = a + (k-1)*n;
                                double* row1 = row0+n;
                                double* row2 = row1+n;
                                for (int j=k-1; j<nn; ++j) {
                                    double z0=row0[j], z1=row1[j], z2=row2[j];
                                    double h=z0+q*z1+r*z2;
                                    row0[j]=z0-h*x; row1[j]=z1-h*y; row2[j]=z2-h*z;
                                }
                                #pragma GCC unroll 4
                                for (int i = std::min(nn,k+3); i >= l; --i) {
                                    double* col = a+(i-1)*n+(k-1);
                                    double h=x*col[0]+y*col[1]+z*col[2];
                                    col[0]-=h; col[1]-=h*q; col[2]-=h*r;
                                }
                            } else {
                                for (int j=k; j<=nn; ++j) {
                                    double h=A_(k,j)+q*A_(k+1,j);
                                    A_(k+1,j)-=h*y; A_(k,j)-=h*x;
                                }
                                for (int i=l; i<=nn; ++i) {
                                    double h=x*A_(i,k)+y*A_(i,k+1);
                                    A_(i,k+1)-=h*q; A_(i,k)-=h;
                                }
                            }
                        }
                    }
                }
            }
        } while (l < nn - 1);
    }
    return true;
}
bool hqr(double* a, int n, double* wr, double* wi) {
    if(n==16)return qr_sizes<16>(a,n,wr,wi);
    return qr_sizes<0>(a,n,wr,wi);
}
#undef A_

// LU with partial pivoting of a (n x n, destroyed), nb right-hand sides b (n x nb, overwritten by the solution).
// Returns min |pivot| / max |pivot| (0 if singular).
double lu_solve(double* a, int n, double* b, int nb) {
    double pmin = 1e300, pmax = 0;
    for (int k = 0; k < n; k++) {
        int piv = k; double big = std::fabs(a[k * n + k]);
        for (int i = k + 1; i < n; i++) if (std::fabs(a[i * n + k]) > big) { big = std::fabs(a[i * n + k]); piv = i; }
        if (big == 0) return 0;
        if (piv != k) {
            for (int j = 0; j < n; j++) std::swap(a[k * n + j], a[piv * n + j]);
            for (int j = 0; j < nb; j++) std::swap(b[k * nb + j], b[piv * nb + j]);
        }
        pmin = std::min(pmin, big); pmax = std::max(pmax, big);
        double d = 1 / a[k * n + k];
        for (int i = k + 1; i < n; i++) {
            double f = a[i * n + k] * d;
            if (f != 0) {
                for (int j = k + 1; j < n; j++) a[i * n + j] -= f * a[k * n + j];
                for (int j = 0; j < nb; j++) b[i * nb + j] -= f * b[k * nb + j];
            }
        }
    }
    for (int k = n - 1; k >= 0; k--) {
        double d = 1 / a[k * n + k];
        for (int j = 0; j < nb; j++) {
            double s = b[k * nb + j];
            for (int i = k + 1; i < n; i++) s -= a[k * n + i] * b[i * nb + j];
            b[k * nb + j] = s * d;
        }
    }
    return pmin / pmax;
}

// a^-1 b for nb right-hand sides and the 1-norm condition number of a.  b must have nb + n columns, the last n holding the
// identity on entry (they return a^-1).  The condition number decides which reference angle is used, as cond() does in
// ufca_ik.py (there in the 2-norm; the two differ by at most a factor n).
double solve_cond(double* a, int n, double* b, int nb) {
    double anorm = 0, inorm = 0; const int w = nb + n;
    for (int j = 0; j < n; j++) { double c = 0; for (int i = 0; i < n; i++) c += std::fabs(a[i * n + j]); anorm = std::max(anorm, c); }
    if (lu_solve(a, n, b, w) == 0) return 1e300;
    for (int j = 0; j < n; j++) { double c = 0; for (int i = 0; i < n; i++) c += std::fabs(b[i * w + nb + j]); inorm = std::max(inorm, c); }
    double c = anorm * inorm; return std::isfinite(c) ? c : 1e300;
}

// The eigenvalues of the real pencil A - lambda B of order n <= 16 by the QZ algorithm (Moler and Stewart), which transforms A
// and B by orthogonal matrices only and never forms B^-1 A:  lambda_i = (ar[i] + i ai[i]) / be[i].  A and B are destroyed.
// False if the iteration does not converge.  B must not be singular to working precision.
bool qz_eigvals(double* A, double* B, int n, double* ar, double* ai, double* be) {
    auto a = [&](int i, int j) -> double& { return A[i * n + j]; };
    auto b = [&](int i, int j) -> double& { return B[i * n + j]; };
    // v and beta of the reflection I - beta v v^T that maps x (m entries) to a multiple of the first unit vector; beta = 0 if x = 0
    auto reflect = [](const double* x, int m, double* v) {
        double s = 0; for (int i = 0; i < m; i++) s += x[i] * x[i];
        s = std::sqrt(s);
        if (s == 0) return 0.0;
        for (int i = 0; i < m; i++) v[i] = x[i];
        v[0] += x[0] >= 0 ? s : -s;
        double vv = 0; for (int i = 0; i < m; i++) vv += v[i] * v[i];
        return 2 / vv;
    };
    for (int k = 0; k < n - 1; k++) {                                          // B to upper triangular form
        double x[16], v[16];
        for (int i = k; i < n; i++) x[i - k] = b(i, k);
        const double beta = reflect(x, n - k, v);
        if (beta != 0) {
            for (int j = k; j < n; j++) { double d = 0; for (int i = k; i < n; i++) d += v[i - k] * b(i, j); d *= beta; for (int i = k; i < n; i++) b(i, j) -= d * v[i - k]; }
            for (int j = 0; j < n; j++) { double d = 0; for (int i = k; i < n; i++) d += v[i - k] * a(i, j); d *= beta; for (int i = k; i < n; i++) a(i, j) -= d * v[i - k]; }
        }
        for (int i = k + 1; i < n; i++) b(i, k) = 0;
    }
    for (int k = 0; k < n - 2; k++) for (int l = n - 1; l > k + 1; l--) {       // A to upper Hessenberg form, B stays triangular
        double x = a(l - 1, k), y = a(l, k);
        if (y != 0) {                                                          // rows l-1, l: A[l, k] becomes zero
            const double r = std::hypot(x, y), c = x / r, sn = y / r;
            for (int j = k; j < n; j++) { const double u = a(l - 1, j), w = a(l, j); a(l - 1, j) = c * u + sn * w; a(l, j) = c * w - sn * u; }
            for (int j = l - 1; j < n; j++) { const double u = b(l - 1, j), w = b(l, j); b(l - 1, j) = c * u + sn * w; b(l, j) = c * w - sn * u; }
            a(l, k) = 0;
        }
        x = b(l, l); y = b(l, l - 1);
        if (y != 0) {                                                          // columns l-1, l: B[l, l-1] becomes zero
            const double r = std::hypot(x, y), c = x / r, sn = y / r;
            for (int i = 0; i <= l; i++) { const double u = b(i, l - 1), w = b(i, l); b(i, l - 1) = c * u - sn * w; b(i, l) = sn * u + c * w; }
            for (int i = 0; i < n; i++) { const double u = a(i, l - 1), w = a(i, l); a(i, l - 1) = c * u - sn * w; a(i, l) = sn * u + c * w; }
            b(l, l - 1) = 0;
        }
    }
    // QZ steps with two shifts on the active block [l, en]: only that block is updated, which is enough for the eigenvalues
    const double EPS = std::numeric_limits<double>::epsilon();
    double epsa = 0, epsb = 0;
    for (int i = 0; i < n; i++) { double ra = 0, rb_ = 0; for (int j = 0; j < n; j++) { ra += std::fabs(a(i, j)); rb_ += std::fabs(b(i, j)); } epsa = std::max(epsa, ra); epsb = std::max(epsb, rb_); }
    epsa *= EPS; epsb *= EPS;
    auto safe = [&](double v) { return std::fabs(v) >= epsb ? v : (v >= 0 ? epsb : -epsb); };
    int en = n - 1, its = 0, total = 0;
    while (en >= 0) {
        int l = en;
        while (l > 0 && std::fabs(a(l, l - 1)) > epsa) l--;
        if (l > 0) a(l, l - 1) = 0;
        if (l >= en - 1) { en = l - 1; its = 0; continue; }                    // a block of order 1 or 2 has split off
        if (total == 30 * n) return false;
        its++; total++;
        const double b11 = safe(b(l, l)), b22 = safe(b(l + 1, l + 1)), b33 = safe(b(en - 1, en - 1)), b44 = safe(b(en, en));
        const double a11 = a(l, l) / b11, a12 = a(l, l + 1) / b22, a21 = a(l + 1, l) / b11, a22 = a(l + 1, l + 1) / b22;
        const double a33 = a(en - 1, en - 1) / b33, a34 = a(en - 1, en) / b44, a43 = a(en, en - 1) / b33, a44 = a(en, en) / b44;
        const double b12 = b(l, l + 1) / b22, b34 = b(en - 1, en) / b44;
        // the shifts are the eigenvalues of the trailing block of order 2 of A B^-1: their sum and their product
        double ssum = a33 + a44 - a43 * b34, sprod = a33 * a44 - a34 * a43;
        if (its % 10 == 0) {
            // exceptional shifts: a pair next to the last diagonal entry, at a distance of the size of the entries below the
            // diagonal, so that the progress made so far is kept
            const double e = std::fabs(a43) + std::fabs(a(en - 1, en - 2) / safe(b(en - 2, en - 2)));
            ssum = 2 * a44 + 1.5 * e; sprod = a44 * a44 + 1.5 * e * a44 + e * e;
        }
        // first column of (A B^-1 - s1)(A B^-1 - s2), divided by a21
        double x[3] = {(a11 * a11 - ssum * a11 + sprod) / a21 + a12 - a11 * b12, a11 + a22 - a21 * b12 - ssum, a(l + 2, l + 1) / b22};
        for (int k = l; k < en; k++) {
            const int m = std::min(3, en - k + 1), c0 = std::max(k - 1, l), r1 = std::min(k + 3, en) + 1;   // m rows and columns: 3, and 2 in the last step
            double v[3]; double beta = reflect(x, m, v);                       // rows k .. k+m-1: the entries below A[k, k-1] become zero
            if (beta != 0) {
                for (int j = c0; j <= en; j++) { double d = 0; for (int i = 0; i < m; i++) d += v[i] * a(k + i, j); d *= beta; for (int i = 0; i < m; i++) a(k + i, j) -= d * v[i]; }
                for (int j = k; j <= en; j++) { double d = 0; for (int i = 0; i < m; i++) d += v[i] * b(k + i, j); d *= beta; for (int i = 0; i < m; i++) b(k + i, j) -= d * v[i]; }
            }
            if (k > l) for (int i = 1; i < m; i++) a(k + i, k - 1) = 0;
            for (int j = m; j > 1; j--) {                                      // columns k .. k+j-1: B[k+j-1, k .. k+j-2] becomes zero
                double xr[3], vr[3];
                for (int i = 0; i < j; i++) xr[i] = b(k + j - 1, k + j - 1 - i);
                beta = reflect(xr, j, vr);
                if (beta != 0) {
                    for (int i = l; i < r1; i++) { double d = 0; for (int t = 0; t < j; t++) d += a(i, k + t) * vr[j - 1 - t]; d *= beta; for (int t = 0; t < j; t++) a(i, k + t) -= d * vr[j - 1 - t]; }
                    for (int i = l; i < k + j; i++) { double d = 0; for (int t = 0; t < j; t++) d += b(i, k + t) * vr[j - 1 - t]; d *= beta; for (int t = 0; t < j; t++) b(i, k + t) -= d * vr[j - 1 - t]; }
                }
                for (int t = 0; t < j - 1; t++) b(k + j - 1, k + t) = 0;
            }
            for (int i = 0; i < 3 && k + 1 + i <= en; i++) x[i] = a(k + 1 + i, k);
        }
    }
    for (int i = 0; i < n;) {                                                  // the eigenvalues of the diagonal blocks of order 1 and 2
        if (i == n - 1 || a(i + 1, i) == 0) { ar[i] = a(i, i); ai[i] = 0; be[i] = b(i, i); i++; continue; }
        const double p2 = b(i, i) * b(i + 1, i + 1);                           // p2 lambda^2 + p1 lambda + p0 = 0
        const double p1 = -(a(i, i) * b(i + 1, i + 1) + a(i + 1, i + 1) * b(i, i) - a(i + 1, i) * b(i, i + 1));
        const double p0 = a(i, i) * a(i + 1, i + 1) - a(i, i + 1) * a(i + 1, i);
        const double disc = p1 * p1 - 4 * p2 * p0;
        if (disc >= 0) {                                                       // two real eigenvalues, q / p2 and p0 / q
            const double q = -0.5 * (p1 + (p1 >= 0 ? std::sqrt(disc) : -std::sqrt(disc)));
            ar[i] = q; be[i] = p2; ai[i] = ai[i + 1] = 0;
            if (q != 0) { ar[i + 1] = p0; be[i + 1] = q; } else { ar[i + 1] = 0; be[i + 1] = 1; }
        } else {
            ar[i] = ar[i + 1] = -0.5 * p1; ai[i] = 0.5 * std::sqrt(-disc); ai[i + 1] = -ai[i]; be[i] = be[i + 1] = p2;
        }
        i += 2;
    }
    return true;
}

// Jacobi eigen-decomposition of a symmetric 3x3: eigenvalues ascending in w, eigenvectors in the columns of V
void eig3(const double* S, double* w, double* V) {
    double a[9]; std::memcpy(a, S, sizeof a);
    double v[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int sweep = 0; sweep < 30; sweep++) {
        double off = std::fabs(a[1]) + std::fabs(a[2]) + std::fabs(a[5]);
        if (off < 1e-300 || off < 1e-17 * (std::fabs(a[0]) + std::fabs(a[4]) + std::fabs(a[8]))) break;
        for (int p = 0; p < 2; p++) for (int q = p + 1; q < 3; q++) {
            double apq = a[p * 3 + q];
            if (apq == 0) continue;
            double th = (a[q * 3 + q] - a[p * 3 + p]) / (2 * apq);
            double t = sign_(1.0, th) / (std::fabs(th) + std::sqrt(th * th + 1)), c = 1 / std::sqrt(t * t + 1), s = t * c;
            for (int k = 0; k < 3; k++) { double x = a[k * 3 + p], y = a[k * 3 + q]; a[k * 3 + p] = c * x - s * y; a[k * 3 + q] = s * x + c * y; }
            for (int k = 0; k < 3; k++) { double x = a[p * 3 + k], y = a[q * 3 + k]; a[p * 3 + k] = c * x - s * y; a[q * 3 + k] = s * x + c * y; }
            for (int k = 0; k < 3; k++) { double x = v[k * 3 + p], y = v[k * 3 + q]; v[k * 3 + p] = c * x - s * y; v[k * 3 + q] = s * x + c * y; }
        }
    }
    int idx[3] = {0, 1, 2}; double d[3] = {a[0], a[4], a[8]};
    std::sort(idx, idx + 3, [&](int i, int j) { return d[i] < d[j]; });
    for (int k = 0; k < 3; k++) { w[k] = d[idx[k]]; for (int i = 0; i < 3; i++) V[i * 3 + k] = v[i * 3 + idx[k]]; }
}

// real angles t with det(K0 + Kc cos t + Ks sin t) = 0, n x n (n <= 12).  t = delta + phi, mu = cot(phi / 2):
// (K0 + Kc') mu^2 + 2 Ks' mu + (K0 - Kc') = 0  ->  real eigenvalues of the 2n x 2n companion matrix.
int mobius_roots(const double* K0, const double* Kc, const double* Ks, int n, double* th, bool* regular, double* cond = nullptr) {
    double Q0[144], X[12 * 36], bX[12 * 24]; double best = 1e300, bd = 0; const int w = 3 * n;
    for (int t = 0; t < 4; t++) {
        double cd = std::cos(DELTAS[t]), sd = std::sin(DELTAS[t]);
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
            double kc = Kc[i * n + j] * cd + Ks[i * n + j] * sd, ks = Ks[i * n + j] * cd - Kc[i * n + j] * sd, k0 = K0[i * n + j];
            Q0[i * n + j] = k0 + kc; X[i * w + j] = k0 - kc; X[i * w + n + j] = 2 * ks; X[i * w + 2 * n + j] = i == j ? 1.0 : 0.0;
        }
        double cnd = solve_cond(Q0, n, X, 2 * n);
        if (cnd < best) { best = cnd; bd = DELTAS[t]; for (int i = 0; i < n; i++) std::memcpy(bX + i * 2 * n, X + i * w, sizeof(double) * 2 * n); }
        if (cnd < 1e7) break;
    }
    *regular = best <= 1e13;
    if (cond) *cond = best;
    if (!*regular) return 0;
    int N = 2 * n; double C[576], wr[24], wi[24];
    std::memset(C, 0, sizeof(double) * N * N);
    for (int i = 0; i < n; i++) {
        C[i * N + n + i] = 1;
        for (int j = 0; j < N; j++) C[(n + i) * N + j] = -bX[i * N + j];
    }
    balanc(C, N); elmhes(C, N);
    if (!hqr(C, N, wr, wi)) { *regular = false; return 0; }
    int k = 0;
    for (int i = 0; i < N; i++)
        if (std::fabs(wi[i]) <= ROOT_TOL * (1 + wr[i] * wr[i]) / 2) th[k++] = wrap(bd + 2 * std::atan2(1.0, wr[i]));
    return k;
}

// Householder QR with column pivoting of Q (14 x 8, row-major, destroyed); the reflectors are applied to L (14 x nc).
// Returns the rank; rows rank .. 13 of L are then the combinations free of the eliminated products.
int null_apply(double* Q, double* L, int nc) {
    const int m = 14, n = 8; int rank = 0; double r00 = 0;
    for (int k = 0; k < n; k++) {
        int piv = k; double big = -1;
        for (int j = k; j < n; j++) { double s = 0; for (int i = k; i < m; i++) s += Q[i * n + j] * Q[i * n + j]; if (s > big) { big = s; piv = j; } }
        if (piv != k) for (int i = 0; i < m; i++) std::swap(Q[i * n + k], Q[i * n + piv]);
        double nrm = std::sqrt(big);
        if (k == 0) r00 = nrm;
        if (nrm <= 1e-9 * r00 || nrm == 0) break;
        rank++;
        double v[14], alpha = Q[k * n + k] >= 0 ? -nrm : nrm;
        for (int i = k; i < m; i++) v[i] = Q[i * n + k];
        v[k] -= alpha;
        double vv = 0; for (int i = k; i < m; i++) vv += v[i] * v[i];
        if (vv == 0) continue;
        double beta = 2 / vv;
        for (int j = k; j < n; j++) { double s = 0; for (int i = k; i < m; i++) s += v[i] * Q[i * n + j]; s *= beta; for (int i = k; i < m; i++) Q[i * n + j] -= s * v[i]; }
        for (int j = 0; j < nc; j++) { double s = 0; for (int i = k; i < m; i++) s += v[i] * L[i * nc + j]; s *= beta; for (int i = k; i < m; i++) L[i * nc + j] -= s * v[i]; }
    }
    return rank;
}

struct Work { double R[MAXR * 27]; int n; double W[16]; int path; };

// The loop Rz(q1) F1 ... Rz(q6) F6 (T^-1 B) = I started at joint k + 1: link transforms G[0..5] of a chain of the same form
// whose joints 3, 4, 5 are the kept joints (original joints k+3, k+4, k+5, cyclically).  The target sits in G[5 - k].
struct Chain { double G[6][16], Gi[6][16]; double g[6][8]; int k; };
void make_chain(const Robot& rb, int k, const double* T, Chain& ch) {
    ch.k = k;
    for (int i = 0; i < 6; i++) {
        int j = k + i;
        if (j == 5) { double Ti[16], t[16]; inv_rigid(T, Ti); mul44(rb.F[5], Ti, t); mul44(t, rb.B, ch.G[i]); inv_rigid(ch.G[i], ch.Gi[i]); dq_from44(ch.G[i], ch.g[i]); }
        else { j = j < 5 ? j : j - 6; std::memcpy(ch.G[i], rb.F[j], sizeof ch.G[i]); std::memcpy(ch.Gi[i], rb.Fi[j], sizeof ch.Gi[i]); std::memcpy(ch.g[i], rb.gF[j], sizeof ch.g[i]); }
    }
}

// values on the 3 x 3 x 3 grid -> coefficients of (1, cos, sin)^3, one axis at a time
void dft3(const Robot& rb, const double (*V)[14], double* L) {
    double t1[27][14], t2[27][14];
    for (int x = 0; x < 3; x++) for (int b = 0; b < 3; b++) for (int c = 0; c < 3; c++) for (int k = 0; k < 14; k++)
        t1[x * 9 + b * 3 + c][k] = rb.D3[x * 3] * V[b * 3 + c][k] + rb.D3[x * 3 + 1] * V[9 + b * 3 + c][k] + rb.D3[x * 3 + 2] * V[18 + b * 3 + c][k];
    for (int x = 0; x < 3; x++) for (int y = 0; y < 3; y++) for (int c = 0; c < 3; c++) for (int k = 0; k < 14; k++)
        t2[x * 9 + y * 3 + c][k] = rb.D3[y * 3] * t1[x * 9 + c][k] + rb.D3[y * 3 + 1] * t1[x * 9 + 3 + c][k] + rb.D3[y * 3 + 2] * t1[x * 9 + 6 + c][k];
    for (int x = 0; x < 3; x++) for (int y = 0; y < 3; y++) for (int z = 0; z < 3; z++) for (int k = 0; k < 14; k++)
        L[(x * 9 + y * 3 + z) * 14 + k] = rb.D3[z * 3] * t2[x * 9 + y * 3][k] + rb.D3[z * 3 + 1] * t2[x * 9 + y * 3 + 1][k] + rb.D3[z * 3 + 2] * t2[x * 9 + y * 3 + 2][k];
}
void left_A(const Robot& rb, const double (*G)[16], double* L) {             // Rz(q3) G3 Rz(q4) G4 Rz(q5) G5
    double V[27][14], X[16], t[16], Y[3][16];
    for (int c = 0; c < 3; c++) rz_left(rb.CG[c], rb.SG[c], G[4], Y[c]);
    for (int b = 0; b < 3; b++) for (int c = 0; c < 3; c++) {
        mul44(G[3], Y[c], t); rz_left(rb.CG[b], rb.SG[b], t, X); mul44(G[2], X, t);
        for (int a = 0; a < 3; a++) { rz_left(rb.CG[a], rb.SG[a], t, X); q14(X, V[a * 9 + b * 3 + c]); }
    }
    dft3(rb, V, L);
}
void left_B(const Robot& rb, const double (*Gi)[16], double* L) {            // Rz(-q5) G4^-1 Rz(-q4) G3^-1 Rz(-q3) G2^-1
    double V[27][14], X[16], t[16], Y[3][16];
    for (int a = 0; a < 3; a++) rz_left(rb.CG[a], -rb.SG[a], Gi[1], Y[a]);
    for (int b = 0; b < 3; b++) for (int a = 0; a < 3; a++) {
        mul44(Gi[2], Y[a], t); rz_left(rb.CG[b], -rb.SG[b], t, X); mul44(Gi[3], X, t);
        for (int c = 0; c < 3; c++) { rz_left(rb.CG[c], -rb.SG[c], t, X); q14(X, V[a * 9 + b * 3 + c]); }
    }
    dft3(rb, V, L);
}

// The equations by the two write-ups A and B (about twelve rows of rank 8, six or more from each write-up).  The reduction to a
// quadratic or quartic and the curve search read this form.  The left sides are computed here, nothing is stored for them.
void equations_routes(const Robot& rb, const Chain& ch, Work& wk) {
    const double* W = ch.Gi[5]; const double* Wi = ch.G[5]; double tmp[16], P[3][16], X[16], Y[9][14], Lt[27 * 14];
    std::memcpy(wk.W, W, sizeof wk.W);
    wk.n = 0;
    for (int route = 0; route < 2; route++) {
        for (int a = 0; a < 3; a++) {
            if (route == 0) { rz_left(rb.CG[a], -rb.SG[a], W, tmp); mul44(ch.Gi[0], tmp, P[a]); }          // G1^-1 Rz(-q1) W
            else { rz_left(rb.CG[a], rb.SG[a], ch.G[0], tmp); mul44(Wi, tmp, P[a]); }                       // W^-1 Rz(q1) G1
        }
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) {
            if (route == 0) { rz_left(rb.CG[b], -rb.SG[b], P[a], tmp); mul44(ch.Gi[1], tmp, X); }           // G2^-1 Rz(-q2) ...
            else { rz_left(rb.CG[b], rb.SG[b], P[a], tmp); mul44(ch.G[4], tmp, X); }                        // G5 Rz(q6) ...
            q14(X, Y[a * 3 + b]);
        }
        double c[9][14];                                                       // c[x*3 + y][k]
        for (int x = 0; x < 3; x++) for (int y = 0; y < 3; y++) for (int k = 0; k < 14; k++) {
            double s = 0;
            for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) s += rb.D3[x * 3 + a] * rb.D3[y * 3 + b] * Y[a * 3 + b][k];
            c[x * 3 + y][k] = s;
        }
        if (route == 0) left_A(rb, ch.G, Lt); else left_B(rb, ch.Gi, Lt);
        const double* Ls = Lt;
        double Q8[14 * 8], L[14 * 27];
        for (int k = 0; k < 14; k++) {
            for (int j = 0; j < 8; j++) Q8[k * 8 + j] = c[j + 1][k];
            for (int j = 0; j < 27; j++) L[k * 27 + j] = Ls[j * 14 + k];
            L[k * 27] -= c[0][k];
        }
        int r = null_apply(Q8, L, 27); double mx = 0;
        for (int i = r; i < 14; i++) for (int j = 0; j < 27; j++) mx = std::max(mx, std::fabs(L[i * 27 + j]));
        if (mx == 0) mx = 1;
        for (int i = r; i < 14 && wk.n < MAXR; i++, wk.n++) for (int j = 0; j < 27; j++) wk.R[wk.n * 27 + j] = L[i * 27 + j] / mx;
    }
}

// step 1: the equations R[row][a3*9 + a4*3 + a5] of the chain, written directly from the loop in dual quaternions.
// With the kept joints 3, 4, 5 on the left,   z3 g3 z4 g4 z5 = lambda g2* z2* g1* z1* g6* z6* g5*,   z = cos(q/2) + sin(q/2) k.
// Left = L t, t = u3 x u4 x u5; right = Rm s, s = u2 x u1 x u6 (u = (cos(q/2), sin(q/2)); L, Rm are 8 x 8).  The kept joints
// solve the loop exactly when  y = Rm^-1 L t  is a product of three 2-vectors, i.e. when the 2 x 2 minors of the three
// flattenings of the 2 x 2 x 2 array y vanish.  Nine minors span them all (one combination is identically zero, so the rank
// is 8).  A minor y_a y_b - y_c y_d is of degree 2 in every u, hence linear in (1, cos q, sin q) of every kept joint.
void equations(const Chain& ch, Work& wk) {
    std::memcpy(wk.W, ch.Gi[5], sizeof wk.W);
    const double* g1 = ch.g[0]; const double* g2 = ch.g[1]; const double* g3 = ch.g[2];
    const double* g4 = ch.g[3]; const double* g5 = ch.g[4]; const double* g6 = ch.g[5];
    double A[8][16];                                                           // [Rm | L], rows = the 8 components
    {   // L: column 4a + 2b + c = e_a g3 e_b g4 e_c, e = 1 or k
        double v[2][8], u[8], m[8], km[8];
        std::memcpy(v[0], g4, sizeof v[0]); dq_kright(g4, 1, v[1]);
        for (int b = 0; b < 2; b++) for (int c = 0; c < 2; c++) {
            if (b) dq_kleft(v[c], 1, u); else std::memcpy(u, v[c], sizeof u);
            dqmul(g3, u, m); dq_kleft(m, 1, km);
            for (int i = 0; i < 8; i++) { A[i][8 + 2 * b + c] = m[i]; A[i][8 + 4 + 2 * b + c] = km[i]; }
        }
        // Rm: column 4d + 2e + f = g2* e'_d g1* e'_e g6* e'_f g5*, e' = 1 or -k
        double c1[8], c2[8], c5[8], c6[8], p[8], q[2][8], r[8], sv[8], col[8], a2[2][8];
        dq_conj(g1, c1); dq_conj(g2, c2); dq_conj(g5, c5); dq_conj(g6, c6);
        std::memcpy(a2[0], c2, sizeof a2[0]); dq_kright(c2, -1, a2[1]);        // g2*, g2* (-k)
        dqmul(c6, c5, q[0]); dq_kleft(c5, -1, p); dqmul(c6, p, q[1]);
        for (int e = 0; e < 2; e++) for (int f = 0; f < 2; f++) {
            if (e) dq_kleft(q[f], -1, r); else std::memcpy(r, q[f], sizeof r);
            dqmul(c1, r, sv);
            for (int d = 0; d < 2; d++) {
                dqmul(a2[d], sv, col);
                for (int i = 0; i < 8; i++) A[i][4 * d + 2 * e + f] = col[i];
            }
        }
    }
    // Y = Rm^-1 L by elimination with row pivoting; Y[a][j] = A[a][8 + j] afterwards
    double amax = 0;
    for (int r = 0; r < 8; r++) for (int c = 0; c < 8; c++) amax = std::max(amax, std::fabs(A[r][c]));
    for (int c = 0; c < 8; c++) {
        int p = c; for (int r = c + 1; r < 8; r++) if (std::fabs(A[r][c]) > std::fabs(A[p][c])) p = r;
        if (p != c) for (int j = c; j < 16; j++) std::swap(A[p][j], A[c][j]);
        if (!(std::fabs(A[c][c]) > 1e-10 * amax)) { wk.n = 0; return; }       // the three eliminated joints are a special group
        const double inv = 1 / A[c][c];
        for (int j = c + 1; j < 16; j++) A[c][j] *= inv;
        for (int r = 0; r < 8; r++) if (r != c) { const double f = A[r][c]; if (f != 0) for (int j = c + 1; j < 16; j++) A[r][j] -= f * A[c][j]; }
    }
    // the sixteen products y_a y_b that the nine minors use, in the (1, cos, sin)^3 form (times 8)
    static const unsigned char PA[16] = {0, 1, 0, 2, 0, 3, 1, 2, 1, 3, 2, 3, 0, 1, 4, 5}, PB[16] = {5, 4, 6, 4, 7, 4, 6, 5, 7, 5, 7, 6, 3, 2, 7, 6};
    static const unsigned char MP[9] = {0, 2, 4, 6, 8, 10, 12, 4, 14}, MN[9] = {1, 3, 5, 7, 9, 11, 13, 7, 15};
    double F[16][27];
    for (int n = 0; n < 16; n++) {
        const double* a = A[PA[n]] + 8; const double* b = A[PB[n]] + 8; double O[8][8], P1[4][4][3], P2[2][2][9];
        for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) O[i][j] = a[i] * b[j];
        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) {                 // joint 5: the last bit
            const double o00 = O[2 * i][2 * j], o01 = O[2 * i][2 * j + 1], o10 = O[2 * i + 1][2 * j], o11 = O[2 * i + 1][2 * j + 1];
            P1[i][j][0] = o00 + o11; P1[i][j][1] = o00 - o11; P1[i][j][2] = o01 + o10;
        }
        for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) for (int z = 0; z < 3; z++) {   // joint 4
            const double o00 = P1[2 * i][2 * j][z], o01 = P1[2 * i][2 * j + 1][z], o10 = P1[2 * i + 1][2 * j][z], o11 = P1[2 * i + 1][2 * j + 1][z];
            P2[i][j][z] = o00 + o11; P2[i][j][3 + z] = o00 - o11; P2[i][j][6 + z] = o01 + o10;
        }
        for (int yz = 0; yz < 9; yz++) {                                          // joint 3
            const double o00 = P2[0][0][yz], o01 = P2[0][1][yz], o10 = P2[1][0][yz], o11 = P2[1][1][yz];
            F[n][yz] = o00 + o11; F[n][9 + yz] = o00 - o11; F[n][18 + yz] = o01 + o10;
        }
    }
    double mx = 0;
    for (int e = 0; e < 9; e++) for (int j = 0; j < 27; j++) { const double v = F[MP[e]][j] - F[MN[e]][j]; wk.R[e * 27 + j] = v; mx = std::max(mx, std::fabs(v)); }
    if (mx == 0) mx = 1;
    for (int j = 0; j < 9 * 27; j++) wk.R[j] /= mx;
    wk.n = 9;
}

// The class of a target: the axis of joint 6, which the target fixes, against the axis of joint 1.  0: skew, 1: the axes meet,
// 2: parallel, 3: on one line.  Whether the equations reduce to a quadratic or quartic depends on the arm and on this class.
// mu (may be null): the mutual moment of the two axes, distance times the sine of their angle (lengths in units of the arm).
inline int target_class(const Robot& rb, const double* T, double* mu = nullptr) {
    double Ti[16], t[16], G[16]; inv_rigid(T, Ti); mul44(rb.F[5], Ti, t); mul44(t, rb.B, G);     // from the frame of joint 6 to that of joint 1
    const double cx = -G[6], cy = G[2], c2 = cx * cx + cy * cy;                                   // z x (axis of joint 1 seen from joint 6)
    if (mu) *mu = 0;
    if (c2 < 1e-18) return G[3] * G[3] + G[7] * G[7] < 1e-18 ? 3 : 2;
    const double d = cx * G[3] + cy * G[7], len = std::sqrt(G[3] * G[3] + G[7] * G[7] + G[11] * G[11]);
    if (mu) *mu = std::fabs(d);
    return std::fabs(d) < 1e-9 * std::max(1.0, len) ? 1 : 0;
}

thread_local bool t_routes = false;                // true while a curve query runs: it reads the equations of the two write-ups
// The equations of a set: written directly from the loop; by the two write-ups if the three eliminated joints are a special
// group, for which the direct form does not exist.
inline void build_equations(const Robot& rb, const Chain& ch, Work& wk) {
    if (t_routes) { equations_routes(rb, ch, wk); return; }
    equations(ch, wk);
    if (wk.n == 0) equations_routes(rb, ch, wk);
}

// step 2: the hidden angle q4
int roots_q4(const Robot& rb, const Work& wk, double* th, bool* regular, double* cond = nullptr) {
    int n = wk.n, m2 = 2 * n; double S[3][144];
    for (int b = 0; b < 3; b++) {
        double M[2 * MAXR * 12];
        for (int r = 0; r < n; r++) for (int g = 0; g < 3; g++) {
            double a0 = wk.R[r * 27 + b * 3 + g], a1 = wk.R[r * 27 + 9 + b * 3 + g], a2 = wk.R[r * 27 + 18 + b * 3 + g];
            double* c = M + r * 12; double* s = M + (n + r) * 12;
            c[g] = a0 + 0.5 * a1; c[3 + g] = 0.5 * a2; c[6 + g] = 0.5 * a1; c[9 + g] = 0.5 * a2;          // times cos(q3/2)
            s[g] = 0.5 * a2; s[3 + g] = a0 - 0.5 * a1; s[6 + g] = -0.5 * a2; s[9 + g] = 0.5 * a1;         // times sin(q3/2)
        }
        for (int i = 0; i < 12; i++) for (int j = 0; j < 12; j++) {
            double acc = 0; const double* g = rb.G + i * 2 * MAXR;
            for (int k = 0; k < m2; k++) acc += g[k] * M[k * 12 + j];
            S[b][i * 12 + j] = acc;
        }
    }
    int k = mobius_roots(S[0], S[1], S[2], 12, th, regular, cond);
    std::sort(th, th + k);
    int u = 0;
    for (int i = 0; i < k; i++) if (u == 0 || th[i] - th[u - 1] > 1e-9) th[u++] = th[i];
    return u;
}

// step 2, main path: 8 orthonormal combinations of the equations times the FOUR multipliers {cos, sin}(q3/2) x {cos, sin}(q5/2)
// are linear in 16 unknowns {C1, S1, C3, S3}(q3) x {C1, S1, C3, S3}(q5):  M(q4) = M0 + Mc cos q4 + Ms sin q4, 32 x 16.
// Projected on the left null space of M(q*), S(q4) = N*^T M(q4) is 16 x 16 and vanishes at q*:
//   S = 2 sin(psi) (cos(psi) R' - sin(psi) P),  psi = (q4 - q*) / 2,
// so the roots are the real eigenvalues tan(psi) of the 16 x 16 pencil (R', P): no root is added by the construction.
const double PCd[3][4] = {{1, 0, 0, 0}, {0.5, 0, 0.5, 0}, {0, 0.5, 0, 0.5}}, PSd[3][4] = {{0, 1, 0, 0}, {0, -0.5, 0, 0.5}, {0.5, 0, -0.5, 0}};
// m orthonormal rows E (m x 27) that span the n rows of R (27 entries each): Gram-Schmidt with the largest remaining row first,
// each new row orthogonalized twice.  False if the rows of R span fewer than m dimensions.
bool row_basis(const double* R, int n, double* E, int m = 8) {
    double A[MAXR * 27], top = 0;
    std::memcpy(A, R, sizeof(double) * n * 27);
    for (int e = 0; e < m; e++) {
        int piv = 0; double big = -1;
        for (int i = 0; i < n; i++) { double s = 0; const double* r = A + i * 27; for (int j = 0; j < 27; j++) s += r[j] * r[j]; if (s > big) { big = s; piv = i; } }
        if (e == 0) top = big;
        if (!(big > 1e-20 * top)) return false;
        double* v = E + e * 27; const double inv = 1 / std::sqrt(big); double s = 0;
        for (int j = 0; j < 27; j++) v[j] = A[piv * 27 + j] * inv;
        for (int f = 0; f < e; f++) { const double* u = E + f * 27; double d = 0; for (int j = 0; j < 27; j++) d += u[j] * v[j]; for (int j = 0; j < 27; j++) v[j] -= d * u[j]; }
        for (int j = 0; j < 27; j++) s += v[j] * v[j];
        s = 1 / std::sqrt(s);
        for (int j = 0; j < 27; j++) v[j] *= s;
        for (int i = 0; i < n; i++) { double* r = A + i * 27; double d = 0; for (int j = 0; j < 27; j++) d += r[j] * v[j]; for (int j = 0; j < 27; j++) r[j] -= d * v[j]; }
    }
    return true;
}

// Match all 16 roots, including multiplicities and complex conjugates.
// Use twice the chordal distance in the half-angle chart. The old and
// new solutions must agree to within the narrower QZ error allowance.
// Even the pair outside the real band must be separated from its edge
// in both estimates. Keep both centres inside the enlarged real arcs.
int match_pencil(double* R, double* P, const double* x, const double* y,
                 int real_count, double phase, double width, RootSpectrum& result, double* gap=nullptr) {
    double a[16],b[16],c[16];
    if (!qz_eigvals(R,P,16,a,b,c)) return 0;
    unsigned edge[16]={};
    int owner[16], kept=0;
    std::fill_n(owner,16,-1);
    for (int i=0;i<16;++i) {
        const double scale=a[i]*a[i]+b[i]*b[i]+c[i]*c[i];
        if (!(scale>0 && std::isfinite(scale))) return 0;
        const double height=2*std::abs(b[i]*c[i])/scale;
        const bool real=height<=ROOT_TOL;
        if (real) result.put(kept++,a[i],b[i],c[i],phase,2*width);
        else if (!(height>ROOT_TOL+2*width)) return 0;
        else if (gap) *gap=std::min(*gap,height);
        for (int j=0;j<16;++j) {
            const double norm=1+x[j]*x[j]+y[j]*y[j];
            const double dx=a[i]-x[j]*c[i],dy=b[i]-y[j]*c[i];
            const double h=2*std::abs(y[j])/norm;
            if (!(real ? h<=ROOT_TOL : h>ROOT_TOL+2*width)) continue;
            if (!real && gap) *gap=std::min(*gap,h);
            const double bound=width*width*scale*norm;
            if (!(std::isfinite(norm) && std::isfinite(bound))) return 0;
            if (4*(dx*dx+dy*dy)<=bound) edge[i]|=1u<<j;
        }
        unsigned seen=0;
        if (!RootSpectrum::augment(i,edge,owner,seen))return 0;
    }
    return kept==real_count ? kept : 0;
}

// Require disjoint real slots in both spectra. Widen the QZ allowance
// by the largest mismatch observed after polishing, including the drift
// in roots with weak geometry. A non-real pair inside that wider band
// invalidates this independent check.
inline bool real_slots_disjoint(const RootSpectrum& s,int n) {
    double a[16];
    for(int i=0;i<n;i++) {
        if(s.wi[i]!=0 || (s.wb[i]==0 && s.wr[i]==0))return false;
        a[i]=wrap(s.offset+2*std::atan2(s.wr[i],s.wb[i]));
        for(int j=0;j<i;j++)
            if(!(std::abs(wrap(a[i]-a[j]))>2*ROOT_TOL))return false;
    }
    return true;
}
inline bool verify_real_rows(const double* q,int n,int axis,const RootSpectrum& raw,
                             const RootSpectrum& tight,double gap,const double* rad=nullptr) {
    double allowance=tight.slack;
    for(const RootSpectrum* s : {&raw,&tight}) {
        unsigned used=0;
        double centre[16];
        for(int i=0;i<n;i++) {
            if (s->wi[i]!=0 || (s->wb[i]==0 && s->wr[i]==0)) return false;
            centre[i]=wrap(s->offset+2*std::atan2(s->wr[i],s->wb[i]));
            int slot=-1;
            for(int k=0;k<n;k++){
                const double err=std::abs(wrap(centre[i]-q[6*k+axis]));
                if (err<ROOT_TOL && err<=raw.slack){
                    if(slot!=-1 || (used&(1u<<k)))return false;
                    slot=k;
                    allowance=std::max(allowance,err+tight.slack+(rad?rad[k]:0.));
                }
            }
            if(slot<0)return false;
            used|=1u<<slot;
        }
        for(int i=0;i<n;i++) for(int j=0;j<i;j++)
            if(!(std::abs(wrap(centre[i]-centre[j]))>2*ROOT_TOL))return false;
    }
    return allowance<ROOT_TOL && gap>ROOT_TOL+2*allowance;
}

// nreal (may be null): the number of eigenvalues that count as real, with multiplicity (roots closer than 1e-9 are returned once).
// It is -1 if a complex eigenvalue lies so close to the real band that it may be a real one: the triple is then not certified.
#if defined(__GNUC__) && defined(__x86_64__) && !defined(UFCA_NO_AVX2)
// Update independent columns in parallel. Keep the reduction order over
// rows and the original placements of beta to preserve the scalar result.
template<int N>
__attribute__((target("avx2"),always_inline))
inline void panel_step(double* __restrict__ A, const double* __restrict__ v, double beta, int k) {
    constexpr int W=N/4;
    __m256d sum[W]{};
    for(int i=k;i<32;++i){
        const __m256d a=_mm256_set1_pd(v[i]);
        for(int j=0;j<W;++j)
            sum[j]=_mm256_add_pd(sum[j],_mm256_mul_pd(a,_mm256_loadu_pd(A+i*N+j*4)));
    }
    if constexpr(N==16)
        for(int j=0;j<W;++j) sum[j]=_mm256_mul_pd(sum[j],_mm256_set1_pd(beta));
    for(int i=k;i<32;++i){
        const __m256d a=_mm256_set1_pd(N==16?v[i]:v[i]*beta);
        for(int j=0;j<W;++j){
            double* b=A+i*N+j*4;
            _mm256_storeu_pd(b,_mm256_sub_pd(_mm256_loadu_pd(b),_mm256_mul_pd(a,sum[j])));
        }
    }
}
__attribute__((target("avx2"),noinline))
void qr_panel_16(double* __restrict__ A,double* __restrict__ C,double& dmin,double& dmax){
        for (int k = 0; k < 16; k++) {                                         // Householder QR of A, applied to C
            double nrm = 0; for (int i = k; i < 32; i++) nrm += A[i * 16 + k] * A[i * 16 + k];
            nrm = std::sqrt(nrm); dmin = std::min(dmin, nrm); dmax = std::max(dmax, nrm);
            if (nrm == 0) { dmin = 0; break; }
            double v[32], alpha = A[k * 16 + k] >= 0 ? -nrm : nrm;
            for (int i = k; i < 32; i++) v[i] = A[i * 16 + k];
            v[k] -= alpha; double vv = 0; for (int i = k; i < 32; i++) vv += v[i] * v[i];
            double beta = 2 / vv;
            panel_step<16>(A,v,beta,k);
            panel_step<32>(C,v,beta,k);
            A[k*16+k]=alpha;
        }
}
__attribute__((target("avx2"),always_inline))
inline double lu16(double* __restrict__ a, double* __restrict__ b) {
    constexpr int n=16,nb=32;
    double pmin = 1e300, pmax = 0;
    for (int k = 0; k < n; k++) {
        int piv = k; double big = std::fabs(a[k * n + k]);
        for (int i = k + 1; i < n; i++) if (std::fabs(a[i * n + k]) > big) { big = std::fabs(a[i * n + k]); piv = i; }
        if (big == 0) return 0;
        if (piv != k) {
            for (int j = 0; j < n; j++) std::swap(a[k * n + j], a[piv * n + j]);
            for (int j = 0; j < nb; j++) std::swap(b[k * nb + j], b[piv * nb + j]);
        }
        pmin = std::min(pmin, big); pmax = std::max(pmax, big);
        double d = 1 / a[k * n + k];
        for (int i = k + 1; i < n; i++) {
            double f = a[i * n + k] * d;
            if (f != 0) {
                for (int j = k + 1; j < n; j++) a[i * n + j] -= f * a[k * n + j];
                for (int j = 0; j < nb; j++) b[i * nb + j] -= f * b[k * nb + j];
            }
        }
    }
    for (int k = n - 1; k >= 0; k--) {
        double d = 1 / a[k * n + k];
        for(int j=0;j<nb;j+=8){
            __m256d lo=_mm256_loadu_pd(b+k*nb+j);
            __m256d hi=_mm256_loadu_pd(b+k*nb+j+4);
            for(int i=k+1;i<n;++i){
                __m256d c=_mm256_set1_pd(a[k*n+i]);
                lo=_mm256_sub_pd(lo,_mm256_mul_pd(c,_mm256_loadu_pd(b+i*nb+j)));
                hi=_mm256_sub_pd(hi,_mm256_mul_pd(c,_mm256_loadu_pd(b+i*nb+j+4)));
            }
            _mm256_storeu_pd(b+k*nb+j,_mm256_mul_pd(lo,_mm256_set1_pd(d)));
            _mm256_storeu_pd(b+k*nb+j+4,_mm256_mul_pd(hi,_mm256_set1_pd(d)));
        }
    }
    return pmin / pmax;
}

__attribute__((target("avx2"),noinline))
double solve_cond16(double* __restrict__ a,double* __restrict__ b) {
    constexpr int n=16,nb=16;
    double anorm = 0, inorm = 0; const int w = nb + n;
    for (int j = 0; j < n; j++) { double c = 0; for (int i = 0; i < n; i++) c += std::fabs(a[i * n + j]); anorm = std::max(anorm, c); }
    if (lu16(a,b) == 0) return 1e300;
    for (int j = 0; j < n; j++) { double c = 0; for (int i = 0; i < n; i++) c += std::fabs(b[i * w + nb + j]); inorm = std::max(inorm, c); }
    double c = anorm * inorm; return std::isfinite(c) ? c : 1e300;
}

#endif
int roots_q4_16(const Work& wk, double* th, bool* regular, int* nreal = nullptr, RootSpectrum* spectrum = nullptr,
                RootSpectrum* tighter = nullptr, int* tight_n = nullptr, double* gap=nullptr,int* warning=nullptr,int avoid=-1) {
    const int n = wk.n; double R8[8 * 27], M[3][32 * 16];
    if (nreal) *nreal = 0;
    if (!row_basis(wk.R, n, R8)) { *regular = false; return 0; }               // 8 orthonormal equations
    for (int b = 0; b < 3; b++) for (int e = 0; e < 8; e++) {
        double X[2][3][4];                                                     // contraction with the q5 pattern
        for (int a = 0; a < 3; a++) for (int l = 0; l < 4; l++) {
            const double* r = R8 + e * 27 + a * 9 + b * 3;
            X[0][a][l] = r[0] * PCd[0][l] + r[1] * PCd[1][l] + r[2] * PCd[2][l];
            X[1][a][l] = r[0] * PSd[0][l] + r[1] * PSd[1][l] + r[2] * PSd[2][l];
        }
        for (int m3 = 0; m3 < 2; m3++) for (int m5 = 0; m5 < 2; m5++) {
            const double (*P3)[4] = m3 == 0 ? PCd : PSd; double* row = M[b] + ((m3 * 2 + m5) * 8 + e) * 16;
            for (int k = 0; k < 4; k++) for (int l = 0; l < 4; l++) row[k * 4 + l] = P3[0][k] * X[m5][0][l] + P3[1][k] * X[m5][1][l] + P3[2][k] * X[m5][2][l];
        }
    }
    double best = 1e300, bX[256], bP[256], bR[256], bts = 0;
    for (int t = 0; t < 4; t++) {
        if(t==avoid)continue;
        double ts = DELTAS[t] + PI, cs = std::cos(ts), sn = std::sin(ts);
        double A[32 * 16], C[32 * 32];                                         // A = M(q*),  C = [Mc | Ms]
        for (int i = 0; i < 32; i++) for (int j = 0; j < 16; j++) { A[i * 16 + j] = M[0][i * 16 + j] + M[1][i * 16 + j] * cs + M[2][i * 16 + j] * sn; C[i * 32 + j] = M[1][i * 16 + j]; C[i * 32 + 16 + j] = M[2][i * 16 + j]; }
        double dmin = 1e300, dmax = 0;
#if defined(__GNUC__) && defined(__x86_64__) && !defined(UFCA_NO_AVX2)
        const bool avx2 = __builtin_cpu_supports("avx2");
        if(avx2) qr_panel_16(A,C,dmin,dmax);
        else
#endif
        {
        for (int k = 0; k < 16; k++) {                                         // Householder QR of A, applied to C
            double nrm = 0; for (int i = k; i < 32; i++) nrm += A[i * 16 + k] * A[i * 16 + k];
            nrm = std::sqrt(nrm); dmin = std::min(dmin, nrm); dmax = std::max(dmax, nrm);
            if (nrm == 0) { dmin = 0; break; }
            double v[32], alpha = A[k * 16 + k] >= 0 ? -nrm : nrm;
            for (int i = k; i < 32; i++) v[i] = A[i * 16 + k];
            v[k] -= alpha; double vv = 0; for (int i = k; i < 32; i++) vv += v[i] * v[i];
            double beta = 2 / vv;
            double sum[16] = {};
            // The inactive columns are never read again. Extend down to a
            // multiple of four so the Householder update vectorizes.
            const int start = (k + 1) & ~3;
            for (int i = k; i < 32; i++)
                for (int j = start; j < 16; ++j) sum[j] += v[i] * A[i*16+j];
            for (int j = start; j < 16; ++j) sum[j] *= beta;
            for (int i = k; i < 32; i++)
                for (int j = start; j < 16; ++j) A[i*16+j] -= sum[j] * v[i];
            double w[32];
            for (int j = 0; j < 32; j++) w[j] = 0;
            for (int i = k; i < 32; i++) { const double vi = v[i]; const double* c = C + i * 32; for (int j = 0; j < 32; j++) w[j] += vi * c[j]; }
            for (int i = k; i < 32; i++) { const double vi = v[i] * beta; double* c = C + i * 32; for (int j = 0; j < 32; j++) c[j] -= vi * w[j]; }
            A[k*16+k]=alpha;
        }
        }
        if (dmin <= 1e-10 * dmax) continue;                                    // q* is (close to) a root, or the 32 rows are dependent
        double P[256], X[16 * 32], P0[256];                                    // right-hand sides: R' and the identity
        for (int i = 0; i < 16; i++) for (int j = 0; j < 16; j++) {
            double sc = C[(16 + i) * 32 + j], ss = C[(16 + i) * 32 + 16 + j];
            P[i * 16 + j] = P0[i * 16 + j] = sc * cs + ss * sn; X[i * 32 + j] = -sc * sn + ss * cs; X[i * 32 + 16 + j] = i == j ? 1.0 : 0.0;
        }
        double Rp[256];
        for (int i = 0; i < 16; i++) std::memcpy(Rp + i * 16, X + i * 32, sizeof(double) * 16);
        double cnd =
#if defined(__GNUC__) && defined(__x86_64__) && !defined(UFCA_NO_AVX2)
            avx2 ? solve_cond16(P,X) :
#endif
            solve_cond(P, 16, X, 16);
        if (cnd < best) {
            if(warning) {
                *warning=-1;
                    *warning=t;
            }
            best = cnd; bts = ts; std::memcpy(bP, P0, sizeof bP); std::memcpy(bR, Rp, sizeof bR);
            for (int i = 0; i < 16; i++) std::memcpy(bX + i * 16, X + i * 32, sizeof(double) * 16);
        }
        if (cnd < 1e6) break;
    }
    *regular = best <= 1e7;
    if (!*regular) return 0;
    // The eigenvalues tan(psi) = wr / wb (+ i wi / wb).  P^-1 R' has entries of the size of the condition number of P, and its
    // eigenvalues are found with an error that grows with these entries.  Above 1e6 the eigenvalues are therefore taken from
    // the pencil (R', P) itself.  slack: the error of a double root, in radians.
    const double EPS = std::numeric_limits<double>::epsilon();
    double wr[16], wi[16], wb[16];
    const bool qz = best > 1e6 && qz_eigvals(bR, bP, 16, wr, wi, wb);
    if (!qz) {
        balanc(bX, 16); elmhes(bX, 16);
        if (!hqr(bX, 16, wr, wi)) { *regular = false; return 0; }
        for (int i = 0; i < 16; i++) wb[i] = 1;
    }
    const double slack = qz ? 4 * std::sqrt(EPS * best) : 4 * best * std::sqrt(EPS);
    int k = 0; bool doubt = false;
    for (int i = 0; i < 16; i++) {
        const double im = 2 * std::fabs(wi[i] * wb[i]) / (wb[i] * wb[i] + wr[i] * wr[i]);   // imaginary part of the angle, to first order
        if (im <= ROOT_TOL) {
            if (spectrum) spectrum->put(k, wr[i], wi[i], wb[i], bts, slack);
            th[k++] = wrap(bts + 2 * std::atan2(wr[i], wb[i]));
        }
        else if (im <= ROOT_TOL + slack) doubt = true;
    }
    // A wide inverse-based uncertainty interval may make a normal-only
    // bound unusable. Reuse the same pencil. This does not replace the
    // roots or flags for recovery, even if the QZ check fails.
    if (tighter && !qz && best<=1.e6 && k>0 && (doubt || (!gap && slack >= SING_TOL)))
        *tight_n = match_pencil(bR,bP,wr,wi,k,bts,4*std::sqrt(EPS*best),*tighter,gap);
    if (nreal) *nreal = doubt ? -1 : k;
    std::sort(th, th + k);
    int u = 0;
    for (int i = 0; i < k; i++) if (u == 0 || th[i] - th[u - 1] > 1e-9) th[u++] = th[i];
    return u;
}

// Optional reduction of the merged equations. No trial poses or robot-family tests.
// A negative root/pair count means the small problem was inconclusive.
namespace reduction {
struct Z {
    double x, y;
    Z operator-(Z b) const { return {x - b.x, y - b.y}; }
    Z operator*(Z b) const { return {x * b.x - y * b.y, x * b.y + y * b.x}; }
    double n() const { return x * x + y * y; }
};
// Use four merged rows from one closure route. Combine coefficients of
// cos(t3) and sin(t3) as a complex pair, then take each sign of the t4
// harmonic. Rev exchanges t3 and t5 for the other route. The ranks of
// the three harmonic columns and the augmented fourth column only predict
// the ordering. The actual elimination below must pass its own tests.
template <bool Rev, int S = 1> static int route(const double* R) {
    constexpr int a = Rev ? 1 : 9, c = Rev ? 9 : 1;
    // P = cos(t3) coefficient + i sin(t3) coefficient. Q takes the
    // analogous coefficient in t4. Retain only four initial rows.
    Z M[4][4];
    double scale = 0., m = 0.;
    int u = 0, v = 0;
    for (int i = 0; i < 4; ++i) {
        const double* p = R + 27 * i;
        for (int j = 0; j < 3; ++j) {
            const double* q = p + j * c;
            Z z = {q[a + 3] - S * q[2 * a + 6], q[2 * a + 3] + S * q[a + 6]};
            M[i][j] = z;
            if (z.n() > m) {
                m = z.n();
                u = i;
                v = j;
            }
        }
        M[i][3] = {p[a] + p[a + c] - p[a + 6 + 2 * c] + p[a + 3 + c],
                   p[2 * a] + p[2 * a + c] - p[2 * a + 6 + 2 * c] + p[2 * a + 3 + c]};
        scale = std::max(scale, M[i][3].n());
    }
    scale = std::max(scale, m);
    if (!(m > 1.e-22 * scale)) {
        if constexpr (S == 1) return route<Rev, -1>(R);
        return 1;
    }
    const Z z = M[u][v];
    int c0 = (v + 1) % 3, c1 = (v + 2) % 3;
    Z X[3][3];
    double next = 0.;
    int r = 0, t = 0;
    for (int i = 0; i < 3; ++i) {
        int l = i + (i >= u);
        X[i][0] = M[l][c0] * z - M[l][v] * M[u][c0];
        X[i][1] = M[l][c1] * z - M[l][v] * M[u][c1];
        X[i][2] = M[l][3] * z - M[l][v] * M[u][3];
        for (int j = 0; j < 2; ++j)
            if (X[i][j].n() > next) {
                next = X[i][j].n();
                r = i;
                t = j;
            }
    }
    if (next <= 1.e-19 * m * scale) {
        if constexpr (S == 1) return route<Rev, -1>(R);
        return 1;
    } // rank Q <= 1
    Z p = X[r][t], Y[2][2];
    double mx = 0.;
    for (int i = 0; i < 2; ++i) {
        int l = i + (i >= r);
        for (int j = 0; j < 2; ++j) {
            int col = j ? 2 : 1 - t;
            Y[i][j] = X[l][col] * p - X[l][t] * X[r][col];
            mx = std::max(mx, Y[i][j].n());
        }
    }
    if (mx <= 1.e-18 * next * m * scale) return 2;
    if ((Y[0][0] * Y[1][1] - Y[0][1] * Y[1][0]).n() <= 1.e-18 * mx * next * m * scale) return 3;
    return 4;
}
static bool dependent_minor(const double* R) {
    constexpr int J[8] = {0, 1, 3, 9, 5, 15, 19, 25};
    double h[12][8];
    for (int i = 0; i < 12; i++)
        for (int j = 0; j < 8; j++) h[i][j] = R[27 * i + J[j]];
    for (int l = 0; l < 7; l++) {
        int r = l, c = l;
        double best = 0.;
        for (int i = l; i < 12; i++)
            for (int j = l; j < 8; j++) {
                double x = std::abs(h[i][j]);
                if (x > best) {
                    r = i;
                    c = j;
                    best = x;
                }
            }
        if (best < 1.e-9) return true;
        for (int j = l; j < 8; j++) std::swap(h[l][j], h[r][j]);
        for (int i = l; i < 12; i++) std::swap(h[i][l], h[i][c]);
        for (int i = l + 1; i < 12; i++) {
            double f = h[i][l] / h[l][l];
            for (int j = l + 1; j < 8; j++) h[i][j] -= f * h[l][j];
        }
    }
    return false;
}

struct Plan {
    int k;
    bool transpose;
};
static Plan predict(const Work& wk, int k) {
    // Each route contributes at least six rows. Additional rows encode
    // dependencies already found by the two QR eliminations.
    if (wk.n == 22) return route<true>(wk.R + 18 * 27) == 1 ? Plan{(k + 1) % 6, false} : Plan{(k + 5) % 6, true};
    if (wk.n > 12) return {(k + 3) % 6, false};
    if (wk.n != 12) return {-1, false};
    const int a = route<false>(wk.R), b = route<true>(wk.R + 6 * 27);
    if (a == 2) return {k, true};
    if (b == 2) return {k, false};
    if (a == 1) return {(k + 3) % 6, true};
    if (b == 1) return {(k + 3) % 6, false};
    if (a == 3 && b == 3 && dependent_minor(wk.R)) return {(k + 4) % 6, false};
    return {-1, false};
}

static double dot(const double* x, const double* y) { return x[0] * y[0] + x[1] * y[1] + x[2] * y[2]; }
static double cross(const double* x, const double* y, double* p) {
    p[0] = x[1] * y[2] - x[2] * y[1];
    p[1] = x[2] * y[0] - x[0] * y[2];
    p[2] = x[0] * y[1] - x[1] * y[0];
    return dot(p, p);
}
// All exits returning -1 below request a new solve with the full system.
static int circle(const double* n, double (&roots)[2][3]) {
    double r = n[1] * n[1] + n[2] * n[2], d = r - n[0] * n[0];
    if (d < -1.e-6 * dot(n, n)) return 0;
    if (!(d > 1.e-10 * r)) return -1;
    double a = -n[0] / r, b = std::sqrt(d) / r;
    for (auto& q : roots) {
        q[0] = 1.;
        q[1] = a * n[1] - b * n[2];
        q[2] = a * n[2] + b * n[1];
        b = -b;
    }
    return 2;
}
static bool unpack(const double* x, double& t3, double& t5) {
    double a = x[0];
    if (!(std::abs(a) > 1.e-12)) return false;
    double c = x[3] / a, s = x[6] / a, C = x[1] / a, S = x[2] / a;
    double err = std::max(std::abs(c * c + s * s - 1), std::abs(C * C + S * S - 1));
    err = std::max(err, std::max(std::abs(c * C - x[4] / a), std::abs(c * S - x[5] / a)));
    err = std::max(err, std::max(std::abs(s * C - x[7] / a), std::abs(s * S - x[8] / a)));
    if (!(err < 1.e-6)) return false;
    t3 = std::atan2(s, c);
    t5 = std::atan2(S, C);
    return true;
}
// A projective line cuts one of the two circle quadrics in at most two points.
static int pair(const double* u, const double* v, double* t3, double* t5) {
    double a = 0., b = 0., c = 0., best = 0.;
    for (int i : {1, 3}) {
        double A = u[0] * u[0] - u[i] * u[i] - u[2 * i] * u[2 * i];
        double B = u[0] * v[0] - u[i] * v[i] - u[2 * i] * v[2 * i];
        double C = v[0] * v[0] - v[i] * v[i] - v[2 * i] * v[2 * i];
        double norm = A * A + 2 * B * B + C * C;
        if (norm > best) {
            a = A;
            b = B;
            c = C;
            best = norm;
        }
    }
    if (!(best > 1.e-14)) return -1;
    const double d = b * b - a * c;
    if (d < -1.e-6 * best) return 0;
    if (!(d > 1.e-11 * best)) return -1;
    const double h = -b - std::copysign(std::sqrt(d), b);
    double x[9], y[9];
    for (int i = 0; i < 9; i++) {
        x[i] = c * u[i] + h * v[i];
        y[i] = h * u[i] + a * v[i];
    }
    if (!unpack(x, t3[0], t5[0]) || !unpack(y, t3[1], t5[1])) return -1;
    return 2;
}
// For valid X the first column is proportional to (1,cos t3,sin t3).
// The first row gives the analogous constraint on t5. A rank-two image
// bounds the first angle. Contracting the pivot rows then bounds the other.
static int planes(const double (&v)[4][9], int k, const double* H, const int* cp, bool swap, double* t3, double* t5) {
    double f[4][3], n[3] = {};
    int u = 0, step = swap ? 1 : 3;
    for (int r = 0; r < 9 - k; r++) {
        for (int i = 0; i < 3; i++) f[r][i] = v[r][i * step];
        if (dot(f[r], f[r]) > dot(f[u], f[u])) u = r;
    }
    double best = 0., scale = dot(f[u], f[u]);
    for (int r = 0; r < 9 - k; r++) {
        double p[3], m = cross(f[u], f[r], p);
        if (m > best) {
            best = m;
            std::copy_n(p, 3, n);
        }
    }
    if (!(best > 1e-13 * scale * scale)) return -1;
    for (int r = 0; r < 9 - k; r++) {
        double res = dot(f[r], n);
        if (!(res * res < 1.e-14 * best * scale)) return -1;
    }
    double first[2][3];
    int count = circle(n, first);
    if (count < 2) return count;
    int nr = 0;
    for (const auto& a : first) {
        double K[7][3] = {};
        int h = 0;
        for (int i = 0; i < k; i++) {
            for (int j = i; j < 9; j++) {
                int l = cp[j] / 3, r = cp[j] % 3;
                K[i][swap ? l : r] += H[i * 9 + j] * a[swap ? r : l];
            }
            if (dot(K[i], K[i]) > dot(K[h], K[h])) h = i;
        }
        double maxlen = dot(K[h], K[h]), len = 0., vec[3] = {};
        for (int i = 0; i < k; i++) {
            double p[3], m = cross(K[h], K[i], p);
            if (m > len) {
                len = m;
                std::copy_n(p, 3, vec);
            }
        }
        double other[2][3];
        int cnt = 0;
        if (len < 1.e-14 * maxlen * maxlen) {
            cnt = circle(K[h], other);
            if (cnt < 0) return -1;
        } else if (len > 1.e-10 * maxlen * maxlen && std::abs(vec[0]) > 1.e-9 * maxlen) {
            for (int j = 0; j < 3; j++) other[0][j] = vec[j] / vec[0];
            if (!(std::abs(dot(other[0], other[0]) - 2.) < 1.e-6)) return -1;
            cnt = 1;
        } else
            return -1;
        for (int l = 0; l < cnt; l++) {
            for (int i = 0; i < k; i++) {
                double r = dot(K[i], other[l]);
                if (!(r * r < 1.e-12 * maxlen)) return -1;
            }
            (swap ? t5 : t3)[nr] = std::atan2(a[2], a[1]);
            (swap ? t3 : t5)[nr] = std::atan2(other[l][2], other[l][1]);
            nr++;
        }
    }
    return nr;
}
// H has already undergone k complete pivot steps in fast_linear.
// Recover all pairs sharing this hidden angle, or -1 when uncertain.
static int recover(int k, const double* H, const int* cp, double* t3, double* t5) {
    if (k < 5 || k > 7) return -1;
    double v[4][9];
    for (int b = k; b < 9; ++b) {
        double x[9] = {};
        x[b] = 1.;
        for (int i = k - 1; i >= 0; --i) {
            double sum = H[9 * i + b];
            for (int j = i + 1; j < k; ++j) sum += H[9 * i + j] * x[j];
            x[i] = -sum / H[9 * i + i];
        }
        for (int i = 0; i < 9; i++) v[b - k][cp[i]] = x[i];
    }
    if (k == 7) return pair(v[0], v[1], t3, t5);
    int m = planes(v, k, H, cp, false, t3, t5);
    if (m < 0) m = planes(v, k, H, cp, true, t3, t5);
    return m;
}

// Rows that annihilate all terms involving either outer angle give a
// scalar linear equation in (1, cos t4, sin t4).
static int extract_t4(const Work& wk, double* th) {
    constexpr int order[27] = {1,  2,  4,  5,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16,
                               17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 0,  3,  6};
    double L[MAXR][27], scale = 0;
    const int n = wk.n;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < 27; ++j) {
            L[i][j] = wk.R[27 * i + order[j]];
            scale = std::max(scale, std::abs(L[i][j]));
        }
    for (int k = 0; k < n && k < 24; ++k) {
        int pi = k, pj = k;
        double best = 0.;
        for (int i = k; i < n; ++i)
            for (int j = k; j < 24; ++j) {
                double x = std::abs(L[i][j]);
                if (x > best) {
                    best = x;
                    pi = i;
                    pj = j;
                }
            }
        if (!(best > 0) || best < 1.e-12 * scale) {
            double amp = 0.;
            int row = k;
            for (int i = k; i < n; ++i) {
                double m = std::max(std::abs(L[i][25]), std::abs(L[i][26]));
                if (m > amp) {
                    amp = m;
                    row = i;
                }
            }
            if (amp <= 1.e-7 * scale || best > 1.e-10 * amp) return -1;
            double pair[2][3];
            int roots = circle(L[row] + 24, pair);
            if (roots != 2) return -1;
            for (int r = 0; r < 2; r++) th[r] = std::atan2(pair[r][2], pair[r][1]);
            if (th[1] < th[0]) std::swap(th[0], th[1]);
            return roots;
        }
        if (pi != k)
            for (int j = k; j < 27; ++j) std::swap(L[k][j], L[pi][j]);
        if (pj != k)
            for (int i = k; i < n; ++i) std::swap(L[i][k], L[i][pj]);
        double inv = 1. / L[k][k];
        for (int i = k + 1; i < n; ++i) {
            double c = inv * L[i][k];
            for (int j = k + 1; j < 27; ++j) L[i][j] -= c * L[k][j];
        }
    }
    return -1;
}

// Extract a low-order equation from the *same* merged coefficients.
// Returns -1 if the structure is absent or if the reduction is ill-conditioned.
// transpose exchanges the two outer retained joints, leaving t4 unchanged.
static int quartic(const Work& wk, bool transpose, double* th, int& degree) {
    // Partition the rows according to the last angle. The first 18 columns
    // carry cos(t5), sin(t5); the last nine are products of phi(t3), phi(t4).
    double z[MAXR][27];
    for (int r = 0; r < wk.n; ++r) {
        const double* a = wk.R + 27 * r;
        for (int j = 0; j < 9; ++j) {
            const int i = transpose ? 3 * (j % 3) + j / 3 : 3 * j;
            z[r][2 * j] = a[i + (transpose ? 9 : 1)];
            z[r][2 * j + 1] = a[i + (transpose ? 18 : 2)];
            z[r][18 + j] = a[i];
        }
    }
    // Complete pivoting by row operations only, preserving the column order.
    // Nonzero rows with zero leading block give the pure (t3,t4) equations.
    if (wk.n < 8) return -1;
    for (int k = 0; k < 8; ++k) {
        const int first = k < 5 ? 0 : 18, limit = k < 5 ? 18 : 27;
        int best = -1, col = -1;
        double m = 0.;
        for (int i = k; i < wk.n; ++i)
            for (int j = first; j < limit; ++j) {
                const double t = std::abs(z[i][j]);
                if (t > m) {
                    m = t;
                    best = i;
                    col = j;
                }
            }
        if (!(m > 1e-9)) return -1;
        if (k == 5) {
            double residual = 0.;
            for (int i = k; i < wk.n; ++i)
                for (int j = 0; j < 18; ++j) residual = std::max(residual, std::abs(z[i][j]));
            if (residual > 1e-11 * m) return -1;
        }
        if (k != best)
            for (int j = first; j < 27; ++j) std::swap(z[k][j], z[best][j]);
        const double inv = 1. / z[k][col];
        for (int j = first; j < 27; ++j) z[k][j] *= inv;
        for (int i = k + 1; i < wk.n; ++i) {
            const double f = z[i][col];
            for (int j = first; j < 27; ++j) z[i][j] -= f * z[k][j];
            z[i][col] = 0.;
        }
    }
    // Three equations P[:,0,:]+cos(t3) P[:,1,:]+sin(t3) P[:,2,:],
    // each multiplied by phi(t4)=(1,cos(t4),sin(t4)). A complex row
    // combination annihilating C=P[:,1,:]+i P[:,2,:] leaves only exp(i*t3).
    const double* P[3] = {z[5] + 18, z[6] + 18, z[7] + 18};
    double lr[3] = {}, li[3] = {}, best = 0.;
    for (int j = 0; j < 3; ++j) {
        const int k = (j + 1) % 3;
        double x[3], y[3], s = 0.;
        for (int i = 0; i < 3; ++i) {
            const double* p = P[(i + 1) % 3];
            const double* q = P[(i + 2) % 3];
            x[i] = p[3 + j] * q[3 + k] - p[6 + j] * q[6 + k] - p[3 + k] * q[3 + j] + p[6 + k] * q[6 + j];
            y[i] = p[3 + j] * q[6 + k] + p[6 + j] * q[3 + k] - p[3 + k] * q[6 + j] - p[6 + k] * q[3 + j];
            s += x[i] * x[i] + y[i] * y[i];
        }
        if (s > best) {
            best = s;
            std::copy_n(x, 3, lr);
            std::copy_n(y, 3, li);
        }
    }
    if (!(best > 1e-18)) return -1;
    double K[3][4], ar[3], ai[3], an = 0., bn = 0., err = 0.;
    for (int j = 0; j < 3; ++j) {
        double a = 0., b = 0., c = 0., d = 0., e = 0., f = 0.;
        for (int i = 0; i < 3; ++i) {
            a += lr[i] * P[i][j];
            b += li[i] * P[i][j];
            c += lr[i] * P[i][3 + j];
            d += li[i] * P[i][3 + j];
            e += lr[i] * P[i][6 + j];
            f += li[i] * P[i][6 + j];
        }
        ar[j] = a;
        ai[j] = b;
        an += a * a + b * b;
        bn += c * c + d * d;
        err += (c - f) * (c - f) + (d + e) * (d + e);
        // det K(t4) = |a(t4)|^2 - |b(t4)|^2 for a+b exp(i*t3)=0.
        K[j][0] = a + c;
        K[j][1] = b + d;
        K[j][2] = d - b;
        K[j][3] = a - c;
    }
    if (!(an + bn > best * 1e-18) || err > best * 1e-20) return -1;
    if (bn <= an * 1e-22) {
        // A real equation times an irrelevant complex phase. Solve it once.
        int j = 0;
        for (int i = 1; i < 3; ++i)
            if (ar[i] * ar[i] + ai[i] * ai[i] > ar[j] * ar[j] + ai[j] * ai[j]) j = i;
        double t[3];
        for (int i = 0; i < 3; ++i) {
            if (std::abs(ar[i] * ai[j] - ai[i] * ar[j]) > 1e-10 * an) return -1;
            t[i] = ar[i] * ar[j] + ai[i] * ai[j];
        }
        const double r2 = t[1] * t[1] + t[2] * t[2], disc = r2 - t[0] * t[0];
        if (!(r2 > 1e-18 * an * an)) return -1;
        if (disc < -1e-8 * r2) return 0;
        if (!(disc > 1e-12 * r2)) return -1;
        const double a = std::atan2(t[2], t[1]), b = std::atan2(std::sqrt(disc), -t[0]);
        th[0] = wrap(a - b);
        th[1] = wrap(a + b);
        if (th[1] < th[0]) std::swap(th[0], th[1]);
        degree = 2;
        return 2;
    }
    if (bn < an * 1e-16) return -1;
    bool ok = false;
    double cond = 1e300;
    const int n = mobius_roots(K[0], K[1], K[2], 2, th, &ok, &cond);
    if (!ok || !(cond <= 1e7) || n < 1 || n > 4) return -1;
    std::sort(th, th + n);
    // An unresolved root cluster may hide more than one branch.
    for (int i = 1; i < n; ++i)
        if (!(th[i] - th[i - 1] > 1e-9)) return -1;
    if (n > 1 && th[0] + 2 * PI - th[n - 1] <= 1e-9) return -1;
    degree = 4;
    return n;
}

static int roots(Work& wk, bool transpose, double* th) {
    int n = quartic(wk, transpose, th, wk.path);
    if (n < 1) {
        n = extract_t4(wk, th);
        if (n > 0) wk.path = 2;
    }
    return n;
}
} // namespace reduction

// step 3, fast path: with q4 known the equations are LINEAR in the 8 products of (1, cos q3, sin q3) x (1, cos q5, sin q5).
// The n x 9 matrix H(q4) has rank 8 at a simple solution; its null vector is (1, c3, s3) x (1, c5, s5).
// The reduced paths also recover multiple pairs at one q4. An uncertain result requires the general solver.
// Every candidate is refined and its pose is checked.
// Keep the general and reduced rank tests separate. Inlining the two back
// substitutions into a larger caller changes floating-point contraction on
// GCC with -march=native, which affects the wrist singularity cases.
template<bool reduced, class Capture = void, int fixed_rows = 0>
#if defined(__GNUC__)
[[gnu::noinline]]
#endif
int fast_linear(const Work& wk, double t4, double* t3, double* t5, bool* sure, Capture* capture = nullptr,
                const Chain* chain = nullptr, bool* used_lift = nullptr) {
    if constexpr (!fixed_rows && !reduced && std::is_void_v<Capture>) {
        if (wk.n == 9) return fast_linear<reduced, Capture, 9>(wk, t4, t3, t5, sure, capture, chain, used_lift);
    }
    const int n = fixed_rows ? fixed_rows : wk.n; double H[MAXR * 9], c4 = std::cos(t4), s4 = std::sin(t4); int cp[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    for (int r = 0; r < n; r++) for (int a = 0; a < 3; a++) for (int g = 0; g < 3; g++) {
        const double* x = wk.R + r * 27 + a * 9 + g; H[r * 9 + a * 3 + g] = x[0] + x[3] * c4 + x[6] * s4;
    }
    double p0 = 0; *sure = false;
    bool extra_pivot = false;
    // Preserve the first maximum in row-major order, with one index update per row.
    auto pivot = [&](auto index) -> int {
        const int k = index;
        int pi = k, pj = k; double big = -1;
        if constexpr (fixed_rows) {
            for (int i = k; i < n; ++i) {
                double row = -1;
                for (int j = k; j < 9; ++j) row = std::max(row, std::fabs(H[i * 9 + j]));
                if (row > big) pi = i;
                big = std::max(big, row);
            }
            for (int j = k; j < 9; ++j) if (std::fabs(H[pi * 9 + j]) == big) { pj = j; break; }
        } else {
            for (int i = k; i < n; i++) for (int j = k; j < 9; j++) if (std::fabs(H[i * 9 + j]) > big) { big = std::fabs(H[i * 9 + j]); pi = i; pj = j; }
        }
        if (k == 0) p0 = big;
        if (k == 8) { if (big > 1e-2 * p0) { *sure = true; return 0; } return -1; }   // rank 9: no solution at this q4
        if constexpr (!reduced && std::is_void_v<Capture>) {
            // Only try the smaller null-space problem when the caller can check
            // all roots and repeat the ordinary back substitution on failure.
            if (used_lift && (extra_pivot || big <= 1e-7 * p0)) {
                if (k == 5 && big > 1e-12 * p0) extra_pivot = true;
                else {
                    const int count = ranklift::recover(k, H, cp, t3, t5);
                    if (count <= 0) return 0;
                    *used_lift = *sure = true;
                    return count;
                }
            }
        }
        if (!extra_pivot && big <= 1e-7 * p0) {                           // rank < 8: several solutions can share this q4
            if constexpr (!std::is_void_v<Capture>) capture->low(*chain, wk, t4, k, H, cp);
            if constexpr (!reduced) return 0;
            const int count = reduction::recover(k, H, cp, t3, t5);
            if (count < 0) return 0;
            *sure = true;
            return count;
        }
        if (pi != k) for (int j = 0; j < 9; j++) std::swap(H[k * 9 + j], H[pi * 9 + j]);
        if (pj != k) { for (int i = 0; i < n; i++) std::swap(H[i * 9 + k], H[i * 9 + pj]); std::swap(cp[k], cp[pj]); }
        double d = 1 / H[k * 9 + k];
        for (int i = k + 1; i < n; i++) { double f = H[i * 9 + k] * d; if (f != 0) for (int j = k + 1; j < 9; j++) H[i * 9 + j] -= f * H[k * 9 + j]; }
        return -1;  // continue the elimination
    };
    if constexpr (fixed_rows) {
        int result;
        if ((result = pivot(std::integral_constant<int, 0>{})) >= 0) return result;
        if ((result = pivot(std::integral_constant<int, 1>{})) >= 0) return result;
        if ((result = pivot(std::integral_constant<int, 2>{})) >= 0) return result;
        if ((result = pivot(std::integral_constant<int, 3>{})) >= 0) return result;
        if ((result = pivot(std::integral_constant<int, 4>{})) >= 0) return result;
        if ((result = pivot(std::integral_constant<int, 5>{})) >= 0) return result;
        if ((result = pivot(std::integral_constant<int, 6>{})) >= 0) return result;
        if ((result = pivot(std::integral_constant<int, 7>{})) >= 0) return result;
        if ((result = pivot(std::integral_constant<int, 8>{})) >= 0) return result;
    } else {
        for (int k = 0; k < 9; k++) {
            const int result = pivot(k);
            if (result >= 0) return result;
        }
    }
    double x[9], m[9]; x[8] = 1;
    for (int i = 7; i >= 0; i--) { double sum = 0; for (int j = i + 1; j < 9; j++) sum += H[i * 9 + j] * x[j]; x[i] = -sum / H[i * 9 + i]; }
    for (int j = 0; j < 9; j++) m[cp[j]] = x[j];
    if (std::fabs(m[0]) < 1e-9 * (std::fabs(m[1]) + std::fabs(m[2]) + std::fabs(m[3]) + std::fabs(m[6]) + 1e-300)) return 0;
    double c5 = m[1] / m[0], s5 = m[2] / m[0], c3 = m[3] / m[0], s3 = m[6] / m[0];
    double dev = std::max(std::max(std::fabs(c3 * c3 + s3 * s3 - 1), std::fabs(c5 * c5 + s5 * s5 - 1)),
                          std::max(std::max(std::fabs(m[4] / m[0] - c3 * c5), std::fabs(m[5] / m[0] - c3 * s5)), std::max(std::fabs(m[7] / m[0] - s3 * c5), std::fabs(m[8] / m[0] - s3 * s5))));
    if (!(dev < 0.3)) return 0;
    *sure = dev < 1e-6;
    *t3 = std::atan2(s3, c3); *t5 = std::atan2(s5, c5); return 1;
}

// step 3, general path: (q3, q5) for one q4.  q3 from a 6 x 6 eigenvalue problem and q5 from a null vector, or with the
// roles of the two angles exchanged if that 6 x 6 problem is the better conditioned one.
struct CachedRotation { double c[6],s[6]; };
#if defined(__GNUC__)
[[gnu::noinline]]
#endif
int roots_q3q5(const Robot& rb, const Work& wk, double t4, double* t3o, double* t5o, bool* cont) {
    int n = wk.n; double c4 = std::cos(t4), s4 = std::sin(t4); double K[3][MAXR * 3], Kz[3][9];
    double th3[6]; bool reg = false; int k3 = 0, cnt = 0;
    auto build = [&](bool swap) {                                              // K[a][r, g]: a belongs to the hidden angle
        for (int r = 0; r < n; r++) for (int a = 0; a < 3; a++) for (int g = 0; g < 3; g++) {
            const double* x = wk.R + r * 27 + (swap ? g * 9 + a : a * 9 + g); K[a][r * 3 + g] = x[0] + x[3] * c4 + x[6] * s4;
        }
        for (int a = 0; a < 3; a++) for (int i = 0; i < 3; i++) for (int g = 0; g < 3; g++) {
            double acc = 0; for (int r = 0; r < n; r++) acc += rb.G3[i * MAXR + r] * K[a][r * 3 + g];
            Kz[a][i * 3 + g] = acc;
        }
        double cnd = 1e300; k3 = mobius_roots(Kz[0], Kz[1], Kz[2], 3, th3, &reg, &cnd); return cnd;
    };
    bool swap = false; double c0 = build(false);
    if (c0 >= 1e6) { if (build(true) < c0) swap = true; else build(false); }
    if (!reg) *cont = true;                                                    // the angle is not determined at this q4
    double scale2 = 0;
    for (int a = 0; a < 3; a++) for (int j = 0; j < n * 3; j++) scale2 += K[a][j] * K[a][j];
    for (int i = 0; i < k3; i++) {
        double c3 = std::cos(th3[i]), s3 = std::sin(th3[i]), S[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (int r = 0; r < n; r++) {
            double v[3];
            for (int g = 0; g < 3; g++) v[g] = K[0][r * 3 + g] + K[1][r * 3 + g] * c3 + K[2][r * 3 + g] * s3;
            for (int x = 0; x < 3; x++) for (int y = 0; y < 3; y++) S[x * 3 + y] += v[x] * v[y];
        }
        double w[3], V[9]; eig3(S, w, V);
        if (w[2] <= 1e-14 * scale2) { *cont = true; continue; }                // K vanishes: any value of the other angle solves the equations (a continuum)
        double tol2 = SING_TOL * SING_TOL * w[2];
        if (w[0] > tol2) continue;                                             // a root of the projection only
        if (w[1] > tol2) {
            double v0 = V[0], v1 = V[3], v2 = V[6];
            if (std::fabs(v0) > 1e-9 && std::fabs(std::hypot(v1, v2) / std::fabs(v0) - 1) < 0.1 && cnt < MAXSOL) { t3o[cnt] = th3[i]; t5o[cnt++] = std::atan2(v2 / v0, v1 / v0); }
        } else {                                                               // two-dimensional null space: a conic
            double N0[3] = {V[1], V[4], V[7]}, N1[3] = {V[0], V[3], V[6]};
            double a = N0[0] * N0[0] - N0[1] * N0[1] - N0[2] * N0[2], b = N0[0] * N1[0] - N0[1] * N1[1] - N0[2] * N1[2], c = N1[0] * N1[0] - N1[1] * N1[1] - N1[2] * N1[2];
            double xs[2][2]; int nx = 0;
            if (std::fabs(c) > 1e-12 * std::max(std::max(std::fabs(a), std::fabs(b)), 1e-300)) {
                double disc = b * b - a * c;
                if (disc >= -1e-12 * (b * b + std::fabs(a * c))) { double rt = std::sqrt(std::max(disc, 0.0)); xs[0][0] = 1; xs[0][1] = (-b + rt) / c; xs[1][0] = 1; xs[1][1] = (-b - rt) / c; nx = 2; }
            } else { xs[0][0] = 0; xs[0][1] = 1; nx = 1; if (std::fabs(b) > 1e-300) { xs[1][0] = 1; xs[1][1] = -a / (2 * b); nx = 2; } }
            for (int j = 0; j < nx; j++) {
                double v0 = N0[0] * xs[j][0] + N1[0] * xs[j][1], v1 = N0[1] * xs[j][0] + N1[1] * xs[j][1], v2 = N0[2] * xs[j][0] + N1[2] * xs[j][1];
                if (std::fabs(v0) > 1e-9 && cnt < MAXSOL) { t3o[cnt] = th3[i]; t5o[cnt++] = std::atan2(v2 / v0, v1 / v0); }
            }
        }
    }
    if (swap) for (int i = 0; i < cnt; i++) std::swap(t3o[i], t5o[i]);
    return cnt;
}

// step 4: q1, q2, q6 in closed form; appends to Q (n x 6), returns the new count
// In a four-dimensional group the three eliminated rotations
// have one scalar closure equation in the middle angle. Use both
// circle intersections even when small geometric perturbations make
// the generic two-column fit appear full rank. Both seeds must pass
// the existing FK refinement on the real arm.
template<bool group_pair=false>
int complete(const Chain& ch, const double* W, double t3, double t4, double t5, double* Q, int cnt, bool* cont, CachedRotation* cache=nullptr) {
    double X[16], V[16], tmp[16];
    const double c4_=std::cos(t5),s4_=std::sin(t5); rz_left(c4_, s4_, ch.G[4], X); mul44(ch.G[3], X, tmp);
    const double c3_=std::cos(t4),s3_=std::sin(t4); rz_left(c3_, s3_, tmp, X); mul44(ch.G[2], X, tmp);
    const double c2_=std::cos(t3),s2_=std::sin(t3); rz_left(c2_, s2_, tmp, X); mul44(ch.G[1], X, V);       // G2 Rz(q3) G3 Rz(q4) G4 Rz(q5) G5
    const double* F1 = ch.G[0];
    double vu[3] = {V[2], V[6], V[10]}, vp[3] = {V[3], V[7], V[11]}, wu[3] = {W[2], W[6], W[10]}, wp[3] = {W[3], W[7], W[11]};
    double t1[3] = {F1[3], F1[7], F1[11]}, f3[3] = {F1[8], F1[9], F1[10]}, g[3];
    for (int j = 0; j < 3; j++) g[j] = t1[0] * F1[j] + t1[1] * F1[4 + j] + t1[2] * F1[8 + j];
    double A[4][2], b[4];
    auto row = [](const double* h, const double* v, double* o) { o[0] = h[0] * v[0] + h[1] * v[1]; o[1] = h[1] * v[0] - h[0] * v[1]; };
    double g2[3] = {2 * g[0], 2 * g[1], 2 * g[2]};
    row(f3, vu, A[0]); row(f3, vp, A[1]); row(g2, vp, A[2]); row(g, vu, A[3]);
    double dot = [](const double* x, const double* y) { return x[0] * y[0] + x[1] * y[1] + x[2] * y[2]; }(wp, wp);
    b[0] = wu[2] - f3[2] * vu[2];
    b[1] = wp[2] - t1[2] - f3[2] * vp[2];
    b[2] = dot - (vp[0] * vp[0] + vp[1] * vp[1] + vp[2] * vp[2]) - (t1[0] * t1[0] + t1[1] * t1[1] + t1[2] * t1[2]) - 2 * g[2] * vp[2];
    b[3] = (wp[0] * wu[0] + wp[1] * wu[1] + wp[2] * wu[2]) - (vp[0] * vu[0] + vp[1] * vu[1] + vp[2] * vu[2]) - g[2] * vu[2];
    // singular value decomposition of the 4 x 2 matrix through its 2 x 2 Gram matrix (closed form)
    double s00 = 0, s01 = 0, s11 = 0, r0 = 0, r1 = 0;
    for (int i = 0; i < 4; i++) { s00 += A[i][0] * A[i][0]; s01 += A[i][0] * A[i][1]; s11 += A[i][1] * A[i][1]; r0 += A[i][0] * b[i]; r1 += A[i][1] * b[i]; }
    double q2s[2]; int nq = 0;
    const double trace = s00 + s11, determinant = s00 * s11 - s01 * s01;
    // det(G)/tr(G)^2 <= (sigma_min / sigma_max)^2. Only use this
    // sufficient test far from the original 1e-7 rank boundary.
    if (!group_pair && trace > 1e-22 && determinant > 1e-10 * trace * trace) {
        double x = (s11 * r0 - s01 * r1) / determinant, y = (s00 * r1 - s01 * r0) / determinant;
        q2s[nq++] = std::atan2(y, x);
    } else {
    double tr = s00 + s11, df = std::hypot(s00 - s11, 2 * s01), l0 = 0.5 * (tr + df);
    if (l0 < 1e-24) { *cont = true; return cnt; }                              // q2 is not determined: a continuum
    // second singular value from a QR step (accurate when the Gram matrix is nearly singular)
    double e0[2]; { double ang = 0.5 * std::atan2(2 * s01, s00 - s11); e0[0] = std::cos(ang); e0[1] = std::sin(ang); }
    double e1[2] = {-e0[1], e0[0]}, n0 = 0, n1 = 0, c01 = 0;
    for (int i = 0; i < 4; i++) { double p = A[i][0] * e0[0] + A[i][1] * e0[1], q = A[i][0] * e1[0] + A[i][1] * e1[1]; n0 += p * p; n1 += q * q; c01 += p * q; }
    double sv0 = std::sqrt(n0), sv1 = std::sqrt(std::max(n1 - c01 * c01 / n0, 0.0));
    if (!group_pair && sv1 > 1e-7 * sv0) {
        double det = s00 * s11 - s01 * s01, x = (s11 * r0 - s01 * r1) / det, y = (s00 * r1 - s01 * r0) / det;
        q2s[nq++] = std::atan2(y, x);
    } else {                                                                   // one independent equation: two values of q2
        double pb = 0; for (int i = 0; i < 4; i++) pb += (A[i][0] * e0[0] + A[i][1] * e0[1]) * b[i];
        double al = pb / n0, h = 1 - al * al;
        if (h >= -1e-9) { double rt = std::sqrt(std::max(h, 0.0)); for (int sg = -1; sg <= 1; sg += 2) q2s[nq++] = std::atan2(al * e0[1] + sg * rt * e1[1], al * e0[0] + sg * rt * e1[0]); }
    }
    }
    for (int i = 0; i < nq && cnt < MAXC; i++) {
        double Y[16]; const double c1_=std::cos(q2s[i]),s1_=std::sin(q2s[i]); rz_left(c1_, s1_, V, tmp); mul44(F1, tmp, Y);
        double yu[2] = {Y[2], Y[6]}, yp[2] = {Y[3], Y[7]};
        double q1 = std::atan2(yu[0] * wu[1] - yu[1] * wu[0] + yp[0] * wp[1] - yp[1] * wp[0], yu[0] * wu[0] + yu[1] * wu[1] + yp[0] * wp[0] + yp[1] * wp[1]);
        double Z[16]; const double c0_=std::cos(q1),s0_=std::sin(q1); rz_left(c0_, s0_, Y, Z);
        double r10 = Z[1] * W[0] + Z[5] * W[4] + Z[9] * W[8], r00 = Z[0] * W[0] + Z[4] * W[4] + Z[8] * W[8];   // (Z^T W)[1][0], [0][0]
        double* q = Q + cnt * 6; q[0] = q1; q[1] = q2s[i]; q[2] = t3; q[3] = t4; q[4] = t5; q[5] = std::atan2(r10, r00); if (cache && cnt<16){
            auto& z=cache[cnt];
            const double c[6]={c0_,c1_,c2_,c3_,c4_,std::cos(q[5])};
            const double sn[6]={s0_,s1_,s2_,s3_,s4_,std::sin(q[5])};
            for(int j=0;j<6;j++){z.c[(j+ch.k)%6]=c[j];z.s[(j+ch.k)%6]=sn[j];}
        }
        cnt++;
    }
    return cnt;
}

// The Gauss-Newton step: min ||J step - r|| by Householder QR (J and r are overwritten).  QR keeps the condition number of J,
// where the normal equations J^T J would square it.  The upper triangle of J is left holding R for the test below.

template<int k>
inline bool qr_stage(double J[12][6], double r[12]) {
    double norm2 = 0;
    for (int i = k; i < 12; ++i) norm2 += J[i][k] * J[i][k];
    if (!(norm2 > 1e-28) || !std::isfinite(norm2)) return false;
    const double beta = -std::copysign(std::sqrt(norm2), J[k][k]);
    const double v = J[k][k] - beta, tau = -v / beta;
    J[k][k] = beta;
    // Each trailing column depends on the same Householder vector.
    // Traverse them together so all reductions keep the scalar order.
    double s[6];
    s[k] = r[k];
    for (int j = k+1; j < 6; ++j) s[j] = J[k][j];
    for (int i = k+1; i < 12; ++i) {
        const double a = J[i][k] /= v;
        s[k] += a * r[i];
        for (int j = k+1; j < 6; ++j) s[j] += a * J[i][j];
    }
    for (int j = k; j < 6; ++j) s[j] *= tau;
    r[k] -= s[k];
    for (int j = k+1; j < 6; ++j) J[k][j] -= s[j];
    for (int i = k+1; i < 12; ++i) {
        const double a = J[i][k];
        r[i] -= s[k] * a;
        for (int j = k+1; j < 6; ++j) J[i][j] -= s[j] * a;
    }
    return true;
}
bool qr_step(double J[12][6], double r[12], double step[6]) {
    if (!(qr_stage<0>(J,r) && qr_stage<1>(J,r) && qr_stage<2>(J,r) &&
          qr_stage<3>(J,r) && qr_stage<4>(J,r) && qr_stage<5>(J,r))) return false;
    for (int i = 5; i >= 0; --i) {
        for (int j = i + 1; j < 6; ++j) r[i] -= J[i][j] * step[j];
        step[i] = r[i] / J[i][i];
        if (!std::isfinite(step[i])) return false;
    }
    return true;
}

// cond_1(J^T J) from R alone (J^T J = R^T R), or 0 when a bound shows that it is below limit.  Above 1e14 the Jacobian is
// singular (a multiple solution or a point of a continuum).  Above 1e20 (sixth singular value below about 1e-10 of the first)
// the pose is flat around the solution: postures up to 1e-4 or 1e-3 rad away meet it within the tolerance.
double gram_condition(const double R[12][6], double limit) {
    // Bound each absolute row sum of U = inv(R) by back substitution.
    // cond_1(R^T R) <= 6 ||R||_F^2 ||U||_F^2 <= 6 f g.
    double bound[6], f = 0, g = 0;
    for (int i = 5; i >= 0; --i) {
        double s = 1;
        f += R[i][i] * R[i][i];
        for (int j = i + 1; j < 6; ++j) {
            s += std::fabs(R[i][j]) * bound[j];
            f += R[i][j] * R[i][j];
        }
        bound[i] = s / std::fabs(R[i][i]);
        g += bound[i] * bound[i];
    }
    if (6 * f * g < 0.99 * limit) return 0;

    // The bound is not decisive: compute the column sums of R^T R and U U^T.
    double U[6][6];
    for (int i = 5; i >= 0; --i) {
        U[i][i] = 1 / R[i][i];
        for (int j = i + 1; j < 6; ++j) {
            double z = 0;
            for (int k = i + 1; k <= j; ++k) z += R[i][k] * U[k][j];
            U[i][j] = -z * U[i][i];
        }
    }
    double a[6] = {}, b[6] = {};
    for (int i = 0; i < 6; ++i) for (int j = i; j < 6; ++j) {
        double v = 0, w = 0;
        for (int k = 0; k <= i; ++k) v += R[k][i] * R[k][j];
        for (int k = j; k < 6; ++k) w += U[i][k] * U[j][k];
        a[i] += std::fabs(v); b[i] += std::fabs(w);
        if (i != j) { a[j] += std::fabs(v); b[j] += std::fabs(w); }
    }
    const double cond = (*std::max_element(a, a + 6)) * (*std::max_element(b, b + 6));
    return std::isfinite(cond) ? cond : 1e300;
}

// Gauss-Newton on the 12 pose residuals; returns the final max residual.  singular: the Jacobian is singular at the result;
// flat (may be null): the pose is flat around the result (see gram_condition); weak (may be null): cond_1(J^T J) is above
// 1e8 there, which is a sixth singular value below about 1e-4 of the first.
template<bool preview=false>
double polish(const Robot& rb, const double* T, double* q, bool& singular, bool* flat = nullptr, bool* weak = nullptr, bool quick = false, const CachedRotation* cached=nullptr) {
    if (flat) *flat = false;
    if (weak) *weak = false;
    double res = 1e300, J[12][6], M[16], wax[6][3], org[6][3];
    auto jacobian = [&]() {                                                    // of the 12 residuals at the posture of M, wax, org
        for (int k = 0; k < 6; k++) {
            const double* w = wax[k]; double d[3] = {M[3] - org[k][0], M[7] - org[k][1], M[11] - org[k][2]};
            J[0][k] = w[1] * d[2] - w[2] * d[1]; J[1][k] = w[2] * d[0] - w[0] * d[2]; J[2][k] = w[0] * d[1] - w[1] * d[0];
            for (int j = 0; j < 3; j++) {                                      // column j of [w]x R
                double c0 = M[j], c1 = M[4 + j], c2 = M[8 + j];
                J[3 + j][k] = w[1] * c2 - w[2] * c1; J[6 + j][k] = w[2] * c0 - w[0] * c2; J[9 + j][k] = w[0] * c1 - w[1] * c0;
            }
        }
    };
    for (int it = 0; it < 31; it++) {                                          // 7 steps; more only while the pose is not yet met
        double tmp[16];
        std::memcpy(M, rb.B, sizeof M);
        for (int j = 0; j < 6; j++) {
            wax[j][0] = M[2]; wax[j][1] = M[6]; wax[j][2] = M[10]; org[j][0] = M[3]; org[j][1] = M[7]; org[j][2] = M[11];
            double c, s;
            if (!it && cached) { c=cached->c[j]; s=cached->s[j]; }
            else { c=std::cos(q[j]); s=std::sin(q[j]); }
            for (int i = 0; i < 3; i++) { double x = M[i * 4], y = M[i * 4 + 1]; tmp[i * 4] = c * x + s * y; tmp[i * 4 + 1] = -s * x + c * y; tmp[i * 4 + 2] = M[i * 4 + 2]; tmp[i * 4 + 3] = M[i * 4 + 3]; }
            tmp[12] = tmp[13] = tmp[14] = 0; tmp[15] = 1;
            const double* a = rb.F[j];
            for (int k=0; k<12; k+=4) {
                const double x=tmp[k], y=tmp[k+1], z=tmp[k+2];
                for (int l=0; l<3; ++l) M[k+l]=x*a[l]+y*a[l+4]+z*a[l+8];
                M[k+3]=x*a[3]+y*a[7]+z*a[11]+tmp[k+3];
            }
        }
        double r[12]; res = 0;
        for (int i = 0; i < 3; i++) { r[i] = M[i * 4 + 3] - T[i * 4 + 3]; for (int j = 0; j < 3; j++) r[3 + i * 3 + j] = M[i * 4 + j] - T[i * 4 + j]; }
        for (int i = 0; i < 12; i++) res = std::max(res, std::fabs(r[i]));

        // The candidate already passes the FK test. Certify a lower bound
        // on the minimum singular value before omitting the first Newton step.
        // G is the 6x6 pose Gramian: the orientation block contributes 2*w_i.w_j.
        // A rigid chain of unit reach gives tr(G) <= 18. For s=0.004,
        // cond_1(G) <= 6*18/s^2 < 1e8. For |p| <= 1.5, the spatial Jacobian
        // also has sigma_min >= s/(sqrt(2)+|p|) > 0.001.
        if (quick && !it && res < 5e-14 && !rb.nlim && M[3]*M[3]+M[7]*M[7]+M[11]*M[11] < 2.25) {
            double L[6][6], c[6][3];
            bool strong = true;
            for (int i = 0; i < 6; ++i) {
                const auto v = wax[i]; const auto a = org[i];
                const double x=M[3]-a[0], y=M[7]-a[1], z=M[11]-a[2];
                c[i][0]=v[1]*z-v[2]*y; c[i][1]=v[2]*x-v[0]*z; c[i][2]=v[0]*y-v[1]*x;
                for (int j=0; j<=i; ++j) {
                    double g = c[i][0]*c[j][0] + c[i][1]*c[j][1] + c[i][2]*c[j][2]
                             + 2*(v[0]*wax[j][0]+v[1]*wax[j][1]+v[2]*wax[j][2]);
                    for (int k=0; k<j; ++k) g-=L[i][k]*L[j][k];
                    if (i==j) {
                        g-=1.6e-5;
                        if (!(g>0)) { strong=false; break; }
                        L[i][i]=1/std::sqrt(g);
                    } else L[i][j]=g*L[j][j];
                }
                if (!strong) break;
            }
            if (strong) { singular=false; return res; }
        }
        if ((res < 2e-15 && it > 0) || (it >= 6 && res < 1e-12) || it == 30) break;
        jacobian();
        double step[6];
        if (!qr_step(J, r, step)) { singular = true; return preview ? 1.e300 : res; }
        if constexpr (preview) {
            double err=0;
            for(double v:step) err=std::max(err,std::abs(v));
            return err;
        }
        double mx = 0;
        for (int a = 0; a < 6; ++a) { q[a] -= step[a]; mx = std::max(mx, std::fabs(step[a])); }
        if (mx < 1e-15) { it = 29; }
    }
    double cond = res < rb.tol ? gram_condition(J, 1e8) : 0;
    if (cond > 1e8) {
        // The factor R in J belongs to the iterate before the last step.  Close to a singular solution the smallest singular
        // value changes much over that step, so the Jacobian is taken again at the result.
        double zero[12] = {}, step[6];
        jacobian();
        cond = qr_step(J, zero, step) ? gram_condition(J, 1e8) : 1e300;
    }
    singular = cond > 1e14;
    if (flat) *flat = cond > 1e20;
    if (weak) *weak = cond > 1e8;
    return res;
}

// A kept triple qualifies unless it has failed twice or more and in more than one eighth of its counted tries.  A triple that
// was never tried qualifies.
inline bool qualifies(const Robot& rb, int k) {
    const int f = rb.nf[k].load(std::memory_order_relaxed), n = f + rb.np[k].load(std::memory_order_relaxed);
    return !(f >= 2 && f * 8 > n);
}
// The kept triple whose 16 x 16 problem is tried: the first one in the given order (see set_order) that qualifies.  If none does: the one
// with the smallest share of failures, provided that share is below one half (a try that fails costs as much as it saves when
// it passes); otherwise none (-1): no triple is preferred, and all six are tried in their order.  solving: the call belongs to
// a solve; in the case that no triple qualifies the counts are cleared now and then, so that the triples are looked at again.
inline int first_set(const Robot& rb, bool solving = false, const int* ord = KORDER) {
    int best = -1; double share = 0.5;
    for (int i = 0; i < 6; i++) {
        const int k = ord[i]; if (qualifies(rb, k)) return k;
        const int f = rb.nf[k].load(std::memory_order_relaxed), n = f + rb.np[k].load(std::memory_order_relaxed);
        if ((double)f / n < share) { share = (double)f / n; best = k; }
    }
    if (solving && rb.stale.fetch_add(1, std::memory_order_relaxed) >= 4096) {
        for (int k = 0; k < 6; k++) { rb.np[k].store(0, std::memory_order_relaxed); rb.nf[k].store(0, std::memory_order_relaxed); }
        rb.stale.store(0, std::memory_order_relaxed);
    }
    return best;
}
// Until 0.6.3 a solve counted here whether the 16 x 16 problem of triple k had passed, and the counts changed which triple
// the next solve tried first.  The time of a solve then depended on the targets that the arm object had solved before.
// Since 0.6.4 nothing is counted: the counts stay zero, every triple qualifies, and first_set returns the first triple of
// the built-in order of the class of the target (set_order), so that the work of a solve depends on the target alone.
inline void learn(const Robot&, int, bool) {}
// whether triple k would qualify with one more failure counted (the counts are left as they are)
inline bool qualifies_after_failure(const Robot& rb, int k) {
    int a = rb.np[k].load(std::memory_order_relaxed), b = rb.nf[k].load(std::memory_order_relaxed) + 1;
    if (a + b >= 64) { a /= 2; b /= 2; }
    return !(b >= 2 && b * 8 > a + b);
}

// The 24 x 24 path of a target: the problem of the triple that is the best conditioned, which is the first good one
// in the order: the triples that qualify, then the others.  failed16: the triple whose 16 x 16 try has just failed for this
// target and is not counted yet (-1: none); it stands in the order where it would stand with that failure counted.  Returns the
// number of roots q4; ch, wk and *kk are those of the triple used.  *regular is false if the problems of all six triples fail.
// A target with a continuum of solutions usually leaves the problem of some triple regular (one whose joint q4 does not move
// along the continuum); the continuum is then found when the other joints are read.
int fallback24(const Robot& rb, const double* T, Chain& ch, Work& wk, double* th4, bool* regular, int* kk, int failed16) {
    int fb[6], nf = 0, n4 = 0;
    if (g_kept >= 0) fb[nf++] = g_kept;
    else {
        // Keep the two passes complementary even if another solve updates the counts.
        bool preferred[6];
        for (int k = 0; k < 6; ++k) preferred[k] = k == failed16 ? qualifies_after_failure(rb, k) : qualifies(rb, k);
        for (int pass = 0; pass < 2; ++pass)
            for (int k : KORDER) if (preferred[k] == (pass == 0)) fb[nf++] = k;
    }
    double bestc = 1e301; int bi = 0, lasti = 0;
    for (int i = 0; i < nf; i++) {
        double cnd = 1e300;
        *kk = fb[i];
        // Neither reduction nor the 16x16 solve modifies the merged rows.
        if (ch.k != *kk) {
            make_chain(rb, *kk, T, ch);
            build_equations(rb, ch, wk);
        }
        wk.path = 24;
        n4 = roots_q4(rb, wk, th4, regular, &cnd); lasti = i;
        if (cnd < bestc) { bestc = cnd; bi = i; }
        if (cnd < 1e7) break;
    }
    if (bi != lasti) {                                                     // the best one was not the last one computed
        *kk = fb[bi]; make_chain(rb, *kk, T, ch); build_equations(rb, ch, wk); wk.path = 24; n4 = roots_q4(rb, wk, th4, regular);
    }
    return n4;
}

// Spatial Jacobian in the reference frame of B, with lengths in units of the size of the arm. Each row of jt is
// one joint twist [origin x axis, axis]. Joint 6 cannot change any of the axes.
constexpr double NEAR_SIGMA = 1e-3;
bool near_singular(const Robot& rb, const double* q, double threshold = NEAR_SIGMA, double lower=0.) {
    double M[16], tmp[16], jt[6][6], L[6][6];
    std::memcpy(M, rb.B, sizeof M);
    for (int i = 0; i < 6; ++i) {
        const double x = M[2], y = M[6], z = M[10];
        jt[i][0] = M[7] * z - M[11] * y;
        jt[i][1] = M[11] * x - M[3] * z;
        jt[i][2] = M[3] * y - M[7] * x;
        jt[i][3] = x; jt[i][4] = y; jt[i][5] = z;
        if (i < 5) {
            rz_left(std::cos(q[i]), std::sin(q[i]), rb.F[i], tmp);
            mul44(M, tmp, M);
        }
    }
    auto below=[&](double threshold) {
        // J^T J - threshold^2 I is positive definite exactly when sigma_min > threshold.
        // Cholesky checks this inequality without computing the singular values.
        for (int i = 0; i < 6; ++i) for (int j = 0; j <= i; ++j) {
            double v = 0;
            for (int k = 0; k < 6; ++k) v += jt[i][k] * jt[j][k];
            if (i == j) v -= threshold * threshold;
            for (int k = 0; k < j; ++k) v -= L[i][k] * L[j][k];
            if (i == j) {
                if (!(v > 0) || !std::isfinite(v)) return true;
                L[i][i] = std::sqrt(v);
            } else L[i][j] = v / L[j][j];
        }
        return false;
    };
    return below(threshold) && (lower==0. || !below(lower));
}

// The loop in dual quaternions: smaller elimination problems and the half-turn symmetry of a retained triple.
// Included by ufca_ik.cpp inside its namespace, after the solver's own routines.
//
//   group_solve       a set whose three eliminated joints are a special group (their axes pass through one point or are all
//                     parallel: their poses fill a four-dimensional linear space).  The pose of the three kept joints must lie
//                     in that space: four equations of degree 1, a 4 x 4 problem in the half angle of the middle kept joint.
//   dixon_set_roots   a pair of neighbouring joints with skew axes is eliminated linearly: four equations of degree 1 in the
//                     four other joints.  One of these is hidden; the Dixon matrix of the three others is 6 x 6 of degree 4
//                     in the hidden unknown, and its roots other than the eight at x = +-i, which belong to no solution, are
//                     the eigenvalues of a 16 x 16 matrix.
//   dixon_read        at a root, the three other angles from the null vectors of the Dixon matrix (one solution, or two that
//                     share the root) and the eliminated pair
//                     from the coordinates of the left side in the span of the pair: linear, without iteration.
//   paired_octic      a half-turn symmetry verified on all link coefficients. The even and odd parts of the eight
//                     equations separate, giving an octic whose real roots lift to pairs of solutions.
#include "dq_dixon_table.h"

// The axes of two neighbouring joints, the z axis before a link G and the z axis after it: 0 skew, 1 meeting, 2 parallel,
// 3 on one line.
inline int link_kind(const double* G) {
    const double cx = -G[6], cy = G[2], c2 = cx * cx + cy * cy;
    if (c2 < 1e-18) return G[3] * G[3] + G[7] * G[7] < 1e-18 ? 3 : 2;
    const double d = cx * G[3] + cy * G[7], len = std::sqrt(G[3] * G[3] + G[7] * G[7] + G[11] * G[11]);
    return std::fabs(d) < 1e-9 * std::max(1.0, len) ? 1 : 0;
}

// Orthonormal vectors of R^8 that span the n given ones (the largest remaining first, each orthogonalized twice).
// Returns their number, the rank within the relative tolerance tol.
inline int span8(const double (*v)[8], int n, double (*basis)[8], double tol = 1e-9) {
    double a[16][8], n2[16], top = 0; int r = 0;
    for (int i = 0; i < n; i++) { double s = 0; for (int c = 0; c < 8; c++) { a[i][c] = v[i][c]; s += a[i][c] * a[i][c]; } n2[i] = s; }
    while (r < 8) {
        int p = 0; for (int i = 1; i < n; i++) if (n2[i] > n2[p]) p = i;
        if (r == 0) top = n2[p];
        if (top == 0 || !(n2[p] > tol * tol * top)) break;
        double* b = basis[r];
        for (int c = 0; c < 8; c++) b[c] = a[p][c];
        for (int pass = 0; pass < 2; pass++) for (int j = 0; j < r; j++) {
            double d = 0; for (int c = 0; c < 8; c++) d += b[c] * basis[j][c];
            for (int c = 0; c < 8; c++) b[c] -= d * basis[j][c];
        }
        double s = 0; for (int c = 0; c < 8; c++) s += b[c] * b[c];
        n2[p] = 0;
        if (!(s > tol * tol * top)) continue;
        s = 1 / std::sqrt(s); for (int c = 0; c < 8; c++) b[c] *= s;
        r++;
        for (int i = 0; i < n; i++) if (n2[i] > 0) {
            double d = 0, w = 0; for (int c = 0; c < 8; c++) d += a[i][c] * b[c];
            for (int c = 0; c < 8; c++) { a[i][c] -= d * b[c]; w += a[i][c] * a[i][c]; }
            n2[i] = w;
        }
    }
    return r;
}

// 8 - r orthonormal vectors orthogonal to the r orthonormal vectors in basis.
inline int complement8(const double (*basis)[8], int r, double (*comp)[8]) {
    double e[8][8];
    for (int i = 0; i < 8; i++) {
        for (int c = 0; c < 8; c++) e[i][c] = i == c;
        for (int pass = 0; pass < 2; pass++) for (int j = 0; j < r; j++) {
            double d = 0; for (int c = 0; c < 8; c++) d += e[i][c] * basis[j][c];
            for (int c = 0; c < 8; c++) e[i][c] -= d * basis[j][c];
        }
    }
    return span8(e, 8, comp, 1e-6);
}

// The eight dual quaternions  e'_d g1* e'_e g6* e'_f  (index 4d + 2e + f, e' = 1 or -k): what the joints 2, 1, 6 of a loop can
// make, up to the fixed factors g2* on the left and g5* on the right.
inline void group_poses(const double* g1, const double* g6, double out[8][8]) {
    double c1[8], c6[8], q[2][8], r[8];
    dq_conj(g1, c1); dq_conj(g6, c6);
    std::memcpy(q[0], c6, sizeof q[0]); dq_kright(c6, -1, q[1]);
    for (int e = 0; e < 2; e++) for (int f = 0; f < 2; f++) {
        if (e) dq_kleft(q[f], -1, r); else std::memcpy(r, q[f], sizeof r);
        dqmul(c1, r, out[2 * e + f]); dq_kleft(out[2 * e + f], -1, out[4 + 2 * e + f]);
    }
}

// The mutual moment of the two axes that a link joins: (z x w) . t, the distance of the axes times the sine of their angle.
inline double link_moment(const double* G) { return std::fabs(-G[6] * G[3] + G[2] * G[7]); }

// How far three neighbouring joints are from a special group: the size of the fifth direction of their eight poses relative
// to the first (0 for a special group, whose poses span four dimensions).  g6: the link between the first two joints, g1:
// between the last two.
inline double group_measure(const double* g1, const double* g6) {
    double a[8][8], n2[8], top = 0; group_poses(g1, g6, a);
    for (int i = 0; i < 8; i++) { double s = 0; for (int c = 0; c < 8; c++) s += a[i][c] * a[i][c]; n2[i] = s; }
    for (int r = 0; r < 4; r++) {
        int p = 0; for (int i = 1; i < 8; i++) if (n2[i] > n2[p]) p = i;
        if (r == 0) top = n2[p];
        if (!(n2[p] > 0)) return 0;
        const double inv = 1 / std::sqrt(n2[p]); double b[8];
        for (int c = 0; c < 8; c++) b[c] = a[p][c] * inv;
        n2[p] = -1;
        for (int i = 0; i < 8; i++) if (n2[i] >= 0) {
            double d = 0, w = 0; for (int c = 0; c < 8; c++) d += a[i][c] * b[c];
            for (int c = 0; c < 8; c++) { a[i][c] -= d * b[c]; w += a[i][c] * a[i][c]; }
            n2[i] = w;
        }
    }
    double m = 0; for (int i = 0; i < 8; i++) m = std::max(m, n2[i]);
    return std::sqrt(m / top);
}

// Whether the three eliminated joints of a set are a special group: their eight poses span exactly four dimensions.
inline bool group_special(const double* g1, const double* g6) {
    double P[8][8], b[8][8]; group_poses(g1, g6, P); return span8(P, 8, b) == 4;
}

// The set in ch has a special group.  With N the complement of the span of the group and the kept joints 3, 4, 5,
//     N ( g2 z3 g3 z4 g4 z5 g5 ) = 0 :   four equations, linear in (cos, sin) of half of each kept angle.
// With the middle angle hidden,  K(q4) m = 0,  K = K0 cos(q4/2) + K1 sin(q4/2)  4 x 4,  m = (c3 c5, c3 s5, s3 c5, s3 s5).
// The roots are at most four; the outer angles come from the null vector, which is a product (two solutions that share the
// hidden angle are the two products in a null space of dimension two), and the eliminated joints from complete().
// Anything uncertain rejects the result: returns the number of solutions in Qout (0: certainly none), -1 if the result is
// rejected, -2 if the group is not special.
// A solution near a singularity (from 0.6.2): it rejects the result only if a root that is counted once may be one half of a
// double root.  A double root comes out of the eigenvalue computation as two roots about 1e-7 rad apart; each then gives
// one solution although the root carries two, and solutions are lost.  The sign of it is a matrix at the root whose third
// pivot is small: below 1e-5 of the first, or below the error bound of a double root.  Before 0.6.2 every solution near a
// singularity rejected the result, and the target was solved again by the eight equations, which returned the same
// solutions at ten times the cost.  *near is set if a returned solution is near a singularity.
template<bool paired_back=false>
int group_solve(const Robot& rb, const double* T, const Chain& ch, double* Qout, int* nroots, int* ncand, int* degree, bool* near, bool quick = false) {
    double P[8][8], basis[8][8], N[8][8];
    group_poses(ch.g[0], ch.g[5], P);
    if (span8(P, 8, basis) != 4 || complement8(basis, 4, N) != 4) return -2;
    double Aq[2][8], Bq[2][8], t8[8], Lp[8], K0[16], K1[16];
    dqmul(ch.g[1], ch.g[2], Aq[0]); dq_kright(ch.g[1], 1, t8); dqmul(t8, ch.g[2], Aq[1]);       // g2 e_a g3
    dqmul(ch.g[3], ch.g[4], Bq[0]); dq_kright(ch.g[3], 1, t8); dqmul(t8, ch.g[4], Bq[1]);       // g4 e_c g5
    for (int a = 0; a < 2; a++) for (int c = 0; c < 2; c++) for (int b = 0; b < 2; b++) {
        if (b) { dq_kright(Aq[a], 1, t8); dqmul(t8, Bq[c], Lp); } else dqmul(Aq[a], Bq[c], Lp);
        double* K = b ? K1 : K0;
        for (int j = 0; j < 4; j++) { double s = 0; for (int n = 0; n < 8; n++) s += N[j][n] * Lp[n]; K[4 * j + 2 * a + c] = s; }
    }
    // K(q* + 2 psi) = A cos(psi) + B sin(psi),  A = K(q*),  B = K(q* + pi):  tan(psi) = -eig(B^-1 A)
    double best = 1e300, bq = 0, bM[16];
    for (int t = 0; t < 4; t++) {
        const double c = std::cos(DELTAS[t] / 2), s = std::sin(DELTAS[t] / 2); double B[16], X[32];
        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) {
            B[4 * i + j] = -K0[4 * i + j] * s + K1[4 * i + j] * c; X[8 * i + j] = K0[4 * i + j] * c + K1[4 * i + j] * s; X[8 * i + 4 + j] = i == j;
        }
        const double cn = solve_cond(B, 4, X, 4);
        if (cn < best) { best = cn; bq = DELTAS[t]; for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) bM[4 * i + j] = -X[8 * i + j]; }
        if (cn < 1e3) break;
    }
    if (!(best <= 1e7)) return -1;
    double wr[4], wi[4];
    balanc(bM, 4); elmhes(bM, 4);
    if (!hqr(bM, 4, wr, wi)) return -1;
    const double slack = 4 * best * std::sqrt(std::numeric_limits<double>::epsilon());
    double th[4]; int n4 = 0, at_i = 0;
    for (int i = 0; i < 4; i++) {
        const double im = 2 * std::fabs(wi[i]) / (1 + wr[i] * wr[i] + wi[i] * wi[i]);
        if (std::fabs(wr[i]) < 1e-6 && std::fabs(std::fabs(wi[i]) - 1) < 1e-6) at_i++;          // the half-angle tangent +-i: no solution
        if (im <= ROOT_TOL) th[n4++] = wrap(bq + 2 * std::atan(wr[i]));
        else if (im <= ROOT_TOL + slack) return -1;                                             // real or not: undecided
    }
    for (int i = 1; i < n4; i++) { const double v = th[i]; int j = i; while (j > 0 && th[j - 1] > v) { th[j] = th[j - 1]; j--; } th[j] = v; }   // ascending
    if (n4 > 1 && th[0] + 2 * PI - th[n4 - 1] <= 1e-9) {                                        // two roots across the cut at pi: made neighbours
        const double last = th[n4 - 1] - 2 * PI; for (int i = n4 - 1; i > 0; i--) th[i] = th[i - 1]; th[0] = last;
    }
    *nroots = n4; *degree = at_i >= 2 ? 2 : 4;
    double cand[64 * 6]; int nc = 0; bool cont = false;
    bool incomplete = false;
    int products = 0;                                                                           // real product vectors found
    bool split = false;                                                                         // a root counted once may be half of a double root
    const double split_tol = std::max(1e-5, slack);
    for (int r = 0; r < n4;) {
        // Roots closer than 1e-9 are one root.  Two solutions can share it: the matrix then has a null space of dimension two,
        // and the products in it are the two roots of a quadratic.  Three or more, or a null space of another dimension than
        // the number of roots, is rejected.
        int e = r + 1; while (e < n4 && th[e] - th[e - 1] <= 1e-9) e++;
        const int mult = e - r, rank = 4 - mult;
        if (mult > 2) return -1;
        const double tq = mult == 2 ? 0.5 * (th[r] + th[r + 1]) : th[r];
        const double c = std::cos(tq / 2), s = std::sin(tq / 2);
        double U[4][4], piv0 = 0; int cp[4] = {0, 1, 2, 3};
        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) U[i][j] = K0[4 * i + j] * c + K1[4 * i + j] * s;
        for (int k = 0; k < rank; k++) {                                                        // complete pivoting
            int pi = k, pj = k; double big = 0;
            for (int i = k; i < 4; i++) for (int j = k; j < 4; j++) if (std::fabs(U[i][j]) > big) { big = std::fabs(U[i][j]); pi = i; pj = j; }
            if (k == 0) piv0 = big;
            if (!(big > 1e-7 * piv0) || piv0 == 0) return -1;                    // more solutions share this angle than it has roots
            if (mult == 1 && k == 2 && !(big > split_tol * piv0)) split = true;
            if (pi != k) for (int j = 0; j < 4; j++) std::swap(U[k][j], U[pi][j]);
            if (pj != k) { for (int i = 0; i < 4; i++) std::swap(U[i][k], U[i][pj]); std::swap(cp[k], cp[pj]); }
            for (int i = k + 1; i < 4; i++) { const double f = U[i][k] / U[k][k]; for (int j = k; j < 4; j++) U[i][j] -= f * U[k][j]; }
        }
        double left = 0;                                                                        // what is left vanishes at an accurate root
        for (int i = rank; i < 4; i++) for (int j = rank; j < 4; j++) left = std::max(left, std::fabs(U[i][j]));
        if (!(left < 1e-6 * piv0)) return -1;
        double nv[2][4], ms[2][4]; int nm = 0;
        for (int v = 0; v < mult; v++) {                                                        // a basis of the null space
            double x[4];
            for (int k = rank; k < 4; k++) x[k] = k - rank == v;
            for (int k = rank - 1; k >= 0; k--) { double sum = 0; for (int j = k + 1; j < 4; j++) sum += U[k][j] * x[j]; x[k] = -sum / U[k][k]; }
            for (int k = 0; k < 4; k++) nv[v][cp[k]] = x[k];
        }
        const double* p = nv[0];
        const double pp = p[0] * p[0] + p[1] * p[1] + p[2] * p[2] + p[3] * p[3], dp = p[0] * p[3] - p[1] * p[2];
        if (mult == 1) {
            if (!(std::fabs(dp) < 1e-6 * pp)) return -1;                         // not a product
            std::memcpy(ms[0], p, sizeof ms[0]); nm = 1;
        } else {
            // alpha p + beta q is a product:  dp alpha^2 + b alpha beta + dq beta^2 = 0
            const double* q = nv[1];
            const double qq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3], dq = q[0] * q[3] - q[1] * q[2];
            const double b = p[0] * q[3] + q[0] * p[3] - p[1] * q[2] - q[1] * p[2], disc = b * b - 4 * dp * dq;
            if (std::fabs(disc) <= 1e-10 * pp * qq) return -1;                   // the two products coincide or nearly
            if (disc > 0) {
                const double w = -0.5 * (b + (b >= 0 ? std::sqrt(disc) : -std::sqrt(disc)));
                for (int k = 0; k < 4; k++) { ms[0][k] = w * p[k] + dp * q[k]; ms[1][k] = dq * p[k] + w * q[k]; }
                nm = 2;
            }
        }
        products += nm;
        for (int v = 0; v < nm; v++) {
            const double* m = ms[v];
            const double* u3 = m[0] * m[0] + m[2] * m[2] >= m[1] * m[1] + m[3] * m[3] ? m : m + 1;   // (c3, s3) times c5 or s5: entries 0, 2 or 1, 3
            const double t3 = 2 * std::atan2(u3[2], u3[0]);
            const bool row0 = m[0] * m[0] + m[1] * m[1] >= m[2] * m[2] + m[3] * m[3];                // (c5, s5) times c3 or s3
            const double t5 = 2 * std::atan2(row0 ? m[1] : m[3], row0 ? m[0] : m[2]);
            if (nc + 2 > 64) return -1;
            const int before=nc;
            nc = complete<paired_back>(ch, ch.Gi[5], t3, wrap(tq), t5, cand, nc, &cont);
            if (nc == before + 1) incomplete = true;
            if (cont) return -1;
        }
        r = e;
    }
    *ncand = nc;
    int ns = 0;
    for (int i = 0; i < nc; i++) {
        double q[6];
        for (int j = 0; j < 6; j++) q[(ch.k + j) % 6] = cand[i * 6 + j];
        bool singular = false;
        const double res = polish(rb, T, q, singular, nullptr, nullptr, quick);
        if (!(res < rb.tol) || singular) return -1;
        if (!*near && near_singular(rb, q)) { if (split) return -1; *near = true; }
        for (int j = 0; j < 6; j++) q[j] = wrap(q[j]);
        for (int s = 0; s < ns; s++) {
            double d2 = 0; for (int j = 0; j < 6; j++) { const double d = wrap(q[j] - Qout[s * 6 + j]); d2 += d * d; }
            if (d2 < 1e-10) return -1;
        }
        if (ns >= 32) return -1;
        std::memcpy(Qout + ns * 6, q, 6 * sizeof(double)); ns++;
    }
    // No real product vector at all: the 4 x 4 problem, which loses nothing for a special group, has no real solution.
    // A failed generic recovery still belongs to the existing fallback.
    // Recheck successful results only if a product contributed just one
    // candidate instead of both intersections with the joint circle.
    if constexpr (!paired_back) {
        if (incomplete && ns>0) {
            *near=false;
            return group_solve<true>(rb,T,ch,Qout,nroots,ncand,degree,near,quick);
        }
    }
    return ns ? ns : products ? -1 : 0;
}

// ------------------------------------------------------------------------------------------------ a skew pair: Dixon
// The loop in ch with its joints 5 and 6 eliminated linearly:  g6 z1 g1 z2 g2 z3 g3 z4 g4 = lambda z6^-1 g5^-1 z5^-1.
// The right side spans four dimensions; on their complement the left side gives four equations, multilinear in the half-angle
// (cos, sin) of the joints 1 .. 4: C[j][8a + 4b + 2c + d].  False if the span is not of dimension four.
//
// Bq, Rinv (may be null), for reading the eliminated pair back once the left side is known.  Bq[j][8a + 4b + 2c + d]: the
// coordinates of the left side in an orthonormal basis of the span.  Rinv: the inverse of the 4 x 4 matrix of the coordinates
// of the four generators e'_e g5^-1 e'_f of the span (index 2e + f, e' = 1 or -k).  At a solution, with u the products of the
// (cos, sin) of the four left joints,  Rinv Bq u = lambda (c6 c5, c6 s5, s6 c5, s6 s5).
bool pair_equations(const Chain& ch, double C[4][16], double (*Bq)[16] = nullptr, double* Rinv = nullptr) {
    double c5[8], Mv[4][8], basis[8][8], N[8][8];
    dq_conj(ch.g[4], c5);
    std::memcpy(Mv[0], c5, sizeof Mv[0]); dq_kright(c5, -1, Mv[1]); dq_kleft(c5, -1, Mv[2]); dq_kleft(Mv[1], -1, Mv[3]);
    if (span8(Mv, 4, basis) != 4 || complement8(basis, 4, N) != 4) return false;
    if (Bq) {
        double a[4][8];
        for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) {
            double s = 0; for (int n = 0; n < 8; n++) s += basis[j][n] * Mv[i][n];
            a[j][i] = s; a[j][4 + i] = i == j;
        }
        for (int c = 0; c < 4; c++) {
            int p = c; for (int r = c + 1; r < 4; r++) if (std::fabs(a[r][c]) > std::fabs(a[p][c])) p = r;
            if (std::fabs(a[p][c]) < 1e-300) return false;
            if (p != c) for (int j = 0; j < 8; j++) std::swap(a[p][j], a[c][j]);
            const double inv = 1 / a[c][c];
            for (int j = 0; j < 8; j++) a[c][j] *= inv;
            for (int r = 0; r < 4; r++) if (r != c) { const double f = a[r][c]; if (f != 0) for (int j = 0; j < 8; j++) a[r][j] -= f * a[c][j]; }
        }
        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) Rinv[4 * i + j] = a[i][4 + j];
    }
    double X[2][8], Y[2][8], Z[4][8], W[8][8], t[8], Lv[8];
    std::memcpy(X[0], ch.g[5], sizeof X[0]); dq_kright(ch.g[5], 1, X[1]);
    for (int a = 0; a < 2; a++) dqmul(X[a], ch.g[0], Y[a]);
    for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) {
        if (b) { dq_kright(Y[a], 1, t); dqmul(t, ch.g[1], Z[2 * a + b]); } else dqmul(Y[a], ch.g[1], Z[2 * a + b]);
    }
    for (int ab = 0; ab < 4; ab++) for (int c = 0; c < 2; c++) {
        if (c) { dq_kright(Z[ab], 1, t); dqmul(t, ch.g[2], W[2 * ab + c]); } else dqmul(Z[ab], ch.g[2], W[2 * ab + c]);
    }
    for (int abc = 0; abc < 8; abc++) for (int d = 0; d < 2; d++) {
        if (d) { dq_kright(W[abc], 1, t); dqmul(t, ch.g[3], Lv); } else dqmul(W[abc], ch.g[3], Lv);
        for (int j = 0; j < 4; j++) { double s = 0; for (int n = 0; n < 8; n++) s += N[j][n] * Lv[n]; C[j][2 * abc + d] = s; }
        if (Bq) for (int j = 0; j < 4; j++) { double s = 0; for (int n = 0; n < 8; n++) s += basis[j][n] * Lv[n]; Bq[j][2 * abc + d] = s; }
    }
    return true;
}

// What a loop keeps for reading the solutions at the roots of its hidden angle.  The index of C and Bq is 8a + 4b + 2c + d with
// d the hidden joint and a, b, c the three other joints of the left side in their order (alt = 0: the joints 1, 2, 3 of the
// loop and the hidden joint 4; alt = 1: the joints 2, 3, 4 and the hidden joint 1).
struct Replay47;
struct DixonLoop { int alt; double C[4][16], Bq[4][16], Rinv[16], D[5][36]; Replay47* replay=nullptr; };

// The solutions at the root th of the hidden angle, read from the Dixon matrix there.  The matrix has the rows x2^i x3^j
// (index 3i + j) and the columns x1^i x2^j (index 2i + j), x = tan(q / 2) of the three other joints of the left side.  At a
// solution the row of these monomials is a left null vector and the column a right null vector.  At a simple root each is
// unique, and the two give the three angles.  At a root that two solutions share the matrix has rank 4: the null vectors of
// each side span two dimensions, and the two vectors of the form of the monomials in that span are the two solutions (a
// quadratic equation on each side); a right and a left one belong together if they give the same angle of the middle joint
// and solve the four equations.  The left side of the loop is then known, and its coordinates in the span of the right side
// are lambda (c6 c5, c6 s5, s6 c5, s6 s5): the two eliminated angles.  Nothing is iterated.
// Returns the number of solutions read into q (rows of the six angles in the order of the joints of the loop): 1 or 2, or 0
// if the matrix has neither rank at th or what is read does not solve the four equations to tol: the caller then reads this
// root from the eight equations of the set.
inline int dixon_read(const DixonLoop& dl, double th, double (*q)[6], double tol = 1e-6, bool* proposed = nullptr, bool preview=false,bool correct=false) {
    const double ch = std::cos(th / 2), sh = std::sin(th / 2);
    const double pw[5] = {ch * ch * ch * ch, ch * ch * ch * sh, ch * ch * sh * sh, ch * sh * sh * sh, sh * sh * sh * sh};
    double U[6][6]; int rp[6] = {0, 1, 2, 3, 4, 5}, cp[6] = {0, 1, 2, 3, 4, 5};
    for (int e = 0; e < 36; e++) U[e / 6][e % 6] = pw[0] * dl.D[0][e] + pw[1] * dl.D[1][e] + pw[2] * dl.D[2][e] + pw[3] * dl.D[3][e] + pw[4] * dl.D[4][e];
    double piv0 = 0, piv4 = 0;
    for (int k = 0; k < 5; k++) {                                              // elimination with complete pivoting, the factors kept
        int pi = k, pj = k; double big = 0;
        for (int i = k; i < 6; i++) for (int j = k; j < 6; j++) if (std::fabs(U[i][j]) > big) { big = std::fabs(U[i][j]); pi = i; pj = j; }
        if (k == 0) piv0 = big;
        if (k == 4) { piv4 = big; if (!(big > 1e-9 * piv0)) break; }           // rank 4 at most: the last step is left out
        if (!(big > 1e-9 * piv0) || piv0 == 0) return 0;
        if (pi != k) { for (int j = 0; j < 6; j++) std::swap(U[k][j], U[pi][j]); std::swap(rp[k], rp[pi]); }
        if (pj != k) { for (int i = 0; i < 6; i++) std::swap(U[i][k], U[i][pj]); std::swap(cp[k], cp[pj]); }
        for (int i = k + 1; i < 6; i++) { const double f = U[i][k] / U[k][k]; U[i][k] = f; for (int j = k + 1; j < 6; j++) U[i][j] -= f * U[k][j]; }
    }
    const bool simple = piv4 > 1e-9 * piv0 && (preview || std::fabs(U[5][5]) < 1e-4 * std::fabs(U[4][4]));
    if (!simple && !(piv4 < 1e-4 * std::fabs(U[3][3]))) return 0;            // neither rank 5 nor rank 4
    // (c^2, c s, s^2) up to a factor -> the angle
    auto ang3 = [](double a, double b, double c) { return 2 * (std::fabs(a) >= std::fabs(c) ? std::atan2(b, a) : std::atan2(c, b)); };
    // right vector: (1, x1, x1^2) x (1, x2), index 2i + j -> the angles of the first and of the middle joint
    auto right = [&](const double* v, double& qa, double& qb) {
        const int jc = v[1] * v[1] + v[3] * v[3] + v[5] * v[5] > v[0] * v[0] + v[2] * v[2] + v[4] * v[4];
        qa = ang3(v[jc], v[2 + jc], v[4 + jc]);
        int ir = 0; double best = -1;
        for (int i = 0; i < 3; i++) { const double n = v[2 * i] * v[2 * i] + v[2 * i + 1] * v[2 * i + 1]; if (n > best) { best = n; ir = i; } }
        qb = 2 * std::atan2(v[2 * ir + 1], v[2 * ir]);
    };
    // left vector: (1, x2) x (1, x3, x3^2), index 3i + j -> the angles of the middle and of the last joint
    auto left = [&](const double* w, double& qb, double& qc) {
        int jl = 0; double best = -1;
        for (int j = 0; j < 3; j++) { const double n = w[j] * w[j] + w[3 + j] * w[3 + j]; if (n > best) { best = n; jl = j; } }
        qb = 2 * std::atan2(w[3 + jl], w[jl]);
        const int il = w[3] * w[3] + w[4] * w[4] + w[5] * w[5] > w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
        qc = ang3(w[3 * il], w[3 * il + 1], w[3 * il + 2]);
    };
    // the three angles solve the four equations: the eliminated pair, and the six angles into o
    auto finish = [&](double qa, double qb, double qc, double* o) {
        const double ua[2] = {std::cos(qa / 2), std::sin(qa / 2)}, ub[2] = {std::cos(qb / 2), std::sin(qb / 2)}, uc[2] = {std::cos(qc / 2), std::sin(qc / 2)};
        double mon[16];
        for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) { const double ab = ua[a] * ub[b]; for (int c = 0; c < 2; c++) { const double abc = ab * uc[c]; mon[8 * a + 4 * b + 2 * c] = abc * ch; mon[8 * a + 4 * b + 2 * c + 1] = abc * sh; } }
        double res = 0, y[4], m[4];
        for (int j = 0; j < 4; j++) {
            double r = 0, s = 0; for (int n = 0; n < 16; n++) { r += dl.C[j][n] * mon[n]; s += dl.Bq[j][n] * mon[n]; }
            res = std::max(res, std::fabs(r)); y[j] = s;
        }
        if (!(res < tol)) return false;
        for (int i = 0; i < 4; i++) m[i] = dl.Rinv[4 * i] * y[0] + dl.Rinv[4 * i + 1] * y[1] + dl.Rinv[4 * i + 2] * y[2] + dl.Rinv[4 * i + 3] * y[3];
        const double mm = m[0] * m[0] + m[1] * m[1] + m[2] * m[2] + m[3] * m[3];
        if (!preview && !(std::fabs(m[0] * m[3] - m[1] * m[2]) < 1e-4 * mm)) return false;   // (c6, s6) x (c5, s5), index 2e + f
        const bool col0 = m[0] * m[0] + m[2] * m[2] >= m[1] * m[1] + m[3] * m[3], row0 = m[0] * m[0] + m[1] * m[1] >= m[2] * m[2] + m[3] * m[3];
        const double q6 = 2 * std::atan2(col0 ? m[2] : m[3], col0 ? m[0] : m[1]), q5 = 2 * std::atan2(row0 ? m[1] : m[3], row0 ? m[0] : m[2]);
        if (dl.alt) { o[0] = th; o[1] = qa; o[2] = qb; o[3] = qc; } else { o[0] = qa; o[1] = qb; o[2] = qc; o[3] = th; }
        o[4] = q5; o[5] = q6;
        return true;
    };
    if (simple) {
        double z[6], t[6], v[6], w[6];
        z[5] = 1; t[5] = 1;
        for (int k = 4; k >= 0; k--) {
            double s = 0, u = 0;
            for (int j = k + 1; j < 6; j++) { s += U[k][j] * z[j]; u += U[j][k] * t[j]; }
            z[k] = -s / U[k][k]; t[k] = -u;
        }
        for (int k = 0; k < 6; k++) { v[cp[k]] = z[k]; w[rp[k]] = t[k]; }
        if(correct){
            const double g[]={-2.*pw[1],.5*pw[0]-1.5*pw[2],pw[1]-pw[3],1.5*pw[2]-.5*pw[4],2.*pw[3]};
            double slope=0.;
            for(int i=0;i<6;i++){
                double row=0.;
                for(int j=0;j<6;j++){
                    int h=6*i+j;
                    row+=v[j]*(g[0]*dl.D[0][h]+g[1]*dl.D[1][h]+g[2]*dl.D[2][h]+g[3]*dl.D[3][h]+g[4]*dl.D[4][h]);
                }
                slope+=w[i]*row;
            }
            if(std::abs(U[5][5]) < ROOT_TOL*std::abs(slope))
                return dixon_read(dl,th-U[5][5]/slope,q,tol,nullptr,true,false);
        }
        double qa, qbr, qb, qc;
        right(v, qa, qbr); left(w, qb, qc);
        if (!preview && !(std::fabs(wrap(qb - qbr)) < 1e-3)) return 0;
        return finish(qa, qb, qc, q[0]) ? 1 : 0;
    }
    // Rank 4: two null vectors on each side, from the four steps of the elimination that were made.
    double V[2][6], W[2][6];
    for (int f = 0; f < 2; f++) {
        double z[6], t[6]; z[4] = t[4] = f == 0; z[5] = t[5] = f == 1;
        for (int k = 3; k >= 0; k--) {
            double s = 0, u = 0;
            for (int j = k + 1; j < 6; j++) { s += U[k][j] * z[j]; if (j < 4 || k < 4) u += U[j][k] * t[j]; }
            z[k] = -s / U[k][k]; t[k] = -u;
        }
        double nv = 0, nw = 0;
        for (int k = 0; k < 6; k++) { nv += z[k] * z[k]; nw += t[k] * t[k]; }
        nv = 1 / std::sqrt(nv); nw = 1 / std::sqrt(nw);
        for (int k = 0; k < 6; k++) { V[f][cp[k]] = z[k] * nv; W[f][rp[k]] = t[k] * nw; }
    }
    // The two vectors a p + b q that are products, in the span of the unit vectors p and q.  The entry (i, j) of the array of
    // a vector, i the index in the factor of length three and j in the factor of length two, is x[ls * i + ss * j].  For a
    // product the 2 x 2 minors of the array vanish, and so does  x1j^2 - x0j x2j  (the factor of length three is
    // (c^2, c s, s^2)): quadratics in (a, b) with the same two roots; the one with the largest coefficients is solved.
    auto split = [](const double* p, const double* r, int ls, int ss, double (*out)[6]) {
        auto e = [&](const double* x, int i, int j) { return x[ls * i + ss * j]; };
        static const int IK[3][2] = {{0, 1}, {0, 2}, {1, 2}};
        double A = 0, B = 0, C = 0, size = 0;
        for (int c = 0; c < 5; c++) {
            double a, b, d;
            if (c < 3) {
                const int i = IK[c][0], k = IK[c][1];
                a = e(p, i, 0) * e(p, k, 1) - e(p, i, 1) * e(p, k, 0); d = e(r, i, 0) * e(r, k, 1) - e(r, i, 1) * e(r, k, 0);
                b = e(p, i, 0) * e(r, k, 1) + e(r, i, 0) * e(p, k, 1) - e(p, i, 1) * e(r, k, 0) - e(r, i, 1) * e(p, k, 0);
            } else {
                const int j = c - 3;
                a = e(p, 1, j) * e(p, 1, j) - e(p, 0, j) * e(p, 2, j); d = e(r, 1, j) * e(r, 1, j) - e(r, 0, j) * e(r, 2, j);
                b = 2 * e(p, 1, j) * e(r, 1, j) - e(p, 0, j) * e(r, 2, j) - e(r, 0, j) * e(p, 2, j);
            }
            const double sz = std::max(std::fabs(a), std::max(std::fabs(b), std::fabs(d)));
            if (sz > size) { size = sz; A = a; B = b; C = d; }
        }
        const double disc = B * B - 4 * A * C;
        if (!(size > 1e-8) || !(disc > 1e-10 * size * size)) return false;      // no two separate products
        const double w = -0.5 * (B + (B >= 0 ? std::sqrt(disc) : -std::sqrt(disc)));
        for (int k = 0; k < 6; k++) { out[0][k] = w * p[k] + A * r[k]; out[1][k] = C * p[k] + w * r[k]; }
        for (int n = 0; n < 2; n++) {                                           // each is a product by every one of the conditions
            const double* x = out[n]; double xx = 0, worst = 0;
            for (int k = 0; k < 6; k++) xx += x[k] * x[k];
            for (int c = 0; c < 3; c++) worst = std::max(worst, std::fabs(e(x, IK[c][0], 0) * e(x, IK[c][1], 1) - e(x, IK[c][0], 1) * e(x, IK[c][1], 0)));
            for (int j = 0; j < 2; j++) worst = std::max(worst, std::fabs(e(x, 1, j) * e(x, 1, j) - e(x, 0, j) * e(x, 2, j)));
            if (!(worst < 1e-6 * xx)) return false;
        }
        return true;
    };
    double Vs[2][6], Ws[2][6];
    const bool got_v=split(V[0],V[1],2,1,Vs);
    if(!got_v && !proposed)return 0;
    const bool got_w=split(W[0],W[1],1,3,Ws);
    if(!got_v || !got_w) {
        // When both solutions share an outer joint of the retained triple,
        // every vector on one side can have the monomial structure. Read
        // the two angles from the opposite side. Each of the four original
        // equations then becomes linear in the other half-angle pair.
        if(!proposed || got_v==got_w)return 0;
        for(int r=0;r<2;++r){
            double a=0,b=0,c=0;
            if(got_v)right(Vs[r],a,b);else left(Ws[r],b,c);
            const double t=got_v?a:c;
            const double u[2]={std::cos(t*.5),std::sin(t*.5)};
            const double v[2]={std::cos(b*.5),std::sin(b*.5)};
            double x=0,y=0,best=0;
            for(int j=0;j<4;++j){
                double e[2]={};
                for(int i=0;i<2;++i)for(int k=0;k<2;++k)for(int z=0;z<2;++z){
                    int l=4*k+(got_v?8*i+2*z:2*i+8*z);
                    e[z]+=u[i]*v[k]*(ch*dl.C[j][l]+sh*dl.C[j][l+1]);
                }
                double d=e[0]*e[0]+e[1]*e[1];
                if(d>best){best=d;x=e[0];y=e[1];}
            }
            if(!(best>1.e-20))return 0;
            (got_v?c:a)=2*std::atan2(-x,y);
            if(!finish(a,b,c,q[r]))return 0;
        }
        *proposed=true;
        return 2;
    }
    double qa[2], qbr[2], qb[2], qc[2];
    for (int n = 0; n < 2; n++) { right(Vs[n], qa[n], qbr[n]); left(Ws[n], qb[n], qc[n]); }
    int n = 0; double o[6];
    for (int r = 0; r < 2; r++) for (int l = 0; l < 2; l++) {
        if (!(std::fabs(wrap(qb[l] - qbr[r])) < 1e-3) || !finish(qa[r], qb[l], qc[l], o)) continue;
        if (n == 2) return 0;                                                   // more than two: the pairs are not told apart
        std::memcpy(q[n++], o, sizeof o);
    }
    return n == 2 ? 2 : 0;
}

// The Dixon matrix of four polynomials that are linear in each of three unknowns, with coefficients C[j][2 p + d] linear in
// the hidden unknown x (d = 0: constant part, 1: the part times x; p = 4a + 2b + c): D(x) = sum D[m] x^m, m = 0 .. 4, 6 x 6.
// Every entry is a sum of 4 x 4 minors of the 4 x 8 coefficient matrix; the minors come from the 2 x 2 minors of its rows
// (0, 1) and (2, 3).
void dixon_matrix(const double C[4][16], double D[5][36]) {
    double top[28][3], bot[28][3]; int id = 0;
    for (int p = 0; p < 8; p++) for (int q = p + 1; q < 8; q++, id++)
        for (int h = 0; h < 2; h++) {
            const double* r0 = C[2 * h]; const double* r1 = C[2 * h + 1]; double* o = h ? bot[id] : top[id];
            const double a0 = r0[2 * p], a1 = r0[2 * p + 1], b0 = r1[2 * q], b1 = r1[2 * q + 1];
            const double c0 = r0[2 * q], c1 = r0[2 * q + 1], d0 = r1[2 * p], d1 = r1[2 * p + 1];
            o[0] = a0 * b0 - c0 * d0; o[1] = a0 * b1 + a1 * b0 - c0 * d1 - c1 * d0; o[2] = a1 * b1 - c1 * d1;
        }
    static const double SGN[6] = {1, -1, 1, 1, -1, 1};
    double PL[NSUB][5];
    for (int s = 0; s < NSUB; s++) {
        if (!SUB_USED[s]) continue;
        double a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0;
        for (int z = 0; z < 6; z++) {
            const double* t = top[SUB_TOP[s][z]]; const double* b = bot[SUB_BOT[s][z]]; const double sg = SGN[z];
            a0 += sg * (t[0] * b[0]); a1 += sg * (t[0] * b[1] + t[1] * b[0]); a2 += sg * (t[0] * b[2] + t[1] * b[1] + t[2] * b[0]);
            a3 += sg * (t[1] * b[2] + t[2] * b[1]); a4 += sg * (t[2] * b[2]);
        }
        PL[s][0] = a0; PL[s][1] = a1; PL[s][2] = a2; PL[s][3] = a3; PL[s][4] = a4;
    }
    std::memset(D, 0, 5 * 36 * sizeof(double));
    for (int z = 0; z < NNZ; z++) {
        const double v = NZ_V[z]; const double* p = PL[NZ_S[z]]; const int e = NZ_E[z];
        for (int m = 0; m < 5; m++) D[m][e] += v * p[m];
    }
}

inline bool inverse6(const double* A, double* Ai) {
    double a[6][12];
    for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++) { a[i][j] = A[6 * i + j]; a[i][6 + j] = i == j; }
    for (int c = 0; c < 6; c++) {
        int p = c; for (int r = c + 1; r < 6; r++) if (std::fabs(a[r][c]) > std::fabs(a[p][c])) p = r;
        if (std::fabs(a[p][c]) < 1e-300) return false;
        if (p != c) for (int j = 0; j < 12; j++) std::swap(a[p][j], a[c][j]);
        const double inv = 1 / a[c][c];
        for (int j = 0; j < 12; j++) a[c][j] *= inv;
        for (int r = 0; r < 6; r++) if (r != c) { const double f = a[r][c]; if (f != 0) for (int j = 0; j < 12; j++) a[r][j] -= f * a[c][j]; }
    }
    for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++) Ai[6 * i + j] = a[i][6 + j];
    return true;
}

// The real roots of the hidden angle from the Dixon matrix.  The hidden angle is turned by the one of four angles that gives
// the best conditioned leading matrix L; with X[m] = L^-1 D'[m] the roots are the eigenvalues of the companion matrix of
// x^4 + X3 x^3 + X2 x^2 + X1 x + X0.  Its eigenvalues +-i (four times each) belong to no solution; their invariant subspace is
// [y; -y], y in the null space of K = [[E, F], [F, -E]], E = I + X0 - X2, F = X1 - X3 (rank 4).  With an orthonormal basis Yp
// of the rows of K, the companion matrix restricted to the complement [[I, Yp'], [I, -Yp']] / sqrt(2) is 16 x 16.
// nreal: the number of eigenvalues that count as real, -1 if one is too close to tell (as in roots_q4_16).
// Returns the number of roots in th, or -1 if the matrix is not fit for this target (limit: the condition number of L).
int dixon_roots16(const double D[5][36], double* th, int* nreal, double limit, RootSpectrum* spectrum = nullptr) {
    static const double BIN[5][5] = {{1, 0, 0, 0, 0}, {1, 1, 0, 0, 0}, {1, 2, 1, 0, 0}, {1, 3, 3, 1, 0}, {1, 4, 6, 4, 1}};
    double best = 1e300, bt = 0, delta = 0, binv[36];
    for (int i = 0; i < 4; i++) {
        const double t = std::tan(DELTAS[i] / 2), mt = -t; double L[36], Li[36], nl = 0, ni = 0;
        for (int e = 0; e < 36; e++) L[e] = D[4][e] + mt * (D[3][e] + mt * (D[2][e] + mt * (D[1][e] + mt * D[0][e])));
        if (!inverse6(L, Li)) continue;
        for (int j = 0; j < 6; j++) { double s = 0, u = 0; for (int r = 0; r < 6; r++) { s += std::fabs(L[6 * r + j]); u += std::fabs(Li[6 * r + j]); } nl = std::max(nl, s); ni = std::max(ni, u); }
        const double cn = nl * ni;
        if (cn < best) { best = cn; bt = t; delta = DELTAS[i]; std::memcpy(binv, Li, sizeof binv); }
        if (cn < 1e3) break;
    }
    if (!(best <= limit)) return -1;
    const double pw[5] = {1, bt, bt * bt, bt * bt * bt, bt * bt * bt * bt};
    double X[4][36];
    for (int j = 0; j < 4; j++) {
        double rot[5], Dj[36];
        for (int m = 0; m < 5; m++) {
            double c = 0;
            for (int i = 0; i <= m && i <= j; i++) { const int l = j - i; if (l > 4 - m) continue; c += BIN[m][i] * pw[m - i] * BIN[4 - m][l] * ((l & 1) ? -pw[l] : pw[l]); }
            rot[m] = c;
        }
        for (int e = 0; e < 36; e++) Dj[e] = rot[0] * D[0][e] + rot[1] * D[1][e] + rot[2] * D[2][e] + rot[3] * D[3][e] + rot[4] * D[4][e];
        for (int r = 0; r < 6; r++) for (int c = 0; c < 6; c++) { double v = 0; for (int k = 0; k < 6; k++) v += binv[6 * r + k] * Dj[6 * k + c]; X[j][6 * r + c] = v; }
    }
    double E[36], F[36], K[12][12];
    for (int e = 0; e < 36; e++) { E[e] = X[0][e] - X[2][e]; F[e] = X[1][e] - X[3][e]; }
    for (int i = 0; i < 6; i++) E[7 * i] += 1;
    for (int r = 0; r < 6; r++) for (int c = 0; c < 6; c++) { K[r][c] = E[6 * r + c]; K[r][6 + c] = F[6 * r + c]; K[6 + r][c] = F[6 * r + c]; K[6 + r][6 + c] = -E[6 * r + c]; }
    // The independent rows of K, nr of them.  Four in general: the roots +-i then have four eigenvectors each.  Two, or none,
    // on an arm in which the joint between two axes can bring them onto one line: a product of three joint factors then
    // vanishes at +-i for every target, and the roots +-i have five or six eigenvectors each.  The null space of K is taken
    // out as it is, and the matrix that is left is (12 + nr) square.
    double yp[4][12], n2[12], first = 0, size2 = 1;
    for (int m = 0; m < 4; m++) for (int e = 0; e < 36; e++) size2 = std::max(size2, X[m][e] * X[m][e]);
    for (int r = 0; r < 12; r++) { double v = 0; for (int c = 0; c < 12; c++) v += K[r][c] * K[r][c]; n2[r] = v; }
    int nr = 4;
    for (int j = 0; j < 4; j++) {
        int p = 0; for (int r = 1; r < 12; r++) if (n2[r] > n2[p]) p = r;
        if (j == 0) { first = n2[p]; if (!(first > 1e-16 * size2)) { nr = 0; break; } }      // K vanishes against the matrices it is made of
        if (!(n2[p] > 1e-16 * first)) { nr = j; break; }
        for (int pass = 0; pass < 2; pass++) for (int i = 0; i < j; i++) { double d = 0; for (int c = 0; c < 12; c++) d += K[p][c] * yp[i][c]; for (int c = 0; c < 12; c++) K[p][c] -= d * yp[i][c]; }
        double v = 0; for (int c = 0; c < 12; c++) v += K[p][c] * K[p][c];
        if (!(v > 1e-16 * first)) return -1;
        const double inv = 1 / std::sqrt(v);
        for (int c = 0; c < 12; c++) yp[j][c] = K[p][c] * inv;
        n2[p] = 0;
        for (int r = 0; r < 12; r++) if (n2[r] > 0) {
            double d = 0, w = 0; for (int c = 0; c < 12; c++) d += K[r][c] * yp[j][c];
            for (int c = 0; c < 12; c++) { K[r][c] -= d * yp[j][c]; w += K[r][c] * K[r][c]; }
            n2[r] = w;
        }
    }
    if (nr == 4) { for (int r = 0; r < 12; r++) if (n2[r] > 1e-16 * first) return -1; }   // more than four independent rows: other roots at +-i
    else if (nr & 1) return -1;                                                // the rows of K come in pairs
    const int n = 12 + nr;                                                     // the size of the matrix that is left
    double A[256]; std::memset(A, 0, sizeof A);
    for (int i = 0; i < 6; i++) A[n * i + 6 + i] = 1;
    for (int r = 0; r < 6; r++) for (int c = 0; c < 6; c++) {
        A[n * (6 + r) + c] = 0.5 * ((r == c) - X[0][6 * r + c] - X[2][6 * r + c]);
        A[n * (6 + r) + 6 + c] = -0.5 * (X[1][6 * r + c] + X[3][6 * r + c]);
    }
    for (int r = 0; r < 6; r++) for (int j = 0; j < nr; j++) {
        double v = 0; for (int c = 0; c < 6; c++) v += E[6 * r + c] * yp[j][c] + F[6 * r + c] * yp[j][6 + c];
        A[n * (6 + r) + 12 + j] = -0.5 * v;
    }
    for (int j = 0; j < nr; j++) for (int c = 0; c < 6; c++) {
        double a = 0, b = 0;
        for (int r = 0; r < 6; r++) { a += yp[j][6 + r] * ((r == c) + X[0][6 * r + c] + X[2][6 * r + c]); b += yp[j][6 + r] * (X[1][6 * r + c] + X[3][6 * r + c]); }
        A[n * (12 + j) + c] = 0.5 * a; A[n * (12 + j) + 6 + c] = 0.5 * b;
    }
    double SY[12][4];
    for (int r = 0; r < 6; r++) for (int j = 0; j < nr; j++) {
        SY[r][j] = 2 * yp[j][6 + r];
        double v = 0; for (int c = 0; c < 6; c++) v += (-(r == c) + X[0][6 * r + c] - X[2][6 * r + c]) * yp[j][c] + F[6 * r + c] * yp[j][6 + c];
        SY[6 + r][j] = v;
    }
    for (int i = 0; i < nr; i++) for (int j = 0; j < nr; j++) { double v = 0; for (int r = 0; r < 12; r++) v += yp[i][r] * SY[r][j]; A[n * (12 + i) + 12 + j] = 0.5 * v; }
    double wr[16], wi[16];
    balanc(A, n); elmhes(A, n);
    if (!hqr(A, n, wr, wi)) return -1;
    const double slack = 4 * best * std::sqrt(std::numeric_limits<double>::epsilon());
    int k = 0; bool doubt = false;
    for (int i = 0; i < n; i++) {
        const double im = 2 * std::fabs(wi[i]) / (1 + wr[i] * wr[i] + wi[i] * wi[i]);
        if (im <= ROOT_TOL) {
            if (spectrum) spectrum->put(k, wr[i], wi[i], 1., delta, slack);
            th[k++] = wrap(delta + 2 * std::atan(wr[i]));
        }
        else if (im <= ROOT_TOL + slack) doubt = true;
    }
    *nreal = doubt ? -1 : k;
    std::sort(th, th + k);
    int u = 0;
    for (int i = 0; i < k; i++) if (u == 0 || th[i] - th[u - 1] > 1e-9) th[u++] = th[i];
    return u;
}

// Whether the pair of joints p + 1, p + 2 can be eliminated by a Dixon loop: its axes are skew and far enough from coplanar.
// For the five pairs of the arm this is the mutual moment found when the links were set.  The pair p = 5, joints 6 and 1, is
// joined by the target: cls is the class of the target, 0 for skew axes, and 4 if they are skew but closer to coplanar than
// FIT_MIN.
inline bool pair_skew(const Robot& rb, int p, int cls) { return p == 5 ? cls == 0 : rb.pair_mu[p] >= FIT_MIN; }

// The hidden joint of set j is the fourth joint of the loop that starts as the set does (alt = 0) and the first joint of the
// loop that starts three joints later (alt = 1).  Each of the two loops eliminates its last two joints.
inline int dixon_pair(int j, int alt) { return ((alt ? j + 3 : j) + 4) % 6; }

// How far the joints g + 1, g + 2, g + 3 are from a group in which the middle joint can bring the axes of the two outer joints
// onto one line (0 if it can; such a posture is singular).  ga: the link between the first two joints, gb: the link between
// the last two.  With i the imaginary unit, a joint at tan(q / 2) = +-i is the factor 1 +- i k, and (1 + i k)(1 - i k) = 0.
// The product  (1 + i k) ga e gb (1 + s i k),  e = 1 or k, s = -1 for the same direction of the two axes and +1 for opposite
// directions, is  X - s k X k + i (k X + s X k)  with X = ga e gb.  It vanishes for a real angle of the middle joint if its
// values for e = 1 and e = k are dependent over the reals: the measure is the smaller singular value of these two vectors of
// 16 numbers.  Where it vanishes the whole left side of a loop vanishes for every target: a root that belongs to no solution.
inline double fold_measure(const double* ga, const double* gb) {
    double X[2][8], t[8]; dqmul(ga, gb, X[0]); dq_kright(ga, 1, t); dqmul(t, gb, X[1]);
    double best = 1e300;
    for (int s = -1; s <= 1; s += 2) {
        double P[2][16];
        for (int e = 0; e < 2; e++) {
            double kx[8], xk[8], kxk[8]; dq_kleft(X[e], 1, kx); dq_kright(X[e], 1, xk); dq_kright(kx, 1, kxk);
            for (int c = 0; c < 8; c++) { P[e][c] = X[e][c] - s * kxk[c]; P[e][8 + c] = kx[c] + s * xk[c]; }
        }
        double uu = 0, vv = 0, uv = 0;
        for (int c = 0; c < 16; c++) { uu += P[0][c] * P[0][c]; vv += P[1][c] * P[1][c]; uv += P[0][c] * P[1][c]; }
        const double lam = 0.5 * ((uu + vv) - std::sqrt((uu - vv) * (uu - vv) + 4 * uv * uv));
        best = std::min(best, std::sqrt(std::max(lam, 0.0)));
    }
    return best;
}

// A Dixon matrix is singular for every angle if the eliminated pair is coplanar or the three unknown joints of the loop (the
// left joints other than the hidden one) are a special group, and it is badly conditioned near these cases.  The three unknown
// joints start at the joint g + 1; if the target does not enter this group (g <= 3), it must be far enough from special.
// The same holds if the middle one of the three unknown joints can bring the axes of the two others onto one line (fold_tau).
inline bool dixon_usable(const Robot& rb, int j, int alt, int cls) {
    const int g = alt ? (j + 4) % 6 : j;
    return pair_skew(rb, dixon_pair(j, alt), cls) && (g > 3 || (rb.group_tau[g] >= FIT_MIN && rb.fold_tau[g] >= FIT_MIN));
}
// Whether the hidden angle of set j can come from a Dixon matrix.
inline bool dixon_possible(const Robot& rb, int j, int cls) { return dixon_usable(rb, j, 0, cls) || dixon_usable(rb, j, 1, cls); }

// The roots of the hidden angle of set j (joint j + 4, counted from 1) by the Dixon matrix of one of its two loops, and in dl
// what the loop keeps for reading the solutions (see dixon_read).  cj: the chain of set j.  Returns -1 if no loop can be used
// or the matrix is not fit for this target; the caller then solves the 16 x 16 problem of the eight equations.
int dixon_set_roots(const Robot& rb, const double* T, int j, int cls, const Chain& cj, double* th, int* nreal, DixonLoop& dl,
                    RootSpectrum* spectrum = nullptr) {
    for (int alt = 0; alt < 2; alt++) {
        if (!dixon_usable(rb, j, alt, cls)) continue;
        const int L = alt ? (j + 3) % 6 : j;
        Chain other; const Chain* c = &cj;
        if (L != cj.k) { make_chain(rb, L, T, other); c = &other; }
        double C[4][16], Bq[4][16];
        if (!pair_equations(*c, C, Bq, dl.Rinv)) continue;
        if (alt) {                                                             // the hidden joint first: index 8b + 4c + 2d + a
            for (int jj = 0; jj < 4; jj++) for (int m = 0; m < 16; m++) { const int to = ((m & 7) << 1) | (m >> 3); dl.C[jj][to] = C[jj][m]; dl.Bq[jj][to] = Bq[jj][m]; }
        } else { std::memcpy(dl.C, C, sizeof C); std::memcpy(dl.Bq, Bq, sizeof Bq); }
        dl.alt = alt;
        dixon_matrix(dl.C, dl.D);
        const int n = dixon_roots16(dl.D, th, nreal, DIXON_LIMIT, spectrum);
        if (n >= 0) return n;
    }
    return -1;
}

// -------------------------------------------------------------- paired solutions
// G maps e(q2) x e(q3) x e(q4) to the dual quaternion F1 z2 F2 z3 F3 z4, with
// e(q) = (cos(q/2), sin(q/2)). H is left multiplication by the quaternion k.
// If G (M2 x M3 x M4) = +/- H G with orthogonal factors, increasing q1 by pi
// and applying the three factors preserves FK, independently of the target.
// Here x in a tensor expression denotes the Kronecker product.
namespace paired_octic {
constexpr int SET = 2;                       // retain q5, q6, q1 in that order
constexpr double EPS = std::numeric_limits<double>::epsilon();

bool initialize(Robot& rb) {
    double G[64], HG[64], X[8 * 16] = {};
    for (int j = 0; j < 8; ++j) {
        double a[8], tmp[8], h[8];
        std::copy_n(rb.gF[0], 8, a);
        for (int k = 0; k < 3; ++k) {
            if (j & (4 >> k)) { dq_kright(a, 1, tmp); std::copy_n(tmp, 8, a); }
            if (k < 2) { dqmul(a, rb.gF[k + 1], tmp); std::copy_n(tmp, 8, a); }
        }
        dq_kleft(a, 1, h);
        for (int i = 0; i < 8; ++i) {
            G[8*i+j] = a[i];
            X[16*i+j] = HG[8*i+j] = h[i];
        }
        X[16*j+8+j] = 1;
    }
    double A[64]; std::copy_n(G, 64, A);
    if (!(solve_cond(A, 8, X, 8) < 1e8)) return false;

    for (int i=0;i<8;++i) std::copy_n(X+16*i+8,8,rb.pair_inv+8*i);
    // Vary one pair of bits at a time around the largest entry of G^-1 H G.
    // Each slice must be a scalar multiple of the corresponding 2x2 factor.
    int row = 0, col = 0; double best = 0;
    for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j) {
        const double v = std::fabs(X[16*i+j]);
        if (v > best) { best = v; row = i; col = j; }
    }
    double M[3][2][2];
    for (int k = 0; k < 3; ++k) {
        const int bit = 4 >> k, i = row & ~bit, j = col & ~bit;
        double x = X[16*i+j], y = X[16*(i+bit)+j];
        const double len = std::sqrt(x*x + y*y);
        if (!(len > 1e-10)) return false;
        const double sign = std::copysign(1., x*X[16*(i+bit)+j+bit] - y*X[16*i+j+bit]);
        x /= len; y /= len;
        M[k][0][0] = x; M[k][1][0] = y; M[k][0][1] = -sign*y; M[k][1][1] = sign*x;
        rb.pair_sign[k] = sign;
        rb.pair_offset[k] = wrap(2 * std::atan2(y, x));
    }

    // Check all 64 original coefficients, allowing one overall projective sign.
    double plus = 0, minus = 0;
    for (int j = 0; j < 8; ++j) {
        double column[8];
        for (int k = 0; k < 8; ++k)
            column[k] = M[0][k>>2][j>>2] * M[1][(k>>1)&1][(j>>1)&1] * M[2][k&1][j&1];
        for (int i = 0; i < 8; ++i) {
            double a = 0;
            for (int k = 0; k < 8; ++k) a += G[8*i+k] * column[k];
            if (!std::isfinite(a)) return false;
            plus = std::max(plus, std::fabs(a - HG[8*i+j]));
            minus = std::max(minus, std::fabs(a + HG[8*i+j]));
        }
    }
    return std::min(plus, minus) < 128 * EPS;
}

// Each equation is a + b cos(q1) + c sin(q1), with a,b,c in the nine
// products of (1,cos,sin) for q5 and q6. Verify rank [b c | a] = 6 + 2
// and that the row space splits into its odd and even parts.
struct Split { double even[2][9], odd[6][18]; bool reliable; bool chart=false; };

bool split(const Work& w, Split& s) {
    if (w.n < 8) return false;
    double A[MAXR][27];
    for (int i = 0; i < w.n; ++i) for (int j = 0; j < 9; ++j) {
        const double* r = w.R + 27*i + 3*j;
        A[i][2*j] = r[1]; A[i][2*j+1] = r[2]; A[i][18+j] = r[0];
    }
    for (int k = 0; k < 8; ++k) {
        const int begin = k < 6 ? 0 : 18, end = k < 6 ? 18 : 27;
        double norm = 0; int pivot = k;
        for (int i = k; i < w.n; ++i) {
            double d = 0;
            for (int j = begin; j < end; ++j) d += A[i][j]*A[i][j];
            if (d > norm) { norm = d; pivot = i; }
        }
        if (!(norm > 1e-16)) return false;
        const double scale = 1 / std::sqrt(norm);
        for (int j = 0; j < 27; ++j) { std::swap(A[k][j], A[pivot][j]); A[k][j] *= scale; }
        for (int i = k + 1; i < w.n; ++i) {
            double d = 0;
            for (int j = begin; j < end; ++j) d += A[i][j]*A[k][j];
            for (int j = 0; j < 27; ++j) A[i][j] -= d*A[k][j];
        }
        if (k == 5) for (int i = 6; i < w.n; ++i) {
            double d = 0;
            for (int j = 0; j < 18; ++j) d += A[i][j]*A[i][j];
            if (!(d < 1e-24)) return false;
        }
    }
    // Propagate odd coefficients through the last two row operations
    // as well, so a small pivot cannot silently amplify the odd residue.
    s.reliable=true;
    for(int i=6;i<8;++i) {
        double n=0;
        for(int j=0;j<18;++j)n+=A[i][j]*A[i][j];
        if(!(n<1.e-26))s.reliable=false;
    }
    for (int i = 0; i < 2; ++i) std::copy_n(A[i+6] + 18, 9, s.even[i]);
    for (int i = 0; i < 6; ++i) std::copy_n(A[i], 18, s.odd[i]);
    for (int i = 0; i < w.n; ++i) {
        const double* z = w.R + 27*i;
        double a = 0, b = 0, err = 0;
        for (int j = 0; j < 9; ++j) { a += s.even[0][j]*z[3*j]; b += s.even[1][j]*z[3*j]; }
        for (int j = 0; j < 9; ++j) {
            const double y = z[3*j] - a*s.even[0][j] - b*s.even[1][j];
            err += y*y;
        }
        if (!(err < 1e-23)) return false;
    }
    return true;
}

// The two even equations annihilate (1,cos(q5),sin(q5)) at the given q6.
inline void cross_at(const Split& s, double c, double z, double* v) {
    double u[2][3];
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 3; ++j) {
        const double* e = s.even[i] + 3*j;
        u[i][j] = e[0] + c*e[1] + z*e[2];
    }
    for (int k = 0; k < 3; ++k) {
        const int f = (k + 1) % 3, g = (k + 2) % 3;
        v[k] = u[0][f]*u[1][g] - u[0][g]*u[1][f];
    }
}

// If z_j are distinct approximate roots, the monic polynomial is the
// characteristic polynomial of diag(z) - w 1^T, w_j=P(z_j)/(P8 prod_{k!=j}(z_j-z_k)).
// Disjoint Gershgorin disks enlarged to radius 8 |w_j| about z_j each contain
// one root. Include a floating-point allowance for Horner evaluation. Reject
// overlapping disks and any ambiguous real/complex decision.
int separated_roots(const double* P, double shift, const double* re, const double* im, double* angles) {
    double radius[8]; int n = 0;
    for (int j = 0; j < 8; ++j) {
        const double x = re[j], y = im[j], absz = std::sqrt(x*x + y*y);
        double a = P[8], b = 0, den = P[8]*P[8], size = std::fabs(P[8]);
        for (int k = 7; k >= 0; --k) {
            const double u = a*x - b*y + P[k];
            b = a*y + b*x; a = u; size = size*absz + std::fabs(P[k]);
            if (k != j) {
                const double dx = x - re[k], dy = y - im[k];
                den *= dx*dx + dy*dy;
            }
        }
        if (!(den > 0 && std::isfinite(den))) return -1;
        radius[j] = 8 * (std::sqrt(a*a + b*b) + 64*EPS*size) / std::sqrt(den);
        if (!std::isfinite(radius[j])) return -1;
        if (y == 0) angles[n++] = wrap(shift + 2*std::atan(x));
        else if (std::fabs(y) <= radius[j] || 2*std::fabs(y) <= ROOT_TOL*(1+x*x+y*y)) return -1;
        for (int k = 0; k < j; ++k) {
            const double dx = x - re[k], dy = y - im[k], sum = radius[j] + radius[k];
            if (!(dx*dx + dy*dy > sum*sum)) return -1;
        }
    }
    return n;
}

// v = u0 x u1 must lie on the cone v0^2 = v1^2 + v2^2. Choose the pole of
// the half-angle substitution away from the roots, then form the octic.

struct Roots8 {
    int separated=-1;
    double re[8],im[8],p[9],shift,vnorm[5];
    bool valid = false;
};
inline void local_coeff(const Split& s, double angle, double* p, double* vnorm) {
    const double c=std::cos(angle), z=std::sin(angle);
    double u[2][3][3], v[3][5]={};
    for (int i=0; i<2; ++i) for(int j=0;j<3;++j) {
        const double* e=s.even[i]+3*j;
        const double a=c*e[1]+z*e[2];
        u[i][j][0]=e[0]+a; u[i][j][1]=2*(c*e[2]-z*e[1]); u[i][j][2]=e[0]-a;
    }
    for(int k=0;k<3;++k){
        const int f=(k+1)%3,g=(k+2)%3;
        for(int i=0;i<3;++i) for(int j=0;j<3;++j)
            v[k][i+j]+=u[0][f][i]*u[1][g][j]-u[0][g][i]*u[1][f][j];
    }
    for(int i=0;i<5;++i) {
        vnorm[i]=std::abs(v[0][i])+std::abs(v[1][i])+std::abs(v[2][i]);
        for(int j=0;j<5;++j)
            p[i+j]+=v[0][i]*v[0][j]-v[1][i]*v[1][j]-v[2][i]*v[2][j];
    }
}
struct Arc { double q,r; int n; };
struct Cone {
    double x[8],y[8],w[8]; int used=0;
    Arc arc[8]; int n=0;
    bool insert(double a,double b,double r) {
        if(!(r>=0 && std::isfinite(r) && std::isfinite(a) && std::isfinite(b))) return false;
        for(int i=0;i<used;++i){
            double dx=x[i]-a, dy=y[i]-b, dr=w[i]+r;
            if(!(dx*dx+dy*dy>dr*dr)) return false;
        }
        x[used]=a; y[used]=b; w[used++]=r; return true;
    }
// Rotate the half-angle chart to the real part of this conjugate pair.
    // Count one non-real root by Taylor dominance in this local chart.
    // The mapped disk is inserted back in the common chart for disjointness.
    bool local_nonreal(const Split& s,const Roots8& a,double x,double y){
        if(!(std::abs(x)<8. && std::abs(y)<1.))return false;
        const double mid=wrap(a.shift+2*std::atan(x));
        const double t=std::tan(.5*wrap(mid-a.shift)), b=1.+t*x, c=t*y;
        const double den=b*b+c*c;
        const double u=((x-t)*b+y*c)/den, v=(y*b-(x-t)*c)/den;
        if(!(std::abs(u)<0.1 && std::abs(v)>1.e-5 && std::abs(v)<0.2))return false;
        double p[9]={},vn[5]; local_coeff(s,mid,p,vn);
        double re[9]={},im[9]={};
        for(int i=8;i>=0;--i){
            for(int k=8-i;k>=0;--k) {
                const double tmp=re[k]*u-im[k]*v+(k?re[k-1]:p[i]);
                im[k]=im[k]*u+re[k]*v+(k?im[k-1]:0.);
                re[k]=tmp;
            }
        }
        double h[9];for(int i=0;i<=8;i++)h[i]=std::hypot(re[i],im[i]);
        const double cap=.25*std::abs(v),rho=std::hypot(u,v)+cap;
        double V=0,mag=0;
        for(int j=4;j>=0;--j)V=V*rho+vn[j];
        for(int j=8;j>=0;--j)mag=mag*rho+std::abs(p[j]);
        const double w=(1+rho)*(1+rho),delta=2.e-13*w*w;
        const double eps=delta*(2*V+delta)+1.e-13*mag;
        const double r=4*(h[0]+eps)/h[1];
        if(!(r>0 && r<cap))return false;
        double rest=0;
        for(int k=8;k>=2;k--)rest=rest*r+h[k];
        if(!(h[1]*r > h[0]+eps+r*r*rest))return false;
        const double l=std::hypot(1-t*u,t*v),m=l-std::abs(t)*r;
        if(!(m>0.01))return false;
        const double R=r*(1+t*t)/(l*m)+2.e-13*(1+std::abs(x)+std::abs(y));
        return R<std::abs(y) && insert(x,y,R);
    }

    bool census(const Split& s,const Roots8& a,double gap=.00055,double single=2.e-11) {
        if (!a.valid) return false;
        bool accounted[8]={};
        double q[8];
        for(int i=0;i<8;++i) {
            const double x=a.re[i], y=a.im[i];
            if (!std::isfinite(x+y)) return false;
            if (2*std::abs(y) <= ROOT_TOL*(1+x*x+y*y)) {
                q[i]=wrap(a.shift+2*std::atan(x)); continue;
            }
            // Pure non-real roots. Taylor dominance on a disk avoiding R.
            double vr=a.p[8],vi=0,dr=0,di=0;
            const double az=std::sqrt(x*x+y*y);
            double mag=std::abs(a.p[8]),dm=0,hh=0;
            for(int j=7;j>=0;--j){
                double tmp=dr*x-di*y+vr; di=dr*y+di*x+vi; dr=tmp;
                tmp=vr*x-vi*y+a.p[j]; vi=vr*y+vi*x; vr=tmp;
                hh=hh*az+dm; dm=dm*az+mag; mag=mag*az+std::abs(a.p[j]);
            }
            const double slope=std::sqrt(dr*dr+di*di);
            // Budget formation error before the subtractive squares.
            // Use the largest allowed radius in the budget, independently
            // of the final radius. Degree eight bounds the curvature
            // increase on this disk by (1.01)^6 < 1.062.
            const double cap=.01*std::abs(y),rho=az+cap;
            double V=0;
            for (int j=4;j>=0;--j) V=V*rho+a.vnorm[j];
            const double t=(1+rho)*(1+rho),delta=2e-13*t*t;
            const double err=std::hypot(vr,vi)+1.e-13*mag+delta*(2*V+delta);
            const double r=4*err/slope;
            if(!(0<r && r<cap && err+1.062*hh*r*r < slope*r && 4*r*hh<slope && insert(x,y,r)) && !(s.chart && local_nonreal(s,a,x,y))) return false;
            accounted[i]=true;
        }
        for(int i=0;i<8;++i)if(!accounted[i]){
            int k=1;
            double mid=q[i];
            for(int j=i+1;j<8;++j)if(!accounted[j]){
                double diff=wrap(q[j]-q[i]);
                if (std::abs(diff)<gap) {mid+=diff; ++k; accounted[j]=true;}
            }
            mid=wrap(q[i]+(mid-q[i])/k);
            double p[9]={},v[5];
            local_coeff(s,mid,p,v);
            double r=single;
            if (k>1) r=2.e-8;
            bool ok=false;
            for(;r<gap;r*=1.75) {
                double sum=0,vn=0;
                for(int j=8;j>=0;--j) sum=sum*r+(j==k?0:std::abs(p[j]));
                for(int j=4;j>=0;--j) vn=vn*r+v[j];
                const double t=(1+r)*(1+r), delta=2.e-13*t*t;
                const double roundoff=delta*(2*vn+delta);
                double lead=std::abs(p[k]);
                for(int j=0;j<k;++j)lead*=r;
                if(lead>sum+roundoff) {ok=true;break;}
            }
            if(!ok)return false;
            // Map the whole disk |tan((theta-mid)/2)|<=r back to the global chart.
            const double t=std::tan(.5*wrap(mid-a.shift)),den=1-r*std::abs(t);
            if(!(den>0 && insert(t,0,r*(1+t*t)/den+2.e-14))) return false;
            arc[n++]={mid,2*r+2.e-13,k};
        }
        return true;
    }
};

int roots(const Split& s, double* angles, Roots8* save=nullptr) {
    double best = 0, c = 0, z = 0, shift = 0;
    for (int j = 0; j < 16; ++j) {
        const double a = PI*j/8, x = std::cos(a), y = std::sin(a);
        double v[3]; cross_at(s, x, y, v);
        const double score = std::fabs(v[0]*v[0] - v[1]*v[1] - v[2]*v[2]);
        if (score > best) { best = score; c = -x; z = -y; shift = a - PI; }
    }
    if (!(best > 1e-16)) return -1;
    double u[2][3][3], v[3][5] = {}, P[9] = {};
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 3; ++j) {
        const double* e = s.even[i] + 3*j;
        const double a = c*e[1] + z*e[2];
        u[i][j][0] = e[0] + a; u[i][j][1] = 2*(c*e[2] - z*e[1]); u[i][j][2] = e[0] - a;
    }
    for (int k = 0; k < 3; ++k) {
        const int f = (k+1)%3, g = (k+2)%3;
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j)
            v[k][i+j] += u[0][f][i]*u[1][g][j] - u[0][g][i]*u[1][f][j];
    }
    for (int i = 0; i < 5; ++i) for (int j = 0; j < 5; ++j)
        P[i+j] += v[0][i]*v[0][j] - v[1][i]*v[1][j] - v[2][i]*v[2][j];

    double H[64] = {}, re[8], im[8];
    if (!(std::fabs(P[8]) > 0)) return -1;
    for (int j = 0; j < 8; ++j) { H[j] = -P[7-j]/P[8]; if (j) H[9*j-1] = 1; }
    balanc(H, 8);
    if (!hqr(H, 8, re, im)) return -1;
    if(save){
        save->shift=shift;std::copy_n(re,8,save->re);std::copy_n(im,8,save->im);
        std::copy_n(P,9,save->p);
        for (int j=0;j<5;++j)
            save->vnorm[j]=std::abs(v[0][j])+std::abs(v[1][j])+std::abs(v[2][j]);
        save->valid=true;
    }
    const int n=separated_roots(P, shift, re, im, angles);
    if(save)save->separated=n;
    return n;
}

// At a simple root the even equations must determine one q5, and the
// remaining 6 x 2 homogeneous system must determine q1 modulo pi.
bool lift(const Split& s, double q6, double& q5, double& q1) {
    const double c = std::cos(q6), z = std::sin(q6);
    double v[3]; cross_at(s, c, z, v);
    if (!(std::fabs(v[0]) > std::sqrt(EPS))) return false;
    const double x = v[1]/v[0], y = v[2]/v[0];
    if (!(std::fabs(x*x + y*y - 1) < 1e-5)) return false;
    const double p[9] = {1,c,z,x,x*c,x*z,y,y*c,y*z};
    double best = 0, m = 0, n = 0, a[6] = {}, b[6] = {};
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 9; ++j) {
            a[i] += s.odd[i][2*j]*p[j];
            b[i] += s.odd[i][2*j+1]*p[j];
        }
        const double d = a[i]*a[i] + b[i]*b[i];
        if (d > best) { best = d; m = a[i]; n = b[i]; }
    }
    if (!(best > EPS)) return false;
    for (int i = 0; i < 6; ++i) if (!(std::fabs(a[i]*n - m*b[i]) <= 1e-5*best)) return false;
    q1 = std::atan2(m, -n); q5 = std::atan2(y, x);
    return true;
}

bool partner(const Robot& rb, const double* T, const double* q, double* other) {
    other[0] = wrap(q[0] + PI); other[4] = q[4]; other[5] = q[5];
    for (int j = 1; j < 4; ++j) other[j] = wrap(q[j]*rb.pair_sign[j-1] + rb.pair_offset[j-1]);
    double M[16], X[16]; std::copy_n(rb.B, 16, M);
    for (int j = 0; j < 6; ++j) {
        rz_left(std::cos(other[j]), std::sin(other[j]), rb.F[j], X);
        mul44(M, X, M);
    }
    for (int i = 0; i < 12; ++i) if (!(std::fabs(M[i] - T[i]) < rb.tol)) return false;
    return true;
}

// Account for exactly two distinct, FK-verified configurations at every
// real root BEFORE applying output filters. Any doubt discards the whole try.
int solve_pairs(const Robot& rb, const double* T, Chain& ch, Work& w, double* Q, bool quick = false,
                Split* keep=nullptr, Roots8* save=nullptr) {
    make_chain(rb, SET, T, ch);
    build_equations(rb, ch, w);
    Split tmp_s; Split& s=keep?*keep:tmp_s;
    if (!split(w, s)) return -1;
    double angles[8];
    const int nr = roots(s, angles,save);
    // An effectively vanishing polynomial can be rounded to one with no
    // real root. Never certify an empty result by this reduction alone.
    if (nr <= 0) return -1;
    for (int i = 0; i < nr; ++i) {
        double q1, q5, temp[12]; bool cont = false, singular = false;
        if (!lift(s, angles[i], q5, q1)) return -1;
        if (complete(ch, w.W, q5, angles[i], q1, temp, 0, &cont) != 1 || cont) return -1;
        double* q = Q + 12*i;
        for (int j = 0; j < 6; ++j) q[(j+SET)%6] = temp[j];
        if (!(polish(rb, T, q, singular, nullptr, nullptr, quick) < rb.tol) || singular) return -1;
        for (int j = 0; j < 6; ++j) q[j] = wrap(q[j]);
        if (!partner(rb, T, q, q+6)) return -1;

        for (int side = 0; side < 2; ++side) {
            const double* row = q + 6*side;
            if (!(std::fabs(wrap(row[5] - angles[i])) <= 1e-5 && std::fabs(wrap(row[4] - q5)) <= 1e-5 &&
                  std::fabs(wrap(row[0] - q1 - side*PI)) <= 1e-5)) return -1;
            // Near the classification boundary the two numerical paths can
            // round to different sides. Keep the original solve in that band.
            const double d = std::sqrt(EPS);
            if (near_singular(rb, row, NEAR_SIGMA*(1+d)) && !near_singular(rb, row, NEAR_SIGMA*(1-d))) return -1;
            for (int k = 0; k < 2*i + side; ++k) {
                double norm = 0;
                for (int j = 0; j < 6; ++j) { double diff = wrap(row[j] - Q[6*k+j]); norm += diff*diff; }
                if (!(norm > 1e-10)) return -1;
            }
        }
    }
    return 2*nr;
}
// Include inside paired_octic after solve_pairs.
inline bool project(const Robot& rb,const double* T,const Arc& v,const Split& s){
    // Enclose q5 by one non-vanishing even equation evaluated on the q6 arc.
    const double c=std::cos(v.q),z=std::sin(v.q);
    double score=0, lo=0, hi=0, mid=0;
    for (int i=0;i<2;++i) {
        double x[3],dx[3];
        for(int j=0;j<3;++j){
            const double* a=s.even[i]+3*j;
            x[j]=a[0]+a[1]*c+a[2]*z; dx[j]=-a[1]*z+a[2]*c;
        }
        const double amp=std::sqrt(x[1]*x[1]+x[2]*x[2]);
        if (!(amp>score+1.e-8))continue;
        const double w=(std::abs(dx[0])+std::sqrt(dx[1]*dx[1]+dx[2]*dx[2])+v.r)*v.r+2.e-12;
        const double a=(std::abs(x[0])-w)/amp,b=(std::abs(x[0])+w)/amp;
        if(!(a>.9990 && a<=1))continue;
        score=amp;lo=std::acos(std::min(1.,b));hi=std::acos(a);
        mid=std::atan2(x[2],x[1])+(x[0]>0?PI:0);
    }
    if(!score)return false;
    double h6[16],h5[16],h4[16],A[16];
    mul44(T,rb.Fi[5],h6);
    rz_left(c,-z,rb.Fi[4],A); mul44(h6,A,h5);
    auto len=[](const double* a){return std::sqrt(a[3]*a[3]+a[7]*a[7]+a[11]*a[11]);};
    const double reach=len(h6)+len(rb.Fi[4])+len(rb.Fi[3])+1.e-8;
    const double lip=std::sqrt(1+4*reach*reach);
    // Interpolate the fourth twist between its endpoints for fixed q6.
    // D=Ad(E rotation) D0 has second derivative norm <= sqrt(1+4*reach^2).
    const double w=(hi-lo)*.5+1.e-10;
    const double margin=NEAR_SIGMA-1e-8-lip*(1.415*v.r+.5*w*w);
    if(!(margin>1.e-6))return false;
    auto twist=[](const double* a,double* b){
        b[0]=a[7]*a[10]-a[11]*a[6]; b[1]=a[11]*a[2]-a[3]*a[10]; b[2]=a[3]*a[6]-a[7]*a[2];
        b[3]=a[2]; b[4]=a[6]; b[5]=a[10];
    };
    double basis[3][6];
    twist(rb.B,basis[0]); twist(h5,basis[1]); twist(h6,basis[2]);
    auto dot=[](const double* a,const double* b){
        double m=0;for(int j=0;j<6;++j)m+=a[j]*b[j];return m;
    };
    // Solve for the three coefficients. Recompute the actual residual.
    double L[3][3];
    for(int i=0;i<3;++i)for(int j=0;j<=i;++j){
        double m=dot(basis[i],basis[j]);
        for(int k=0;k<j;++k)m-=L[i][k]*L[j][k];
        if(i==j){if(!(m>1.e-12))return false;L[i][j]=1/std::sqrt(m);}
        else L[i][j]=m*L[j][j];
    }
    auto end=[&](double angle,double* x){
        rz_left(std::cos(angle),-std::sin(angle),rb.Fi[3],A);mul44(h5,A,h4);
        double t[6];twist(h4,t);
        for(int j=0;j<3;++j){double m=dot(basis[j],t);for(int k=0;k<j;++k)m-=x[k]*L[j][k];x[j]=m*L[j][j];}
        for(int j=2;j>=0;--j){
            for(int k=j+1;k<3;++k)x[j]-=L[k][j]*x[k];
            x[j]*=L[j][j];
        }
        for(int j=0;j<3;++j)for(int k=0;k<6;++k)t[k]-=x[j]*basis[j][k];
        return std::sqrt(dot(t,t));
    };
    for (double sign:{-1.,1.}){
        double a[3],b[3];
        const double p=end(mid+sign*lo,a),q=end(mid+sign*hi,b);
        double n=1;
        for(int j=0;j<3;++j)if(a[j]*b[j]>0)n+=std::min(a[j]*a[j],b[j]*b[j]);
        if(!(std::max(p,q)<margin*std::sqrt(n)))return false;
    }
    return true;
}
// The first and fifth axes span a plane together with the sixth one.
// Get a uniform column-combination residual on a whole (q5,q6) rectangle.
inline bool cover_rect(const Robot& rb,const double* T,const Arc& v,
                       double mid,double lo,double hi){
    double h6[16],h5[16],h4[16],A[16];
    mul44(T,rb.Fi[5],h6);
    auto len=[](const double* a){return std::sqrt(a[3]*a[3]+a[7]*a[7]+a[11]*a[11]);};
    const double reach=len(h6)+len(rb.Fi[4])+len(rb.Fi[3])+1.e-8;
    const double lip=std::sqrt(1+4*reach*reach);
    const double w=(hi-lo)*.5+1.e-10;
    // Fit D = a A + b E + c F at all four corners (A,E,F unaffected
    // by q5). Interpolate the fitted coefficients bilinearly.
    auto twist=[](const double* a,double* b){
        b[0]=a[7]*a[10]-a[11]*a[6]; b[1]=a[11]*a[2]-a[3]*a[10]; b[2]=a[3]*a[6]-a[7]*a[2];
        b[3]=a[2]; b[4]=a[6]; b[5]=a[10];
    };
    double basis[3][6];
    twist(rb.B,basis[0]); twist(h6,basis[2]);
    auto dot=[](const double* a,const double* b){
        double m=0;for(int j=0;j<6;++j)m+=a[j]*b[j];return m;
    };
    double X[2][2][2][3],R[2][2][2]; // sign, q6 endpoint, q5 endpoint.
    for(int j6=0;j6<2;++j6) {
        const double q6=v.q+(j6?1:-1)*v.r;
        rz_left(std::cos(q6),-std::sin(q6),rb.Fi[4],A); mul44(h6,A,h5);
        twist(h5,basis[1]);
        double L[3][3];
        for(int i=0;i<3;++i)for(int j=0;j<=i;++j){
            double m=dot(basis[i],basis[j]);
            for(int k=0;k<j;++k)m-=L[i][k]*L[j][k];
            if(i==j){if(!(m>1.e-12))return false;L[i][j]=1/std::sqrt(m);}
            else L[i][j]=m*L[j][j];
        }
        for (int sign=0;sign<2;++sign)for(int j5=0;j5<2;++j5) {
            const double angle=mid+(sign?1:-1)*(j5?hi:lo);
            double* x=X[sign][j6][j5];
            rz_left(std::cos(angle),-std::sin(angle),rb.Fi[3],A);mul44(h5,A,h4);
            double t[6];twist(h4,t);
            for(int j=0;j<3;++j){double m=dot(basis[j],t);for(int k=0;k<j;++k)m-=x[k]*L[j][k];x[j]=m*L[j][j];}
            for(int j=2;j>=0;--j){
                for(int k=j+1;k<3;++k)x[j]-=L[k][j]*x[k];
                x[j]*=L[j][j];
                if(!(std::abs(x[j])<=100))return false;
            }
            for(int j=0;j<3;++j)for(int k=0;k<6;++k)t[k]-=x[j]*basis[j][k];
            const double res=std::sqrt(dot(t,t));
            if(!std::isfinite(res))return false;
            R[sign][j6][j5]=res;
        }
    }
    for(int sign=0;sign<2;++sign){
        const auto& x=X[sign];
        double n=1,b=0,db=0,r=0;
        for(int j=0;j<3;++j){
            double low=0,high=0;
            for(int i=0;i<4;++i){
                const double a=x[i>>1][i&1][j];
                if(!i || a<low)low=a;
                if(!i || a>high)high=a;
            }
            if(low>0)n+=low*low;
            if(high<0)n+=high*high;
            if(j==1)b=std::max(std::abs(low),std::abs(high));
        }
        for(int j5=0;j5<2;++j5) {
            db=std::max(db,std::abs(x[0][j5][1]-x[1][j5][1]));
            for(int j6=0;j6<2;++j6)r=std::max(r,R[sign][j6][j5]);
        }
        // D has second derivative at most lip along either coordinate.
        // For b E add b E'' and 2 b' E', where |b'| <= db/(2*v.r).
        const double err=.5*lip*(w*w+v.r*((1+b)*v.r+db));
        if(!(r+err+1.e-8<NEAR_SIGMA*std::sqrt(n)))return false;
    }
    return true;
}
inline bool narrow(const Robot& rb,const double* T,const Arc& v,const Split& s) {
    const double c=std::cos(v.q),z=std::sin(v.q);
    for(int i=0;i<2;++i){
        double x[3],dx[3];
        for(int j=0;j<3;++j){
            const double* a=s.even[i]+3*j;
            x[j]=a[0]+a[1]*c+a[2]*z; dx[j]=-a[1]*z+a[2]*c;
        }
        const double amp=std::sqrt(x[1]*x[1]+x[2]*x[2]);
        if(!(amp>1.e-8))continue;
        const double d=std::sqrt(dx[1]*dx[1]+dx[2]*dx[2]);
        const double w=(std::abs(dx[0])+d+v.r)*v.r+2.e-12;
        const double a=(std::abs(x[0])-w)/amp;
        if(!(a>.9980 && a<=1.))continue;
        // The q5 unit vector is already within sqrt(2*(1-a)) of its
        // nominal direction. Preserve cancellation in the q6 derivative.
        const double e=dx[0]-(x[0]>0?1:-1)*(dx[1]*x[1]+dx[2]*x[2])/amp;
        const double dw=(std::abs(e)+d*std::sqrt(2*(1.-a)+1.e-12)+v.r)*v.r+2.e-12;
        const double r=std::min(w,dw),u=(std::abs(x[0])-r)/amp;
        if(!(u<=1.))continue;
        const double lo=std::acos(std::min(1.,(std::abs(x[0])+r)/amp)),hi=std::acos(u);
        const double mid=std::atan2(x[2],x[1])+(x[0]>0?PI:0);
        if(cover_rect(rb,T,v,mid,lo,hi))return true;
    }
    return false;
}

// Let A..F be the unit joint directions, U the normalized projection of B
// onto A-perp, and Z on E, close to its intersection with D. Take a force
// through Z in direction W=(A.N)U-(U.N)A, N=E x F. Normalize W afterwards.
// E and F have zero residual except for the E/F joint offset. The A and B
// residuals are bounded by the distance from Z to the first axis (plus
// the A/B joint offset), since W lies in span(A,B).
inline bool test_force(const Robot& rb,const double* T,const Arc& v){
    using V=const double*;
    const auto& L=rb.F;
    auto err=[](V m,double t,double l){
        return std::sqrt(std::pow(m[3]-t*m[2],2)+std::pow(m[7]-t*m[6],2)+std::pow(m[11]-t*m[10]-l,2));
    };
    auto along=[](V m){return m[3]*m[2]+m[7]*m[6]+m[11]*m[10];};
    const double h=along(L[3]),l=L[3][11];
    const double ab=err(L[0],0,0),cd=err(L[2],0,0),de=err(L[3],h,l),ef=err(L[4],along(L[4]),0);
    const double uc=1.415*(std::abs(L[0][10])+std::hypot(L[1][2],L[1][6]))+1.e-9;
    if (!(ab+cd+de+ef<.003 && uc<.01 && std::abs(rb.B[3])<4 && std::abs(rb.B[7])<4 && std::abs(rb.B[11])<4))return false;
    double H[16],Y[16],X[16];mul44(T,rb.Fi[5],H);
    rz_left(std::cos(v.q),-std::sin(v.q),rb.Fi[4],X);mul44(H,X,Y);
    double a[3],e[3],f[3],z[3],ae=0;
    for(int j=0;j<3;++j){
        a[j]=rb.B[4*j+2]; e[j]=Y[4*j+2]; f[j]=H[4*j+2];
        z[j]=Y[4*j+3]-h*e[j]-rb.B[4*j+3]; ae+=a[j]*e[j];
    }
    double an=0,dist2=0;
    for(int j=0;j<3;++j){
        const int k=(j+1)%3,i=(j+2)%3;
        an+=a[j]*(e[k]*f[i]-e[i]*f[k]);
        double t=z[k]*a[i]-z[i]*a[k];dist2+=t*t;
    }
    const double zmax=std::sqrt(dist2)+(std::abs(h)+ef)*v.r+1.e-9;
    const double min_an=std::abs(an)-v.r-1.e-9;
    if(!(zmax<NEAR_SIGMA && min_an>1.e-6))return false;
    // Up to orientation C differs from U by at most uc. In A-perp,
    // (A x D) projected perpendicularly to U has norm |D.U|. Thus
    // |U.N| |A x D| <= |(A x D).(E x F)|+|D.U|.
    // The first term is at most |A.E| + |D.E|, uniformly on the arc.
    const double num=std::abs(ae)+v.r+std::abs(L[3][10])+std::abs(L[2][10])+uc+1.e-9;
    const double rc=cd+de+std::abs(l)*(uc+num/min_an);
    return zmax*zmax+(zmax+ab)*(zmax+ab)+rc*rc+de*de+ef*ef < (NEAR_SIGMA-1.e-8)*(NEAR_SIGMA-1.e-8);
}

inline bool from_tensor(const Robot& rb,const double* T,double q1,double q5,double q6,double* q) {
    double a[16],b[16],t[16],y[8];
    mul44(T,rb.Fi[5],a);
    rz_left(std::cos(q6),-std::sin(q6),rb.Fi[4],t);mul44(a,t,b);
    rz_left(std::cos(q5),-std::sin(q5),rb.Fi[3],t);mul44(b,t,a);
    mul44(rb.Bi,a,b);rz_left(std::cos(q1),-std::sin(q1),b,t);
    dq_from44(t,y);
    int best=0;
    double v[8]={};
    for(int i=0;i<8;++i){
        for(int j=0;j<8;++j)v[i]+=rb.pair_inv[8*i+j]*y[j];
        if(std::abs(v[i])>std::abs(v[best]))best=i;
    }
    if(!(std::abs(v[best])>.25))return false;
    q[0]=q1;q[4]=q5;q[5]=q6;
    for(int j=0;j<3;++j){
        int k=4>>j;
        q[1+j]=2*std::atan2(v[best|k],v[best&~k]);
    }
    return true;
}

// Last resort for one crowded q6 arc. The second axis lies near the line
// through O in direction A x (Z - O), where Z is the fifth frame origin.
// Use a fixed A,B,D,E,F relation over both independently counted arcs.
inline bool with_shoulder(const Robot& rb,const double* T,const Arc& v,const Split& s){
    if(!s.reliable || !(v.n>=4 && v.r<0.005))return false;
    const auto& f=rb.F;
    auto len=[](const double* h){return std::sqrt(h[3]*h[3]+h[7]*h[7]+h[11]*h[11]);};
    if(!(len(rb.B)<4))return false;
    const double ab=std::abs(f[0][10]),bc=1.415*std::hypot(f[1][2],f[1][6]);
    const double off=len(f[0]);
    // Bound |B.(Z-O)| link by link. Up to sign ||B-C|| <= bc.
    const double bz=off+std::abs(f[1][11])+len(f[2])+std::hypot(f[3][3],f[3][7])
                    +std::abs(f[3][11])*(std::abs(f[2][10])+bc);
    if(!(ab+bz<.005)) return false;
    double h6[16],h5[16],h4[16],M[16],J[5][6];
    auto back=[&](double q,const double* H,int i,double* G){
        rz_left(std::cos(q),-std::sin(q),rb.Fi[i],M);mul44(H,M,G);
    };
    auto twist=[](const double* a,double* b){
        b[0]=a[7]*a[10]-a[11]*a[6]; b[1]=a[11]*a[2]-a[3]*a[10]; b[2]=a[3]*a[6]-a[7]*a[2];
        b[3]=a[2]; b[4]=a[6]; b[5]=a[10];
    };
    mul44(T,rb.Fi[5],h6);back(v.q,h6,4,h5);
    const auto O=rb.B;
    twist(O,J[0]);twist(h6,J[4]);twist(h5,J[3]);
    double U[16]={};double len2=0,w2=0;
    for(int i=0;i<3;i++){
        const int j=(i+1)%3,k=(i+2)%3;
        const double t=O[j*4+2]*(h5[k*4+3]-O[k*4+3])-O[k*4+2]*(h5[j*4+3]-O[j*4+3]);
        U[i*4+2]=t;U[i*4+3]=O[i*4+3];len2+=t*t;
        const double u=h5[i*4+3]-O[i*4+3];w2+=u*u;
    }
    if(!(len2>1.e-10))return false;
    const double rho=std::sqrt(len2);
    for(int i=0;i<3;i++)U[i*4+2]/=rho;
    twist(U,J[1]);
    const double delta=len(rb.Fi[4])*v.r;
    const double b_err=off+1.415*std::hypot(1.,len(O))*(ab+(bz+delta+ab*std::sqrt(w2)+4.e-11)/(rho-4.e-11))+1.e-8;
    Split t{}; t.chart=s.chart;
    for(int i=0;i<2;i++)for(int j=0;j<3;j++)for(int k=0;k<3;k++)t.even[i][3*j+k]=s.even[i][3*k+j];
    double angles[8];Roots8 a;roots(t,angles,&a);
    Cone c;
    if(!c.census(t,a,.0025)||c.n!=1||c.arc[0].n!=v.n)return false;
    const auto u=c.arc[0];
    back(u.q,h5,3,h4);twist(h4,J[2]);
    auto dot=[](const double* x,const double* y){double d=0;for(int j=0;j<6;j++)d+=x[j]*y[j];return d;};
    // Choose coefficients by least squares, verify directly on the rectangle.
    double H[4][4],x[4];
    for(int i=0;i<4;i++){
        for(int j=0;j<=i;j++){
            double r=dot(J[i],J[j]);for(int k=0;k<j;k++)r-=H[i][k]*H[j][k];
            if(i==j){if(!(r>1.e-12))return false;H[i][j]=1/std::sqrt(r);}
            else H[i][j]=r*H[j][j];
        }
        double r=dot(J[i],J[4]);for(int k=0;k<i;k++)r-=H[i][k]*x[k];x[i]=r*H[i][i];
    }
    double n=1;
    for(int i=3;i>=0;i--){for(int k=i+1;k<4;k++)x[i]-=H[k][i]*x[k];x[i]*=H[i][i];n+=x[i]*x[i];}
    const double reach=len(h6)+len(rb.Fi[4])+len(rb.Fi[3])+1.e-8;
    const double lip=std::hypot(1.,2*reach);
    const double err=std::abs(x[1])*b_err+.5*lip*(std::abs(x[2])*(v.r*v.r+u.r*u.r)+std::abs(x[3])*v.r*v.r);
    const double margin=(NEAR_SIGMA-1.e-8)*std::sqrt(n)-err;
    if(!(margin>0))return false;
    for(double d:{-v.r,v.r}){
        back(v.q+d,h6,4,h5);twist(h5,J[3]);
        for(double e:{-u.r,u.r}){
            back(u.q+e,h5,3,h4);twist(h4,J[2]);
            double r=0;
            for(int k=0;k<6;k++){double p=J[4][k];for(int j=0;j<4;j++)p-=x[j]*J[j][k];r+=p*p;}
            if(!(r<margin*margin))return false;
        }
    }
    return true;
}

inline int cover_pairs(const Robot& rb,const double* T,Chain&,Work&,double* Q, const Split& s, const Roots8& a) {
    // Dispatch only. A quartet is expensive to recover from a single
    // hidden angle. Close values merely trigger the independent disk test.
    bool crowded=false;
    for(int j=0;j<8 && !crowded;++j){
        const double u=a.re[j],d=1+u*u;
        if(2*std::abs(a.im[j])>ROOT_TOL*d)continue;
        int nclose=0;
        for(int k=0;k<8;++k)
            if(2*std::abs(u-a.re[k])<=ROOT_TOL*d && 2*std::abs(a.im[k])<=ROOT_TOL*d)++nclose;
        crowded=nclose>=4;
    }
    if(!crowded)return -1;
    Cone c6;
    if(!c6.census(s,a) || c6.n==0) {
        c6.n=c6.used=0;
        if(!c6.census(s,a,.0025) || !c6.n)return -1;
    }
    int n=0;
    bool excluded=false;
    for(int i=0;i<c6.n;++i){
        const auto& v=c6.arc[i];
        if ((v.n!=1 || v.r>1.e-7) && (project(rb,T,v,s)||test_force(rb,T,v)||narrow(rb,T,v,s)||(c6.n==1&&with_shoulder(rb,T,v,s)))){excluded=true;continue;}
        if (v.n!=1 || v.r>1.e-7) return -1;
        double q1,q5;bool singular=false;
        if (!lift(s,v.q,q5,q1)) return -1;
        double* q=Q+6*n;
        if(!from_tensor(rb,T,q1,q5,v.q,q))return -1;
        if (!(polish(rb,T,q,singular)<rb.tol) || singular) return -1;
        for(int j=0;j<6;++j)q[j]=wrap(q[j]);
        if(!partner(rb,T,q,q+6))return -1;
        for(int k=0;k<2;++k){
            auto row=q+6*k;
            if(!(std::abs(wrap(row[5]-v.q))<=v.r && std::abs(wrap(row[4]-q5))<=1.e-5 &&
                 std::abs(wrap(row[0]-q1-k*PI))<=1.e-5))return -1;
            if(near_singular(rb,row,NEAR_SIGMA+1.e-8))return -1;
            for(int r=0;r<n+k;++r){
                double dist=0;
                for(int j=0;j<6;++j){double z=wrap(row[j]-Q[6*r+j]);dist+=z*z;}
                if(!(dist>1.e-10))return -1;
            }
        }
        n+=2;
    }
    return excluded ? n : -1;
}

}  // namespace paired_octic


// A sufficient bound on sigma_min over the entire inverse image of T. It is
// used only for an unconfirmed point solve that would otherwise add 24x24
// fallback rows. It cannot give a count of the filtered rows or certify a set.
namespace near_bound {
struct Vec { double x, y, z; };
inline Vec col(const double* R, int i) { return {R[i], R[4+i], R[8+i]}; }
inline double dot(Vec a, Vec b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline double norm(Vec a) { return std::sqrt(dot(a,a)); }
inline double xy(Vec a) { return std::sqrt(a.x*a.x + a.y*a.y); }
inline Vec add(Vec a, Vec b, double k) { return {a.x+k*b.x, a.y+k*b.y, a.z+k*b.z}; }
inline double cross_norm(Vec a, Vec b) {
    return norm({a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x});
}

bool only_near(const Robot& rb, const double* T) {
    const double threshold2 = NEAR_SIGMA*NEAR_SIGMA;
    double terminal[16], G[16], Gi[16];
    mul44(T, rb.Fi[5], terminal); mul44(rb.Bi, terminal, Gi); inv_rigid(Gi, G);
    const double* g[] = {rb.F[0], rb.F[1], rb.F[2], rb.F[3], rb.F[4], G};
    const double* gi[] = {rb.Fi[0], rb.Fi[1], rb.Fi[2], rb.Fi[3], rb.Fi[4], Gi};

    // Only the closing edge varies within the FK acceptance tolerance.
    const double eps = std::numeric_limits<double>::epsilon();
    const double span = 2 + norm(col(rb.B,3)) + norm(col(T,3));
    const double angle = 4*(rb.tol + 32*eps), trans = 2*angle*span;
    double cap[6], length = norm(col(rb.B,3));
    for (int i = 0; i < 6; ++i) { cap[i] = length; length += norm(col(rb.F[i],3)); }
    cap[5] = std::min(cap[5], norm(col(terminal,3)) + trans);

    // Label the loop A..F in each order. Project the directions of C,D,F
    // onto B at the same origins. The four resulting twists B,C,D,F span
    // at most three dimensions. The Frobenius norm of the change bounds
    // sigma_min from above. Each squared column cost is <= (1+|origin|^2) sin^2.
    for (int dir : {1,-1}) for (int first = 0; first < 6; ++first) {
        auto index = [&](int i) { return (first + dir*i + 12) % 6; };
        auto edge = [&](int i) { return dir == 1 ? g[index(i)] : gi[index(i+1)]; };
        const double* B = edge(1); const double* C = edge(2);
        const double dC = xy(col(B,2)) + angle;
        if (!(dC < NEAR_SIGMA)) continue;
        const double sC = xy(col(C,2)) + angle;
        const double dD = dC + (std::fabs(B[10]) + angle)*sC;
        const double oC = cap[index(2)], oD = cap[index(3)], oF = cap[index(5)];
        const double cost = (1+oC*oC)*dC*dC + (1+oD*oD)*dD*dD;
        if (!(cost < threshold2)) continue;

        // In frame A the B direction is Rz(a) h, and the F direction is Z.
        // Write the last translation as lambda*v + b*z + f. Projection of
        // loop closure onto B then gives
        // |ac cos(a) + as sin(a) - c| <= err + beta |Rz(a) h x Z|.
        const double* A = edge(0); const double* D = edge(3); const double* E = edge(4);
        const double* M = dir == 1 ? gi[index(5)] : g[first];
        const Vec h = col(A,2), Z = col(M,2), v = col(E,2), t = col(E,3);
        const double lambda = (t.x*v.x + t.y*v.y)/(v.x*v.x + v.y*v.y + eps);
        const double b = t.z - lambda*v.z;
        const Vec f{t.x-lambda*v.x, t.y-lambda*v.y, 0};
        const double beta = cross_norm(f,v);
        const Vec W = add(col(M,3), Z, -lambda), V = add(col(D,3), col(D,2), b);
        const double proj = dot(h,col(A,3)) + B[11] + B[10]*(C[11] + C[10]*V.z);
        const double pad = 32*(trans + angle*span)*(1 + std::fabs(b) + std::fabs(lambda));
        const double err = dC*(xy(col(C,3)) + norm(V)) + std::fabs(B[10])*sC*xy(V) + std::fabs(dot(f,v)) + pad;
        const double ac = h.x*W.x + h.y*W.y, as = h.x*W.y - h.y*W.x, c = proj - h.z*W.z;
        const double R2 = ac*ac + as*as, wall = std::fabs(c) + beta + err;
        if (!(R2 > wall*wall)) continue;

        // Two disjoint arcs. The derivative bound for acos controls how
        // far each direction moves from its arc center. Both must pass.
        const double slope = xy(h)/std::sqrt(R2 - wall*wall), k = slope*beta;
        if (!(k < 1)) continue;
        const double H = std::sqrt(R2 - c*c);
        bool both = true;
        for (double root : {-H, H}) {
            const double u = (c*ac - root*as)/R2, w = (c*as + root*ac)/R2;
            const Vec axis{u*h.x - w*h.y, u*h.y + w*h.x, h.z};
            const double dF = (cross_norm(axis,Z) + slope*err + 2*angle + 64*eps)/(1-k);
            if (!(cost + (1+oF*oF)*dF*dF < threshold2)) { both = false; break; }
        }
        if (both) return true;
    }
    return false;
}
}  // namespace near_bound
#include "opp_bound.h"
#include "wrench_bound.h"
#include "orbit.h"
#include "plane_bound.h"

// The sets in the order in which they are tried for a target of class cls: first those whose hidden angle can come from a Dixon
// matrix (if dixon is set), then the others, each part in the order KORDER.
inline void set_order(const Robot& rb, int cls, bool dixon, int* ord) {
    // Among the sets with a Dixon loop, those whose hidden joint is an outer joint of every group whose middle joint can bring
    // its outer axes onto one line come first (fold_ok): the root that belongs to no solution then lies at +-i and is taken
    // out with the others; with another hidden joint it is a root of the hidden angle that the count cannot certify.
    int n = 0; int rank[6];
    for (int k = 0; k < 6; k++) rank[k] = dixon && dixon_possible(rb, k, cls) ? (rb.fold_ok[k] ? 0 : 1) : 2;
    for (int pass = 0; pass < 3; pass++) for (int k : KORDER) if (rank[k] == pass) ord[n++] = k;
}

// Only a normal-only query without an exact filtered count can stop after
// accounting for the remaining roots without recovering all near-singular rows.
struct OutputOptions {
    bool include_near;
    unsigned char* mask = nullptr;  // one byte per returned row
    int* filtered = nullptr;        // number of rows excluded
    int* normal_checked = nullptr;  // independent of the seven public info entries
};

// Recover joint angles, polish and merge. A negative count rejects the entire reduction,
// including any rows written so far. The full solver always starts with an empty list.
// weak (32 bytes, may be null): for each solution kept, whether the pose is weakly determined there (see polish).

// Buffer successes of the first pass so an inconclusive count can replay the
// original order with the same merge and residual tie-break rules.
struct Kept46 {
    double q[6],res;
    bool singular,flat,weak;
};
// Lifetime is one Dixon projection of one target. Only reuse exactly
// equal, unrounded initial angles on the same quick-polish path.
struct Replay47 {
    // One projection, one Work matrix. Store only successful regular
    // back substitutions, keyed by the exact hidden angle. If the small
    // buffer fills, the remaining requests use the ordinary calculation.
    struct Entry { double angle; int begin, count; };
    Entry entry[16];
    double a3[16],a5[16];
    int blocks=0;
    int pairs(const Robot& rb,const Work& wk,double angle,double* t3,double* t5,bool& cont) {
        for(int k=0;k<blocks;k++){
            const Entry& e=entry[k];
            if(std::memcmp(&angle,&e.angle,sizeof(angle)))continue;
            std::copy_n(a3+e.begin,e.count,t3);
            std::copy_n(a5+e.begin,e.count,t5);
            return e.count;
        }
        const int n=roots_q3q5(rb,wk,angle,t3,t5,&cont);
        const int off=blocks?entry[blocks-1].begin+entry[blocks-1].count:0;
        if(!cont && blocks<16 && n>=0 && off+n<=16){
            std::copy_n(t3,n,a3+off);
            std::copy_n(t5,n,a5+off);
            entry[blocks++]={angle,off,n};
        }
        return n;
    }
    int used=0;
    double start[32][6];
    Kept46 result[32];
    double repeat(const Robot& rb,const double* T,double* q,bool& singular,bool& flat,bool& weak) {
        int i=0;
        while(i<used && (start[i][0]!=q[0] || std::memcmp(start[i],q,6*sizeof(double))!=0))++i;
        if(i==used){
            if(i==32)return polish(rb,T,q,singular,&flat,&weak,true);
            std::copy_n(q,6,start[i]);
            Kept46 &r=result[used++];
            r.res=polish(rb,T,q,singular,&flat,&weak,true);
            std::copy_n(q,6,r.q);r.singular=singular;r.flat=flat;r.weak=weak;
            return r.res;
        }
        const Kept46 &r=result[i];
        std::copy_n(r.q,6,q);singular=r.singular;flat=r.flat;weak=r.weak;
        return r.res;
    }
};
inline bool sparse46(const Robot& rb,const double* T,int kk,const double* cand,int nc,
                     int budget,const RootSpectrum& slots,const CachedRotation* rot,bool quick,
                     double* out,unsigned char* weak,Kept46* kept,unsigned long long& skip,Replay47* replay=nullptr) {
    const int hidden=(kk+3)%6;
    int used=0;
    bool suspect=false;
    for(int i=0;i<nc;++i) {
        if(used==budget) {skip|=~0ull<<i;break;}
        Kept46 &r=kept[i];
        for(int j=0;j<6;++j)r.q[(kk+j)%6]=cand[i*6+j];
        bool hold=false;
        for(int k=0;k<used && !hold;++k) {
            int j=0;
            for(;j<6;++j)if(!(std::abs(wrap(r.q[j]-out[6*k+j]))<0.01))break;
            hold=j==6;
        }
        if(hold){skip|=1ull<<i;continue;}
        r.flat=r.singular=r.weak=false;
        r.res=(replay && quick && !rot)?replay->repeat(rb,T,r.q,r.singular,r.flat,r.weak):polish(rb,T,r.q,r.singular,&r.flat,&r.weak,quick,i<16 && rot?rot+i:nullptr);
        if(!(r.res<rb.tol))continue;
        if(r.singular||r.flat){suspect=true;skip|=~0ull<<(i+1);break;}
        bool distinct=true;
        for(int k=0;k<used;++k){
            double sum=0;
            for(int j=0;j<6;++j){const double d=wrap(r.q[j]-out[k*6+j]);sum+=d*d;}
            if(!(sum>1.e-10)){distinct=false;break;}
        }
        if(!distinct)continue;
        for(int j=0;j<6;++j)out[6*used+j]=wrap(r.q[j]);
        weak[used++]=r.weak;
    }
    double zero[16]={};
    if(suspect||!skip || used!=budget || !slots.covers(out,used,budget,hidden,zero))return false;
    for(int i=0;i<used;++i){
        const double* q=out+6*i;
        if(near_singular(rb,q,NEAR_SIGMA+1.e-8) && !near_singular(rb,q,NEAR_SIGMA-1.e-8))return false;
    }
    return true;
}

template<bool reduced, class Capture = void>
int recover_solutions(const Robot& rb, const double* T, const Chain& ch, const Work& wk, const double* th4,
                      int n4, double* Qout, int& nc, bool& cont, Capture* capture = nullptr, unsigned char* weak = nullptr,
                      bool* used_lift = nullptr, bool quick = false, bool* unsure = nullptr, bool* shortlist = nullptr, const RootSpectrum* slots=nullptr, int budget=0) {
    const int kk = ch.k;
    CachedRotation rotations[16]; double cand[MAXC * 6]; nc = 0; cont = false;
    bool multiple_q2=false;
    for (int i = 0; i < n4; i++) {
        double t3[MAXSOL + 1], t5[MAXSOL + 1]; bool sure = false;
        int k = 0;
        if (g_fast) {
            if constexpr (std::is_void_v<Capture>) k = fast_linear<reduced, void>(wk, th4[i], t3, t5, &sure, nullptr, nullptr, used_lift);
            else k = fast_linear<reduced>(wk, th4[i], t3, t5, &sure, capture, &ch);
        }
        if (reduced && !sure) return -1;
        if (!sure) k += roots_q3q5(rb, wk, th4[i], t3 + k, t5 + k, &cont);
        if (g_stage < 4) { nc += k; continue; }
        for (int j = 0; j < k; j++) {
            const int before=nc;
            nc = complete(ch, wk.W, t3[j], th4[i], t5[j], cand, nc, &cont, rotations);
            multiple_q2 |= nc>before+1;
        }
        if (reduced && cont) return -1;
    }
    if (unsure) *unsure=cont || multiple_q2 || nc>=MAXC;
    if (shortlist && !cont && !multiple_q2 && n4>0 && n4<=16 && nc>n4 && nc<MAXC) {
        double best[16]; int pick[16]={};
        std::fill_n(best,n4,1.e300);
        for(int i=0;i<nc;++i){
            int slot=0;
            while(slot<n4 && th4[slot]!=cand[6*i+3])++slot;
            if(slot==n4)continue;
            double q[6]; bool singular=false;
            for(int j=0;j<6;++j)q[(kk+j)%6]=cand[6*i+j];
            const double err=polish<true>(rb,T,q,singular);
            if(err<best[slot]){best[slot]=err;pick[slot]=i;}
        }
        if (*std::max_element(best,best+n4)<1.e300) {
            double chosen[16*6];
            for(int i=0;i<n4;++i) std::copy_n(cand+6*pick[i],6,chosen+6*i);
            std::copy_n(chosen,6*n4,cand);
            nc=n4; *shortlist=true;
        }
    }
    if (g_stage < 5) return nc;
    Kept46 keep[63];unsigned long long skip=0;
    bool lazy=slots && budget>0 && nc>budget && nc<=63 && weak && !cont;
    if(lazy && sparse46(rb,T,kk,cand,nc,budget,*slots,rotations,quick,Qout,weak,keep,skip))return budget;
    int ns = 0; double rs[32]; bool fl[32]; unsigned char wf[32];          // pose residual of each solution kept so far, its flat and weak flags
    for (int i = 0; i < nc; i++) {
        double q[6];
        for (int j = 0; j < 6; j++) q[(kk + j) % 6] = cand[i * 6 + j];     // back to the original numbering of the joints
        bool singular = false, flat = false, weakly = false;
        double res;
        if(lazy && !(skip&(1ull<<i))) {
            const Kept46& r=keep[i];res=r.res;singular=r.singular;flat=r.flat;weakly=r.weak;
            std::copy_n(r.q,6,q);
        }else res = polish(rb, T, q, singular, &flat, &weakly, quick, i<16 && !(shortlist && *shortlist)?rotations+i:nullptr);
        if (reduced && (!(res < rb.tol) || singular || near_singular(rb, q))) return -1;
        if (res >= rb.tol) continue;                                           // not converged on the target: no solution
        if (singular) cont = true;
        for (int j = 0; j < 6; j++) q[j] = wrap(q[j]);
        int same = -1;                                                         // a solution already kept that is closer than 1e-5 rad,
        for (int s = 0; s < ns && same < 0; s++) {                             // or than 1e-3 rad if the pose is flat around both
            double d2 = 0;
            for (int j = 0; j < 6; j++) {
                double d = wrap(q[j] - Qout[s * 6 + j]);
                d2 += d * d;
                if (d2 >= 1e-6) break;
            }
            if (d2 < 1e-10 || (flat && fl[s] && d2 < 1e-6)) same = s;
        }
        if (reduced && same >= 0) return -1;
        if (same >= 0) { if (res < rs[same]) { std::memcpy(Qout + same * 6, q, 6 * sizeof(double)); rs[same] = res; fl[same] = flat; wf[same] = weakly; } }   // the more accurate of the two
        else if (ns < 32) { std::memcpy(Qout + ns * 6, q, 6 * sizeof(double)); rs[ns] = res; fl[ns] = flat; wf[ns] = weakly; ns++; }
    }
    if (weak) std::copy_n(wf, ns, weak);
    return reduced && (!ns || nc != ns) ? -1 : ns;
}

// The solutions of a set whose hidden angle came from the Dixon matrix of the loop dl.  At each root the other angles are read
// from the null vectors of that matrix (dixon_read: one solution, or two that share the root); a root at which this does not
// apply is read from the eight equations of the set, which are built only then (built).  The rest is as in recover_solutions.
namespace dixon_real { inline bool exclude(const DixonLoop&,double,double); }
inline bool check_lift(const Robot&,const double*,int,int,int,const RootSpectrum&);
// A short spatial Newton trial for well-separated simple roots.  It
// gives up on a weak pivot, a large step, an unverified FK or a weak
// final Jacobian; the caller then uses the original pose refinement.
inline bool trial47(const Robot& rb,const double* T,double* q){
    if(rb.nlim)return false;
    double x[6];std::copy_n(q,6,x);
    for(int it=0;it<=3;++it){
        double M[16], W[16], J[6][7];
        std::copy_n(rb.B,16,M);
        for(int i=0;i<6;++i){
            const double a=M[2],b=M[6],c=M[10];
            J[0][i]=M[7]*c-M[11]*b;J[1][i]=M[11]*a-M[3]*c;J[2][i]=M[3]*b-M[7]*a;
            J[3][i]=a;J[4][i]=b;J[5][i]=c;
            rz_left(std::cos(x[i]),std::sin(x[i]),rb.F[i],W);
            mul44(M,W,M);
        }
        double err=0.;for(int z=0;z<12;z++)err=std::max(err,std::abs(M[z]-T[z]));
        if(err<5e-14 && err<rb.tol){
            double L[6][6];
            for(int i=0;i<6;++i)for(int j=0;j<=i;++j){
                double v=0.;for(int k=0;k<6;k++)v+=J[k][i]*J[k][j];
                if(i==j)v-=16*NEAR_SIGMA*NEAR_SIGMA;
                for(int k=0;k<j;k++)v-=L[i][k]*L[j][k];
                if(i==j){
                    if(!(v>0 && std::isfinite(v)))return false;
                    L[i][i]=std::sqrt(v);
                }else L[i][j]=v/L[j][j];
            }
            std::copy_n(x,6,q);return true;
        }
        if(it==3 || !(err<ROOT_TOL))break;
        double R[16];inv_rigid(T,W);mul44(M,W,R);
        J[0][6]=R[3];J[1][6]=R[7];J[2][6]=R[11];
        J[3][6]=.5*(R[9]-R[6]);J[4][6]=.5*(R[2]-R[8]);J[5][6]=.5*(R[4]-R[1]);
        for(int k=0;k<6;k++){
            int p=k;for(int i=k+1;i<6;i++)if(std::abs(J[i][k])>std::abs(J[p][k]))p=i;
            if(!(std::abs(J[p][k])>NEAR_SIGMA))return false;
            if(p!=k)for(int j=k;j<7;j++)std::swap(J[k][j],J[p][j]);
            double f=1./J[k][k];
            for(int i=k+1;i<6;i++){
                double b=J[i][k]*f;
                for(int j=k+1;j<7;j++)J[i][j]-=b*J[k][j];
            }
        }
        double z[6];
        for(int i=5;i>=0;i--){
            double t=J[i][6];for(int j=i+1;j<6;j++)t-=J[i][j]*z[j];
            z[i]=t/J[i][i];
            if(!(std::abs(z[i])<ROOT_TOL))return false;
            x[i]-=z[i];
        }
    }
    return false;
}

inline bool leaders47(const Robot& rb,const double* T,const double* cand,int m,int count,int k,const RootSpectrum& spec,double* out,unsigned char* weak){
    if(!(m>0 && count<=16 && m<=count && count<=m+1))return false;
    double reflection[6], drift=-1;
    const int h=(k+3)%6;
    for(int i=0;i<count;++i){
        double* x=out+6*i;
        if(i<m){
            for(int z=0;z<6;z++)x[(k+z)%6]=cand[6*i+z];
        } else {if(!(drift>=0.))return false;std::copy_n(reflection,6,x);}
        double seed[6];if(m<count)std::copy_n(x,6,seed);
        bool singular=false,flat=false,w=false;
        if(!(m==count && trial47(rb,T,x))){
            if(!(polish(rb,T,x,singular,&flat,&w,true)<rb.tol) || singular || flat)return false;
            if(near_singular(rb,x,NEAR_SIGMA+1.e-8,NEAR_SIGMA-1.e-8))return false;
        }
        for(int z=0;z<6;z++)x[z]=wrap(x[z]);
        for(int l=0;l<i;l++){
            double d=0;for(int z=0;z<6 && d<=1.e-10;z++){double e=wrap(x[z]-out[6*l+z]);d+=e*e;}
            if(!(d>1.e-10))return false;
        }
        weak[i]=w;
        if(m<count && i<m && std::abs(wrap(seed[h]-x[h]))>drift){
            drift=std::abs(wrap(seed[h]-x[h]));
            for(int z=0;z<6;z++)reflection[z]=wrap(2.*seed[z]-x[z]);
        }
    }
    // All final Jacobians passed the margin check above. Match the
    // independent projected slots exactly as in check_lift.
    double zero[16]={};
    return spec.covers(out,count,count,h,zero);
}
int recover_dixon(const Robot& rb, const double* T, const Chain& ch, Work& wk, bool& built, const DixonLoop& dl,
                  const double* th4, int n4, double* Qout, int& nc, bool& cont, unsigned char* weak, bool quick = false, const RootSpectrum* slots=nullptr, int budget=0, bool* pending=nullptr, bool* deferred=nullptr) {
    const int kk = ch.k;
    double cand[MAXC * 6]; nc = 0; cont = false;
    bool tried=false;
    const bool shortlist=quick && slots && weak && budget>0 && budget<=16 && n4>0 && n4<=budget && n4+1>=budget;
    for (int i = 0; i < n4; i++) {
        double q[2][6];
        const int nr = nc + 2 <= MAXC ? dixon_read(dl, th4[i], q, 1.e-6, pending) : 0;
        for (int r = 0; r < nr; r++, nc++) {
            double* o = cand + 6 * nc;                                         // the order of the joints of the set
            if (dl.alt) for (int j = 0; j < 6; j++) o[(j + 3) % 6] = q[r][j]; else std::memcpy(o, q[r], sizeof q[r]);
        }
        if (nr) continue;
        if(deferred && !shortlist) { *deferred=true;continue; }
        // Retry the entire original path if the direct readings plus the
        // real null-vector checks cannot account for all remaining roots.
        if (pending && slots->slack>=0 && slots->slack<NEAR_SIGMA &&
            dixon_real::exclude(dl,th4[i],slots->slack+1.001e-7)) { *pending=true;continue; }
        if(shortlist && !tried && nc==i && !cont && g_stage>=5){
            tried=true;
            bool ok=true;
            for(int k=i;k<n4;k++){
                double trial[2][6];
                if(dixon_read(dl,th4[k],trial,ROOT_TOL,nullptr,true,n4==budget)!=1){ok=false;break;}
                for(int z=0;z<6;z++)cand[6*k+(dl.alt?(z+3)%6:z)]=trial[0][z];
            }
            if(ok && leaders47(rb,T,cand,n4,budget,kk,*slots,Qout,weak)){
                nc=n4;return budget;
            }
        }
        if(deferred) { *deferred=true;continue; }
        if (!built) { build_equations(rb, ch, wk); wk.path = 16; built = true; }
        double t3[MAXSOL + 1], t5[MAXSOL + 1]; bool sure = false;
        int k = g_fast ? fast_linear<false>(wk, th4[i], t3, t5, &sure) : 0;
        if (!sure) k += dl.replay && dl.replay->blocks
            ? dl.replay->pairs(rb,wk,th4[i],t3+k,t5+k,cont)
            : roots_q3q5(rb,wk,th4[i],t3+k,t5+k,&cont);
        for (int j = 0; j < k; j++) nc = complete(ch, wk.W, t3[j], th4[i], t5[j], cand, nc, &cont);
    }
    if (g_stage < 5) return nc;
    Kept46 keep[63];unsigned long long skip=0;
    bool lazy=slots && budget>0 && nc>budget && nc<=63 && weak && !cont;
    if(lazy && sparse46(rb,T,kk,cand,nc,budget,*slots,nullptr,quick,Qout,weak,keep,skip,dl.replay))return budget;
    int ns = 0; double rs[32]; bool fl[32]; unsigned char wf[32];
    for (int i = 0; i < nc; i++) {
        double q[6];
        for (int j = 0; j < 6; j++) q[(kk + j) % 6] = cand[i * 6 + j];
        bool singular = false, flat = false, weakly = false;
        double res;
        if(lazy && !(skip&(1ull<<i))) {
            const Kept46& r=keep[i];res=r.res;singular=r.singular;flat=r.flat;weakly=r.weak;
            std::copy_n(r.q,6,q);
        }else if(quick && dl.replay) res=dl.replay->repeat(rb,T,q,singular,flat,weakly);
        else res = polish(rb, T, q, singular, &flat, &weakly, quick);
        if (res >= rb.tol) continue;
        if (singular) cont = true;
        for (int j = 0; j < 6; j++) q[j] = wrap(q[j]);
        int same = -1;
        for (int s = 0; s < ns && same < 0; s++) {
            double d2 = 0;
            for (int j = 0; j < 6; j++) {
                double d = wrap(q[j] - Qout[s * 6 + j]);
                d2 += d * d;
                if (d2 >= 1e-6) break;
            }
            if (d2 < 1e-10 || (flat && fl[s] && d2 < 1e-6)) same = s;
        }
        if (same >= 0) { if (res < rs[same]) { std::memcpy(Qout + same * 6, q, 6 * sizeof(double)); rs[same] = res; fl[same] = flat; wf[same] = weakly; } }
        else if (ns < 32) { std::memcpy(Qout + ns * 6, q, 6 * sizeof(double)); rs[ns] = res; fl[ns] = flat; wf[ns] = weakly; ns++; }
    }
    if (weak) std::copy_n(wf, ns, weak);
    return ns;
}

// Internal checks for normal-only solves. Included after recover_dixon.

// Local fold accounting for filtered point queries. Requires the same numerical
// multiplicity and real-root budget assumptions as the 16x16 solver. Never sets
// regular: a local complex pair need not give two distinct real rows.
namespace fold {
inline double length(const double* a, int n) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += a[i] * a[i];
    return std::sqrt(s);
}
inline void add_cross(double* out, const double* a, const double* b, double k) {
    out[0] += k * (a[1] * b[2] - a[2] * b[1]);
    out[1] += k * (a[2] * b[0] - a[0] * b[2]);
    out[2] += k * (a[0] * b[1] - a[1] * b[0]);
}
// Five steps of complete pivoting. The complement is the coordinate plane
// y[free]=0. Take P to select the five pivot rows. u and v are unit vectors
// with u^T J y=0, P J v=0. pinv bounds the inverse of P J on that plane.
inline bool axes(const double J[6][6], double* u, double* v, double& pinv, int& free, double (*out)[6] = nullptr) {
    double A[6][12] = {};
    int c[6] = {0, 1, 2, 3, 4, 5};
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j < 6; j++) A[i][j] = J[i][j];
        A[i][6 + i] = 1;
    }
    for (int k = 0; k < 5; k++) {
        int x = k, y = k;
        double best = 0;
        for (int i = k; i < 6; i++)
            for (int j = k; j < 6; j++)
                if (std::fabs(A[i][c[j]]) > best) {
                    best = std::fabs(A[i][c[j]]);
                    x = i;
                    y = j;
                }
        if (!(best > 1e-10)) return false;
        std::swap(c[k], c[y]);
        if (x != k)
            for (int j = 0; j < 12; j++) std::swap(A[k][j], A[x][j]);
        const double p = 1 / A[k][c[k]];
        for (int j = 0; j < 12; j++) A[k][j] *= p;
        for (int i = 0; i < 6; i++)
            if (i != k) {
                const double q = A[i][c[k]];
                for (int j = 0; j < 12; j++) A[i][j] -= q * A[k][j];
            }
    }
    double ss = 0;
    free = c[5];
    v[free] = 1;
    for (int i = 0; i < 5; i++) {
        v[c[i]] = -A[i][free];
        if(out)std::copy_n(A[i]+6,6,out[c[i]]);
        for (int j = 6; j < 12; j++) ss += A[i][j] * A[i][j];
    }
    pinv = 1.001 * std::sqrt(ss);
    const double sv = 1 / length(v, 6), su = 1 / length(A[5] + 6, 6);
    for (int i = 0; i < 6; i++) {
        u[i] = su * A[5][6 + i];
        v[i] *= sv;
    }
    return pinv < 1e7;
}
enum class RootKind { Normal, NearSimple, Fold, Directed };
// Reuse the last directed factorization only as a proposal for the
// missing partner. It never replaces the partner's own verification.
struct Seed {
    const double* q=nullptr;
    double u[6],v[6],A[6][6],M[16],s,d;
};

inline double radius(const Robot& rb, const double* T, const double* q, RootKind kind, bool* classify=nullptr, double min_r=0., Seed* seed=nullptr) {
    // z_i = 2 tan((q'_i-q_i)/2), F = twice the dual and real vector parts
    // of product_i (1+S_i z_i/2) E, E=FK(q) T^-1. S_i are spatial twists.
    double J[6][6], M[16], W[16], m = 0;
    std::copy_n(rb.B, 16, M);
    for (int i = 0; i < 6; i++) {
        const double x = M[2], y = M[6], z = M[10];
        const double p = M[7] * z - M[11] * y, b = M[11] * x - M[3] * z, c = M[3] * y - M[7] * x;
        J[0][i] = p;
        J[1][i] = b;
        J[2][i] = c;
        J[3][i] = x;
        J[4][i] = y;
        J[5][i] = z;
        m = std::max(m, p * p + b * b + c * c);
        rz_left(std::cos(q[i]), std::sin(q[i]), rb.F[i], W);
        mul44(M, W, M);
    }
    double dr = 0, dp = 0, pos = 0;
    for (int i = 0; i < 12; i++) {
        const double d = M[i] - T[i];
        if (i % 4 == 3) {
            dp += d * d;
            pos += T[i] * T[i];
        } else
            dr += d * d;
    }
    // For |z|<0.001 and max |moment| <= 8, product norm in the
    // sum of quaternion norms <1.012. E changes F by at most err.
    const double err = 1.02 * (std::sqrt(dp) + std::sqrt(dr) * (1 + std::sqrt(pos))) +
                       128 * std::numeric_limits<double>::epsilon() * (1 + std::sqrt(pos));
    if (!(m <= 64 && err < 1e-10)) return 0;
    const double C2 = 1.251 * std::sqrt(1 + 4 * m), C3 = 0.35 * std::sqrt(1 + 9 * m);
    // For the spatial Jacobian, a derivative of an affected column is
    // a Lie bracket. Its norm is <= sqrt(1+4*reach^2). There are at most
    // 15 affected pairs, so the following Euclidean Lipschitz bound holds.
    const double a[3] = {rb.B[3], rb.B[7], rb.B[11]};
    const double reach = length(a, 3) + 1.001;
    const double lip = std::sqrt(15 * (1 + 4 * reach * reach));
    // A simple root below the filter threshold still accounts for one slot.
    // Try successively smaller lower bounds on sigma_min. Reject as soon as
    // the required radius would exceed the simple-root projection allowance.
    // Cholesky uses exactly the same six twists as the local proof.
    // For simple roots, avoid rebuilding FK for each threshold.
    double gram[6][6];
    auto below = [&](double threshold) {
        double L[6][6];
        for(int i=0;i<6;i++)for(int j=0;j<=i;j++){
            double t=gram[i][j];
            if(i==j)t-=threshold*threshold;
            for(int k=0;k<j;k++)t-=L[i][k]*L[j][k];
            if(i==j){
                if(!(t>0 && std::isfinite(t)))return true;
                L[i][i]=std::sqrt(t);
            }else L[i][j]=t/L[j][j];
        }
        return false;
    };
    if(kind==RootKind::Normal || kind==RootKind::NearSimple) {
        for(int i=0;i<6;i++)for(int j=0;j<=i;j++){
            double v=0;
            for(int k=0;k<6;k++)v+=J[k][i]*J[k][j];
            gram[i][j]=v;
        }
        if(classify){
            *classify=below(NEAR_SIGMA);
            kind=*classify ? RootKind::NearSimple : RootKind::Normal;
        }
    }
    if (kind == RootKind::NearSimple) {
        for (double sigma = NEAR_SIGMA * .5; sigma >= 1e-8; sigma *= .5) {
            const double r = 2 * err / sigma;
            if (!(r < 9.9e-8 && err + (C2 + C3 * r) * r * r < sigma * r)) break;
            if (!below(sigma)) {
                if(below(NEAR_SIGMA - lip * r))return 1.001*r;
                break;
            }
        }
        if(!seed)return 0;
        kind=RootKind::Directed;
    }
    // Linear dominance gives one simple solution. Also require the whole
    // neighborhood of that solution to lie above the filtering threshold.
    if (kind == RootKind::Normal) {
        const double r = 2 * err / NEAR_SIGMA;
        if (!(r < 1e-7 && err + (C2 + C3 * r) * r * r < NEAR_SIGMA * r)) return 0;
        return below(NEAR_SIGMA + lip * r) ? 0 : 1.001 * r;
    }
    double u[6], v[6], inv,A[6][6]={};
    int free;
    if (!axes(J, u, v, inv, free, kind==RootKind::Directed?A:nullptr)) return 0;
    double H[6] = {}, pref[6] = {}, V[6] = {}, U[6] = {};
    for (int i = 0; i < 6; i++) {
        double w[6];
        for (int j = 0; j < 6; j++) {
            w[j] = J[j][i];
            V[j] += w[j] * v[i];
            U[i] += w[j] * u[j];
        }
        add_cross(H, pref, w + 3, .5 * v[i]);
        add_cross(H, pref + 3, w, .5 * v[i]);
        add_cross(H + 3, pref + 3, w + 3, .5 * v[i]);
        for (int j = 0; j < 6; j++) pref[j] += v[i] * w[j];
    }
    // Project onto u and five complementary equations. Unprojected
    // norm bounds in the complementary block are conservative.
    double h = 0;
    for (int i = 0; i < 6; i++) h += u[i] * H[i];
    if(seed){
        seed->q=q;seed->s=0.;seed->d=2.*h;
        for(int i=0;i<6;i++)seed->s+=u[i]*V[i];
        std::memcpy(seed->M,M,sizeof M);std::memcpy(seed->A,A,sizeof A);
        std::copy_n(u,6,seed->u);std::copy_n(v,6,seed->v);
    }
    h = std::fabs(h);
    const double uJ = length(U, 6) + 1e-13, jv = length(V, 6) + 1e-13;
    if (!(h > 0 && uJ < NEAR_SIGMA)) return 0;
    // One isolated weak root. Use z = t*v + y, y[free] = 0, in the
    // existing dual quaternion chart. On the scalar and transverse
    // boundary faces separately, bound the actual projected nonlinearity.
    if (kind == RootKind::Directed) {
        double s=0,linear=0,ata=0,ah=0,aj=0;
        for(int i=0;i<6;i++){
            s+=u[i]*V[i];
            if(i!=free) linear+=U[i]*U[i];
            double a=0,b=0;
            for(int j=0;j<6;j++){ a+=A[i][j]*H[j]; b+=A[i][j]*V[j]; }
            ah+=a*a;aj+=b*b;
            for(int j=0;j<6;j++) if(j!=free){
                double d=i==j?-1.:0.;
                for(int k=0;k<6;k++) d+=A[i][k]*J[k][j];
                ata+=d*d;
            }
        }
        s=std::abs(s)-1.e-13;
        const double pad=1.e-12*inv;
        if (!(s>0 && inv<1.e6)) return 0;
        linear=std::sqrt(linear)+1.e-13;
        ata=std::sqrt(ata)+pad;ah=std::sqrt(ah)+pad;aj=std::sqrt(aj)+pad;
        double grad=0;
        for(int i=0;i<6;i++)if(i!=free){
            double D[6]={}, w[6], delta[6]={};
            for(int j=0;j<6;j++){
                w[j]=J[j][i];
                for(int k=0;k<6;k++) if(i!=k)
                    delta[j]+=(k<i?1:-1)*J[j][k]*v[k];
            }
            add_cross(D,delta,w+3,.5);
            add_cross(D,delta+3,w,.5);
            add_cross(D+3,delta+3,w+3,.5);
            double d=0;
            for(int k=0;k<6;k++)d+=u[k]*D[k];
            grad+=d*d;
        }
        grad=std::sqrt(grad)+1.e-12;
        // Twice the vector part of the cubic term along v. P is the
        // first-order vector and B the second-order quaternion.
        double P[6]={},B[6]={},G[6]={},dr=0,rr=0;
        for(int i=0;i<6;i++){
            double w[6];
            for(int j=0;j<6;j++) w[j]=v[i]*J[j][i];
            add_cross(G,B,w+3,.25);
            add_cross(G,B+3,w,.25);
            add_cross(G+3,B+3,w+3,.25);
            for(int j=0;j<3;j++){
                G[j]+=.25*(dr*w[j+3]+rr*w[j]);G[j+3]+=.25*rr*w[j+3];
                dr-=P[j]*w[j+3]+P[j+3]*w[j];rr-=P[j+3]*w[j+3];
            }
            add_cross(B,P,w+3,1.);
            add_cross(B,P+3,w,1.);
            add_cross(B+3,P+3,w+3,1.);
            for(int j=0;j<6;j++)P[j]+=w[j];
        }
        double cubic=0;
        for(int j=0;j<6;j++)cubic+=G[j]*u[j];
        const double Cmix=.613*std::sqrt(1+9*m), C4=.06*std::sqrt(1+16*m);
        for(double r=std::max(min_r,1.3*err/s);r<.001;r*=1.45){
            const double b=1.4*(inv*(err+C3*r*r*r)+aj*r+ah*r*r);
            const double R=r+b;
            if(!(R<.001 && uJ+lip*R<NEAR_SIGMA))return 0;
            const double f=err+C3*R*R*R+C2*b*(2*r+b);
            const double g=err+C4*R*R*R*R+Cmix*b*(R*R+R*r+r*r)+
                      (std::abs(cubic)+1.e-12)*r*r*r+(h+1.e-12)*r*r+
                      grad*r*b+linear*b+C2*b*b;
            if (b>ata*b+aj*r+ah*r*r+inv*f && s*r>g)return 1.001*R;
        }
        return 0;
    }

    const double hfull = length(H, 6);
    // z=t v+y. On the two faces |t|=r and ||y||=b, respectively,
    // the homotopy to (u.H t^2, P J y) has no zero. Thus two complex
    // roots counted with multiplicity lie here. Every real one is near.
    double r = (uJ + std::sqrt(uJ * uJ + 4 * h * err)) / h;
    for (int trial = 0; trial < 5; trial++, r *= 1.5) {
        const double b = 1.4 * inv * (err + jv * r + hfull * r * r + C3 * r * r * r);
        const double R = r + b;
        if (!(R < 0.001 && uJ + lip * R < NEAR_SIGMA)) return 0;
        const double rem = err + C2 * (2 * r * b + b * b) + C3 * R * R * R;
        if (h * r * r > uJ * R + rem && b > inv * (jv * r + hfull * r * r + rem)) return 1.001 * R;
    }
    return 0;
}
inline bool disjoint(const double* Q, const double* rad, int i) {
    if (!(rad[i] > 0 && rad[i] < ROOT_TOL)) return false;
    for (int k = 0; k < i; ++k) {
        double d = 0;
        for (int t = 0; t < 6; ++t) {
            const double dx = wrap(Q[6 * i + t] - Q[6 * k + t]);
            d += dx * dx;
        }
        if (!(d > (rad[i] + rad[k]) * (rad[i] + rad[k]))) return false;
    }
    return true;
}

inline bool check(const Robot& rb, const double* T, const double* Q, int n, int nreal, int j, const double* th, int nr,
                  double* radii = nullptr) {
    if (n < 1 || nreal <= n || nreal > 2 * n || nreal > 16 || nr < 1 || nr > nreal) return false;
    bool weak[16];
    int extra = 0;
    for (int i = 0; i < n; i++) {
        weak[i] = near_singular(rb, Q + 6 * i);
        extra += weak[i];
    }
    if (n + extra != nreal) return false;
    double rad[16];
    for (int i = 0; i < n; i++) {
        const double* q = Q + 6 * i;
        rad[i] = radius(rb, T, q, weak[i] ? RootKind::Fold : RootKind::Normal);
        if (!disjoint(Q, rad, i)) return false;
        if (radii) radii[i] = weak[i] ? rad[i] : 0;
    }
    // The actual unreduced real-root list can be matched by the caller.
    // Require consistency of the deduplicated angles in both directions.
    bool used[16] = {};
    for (int i = 0; i < n; i++) {
        bool found = false;
        for (int k = 0; k < nr; k++)
            if (std::fabs(wrap(Q[6 * i + (j + 3) % 6] - th[k])) <= ROOT_TOL) used[k] = found = true;
        if (!found) return false;
    }
    for (int k = 0; k < nr; k++)
        if (!used[k]) return false;
    return true;
}
} // namespace fold

// Exclude resolved non-real Dixon roots. Uses the 6x6 quartic, not the
// companion eigenvalues alone. No assumption that slow targets are singular.
namespace dixon_check {
struct Z {
    double x, y;
    Z operator+(Z b) const { return {x + b.x, y + b.y}; }
    Z operator-(Z b) const { return {x - b.x, y - b.y}; }
    Z operator*(Z b) const { return {x * b.x - y * b.y, x * b.y + y * b.x}; }
    Z operator*(double k) const { return {x * k, y * k}; }
    double sq() const { return x * x + y * y; }
    Z inv() const {
        double s = 1 / sq();
        return {s * x, -s * y};
    }
};
// After five pivot steps applied to P=D(z), form W and V=[V0,v]
// such that W P V is approximately diag(I5,s), with V0 orthonormal.
// Re-evaluate all four blocks to bound their actual defects. In the disk
// |w|<=r the upper block stays invertible; on the boundary of the disk
// the linear scalar exceeds all other terms of its Schur complement.
inline double disk(const double D[5][36], Z z, bool flip, double cap) {
    Z P[6][6], Q[6][6], L[6][6], W[6][6] = {};
    double co = 0, dd = 0;
    int col[6] = {0, 1, 2, 3, 4, 5};
    for (int i = 0; i < 6; i++) {
        W[i][i] = {1, 0};
        for (int j = 0; j < 6; j++) {
            int k = i * 6 + j;
            Z a{D[flip ? 0 : 4][k], 0}, b{};
            for (int s = 3; s >= 0; s--) {
                b = b * z + a;
                a = a * z + Z{D[flip ? 4 - s : s][k], 0};
            }
            P[i][j] = L[i][j] = a;
            Q[i][j] = b;
            dd += b.sq();
            for (int s = 0; s < 5; s++) co += D[s][k] * D[s][k];
        }
    }
    if (!(co > 0 && std::isfinite(co))) return 0;
    for (int k = 0; k < 5; k++) {
        int p = k, q = k;
        double best = 0;
        for (int i = k; i < 6; i++)
            for (int j = k; j < 6; j++) {
                double sm = L[i][col[j]].sq();
                if (sm > best) {
                    best = sm;
                    p = i;
                    q = j;
                }
            }
        if (!(best > 1e-30 * co)) return 0;
        std::swap(col[q], col[k]);
        if (p != k)
            for (int j = 0; j < 6; j++) {
                std::swap(L[k][j], L[p][j]);
                std::swap(W[k][j], W[p][j]);
            }
        Z t = L[k][col[k]].inv();
        for (int j = k + 1; j < 6; j++) L[k][col[j]] = L[k][col[j]] * t;
        for (int j = 0; j < 6; j++) W[k][j] = W[k][j] * t;
        for (int i = 0; i < 6; i++)
            if (i != k) {
                Z a = L[i][col[k]];
                for (int j = k + 1; j < 6; j++) L[i][col[j]] = L[i][col[j]] - a * L[k][col[j]];
                for (int j = 0; j < 6; j++) W[i][j] = W[i][j] - a * W[k][j];
            }
    }
    double a2 = 0, u2 = 0, v2 = 1, ea = 0, eb = 0, ec = 0, es = 0;
    Z v[6], pv[6], slope{};
    v[col[5]] = {1, 0};
    for (int i = 0; i < 5; i++) {
        v[col[i]] = L[i][col[5]] * (-1.);
        v2 += v[col[i]].sq();
    }
    for (int i = 0; i < 6; i++) {
        Z p{}, q{};
        for (int j = 0; j < 6; j++) {
            p = p + P[i][j] * v[j];
            q = q + Q[i][j] * v[j];
        }
        pv[i] = p;
        slope = slope + W[5][i] * q;
    }
    for (int i = 0; i < 6; i++) {
        Z s{};
        for (int k = 0; k < 6; k++) {
            s = s + W[i][k] * pv[k];
            (i == 5 ? u2 : a2) += W[i][k].sq();
        }
        (i == 5 ? es : eb) += s.sq();
        for (int j = 0; j < 5; j++) {
            Z t{i == j ? -1. : 0., 0};
            for (int k = 0; k < 6; k++) t = t + W[i][k] * P[k][col[j]];
            (i == 5 ? ec : ea) += t.sq();
        }
    }
    const double A = std::sqrt(a2), U = std::sqrt(u2), V = std::sqrt(v2);
    ea = std::sqrt(ea);
    eb = std::sqrt(eb);
    ec = std::sqrt(ec);
    es = std::sqrt(es);
    // |z|<=1. The terms of degree 2..4 in D(z+w) have norm at
    // most 8||coefficients||_F r^2 for r<=0.002. Allow also for
    // binary64 roundoff in the evaluation of the reduced quartic.
    double C = std::sqrt(co), Qn = std::sqrt(dd), sl = std::sqrt(slope.sq());
    double e = 512 * std::numeric_limits<double>::epsilon() * C;
    if (!(sl > 0 && cap > 0 && cap <= ROOT_TOL)) return 0;
    double r = 2 * (es + U * V * e) / sl;
    if (!(r > 0 && r < cap)) return 0;
    for (int s = 0; s < 4 && r < cap; s++, r *= 2) {
        const double rem = e + 8 * C * r * r;
        const double pert = rem + r * Qn;
        const double q = ea + A * pert;
        if (!(q < 1)) return 0;
        const double loss = es + U * V * rem + (eb + A * V * pert) * (ec + U * pert) / (1 - q);
        if (sl * r > 1.1 * loss) return r;
    }
    return 0;
}
struct ReducedSpectrum : RootSpectrum {
    Z centers[8];
    double radii[8];
    bool reciprocal[8];
    int pairs = 0;

    // A fold can itself contain a conjugate pair. Its projection in the
    // local coordinate 2*tan((theta-q)/2) must miss every removed disk.
    bool misses_fold(double q, double radius) const {
        const double a = std::cos(q / 2), b = std::sin(q / 2);
        for (int i = 0; i < pairs; ++i) {
            const double c = reciprocal[i] ? b : a, s = reciprocal[i] ? a : b;
            const Z z = centers[i];
            const double lo = std::sqrt((z * c - Z{s, 0}).sq()) - std::abs(c) * radii[i];
            const double hi = std::sqrt((Z{c, 0} + z * s).sq()) + std::abs(s) * radii[i];
            if (!(2 * lo > radius * hi + 32 * std::numeric_limits<double>::epsilon())) return false;
        }
        return true;
    }
};

// Only count conjugate pairs with disjoint disks strictly inside the
// original ROOT_TOL window. The caller must account for all remaining
// roots by a capacity-constrained projection match and local checks.
inline int reduce(const double D[5][36], const RootSpectrum& input, int nreal, int nrows, ReducedSpectrum& reduced) {
    if (nreal <= nrows || nreal > 16 || nrows < 1 || nreal - nrows < 2) return -1;
    int ids[8], np = 0;
    for (int j = 0; j < nreal; j++) {
        if (input.wi[j] == 0) continue;
        if (j + 1 >= nreal || input.wb[j] != 1 || input.wb[j + 1] != 1 || input.wr[j + 1] != input.wr[j] ||
            input.wi[j + 1] != -input.wi[j])
            return -1;
        ids[np++] = j++;
    }
    if (np == 0) return -1;
    auto& centers = reduced.centers;
    auto& flips = reduced.reciprocal;
    auto& rad = reduced.radii;
    int& nc = reduced.pairs;
    const double bt = std::tan(.5 * input.offset);
    unsigned removed = 0;
    for (int p = 0; p < np && nreal - 2 * nc >= nrows + 2; p++) {
        const int j = ids[p];
        Z x{input.wr[j], std::fabs(input.wi[j])};
        Z a = x + Z{bt, 0}, b = Z{1, 0} - x * bt;
        bool flipped = a.sq() > b.sq();
        Z z = flipped ? b * a.inv() : a * b.inv();
        z.y = std::fabs(z.y);
        const double height = 2 * z.y / (1 + z.sq());
        // Keep the entire single-precision band. Outside it a nonzero imaginary
        // part is still only a proposal: the disk test must succeed as well.
        if (!(height > std::numeric_limits<float>::epsilon())) continue;
        const double cap = 0.49 * std::min(z.y, ROOT_TOL - height);
        if (!(cap > 1e-13 && z.sq() <= 1.0000001)) continue;
        const double r = disk(D, z, flipped, cap);
        if (!(r > 0)) continue;
        for (int k = 0; k < nc; k++) {
            // Compare centers in a common projective coordinate. A
            // reciprocal chart above the real line uses 1/conj(z).
            double d2 = flipped == flips[k] ? (z - centers[k]).sq() : (Z{1, 0} - z * Z{centers[k].x, -centers[k].y}).sq();
            if (!(d2 > 5 * (r + rad[k]) * (r + rad[k]))) return -1;
        }
        centers[nc] = z;
        flips[nc] = flipped;
        rad[nc++] = r;
        removed |= 3u << j;
    }
    if (!nc) return -1;
    int k = 0;
    for (int i = 0; i < nreal; i++)
        if (!(removed >> i & 1u)) reduced.put(k++, input.wr[i], input.wi[i], input.wb[i], input.offset, input.slack);
    return k;
}

// Account for every remaining eigenvalue after removing a verified pair.
// A simple row takes one slot, a fold takes two. They cannot share a slot.
inline bool account(const Robot& rb, const double* T, const double* Q, int n, int j, const ReducedSpectrum& reduced,
                    int count, const double* th, int nr) {
    if (n < 1 || n > count || count > 2 * n || count > 16) return false;
    double radii[16] = {};
    if (count == n) {
        for (int i = 0; i < n; i++) {
            const double* q = Q + 6 * i;
            if (near_singular(rb, q) || !(fold::radius(rb, T, q, fold::RootKind::Normal) > 0)) return false;
            for (int a = 0; a < i; a++) {
                double ds = 0;
                for (int b = 0; b < 6; b++) {
                    double d = wrap(q[b] - Q[6 * a + b]);
                    ds += d * d;
                }
                if (!(ds > 4.1e-14)) return false;
            }
        }
    } else if (!fold::check(rb, T, Q, n, count, j, th, nr, radii))
        return false;
    const int hidden = (j + 3) % 6;
    for (int i = 0; i < n; ++i)
        if (radii[i] > 0 && !reduced.misses_fold(Q[6 * i + hidden], radii[i])) return false;
    return reduced.covers(Q, n, count, hidden, radii);
}

inline void angles(const RootSpectrum& spectrum, int n, double* th) {
    for (int i = 0; i < n; i++) th[i] = wrap(spectrum.offset + 2 * std::atan2(spectrum.wr[i], spectrum.wb[i]));
}

inline int update_pair(const double D[5][36], const RootSpectrum& input, int nreal, int nrows, ReducedSpectrum& reduced);
// Speculative recovery uses its own angle array. A failure leaves th and
// the first-set multiplicities untouched for the ordinary recovery.
inline int try_early(const Robot& rb, const double* T, const Chain& ch, Work& w, bool& built, const DixonLoop& dl,
                     const RootSpectrum& input, int nreal, double* out, int& nr, int& nc, int* mixed=nullptr) {
    if (nreal < 3 || nreal > 16) return 0;
    bool worth = false;
    for (int i = 0; i < nreal; ++i)
        if (input.wi[i] != 0) {
            const double x = input.wr[i], y = input.wi[i];
            if (2 * std::fabs(y) > input.slack * (1 + x * x + y * y)) {
                worth = true;
                break;
            }
        }
    ReducedSpectrum reduced;
    int k = worth?reduce(dl.D, input, nreal, 1, reduced):-1;
    const bool local=k<1;
    if (local) {
        if(!mixed || nreal<4)return 0;
        int nonreal=0;
        for(int i=0;i<nreal;i++)nonreal+=input.wi[i]!=0;
        if(nonreal!=2)return 0;
        reduced.pairs=0;
        k=update_pair(dl.D,input,nreal,nreal-2,reduced);
        if(k!=nreal-2)return 0;
    }
    double th[16];
    angles(reduced, k, th);
    std::sort(th, th + k);
    nr = 0;
    for (int i = 0; i < k; i++)
        if (!nr || th[i] - th[nr - 1] > 1e-9) th[nr++] = th[i];
    bool cont = false;
    int n = recover_dixon(rb, T, ch, w, built, dl, th, nr, out, nc, cont, nullptr, true);
    if(local && n!=k)return 0;
    // Certify the exact same conjugate pair and simple rows as local_pair.
    // The disk is already available. Avoid re-reading a nonreal root as real.
    // Preserve normal-only success/failure counters for the two paths.
    if(n==k && n+2==nreal && n>=2 && mixed){
        int near=0;
        for(int row=0;row<k;row++)if(reduced.wi[row]!=0)return account(rb,T,out,n,ch.k,reduced,k,th,nr)?n:0;
        double radius[16],zero[16]={};
        for(int row=0;row<n;row++){
            const double* q=out+6*row;
            bool low=false;
            radius[row]=fold::radius(rb,T,q,fold::RootKind::Normal,&low);
            near+=low;
            if(!fold::disjoint(out,radius,row))return 0;
        }
        if(near==n || !reduced.covers(out,n,n,(ch.k+3)%6,zero))return 0;
        if(near){*mixed=n;return 0;}
        return local ? 0 : n;
    }
    return account(rb, T, out, n, ch.k, reduced, k, th, nr) ? n : 0;
}

// The full recovery can resolve cases where the short recovery failed.
// Use the actual number of distinct configurations to limit pair removal.
inline bool after_recovery(const Robot& rb, const double* T, const double* Q, int n, int nreal, int j,
                           const double D[5][36], const RootSpectrum& input) {
    if (nreal < n + 2 || n < 1) return false;
    ReducedSpectrum reduced;
    int k = reduce(D, input, nreal, n, reduced);
    if (k < n || k > 2 * n) return false;
    double th[16];
    angles(reduced, k, th);
    return account(rb, T, Q, n, j, reduced, k, th, k);
}
inline double local_disk(const double D[5][36], Z& z, bool flip, double cap,int steps=2) {
    Z P[6][6], Q[6][6], L[6][6], W[6][6] = {};
    double co = 0;
    int col[6] = {0, 1, 2, 3, 4, 5};
    for (int i = 0; i < 6; i++) {
        W[i][i] = {1, 0};
        for (int j = 0; j < 6; j++) {
            int k = i * 6 + j;
            Z a{D[flip ? 0 : 4][k], 0}, b{};
            for (int s = 3; s >= 0; s--) {
                b = b * z + a;
                a = a * z + Z{D[flip ? 4 - s : s][k], 0};
            }
            P[i][j] = L[i][j] = a;
            Q[i][j] = b;

            for (int s = 0; s < 5; s++) co += D[s][k] * D[s][k];
        }
    }
    if (!(co > 0 && std::isfinite(co))) return 0;
    for (int k = 0; k < 5; k++) {
        int p = k, q = k;
        double best = 0;
        for (int i = k; i < 6; i++)
            for (int j = k; j < 6; j++) {
                double sm = L[i][col[j]].sq();
                if (sm > best) {
                    best = sm;
                    p = i;
                    q = j;
                }
            }
        if (!(best > 1e-30 * co)) return 0;
        std::swap(col[q], col[k]);
        if (p != k)
            for (int j = 0; j < 6; j++) {
                std::swap(L[k][j], L[p][j]);
                std::swap(W[k][j], W[p][j]);
            }
        Z t = L[k][col[k]].inv();
        for (int j = k + 1; j < 6; j++) L[k][col[j]] = L[k][col[j]] * t;
        for (int j = 0; j < 6; j++) W[k][j] = W[k][j] * t;
        for (int i = 0; i < 6; i++)
            if (i != k) {
                Z a = L[i][col[k]];
                for (int j = k + 1; j < 6; j++) L[i][col[j]] = L[i][col[j]] - a * L[k][col[j]];
                for (int j = 0; j < 6; j++) W[i][j] = W[i][j] - a * W[k][j];
            }
    }
    
    Z v[6], defect{}, slope{};
    v[col[5]] = {1, 0};
    for (int i = 0; i < 5; i++) {
        v[col[i]] = L[i][col[5]] * (-1.);

    }
    if (!(cap>0 && cap<=ROOT_TOL))return 0;
    auto norm=[](Z x){return std::sqrt(x.sq());};
    double vv[6],base[6][6],linear[6][6],err[6][6];
    const double rho=norm(z)+cap;
    double rem[6][6], eps[6][6];
    for(int i=0;i<6;i++) {
        vv[i]=norm(v[i]);
        for(int j=0;j<6;j++){
            const int k=i*6+j;
            double c=0,d=0;
            for(int l=4;l>=0;--l){
                const double a=std::abs(D[flip?4-l:l][k]);
                c=c*rho+a;
                if(l>=2)d=d*rho+(l*(l-1)*.5)*a;
            }
            rem[i][j]=d;eps[i][j]=512*std::numeric_limits<double>::epsilon()*c;
        }
    }
    double remainder[6][6]={};
    for(int i=0;i<6;++i){
        Z rowP[6]={},rowQ[6]={},u{},w{};
        double e[6]={},d[6]={};
        for(int k=0;k<6;k++){
            const double a=norm(W[i][k]);
            for(int j=0;j<6;j++){
                rowP[j]=rowP[j]+W[i][k]*P[k][j];
                rowQ[j]=rowQ[j]+W[i][k]*Q[k][j];
                e[j]+=a*eps[k][j];
                d[j]+=a*rem[k][j];
            }
        }
        double ev=0,dv=0;
        for(int j=0;j<6;++j){
            u=u+rowP[j]*v[j];w=w+rowQ[j]*v[j];
            ev+=e[j]*vv[j];dv+=d[j]*vv[j];
            if(j<5){
                base[i][j]=norm(rowP[col[j]]-Z{double(i==j),0})+e[col[j]];
                linear[i][j]=norm(rowQ[col[j]]);
                remainder[i][j]=d[col[j]];
            }
        }
        if(i==5){defect=u;slope=w;}base[i][5]=norm(u)+ev;linear[i][5]=norm(w);remainder[i][5]=dv;
    }
    // The scalar quadratic term also has strong cancellation.
    // Form it before taking its magnitude. Bound degree 3 and 4
    // entrywise on the whole disk.
    Z second{};
    double upper=0;
    for(int i=0;i<6;++i)for(int j=0;j<6;++j){
        const int k=i*6+j;
        const double u=D[flip?1:3][k], w=D[flip?0:4][k];
        const Z coeff=Z{D[2][k],0}+z*(3*u)+(z*z)*(6*w);
        const Z f=W[5][i]*v[j];
        second=second+coeff*f;
        upper+=norm(f)*(std::abs(u)+4*rho*std::abs(w));
    }
    remainder[5][5]=norm(second)+cap*upper+1.e-12*remainder[5][5];
    const double slope2=linear[5][5];
    if(steps>0 && norm(defect)>1.e-18 && slope2>0){
        Z w=z-defect*slope.inv();
        const double h=2*w.y/(1+w.sq());
        const double hcap=.49*std::min(w.y,ROOT_TOL-h);
        if(h>std::numeric_limits<float>::epsilon() && w.sq()<=1.0000001 &&
           hcap>1.e-13 && norm(w-z)<.25*cap){
            z=w;
            return local_disk(D,z,flip,std::min(cap,hcap),steps-1);
        }
    }
    linear[5][5]=0;
    double r=2*base[5][5]/slope2;
    for(int turn=0;turn<3 && r>0 && r<cap;++turn,r*=2){
        for(int i=0;i<6;++i)for(int j=0;j<6;++j)
            err[i][j]=base[i][j]+r*(linear[i][j]+r*remainder[i][j]);
        double y[5]={};
        for(int t=0;t<6;++t){
            bool ok=true;
            for(int i=0;i<5;++i){
                double m=err[i][5];
                for(int j=0;j<5;++j)m+=err[i][j]*y[j];
                if(!(m<.99*y[i])) {y[i]=m*1.25+1.e-30;ok=false;}
            }
            if(ok){
                double loss=err[5][5];
                for(int j=0;j<5;++j)loss+=err[5][j]*y[j];
                if(slope2*r>1.1*loss)return r;
                break;
            }
        }
    }
    return 0;
}
inline int update_pair(const double D[5][36], const RootSpectrum& input, int nreal, int nrows, ReducedSpectrum& reduced) {
    if (nreal <= nrows || nreal > 16 || nrows < 1 || nreal - nrows < 2) return -1;
    int ids[8], np = 0;
    for (int j = 0; j < nreal; j++) {
        if (input.wi[j] == 0) continue;
        if (j + 1 >= nreal || input.wb[j] != 1 || input.wb[j + 1] != 1 || input.wr[j + 1] != input.wr[j] ||
            input.wi[j + 1] != -input.wi[j])
            return -1;
        ids[np++] = j++;
    }
    if (np == 0) return -1;
    auto& centers = reduced.centers;
    auto& flips = reduced.reciprocal;
    auto& rad = reduced.radii;
    int& nc = reduced.pairs;
    const double bt = std::tan(.5 * input.offset);
    unsigned removed = 0;
    for (int p = 0; p < np && nreal - 2 * nc >= nrows + 2; p++) {
        const int j = ids[p];
        Z x{input.wr[j], std::fabs(input.wi[j])};
        Z a = x + Z{bt, 0}, b = Z{1, 0} - x * bt;
        bool flipped = a.sq() > b.sq();
        Z z = flipped ? b * a.inv() : a * b.inv();
        z.y = std::fabs(z.y);
        const double height = 2 * z.y / (1 + z.sq());
        // Keep the entire single-precision band. Outside it a nonzero imaginary
        // part is still only a proposal: the disk test must succeed as well.
        if (!(height > std::numeric_limits<float>::epsilon())) continue;
        const double cap = 0.49 * std::min(z.y, ROOT_TOL - height);
        if (!(cap > 1e-13 && z.sq() <= 1.0000001)) continue;
        double r = disk(D, z, flipped, cap);
        if(!(r>0))r=local_disk(D,z,flipped,cap);
        if (!(r > 0)) continue;
        for (int k = 0; k < nc; k++) {
            // Compare centers in a common projective coordinate. A
            // reciprocal chart above the real line uses 1/conj(z).
            double d2 = flipped == flips[k] ? (z - centers[k]).sq() : (Z{1, 0} - z * Z{centers[k].x, -centers[k].y}).sq();
            if (!(d2 > 5 * (r + rad[k]) * (r + rad[k]))) return -1;
        }
        centers[nc] = z;
        flips[nc] = flipped;
        rad[nc++] = r;
        removed |= 3u << j;
    }
    if (!nc) return -1;
    int k = 0;
    for (int i = 0; i < nreal; i++)
        if (!(removed >> i & 1u)) reduced.put(k++, input.wr[i], input.wi[i], input.wb[i], input.offset, input.slack);
    return k;
}


// Separate proof for a single unresolved conjugate pair and disjoint
// simple real rows. Even the near-singular rows must pass the radius test.
inline bool local_pair(const Robot& rb,const double* T,const double* Q,
                       int n,int j,const double D[5][36],const RootSpectrum& input){
    if(n<2 || n>14)return false;
    int count=0;
    for(int i=0;i<n+2;i++) count+=input.wi[i]!=0;
    if(count!=2)return false;
    double rad[16],zero[16]={}; int near=0;
    for(int i=0;i<n;i++){
        const double* q=Q+6*i;
        const bool low=near_singular(rb,q);
        near+=low;
        rad[i]=fold::radius(rb,T,q,low?fold::RootKind::NearSimple:fold::RootKind::Normal);
        if(!fold::disjoint(Q,rad,i))return false;
    }
    if(!near || near==n)return false;
    ReducedSpectrum reduced;
    if(update_pair(D,input,n+2,n,reduced)!=n)return false;
    return reduced.covers(Q,n,n,(j+3)%6,zero);
}
} // namespace dixon_check

// A different triple gives a fresh projection of the same joint vectors. Use
// it only if ALL of its roots are accounted for. Otherwise recover every angle
// of this triple, including those that looked like matches.
// Necessary closure conditions at a short arc of joint 2.
// If every possible lifting of the arc is near-singular, no normal
// solution can be lost by omitting it in a normal-only solve.
namespace joint2_47 {
using namespace near_bound;
inline double sq(double t){return t*t;}
inline Vec rotate(const double* m,Vec v) {
    return add(add(add({},col(m,0),v.x),col(m,1),v.y),col(m,2),v.z);
}
struct Bound {
    static constexpr double pad=1.e-10;
    const Robot& rb;
    Vec W,f,h,t0,t1;
    double g,delta,rd,re,rf,L,offset,k,orth;
    explicit Bound(const Robot& x):rb(x) {}
    bool init(const double* T){
        // Origins of C and the wrist satisfy W-C=d D+e E+residue.
        const auto& R=rb.F;
        double lambda[3],rem[3];Vec v[3];
        for(int i=0;i<3;i++){
            const auto m=R[2+i];v[i]=col(m,2);
            const Vec t=col(m,3);
            lambda[i]=dot(t,v[i]);
            rem[i]=norm(add(t,v[i],-lambda[i]))+pad;
        }
        rd=rem[0];re=rd+rem[1];rf=re+rem[2];
        if(!(re<NEAR_SIGMA && std::abs(lambda[0])>pad && rigid_links(rb)
          && norm(col(rb.B,3))<2 && norm(col(T,3))<4))return false;
        double H[16],M[16];mul44(T,rb.Fi[5],H);mul44(rb.Bi,H,M);
        h=col(R[0],2);t0=col(R[0],3);t1=col(R[1],3);f=col(M,2);
        W=add(col(M,3),f,-lambda[2]);
        g=std::abs(lambda[0]);
        const double w2=sq(g)+sq(lambda[1])+2*lambda[0]*lambda[1]*v[1].z;
        if(!(w2>pad))return false;
        L=std::sqrt(w2)+pad;
        offset=dot(f,W)-lambda[1]*v[2].z;
        delta=rf*(L+.5*rf)+pad;
        k=.5*(dot(W,W)-w2);
        orth=std::abs(v[0].z)+xy(col(R[1],2))+pad;
        return true;
    }
    bool excludes(double angle,double width,bool& pole)const{
        const Vec rotated{t1.x*std::cos(angle)-t1.y*std::sin(angle), t1.x*std::sin(angle)+t1.y*std::cos(angle),t1.z};
        const Vec center=add(t0,rotate(rb.F[0],rotated),1.);
        const double move=xy(t1)*width;
        double rho=xy(center)+move+pad;
        // Restrict this fast path to the ambiguous arc straddling the
        // base line. Displaced arcs continue through the ordinary solver.
        if(!(xy(center)<=move+pad && rho<NEAR_SIGMA))return false;
        const double dz=std::abs(rb.F[0][9]*rotated.x-rb.F[0][8]*rotated.y)*width+.5*move*width+pad;
        // Bounds on horizontal dot products of C, the origin of axis 3.
        const double b=std::abs(dot(h,t0)+t1.z-h.z*center.z)+std::abs(h.z)*dz+pad;
        const double w=std::abs(k+.5*dot(center,center)-W.z*center.z)+norm(t0)*move+std::abs(W.z)*dz+delta+pad;
        const double signedWF=W.x*f.x+W.y*f.y;
        const double wf=std::abs(signedWF);
        // Dispatch only. At an axial crossing, C_h and f_h are parallel
        // when D and F coincide. Eliminate f_h.C_h via W_h.C_h before
        // testing the pole identity to working precision. The actual
        // exclusion still requires the full-arc inequality below.
        const double wc=k+.5*dot(center,center)-W.z*center.z;
        const double proj=(offset-f.z*center.z)*signedWF-wc*(f.x*f.x+f.y*f.y);
        const double roundoff=128*std::numeric_limits<double>::epsilon();
        pole=wf>std::sqrt(roundoff) && std::abs(std::abs(proj)-g*wf)<=roundoff*wf;
        for(int i=0;i<3;i++){
            double cosine=std::max(0.,(std::abs(offset-f.z*center.z)-xy(f)*rho-std::abs(f.z)*dz-rf-pad)/g-pad);
            if(cosine>1+pad)return true;
            const double sf=std::sqrt(std::max(0.,1-cosine*cosine))+pad;
            // Take moments about C. A,C,D nearly pass through C.
            // Moments of E,F lie along D cross E up to the bounds below.
            // B has arbitrary moment. Hence the modified twists have rank <=5.
            if(sq(rho)+sq(rd)+sq(re)+sq(L*sf+rf)<sq(NEAR_SIGMA-pad))return true;
            if(i==2 || !(xy(h)>pad))break;
            const double beta=orth+sf+std::abs(h.z*f.z)+pad;
            const double den=wf*xy(h)-xy(W)*beta-pad;
            if(!(den>0))break;
            // |W_h.f_h| rho <= |f_h| |W_h.C_h| + |W_h| |f_h x C_h|.
            // Resolve the last term parallel and perpendicular to B_h.
            rho=std::min(rho,(xy(h)*xy(f)*w+xy(W)*xy(f)*b+pad)/den+pad);
        }
        return false;
    }
};
inline int attempt(const Robot& rb,const double* T,const Chain& ch,Work& wk,bool& built,
                 const DixonLoop& dl,const RootSpectrum& slots,int n,double* Q,bool& poles) {
    if(n<3 || n>16 || !(slots.slack>=0 && slots.slack<NEAR_SIGMA))return -1;
    Bound bound(rb);
    if(!bound.init(T))return -1;
    double angles[16];RootSpectrum kept;
    int m=0;
    for(int i=0;i<n;i++){
        const double x=slots.wr[i],y=slots.wi[i],z=slots.wb[i];
        if(!(x*x+y*y+z*z>0))return -1;
        const double q=wrap(slots.offset+std::atan2(2*x*z,z*z-x*x-y*y));
        bool pole=false;
        if(bound.excludes(q,slots.slack+1.001e-7,pole)){poles=poles&&pole;continue;}
        if(y!=0)return -1;
        angles[m]=q;
        kept.put(m++,x,y,z,slots.offset,slots.slack);
    }
    if(m>=n || m==0)return -1;
    std::sort(angles,angles+m);
    int nc=0;
    bool cont=false;
    int k=recover_dixon(rb,T,ch,wk,built,dl,angles,m,Q,nc,cont,nullptr,true);
    if(k!=m || cont)return -1;
    double rad[16],zero[16]={};
    for(int i=0;i<m;++i){
        const double* q=Q+i*6;
        bool low=false;
        rad[i]=fold::radius(rb,T,q,fold::RootKind::Normal,&low);
        if(!fold::disjoint(Q,rad,i))return -1;
    }
    return kept.covers(Q,m,m,1,zero)?m:-1;
}
}

namespace retry_check {
// Distinct, well-separated, real projections of simple normal rows. Check
// mutual uniqueness before accepting the original spectrum with multiplicity.
inline bool isolated(const Robot& rb, const double* Q, const unsigned char* weak, int n, int hidden,
                     const RootSpectrum& spectrum, int nreal, const double* th, int m) {
    if (n < 1 || n > 16 || n != nreal || m != nreal || !(spectrum.slack >= 0 && std::isfinite(spectrum.slack)))
        return false;
    constexpr double tol = 1e-7;
    const double band = tol + std::min(spectrum.slack, ROOT_TOL);
    unsigned used = 0;
    for (int k = 0; k < m; ++k) {
        if (spectrum.wi[k] != 0) return false;
        for (int l = 0; l < k; ++l)
            if (std::abs(wrap(th[k] - th[l])) <= 2 * band) return false;
        int row = -1;
        for (int i = 0; i < n; ++i) {
            const double d = std::abs(wrap(th[k] - Q[6 * i + hidden]));
            if (d > band) continue;
            if (row >= 0 || !(d <= tol)) return false;
            row = i;
        }
        if (row < 0 || (used & (1u << row)) || weak[row] || near_singular(rb, Q + 6 * row, NEAR_SIGMA + 1e-8))
            return false;
        used |= 1u << row;
    }
    const double radii[16] = {};
    return spectrum.covers(Q, n, nreal, hidden, radii);
}

// During a single solve the uncertified pool only grows by appending rows.
// Reuse its disjoint local neighborhoods while the pool stays unchanged.
// The spectral assignment itself must be redone for each new hidden joint.
struct Neighborhoods {
    int rows = 0, slots = 0;
    double folds[16];  // positive radius for a fold (two slots), zero for a simple root

    void update(const Robot& rb, const double* T, const double* Q, int n) {
        rows = n;
        slots = 0;
        double rad[16];
        int doubles = 0;
        // Purely normal pools have no mixed-root certificate to gain.
        unsigned low=0;
        for(int i=0;i<n;i++) if(near_singular(rb,Q+6*i))low|=1u<<i;
        if(!low)return;
        for (int i = 0; i < n; ++i) {
            const double* q = Q + 6 * i;
            folds[i] = 0;
            if (low&(1u<<i)) {
                rad[i] = fold::radius(rb, T, q, fold::RootKind::Fold);
                if (rad[i] > 0) {
                    folds[i] = rad[i];
                    ++doubles;
                } else {
                    rad[i] = fold::radius(rb, T, q, fold::RootKind::NearSimple);
                }
            } else {
                rad[i] = fold::radius(rb, T, q, fold::RootKind::Normal);
            }
            if (!fold::disjoint(Q, rad, i)) return;
        }
        slots = n + doubles;
    }

    bool covers(const Robot& rb, const double* T, const double* Q, int n, int hidden,
                const RootSpectrum& spectrum, int nreal, const DixonLoop* loop) {
        if (n < 1 || n > nreal || nreal > 16) return false;
        if (rows != n) update(rb, T, Q, n);
        if (!slots || slots > nreal) return false;
        if (slots == nreal) return spectrum.covers(Q, n, nreal, hidden, folds);
        if (!loop || (nreal - slots) % 2 != 0) return false;
        dixon_check::ReducedSpectrum reduced;
        if (dixon_check::reduce(loop->D, spectrum, nreal, slots, reduced) != slots) return false;
        for (int i = 0; i < n; ++i)
            if (folds[i] > 0 && !reduced.misses_fold(Q[6 * i + hidden], folds[i])) return false;
        return reduced.covers(Q, n, slots, hidden, folds);
    }
};
} // namespace retry_check

// A null-space seed may stand in for ordinary back substitution only if
// the polished rows exhaust the original root list without reusing a slot.
// Recompute the full recovery if classification is close to the cutoff.
inline bool check_lift(const Robot& rb, const double* Q, int n, int nreal, int j, const RootSpectrum& spectrum) {
    const double radii[16] = {};
    if (n != nreal || !spectrum.covers(Q, n, nreal, (j + 3) % 6, radii)) return false;
    constexpr double guard = 1e-8;
    for (int i = 0; i < n; i++) {
        const double* q = Q + 6 * i;
        if (near_singular(rb, q, NEAR_SIGMA + guard) && !near_singular(rb, q, NEAR_SIGMA - guard)) return false;
    }
    return true;
}

// Try just one six-degree recovery per cluster of ambiguous readings.
// The cutoff affects proposals only. Every original eigenvalue, including
// multiplicities, must still be matched, otherwise use ordinary recovery.
inline bool thin47(const Robot& rb,const double* T,const Chain& ch,Work& wk,bool& built,
                   DixonLoop& dl,const RootSpectrum& spectrum,int nreal,
                   const double* th,int m,double* Q,unsigned char* weak,int& nc,Replay47& replay){
    if(m<2 || nreal<m || nreal>16)return false;
    constexpr double gap=1.e-4;
    // The first crowded angle is a cheap dispatch probe. When it
    // already reads directly, retain the standard fast path.
    int first=std::abs(wrap(th[0]-th[m-1]))<gap ? 0 : -1;
    for(int k=1;k<m && first<0;k++)if(th[k]-th[k-1]<gap)first=k-1;
    if(first<0)return false;
    double pair[2][6];
    if(dixon_read(dl,th[first],pair))return false;
    double cand[MAXC*6];int unread[16],nf=0;
    nc=0;
    for(int k=0;k<m;k++){
        const int n=k==first?0:dixon_read(dl,th[k],pair);
        if(!n)unread[nf++]=k;
        for(int r=0;r<n;r++,nc++)
            for(int l=0;l<6;l++)cand[nc*6+(dl.alt?(l+3)%6:l)]=pair[r][l];
    }
    if(nf<2)return false;
    int representatives[16],ng=0;
    // Place the circular seam in the largest gap, then take a median
    // actual root (the midpoint can miss both branches of a fold).
    int start=0;
    double biggest=2*PI+th[unread[0]]-th[unread[nf-1]];
    for(int k=1;k<nf;k++){
        double d=th[unread[k]]-th[unread[k-1]];
        if(d>biggest){biggest=d;start=k;}
    }
    for(int i=0;i<nf;){
        int j=i+1;
        while(j<nf && std::abs(wrap(th[unread[(start+j)%nf]]-th[unread[(start+i)%nf]]))<gap)++j;
        representatives[ng++]=unread[(start+(i+j)/2)%nf];
        i=j;
    }
    if(ng==nf)return false;
    if(!built){build_equations(rb,ch,wk);wk.path=16;built=true;}
    for(int h=0;h<ng;h++){
        double a=th[representatives[h]];
        double t3[MAXSOL+1],t5[MAXSOL+1];bool sure=false,cont=false;
        int k=g_fast?fast_linear<false>(wk,a,t3,t5,&sure):0;
        if(!sure)k+=roots_q3q5(rb,wk,a,t3+k,t5+k,&cont);
        for(int l=0;l<k;l++)nc=complete(ch,wk.W,t3[l],a,t5[l],cand,nc,&cont);
        if(cont)return false;
    }
    dl.replay=&replay;
    int used=0;
    auto distinct=[&](const double* q){
        for(int i=0;i<used;i++) {
            double d2=0;
            for(int k=0;k<6;k++) {
                const double d=wrap(q[k]-Q[6*i+k]);
                d2+=d*d;
                if(d2>1.e-10)break;
            }
            if(!(d2>1.e-10))return false;
        }
        return true;
    };
    for(int h=0;h<nc && used<nreal;h++){
        double q[6];
        for(int k=0;k<6;k++)q[(k+ch.k)%6]=cand[6*h+k];
        bool singular=false,flat=false,low=false;
        const double res=replay.repeat(rb,T,q,singular,flat,low);
        if(!(res<rb.tol))continue;
        if(singular || flat)return false;
        for(double& v:q)v=wrap(v);
        if(!distinct(q))continue;
        std::copy_n(q,6,Q+6*used);
        weak[used++]=low;
        if(rb.paired && used<nreal){
            double* other=Q+6*used;
            if(paired_octic::partner(rb,T,q,other) && distinct(other))
                weak[used++]=low;
        }
    }
    return used==nreal && check_lift(rb,Q,used,nreal,ch.k,spectrum);
}

namespace joint_check {
using namespace near_bound;
struct Arcs {
    int n=0;
    double angle[16], tol;
    // Every verified normal solution owns one spectral slot. Only consume
    // slots if every admissible matching consumes exactly the same subset.
    bool get(const RootSpectrum& s, int nr, int h, const double* Q, int m) {
        n=0;
        if (!(nr>m && nr<=16 && s.slack>=0 && s.slack<NEAR_SIGMA)) return false;
        tol = s.slack + 1.001e-7;
        unsigned edge[16]={}, used=0;
        int owner[16];
        std::fill_n(owner,nr,-1);
        for(int i=0;i<nr;i++) {
            double x=s.wr[i],y=s.wi[i],b=s.wb[i];
            double ht=2*std::abs(y*b)/(b*b+x*x+y*y);
            if (!(ht<=ROOT_TOL)) return false;
            angle[i]=wrap(s.offset+std::atan2(2*x*b,b*b-x*x-y*y));
            if(!std::isfinite(angle[i]))return false;
            for(int k=0;k<m;k++) {
                double dt=wrap(angle[i]-Q[k*6+h]);
                if(dt*dt+ht*ht<=tol*tol) {
                    edge[k]|=1u<<i;
                    used|=1u<<i;
                }
            }
        }
        for(int k=0;k<m;k++){
            unsigned seen=0;
            if(!RootSpectrum::augment(k,edge,owner,seen))return false;
        }
        // A root remains possible if there is any normal matching
        // avoiding it. Compress overlapping bands into wider arcs.
        int covered=0;
        for (int i=0;i<nr;i++) covered += (used>>i)&1u;
        int nrleft=0;
        double widen=0;
        for(int i=0;i<nr;i++) {
            if(used>>i&1u) {
                if(covered==m)continue;
                bool possible=true;
                std::fill_n(owner,nr,-1);
                for(int k=0;k<m;k++){
                    unsigned seen=1u<<i;
                    if(!RootSpectrum::augment(k,edge,owner,seen)){possible=false;break;}
                }
                if(!possible)continue;
            }
            int l=0;
            for(;l<nrleft;l++) {
                double u=std::abs(wrap(angle[i]-angle[l]));
                if(u<=tol*.25){widen=std::max(widen,u);break;}
            }
            if(l==nrleft)angle[nrleft++]=angle[i];
        }
        if(!nrleft)return false;
        tol+=widen;
        n=nrleft;
        return true;
    }
};
inline Vec cross3(Vec a, Vec b) {
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
struct Tw {
    Vec m,w;
    explicit Tw(const double* M):m(joint_check::cross3(col(M,3),col(M,2))),w(col(M,2)) {}
    double prod(Tw b) const {return dot(m,b.m)+dot(w,b.w);}
    double residue(Tw a, double p, Tw f, double q) const {
        const Vec u=add(add(m,a.m,-p),f.m,-q), v=add(add(w,a.w,-p),f.w,-q);
        return std::sqrt(dot(u,u)+dot(v,v));
    }
};
struct Cache {
    Arcs e,f;
    int count=0;
    double norms[96];
    bool normals(const Robot& rb,const double* T,const double* Q,int n) {
        count=0;
        double rad[16];
        for(int i=0;i<n;++i) {
            auto q=Q+i*6;
            if(near_singular(rb,q))continue;
            if(count>=16)return false;
            std::copy_n(q,6,norms+count*6);
            rad[count]=fold::radius(rb,T,q,fold::RootKind::Normal);
            if (!fold::disjoint(norms,rad,count))return false;
            ++count;
        }
        return true;
    }
    // Project B,C,F onto D: if the weighted error is small, four
    // spatial twists belong to a three-dimensional space up to it.
    bool parallel(const Robot& rb,double reach) const {
        double dc=xy(col(rb.F[2],2)), db=dc+xy(col(rb.F[1],2));
        if (!(db<NEAR_SIGMA))return false;
        for(int i=0;i<e.n;i++){
            double cs=std::cos(e.angle[i]),sn=std::sin(e.angle[i]);
            const Vec Z=col(rb.F[4],2);
            const Vec w{Z.x*cs-Z.y*sn,Z.x*sn+Z.y*cs,Z.z};
            Vec a{rb.F[3][8],rb.F[3][9],rb.F[3][10]};
            double df=cross_norm(w,a)+e.tol;
            if(!(std::sqrt((1+reach*reach)*(db*db+dc*dc+df*df))+1.e-9<NEAR_SIGMA))return false;
        }
        return true;
    }
    bool exclude(const Robot& rb,const double* T)const {
        double reach=norm(col(rb.B,3))+1.001;
        if (!(e.n && reach<4. && rigid_links(rb)))return false;
        if(parallel(rb,reach))return true;
        if(!f.n)return false;
        double H[16]; mul44(T,rb.Fi[5],H);
        Tw A(rb.B),F(H);
        const double aa=A.prod(A),ff=F.prod(F),af=A.prod(F),det=aa*ff-af*af;
        if(!(det>1.e-12))return false;
        // D changes by the bracket with E or F. All moments are bounded
        // by reach on those arcs, so use the bracket norm bound throughout.
        double error=(e.tol+f.tol)*std::sqrt(1+4*reach*reach)+1.e-9;
        double longest=0,sum=0;
        for(int i=0;i<3;i++){
            double length=norm(col(rb.F[i],3));
            longest=std::max(longest,length);
            sum+=length;
        }
        const double width=e.tol*norm(col(rb.F[3],3))+
            f.tol*(norm(col(rb.F[3],3))+norm(col(rb.F[4],3)))+1.e-9;
        for(int i=0;i<f.n;i++){
            double V[16], M[16],W[16];
            rz_left(std::cos(f.angle[i]),-std::sin(f.angle[i]),rb.Fi[4],V);
            mul44(H,V,M);
            for(int j=0;j<e.n;j++){
                rz_left(std::cos(e.angle[j]),-std::sin(e.angle[j]),rb.Fi[3],V);
                mul44(M,V,W);
                // D's origin has to be reachable by the first three edges.
                double d=norm(add(col(W,3),col(rb.B,3),-1.));
                if(d>sum+width || d<2*longest-sum-width)continue;
                Tw D(W);
                double ad=A.prod(D),fd=F.prod(D);
                double p=(ad*ff-fd*af)/det,q=(fd*aa-ad*af)/det;
                if(!(D.residue(A,p,F,q)+error+1.e-9*std::abs(q) <
                     NEAR_SIGMA*std::sqrt(1+p*p+q*q)))return false;
            }
        }
        return true;
    }
    bool covers(const Robot& rb,const double* T,const double* Q,int n,int h,const RootSpectrum& s,int nr) {
        if ((h!=4 && h!=5)||nr<1||nr>16)return false;
        int previous=count;
        if (!normals(rb,T,Q,n))return false;
        if(count!=previous)e.n=f.n=0;
        Arcs& arcs=h==4?e:f;
        return arcs.get(s,nr,h,norms,count)&&exclude(rb,T);
    }
};
} // namespace joint_check

// Contraction bound for the closure equations. Keep every link of the real
// robot, including small tilts and wrist offsets. Return -1 if any branch is
// uncertain. Sign intervals are computed from the actual robot and pose.
namespace branch47 {
using namespace near_bound;
inline Vec rot(const double* m, Vec p){
    return add(add(add({},col(m,0),p.x),col(m,1),p.y),col(m,2),p.z);
}
inline Vec back(const double* m,Vec p){
    return {dot(col(m,0),p),dot(col(m,1),p),dot(col(m,2),p)};
}
inline Vec spin(Vec p,double c,double s){return {c*p.x-s*p.y,s*p.x+c*p.y,p.z};}
inline Vec scale(Vec p,double v){return {v*p.x,v*p.y,v*p.z};}
inline double sq(double x){return x*x;}
struct Cone{
    double x,y,r2;
    Cone(Vec v,Vec p):x(v.x*p.x+v.y*p.y),y(v.x*p.y-v.y*p.x),r2(x*x+y*y){}
    double root(double d,int side)const{ return side*std::sqrt(r2-d*d);}
    double gap(double d)const{return std::sqrt(r2-d*d);}
    void angle(double d,int side,double &c,double &s)const{
        const double g=root(d,side);c=(x*d-y*g)/r2;s=(y*d+x*g)/r2;
    }
    bool inside(double t,int side,double r)const{
        return side*(x*std::sin(t)-y*std::cos(t))>std::sqrt(r2)*r+1.e-11;
    }
};
inline int solve6(const Robot& rb,const double* T,double* Q){
    const auto &L=rb.F;
    constexpr double pad=1.e-10;
    // Error in the intermediate axes, in the frame preceding joint 1.
    const double u=xy(col(L[1],2)),v=xy(col(L[2],2));
    if(!(u+v<NEAR_SIGMA))return -1;
    if(!(norm(col(rb.B,3))<2 && norm(col(T,3))<4))return -1;
    const double dc=u*1.00001+pad,de=v*1.00001+pad,dd=dc+de;
    const double sign=L[1][10]*L[2][10]>=0?1.:-1.;
    double H[16],M[16];mul44(T,rb.Fi[5],H);mul44(rb.Bi,H,M);
    const Vec f=col(M,2),h=col(L[0],2),t0=col(L[0],3),t1=col(L[1],3),t2=col(L[2],3);
    if(!(std::abs(std::abs(h.z)-std::abs(f.z)) < .05 && rigid_links(rb)))return -1;
    for(int i=-1;i<6;i++){
        const double* R=i<0?rb.B:L[i];
        if(!(dot(cross3(col(R,0),col(R,1)),col(R,2))>0.))return -1;
    }
    const Vec v5=col(L[4],2),t4=col(L[4],3);
    if(!(xy(v5)>.1))return -1;
    const double lambda=(t4.x*v5.x+t4.y*v5.y)/sq(xy(v5));
    const Vec fl=add(t4,v5,-lambda);
    const Vec res={fl.x,fl.y,0};
    const double eps=norm(res)+pad;
    const Vec vec=add(col(L[3],3),col(L[3],2),fl.z);
    const double len=norm(vec);
    const Vec W=add(col(M,3),f,-lambda);
    const Cone A(h,W);
    const double ha=dot(h,t0)+t1.z+L[1][10]*t2.z+sign*vec.z-h.z*W.z;
    const double erra=dc*xy(t2)+dd*len+eps+pad;
    const double wa=std::abs(ha)+erra;
    if(!(A.r2>wa*wa+pad))return -1;
    const double ga=A.gap(wa),ra=erra/ga+pad,rd=ra+dd+pad;
    if(!(rd<.01))return -1;
    const double base=norm(col(rb.B,3));
    const double w2=base+norm(t0)+pad,w3=w2+norm(t1),w4=w3+norm(t2);
    const double w6=norm(add(col(rb.B,3),rot(rb.B,W),1.))+pad;
    auto near_arc=[&](double sf){
        // Project [p x u; u] orthogonally to the subspace of screws
        // with angular part along c and moment normal to c. Its rank
        // is at most 3, squared error <= (1+|p|^2) |u x c|^2.
        // c = normalize(3 B + sign(B.f) f), for the actual B.
        const double s=sf+ra+pad;
        if(!(s<.01))return false;
        const double t=s/std::sqrt(10+6*std::sqrt(1-s*s))+pad;
        const double residual=(1+sq(w2))*sq(t)+(1+sq(w3))*sq(t+dc)+
                              (1+sq(w4))*sq(t+dd)+(1+sq(w6))*sq(3*t);
        const double direct=(1+sq(w3))*sq(dc)+(1+sq(w4))*sq(dd)+(1+sq(w6))*sq(s);
        return std::min(residual,direct)<sq(NEAR_SIGMA-pad);
    };
    {
        bool any=false;
        for(int side:{-1,1}){
            double c,s; A.angle(ha,side,c,s);
            any |= near_arc(cross_norm(spin(h,c,s),f));
        }
        (void)any;
    }
    auto lever=[&](double ca,double sa,const Vec& B,double sf){
        const double s=sf+ra+pad;
        if(!(s<.01))return false;
        // In the null space of [axis along B; two moments normal to B],
        // subtract the moment of joint 2 times the first row. The resulting
        // column 2 vanishes. A long wrist lever forces a small coefficient
        // on column 6 of any unit null vector.
        const Vec p6=add(W,back(rb.B,col(rb.B,3)),1.);
        const Vec m6=cross3(p6,f);
        const double drift=std::abs(dot(m6,B))+norm(m6)*ra+pad;
        const double d=cross_norm(add(W,spin(t0,ca,sa),-1.),B)-xy(W)*ra-pad;
        const double lo=d*std::sqrt(1-s*s)-norm(p6)*s-pad;
        if(!(lo>0))return false;
        const double g=sq(norm(t1)+w2*dc+pad)+sq(norm(t1)+norm(t2)+w2*dd+pad);
        const double a=std::sqrt(g/(g+sq(lo)));
        const double e=std::sqrt((1+sq(w3))*sq(dc)+(1+sq(w4))*sq(dd));
        return e+a*std::sqrt(sq(s)+sq(drift))<NEAR_SIGMA-pad;
    };
    const Vec e3={L[3][8],L[3][9],L[3][10]};
    const Cone E(v5,e3);
    const Vec t1c=back(L[1],t1);
    const Cone C(t2,t1c);
    int n=0;double rad[8];
    bool omitted=false;
    for(int ia:{-1,1}){
        double ca,sa; A.angle(ha,ia,ca,sa);
        const Vec B=spin(h,ca,sa),D=scale(B,sign);
        const double cf=dot(D,f),sf=cross_norm(D,f);
        // Four screw columns made parallel have rank <= 3.
        if(near_arc(sf) || lever(ca,sa,B,sf)){
            omitted=true;continue;
        }
        const double he=cf-e3.z*v5.z,ef=(sf+rd)*rd+pad;
        const double we=std::abs(he)+ef;
        if(std::abs(he)>std::sqrt(E.r2)+ef)continue;
        if(!(E.r2>we*we+pad && sf>rd+pad))return -1;
        const double ke=(sf+rd)/E.gap(we)+pad;
        // The wrist's spatial angular velocity satisfies Omega + e' E =
        // alpha f. Its restriction to span(E,f) has minimum gain gap/|E x f|
        // under Omega -> Omega x D. Only the residual sees alpha f.
        const double kv=(len*xy(v5)+eps*xy(e3))/E.gap(we)+pad;
        const double pbound=xy(t0)*ra+kv*rd+pad;
        const Vec bx=scale(add(f,D,-cf),1/sf),by=cross3(D,bx);
        for(int ie:{-1,1}){
            double ce,se; E.angle(he,ie,ce,se);
            const Vec m=rot(L[3],spin(v5,ce,se));
            const Vec X=scale(add(scale(bx,m.x),by,-m.y),1/sf),Y=cross3(D,X);
            const Vec U=add(vec,rot(L[3],spin(res,ce,se)),1.);
            const Vec offset=add(add(scale(X,U.x),Y,U.y),D,U.z);
            const Vec P=add(add(W,spin(t0,ca,sa),-1.),offset,-1.);
            const double rho=norm(P)+pbound, hc=(dot(P,P)-dot(t1,t1)-dot(t2,t2))*.5-t1c.z*t2.z;
            const double errc=rho*pbound+pad,wc=std::abs(hc)+errc;
            if(std::abs(hc)>std::sqrt(C.r2)+errc)continue;
            if(!(C.r2>wc*wc+pad))return -1;
            // Two hypothetical solutions of the same signs. Express their
            // differences in terms of L=|da|+dd |db|+de |dc|.
            const double kp=xy(t0)+kv+pad;
            const double kc=rho*kp/C.gap(wc)+pad;
            const Vec p=back(L[0],spin(P,ca,-sa));
            const double rmin=xy(p)-rho*ra-pbound-pad;
            if(!(rmin>0))return -1;
            const double kb=(PI*.5)*(rho+kp+xy(t2)*kc)/rmin+pad;
            const double ka=(dc*xy(t2)*kc+(len+eps)*(dd*(1+kb)+de*kc)+dd*kv+eps*xy(e3)*ke)/ga+pad;
            if(!(ka+dd*kb+de*kc<1-1.e-6))return -1;
            const Vec prev=back(L[0],spin(f,ca,-sa));
            const Vec x6=back(L[4],spin(back(L[3],Vec{dot(X,col(M,0)),dot(Y,col(M,0)),dot(D,col(M,0))}),ce,-se));
            for(int ic:{-1,1}){
                double cc,sc; C.angle(hc,ic,cc,sc);
                const Vec qv=add(t1,rot(L[1],spin(t2,cc,sc)),1.);
                const double b=std::atan2(qv.x*p.y-qv.y*p.x,qv.x*p.x+qv.y*p.y);
                const Vec u4=back(L[2],spin(back(L[1],spin(prev,std::cos(b),-std::sin(b))),cc,-sc));
                double* q=Q+n*6;
                q[0]=std::atan2(sa,ca);q[1]=b;q[2]=std::atan2(sc,cc);
                q[3]=std::atan2(m.x*u4.y-m.y*u4.x,m.x*u4.x+m.y*u4.y);
                q[4]=std::atan2(se,ce);q[5]=std::atan2(x6.y,x6.x);
                bool singular=false;
                if(!(polish(rb,T,q,singular)<rb.tol) || singular)return -1;
                for(int z=0;z<6;z++)q[z]=wrap(q[z]);
                rad[n]=fold::radius(rb,T,q,near_singular(rb,q)?fold::RootKind::NearSimple:fold::RootKind::Normal);
                if(!(fold::disjoint(Q,rad,n) && A.inside(q[0],ia,rad[n]) &&
                     E.inside(q[4],ie,rad[n]) && C.inside(q[2],ic,rad[n])))return -1;
                ++n;
            }
        }
    }
    return n;
}
} // namespace branch47

// Each simple root has its own 6-D neighborhood, including near roots.
// Projected angles need not separate the rows. Consume one real eigenvalue
// per certified row; partial matches only decide which angles to try first.
namespace fold47 {
// Move to the stationary point of the reduced scalar equation. This
// proposes a center only. Acceptance still uses fold::radius on the
// full robot, disjoint neighborhoods and the original complete spectrum.
inline bool project(const Robot& rb,const double* T,const double* q,double* p,double scale,bool residual,
                    double* M,const double* u,const double* v,const double A[6][6],double s,double d) {
    double W[16];
    if(!(std::abs(s)<ROOT_TOL*std::abs(d)))return false;
    double step=-scale*s/d;
    if(residual){
        // The seed meets the FK tolerance but can have appreciable
        // residual compared with the fold height. Keep the constant
        // term and use the far root of f + s*t + d*t*t/2.
        double E[16];inv_rigid(T,W);mul44(M,W,E);
        const double f=u[0]*E[3]+u[1]*E[7]+u[2]*E[11]+
            .5*(u[3]*(E[9]-E[6])+u[4]*(E[2]-E[8])+u[5]*(E[4]-E[1]));
        const double disc=s*s-2*d*f;
        if(disc>0)step=-(s+std::copysign(std::sqrt(disc),s))/d;
    }
    std::copy_n(rb.B,16,M);
    for(int i=0;i<6;++i){
        p[i]=q[i]+step*v[i];
        rz_left(std::cos(p[i]),std::sin(p[i]),rb.F[i],W);
        mul44(M,W,M);
    }
    double R[16];inv_rigid(T,W);mul44(M,W,R);
    const double e[]={R[3],R[7],R[11],(R[9]-R[6])*.5,(R[2]-R[8])*.5,(R[4]-R[1])*.5};
    for(int i=0;i<6;++i)
        for(int j=0;j<6;++j)p[i]-=A[i][j]*e[j];
    return true;
}
inline bool center(const Robot& rb,const double* T,const double* q,double* p,double scale=1.,bool residual=false,fold::Seed* seed=nullptr) {
    if(seed && seed->q==q)return project(rb,T,q,p,scale,residual,seed->M,seed->u,seed->v,seed->A,seed->s,seed->d);
    double M[16], W[16], J[6][6];
    std::copy_n(rb.B,16,M);
    for(int i=0;i<6;++i){
        const double x=M[2],y=M[6],z=M[10];
        J[0][i]=M[7]*z-M[11]*y; J[1][i]=M[11]*x-M[3]*z; J[2][i]=M[3]*y-M[7]*x;
        J[3][i]=x; J[4][i]=y; J[5][i]=z;
        rz_left(std::cos(q[i]),std::sin(q[i]),rb.F[i],W);
        mul44(M,W,M);
    }
    double u[6],v[6],inv,A[6][6]={};
    int free;
    if(!fold::axes(J,u,v,inv,free,A))return false;
    double prefix[6]={},h[6]={};
    for(int i=0;i<6;++i){
        double w[6]; for(int j=0;j<6;++j)w[j]=J[j][i]*v[i];
        fold::add_cross(h,prefix,w+3,1.);
        fold::add_cross(h,prefix+3,w,1.);
        fold::add_cross(h+3,prefix+3,w+3,1.);
        for(int j=0;j<6;++j)prefix[j]+=w[j];
    }
    double s=0,d=0;
    for(int i=0;i<6;++i){s+=u[i]*prefix[i]; d+=u[i]*h[i];}
    return project(rb,T,q,p,scale,residual,M,u,v,A,s,d);
}
// The regular query already recovered as many rows as there are
// spectral slots. Confirm the normal subset independently of the
// regular flag, without altering any rows or learning updates.
inline bool cover(const Robot& rb,const double* T,const double* q,int n,int j,const RootSpectrum& spec){
    if(!(n>0 && n<=16 && near_bound::rigid_links(rb)))return false;
    double Q[96],rad[16],folds[16]={};int count=0;
    unsigned need=0;
    for(int i=0;i<n;++i){
        const double* x=q+6*i;
        const bool near=near_singular(rb,x);
        double r=fold::radius(rb,T,x,near?fold::RootKind::Directed:fold::RootKind::Normal);
        if(near && !(r>0))r=fold::radius(rb,T,x,fold::RootKind::NearSimple);
        if(near && !(r>0)){need|=1u<<i;continue;}
        std::copy_n(x,6,Q+6*count);rad[count]=r;
        if(!fold::disjoint(Q,rad,count))return false;
        ++count;
    }
    if(count==n)return check_lift(rb,Q,n,n,j,spec);
    if((n-count)%2)return false;
    int consumed=count;
    for(int i=0;i<n;i++)if(need>>i&1u){
        const double* x=q+6*i;
        int peer=-1;double best=ROOT_TOL*ROOT_TOL;
        for(int a=i+1;a<n;a++)if(need>>a&1u){
            double s=0;
            for(int z=0;z<6;z++){double t=wrap(x[z]-q[6*a+z]);s+=t*t;}
            if(s<best){best=s;peer=a;}
        }
        if(peer<0)return false;
        need^=(1u<<i)|(1u<<peer);
        double* p=Q+6*count;
        if(!center(rb,T,x,p))return false;
        rad[count]=folds[count]=fold::radius(rb,T,p,fold::RootKind::Fold);
        if(!fold::disjoint(Q,rad,count))return false;
        ++count;consumed+=2;
    }
    return consumed==n && spec.covers(Q,count,n,(j+3)%6,folds);
}

// If one row collapsed against a neighbor during recovery, recheck
// the entire list against the original (unmerged) eigenvalues. Each
// root must consume a different slot. A near pair may be witnessed
// either by a double enclosure, or by two disjoint simple enclosures.
inline bool one_more(const Robot& rb,const double* T,const double* q,int n,int j,const RootSpectrum& spec,unsigned& skip){
    if(!(n>0 && n<16 && near_bound::rigid_links(rb)))return false;
    double Q[96],rad[16],folds[16]={};int count=0;
    int weak=-1;
    unsigned near=0;
    fold::Seed seed;
    for(int i=0;i<n;++i){
        const double* x=q+6*i;
        bool small=false;
        double r=fold::radius(rb,T,x,fold::RootKind::Normal,&small,0.,&seed);
        if(small)skip|=1u<<i;
        if(small && !(r>0)){
            if(weak>=0)return false;
            weak=i;continue;
        }
        std::copy_n(x,6,Q+6*count);rad[count]=r;
        if(!fold::disjoint(Q,rad,count))return false;
        if(small)near|=1u<<count;
        ++count;
    }
    if(weak>=0){
        double* p=Q+6*count;
        if(!center(rb,T,q+6*weak,p,1.,false,&seed))return false;
        folds[count]=rad[count]=fold::radius(rb,T,p,fold::RootKind::Fold);
        return fold::disjoint(Q,rad,count) && spec.covers(Q,n,n+1,(j+3)%6,folds,rad);
    }
    // Is an individual projected enclosure needed beyond the
    // eigensolver allowance? This selects a proposal, not a proof.
    bool beyond=false;
    for(int i=0;i<=n;i++){
        const double x=spec.wr[i],y=spec.wi[i],b=spec.wb[i];
        if(2*std::abs(b*y)>spec.slack*(x*x+y*y+b*b))beyond=true;
    }
    // The least localized near root is the best first reflection seed.
    while(near){
        int i=-1;
        for(int k=0;k<n;k++)if((near>>k&1u) && (i<0 || rad[k]>rad[i]))i=k;
        near^=1u<<i;
        double* p=Q+6*n;
        if(!center(rb,T,q+6*i,p,2.,beyond,&seed))continue;
        rad[n]=fold::radius(rb,T,p,fold::RootKind::Directed,nullptr,beyond?rad[i]:0.);
        if(!(rad[n]>0)){
            bool singular=false;
            if(!(polish(rb,T,p,singular)<rb.tol))continue;
            rad[n]=fold::radius(rb,T,p,fold::RootKind::Directed,nullptr,rad[i]);
        }
        if(fold::disjoint(Q,rad,n) && spec.covers(Q,n+1,n+1,(j+3)%6,folds,rad))return true;
    }
    return false;
}
} // namespace fold47

namespace reuse47 {
struct Pool {
    int rows=0;
    double rad[16];
    bool prepare(const Robot& rb,const double* T,const double* q,int n) {
        if(n<1 || n>16 || !near_bound::rigid_links(rb))return false;
        for(int i=rows;i<n;i++){
            const double* p=q+6*i;
            if(!near_singular(rb,p)) rad[i]=fold::radius(rb,T,p,fold::RootKind::Normal);
            else {
                rad[i]=fold::radius(rb,T,p,fold::RootKind::Directed);
                if(!(rad[i]>0))rad[i]=fold::radius(rb,T,p,fold::RootKind::NearSimple);
            }
            if(!fold::disjoint(q,rad,i))return false;
            rows=i+1;
        }
        return rows==n;
    }
    // Only certify a pool when the algebraic count is settled.
    // Return a mask of *unassigned* eigenvalues, or -1 on failure.
    int match(const double* q,int h,const RootSpectrum& s,int count,double slack,
              double* left=nullptr) const {
        if(count<rows || rows<=0 || count>16 || !(slack>=0 && slack<NEAR_SIGMA))return -1;
        int owner[16]; unsigned edge[16]={}; double a[16];
        std::fill_n(owner,count,-1);
        for(int j=0;j<count;j++) {
            if(s.wi[j]!=0 || (s.wr[j]==0 && s.wb[j]==0))return -1;
            a[j]=wrap(s.offset+2*std::atan2(s.wr[j],s.wb[j]));
            if(!std::isfinite(a[j]))return -1;
            for(int i=0;i<rows;i++)
                if(std::abs(wrap(a[j]-q[i*6+h])) <= slack+rad[i])edge[i]|=1u<<j;
        }
        for(int i=0;i<rows;i++){
            unsigned seen=0;
            if(!RootSpectrum::augment(i,edge,owner,seen))return -1;
        }
        if(rows==count)return 0;
        // Restore all angles reachable by an alternating path from a free
        // eigenvalue. This includes every possible choice of unassigned roots.
        unsigned free=0;
        for(int j=0;j<count;j++)if(owner[j]<0)free|=1u<<j;
        for(unsigned old=0;old!=free;){
            old=free;
            for(int j=0;j<count;j++)
                if(owner[j]>=0 && (edge[owner[j]] & free))free|=1u<<j;
        }
        if(left){
            int k=0;
            for(int j=0;j<count;j++)if(free&(1u<<j))left[k++]=a[j];
            std::sort(left,left+k);
            return k;
        }
        return int(free);
    }
    bool tight_rows(const Robot& rb,const double* T,const double* q,int n,int h,
                    const RootSpectrum& raw,const RootSpectrum& tight,int count,double gap){
        if(count!=n || n<1 || n>16 || !(gap>ROOT_TOL+2*tight.slack && gap<1))return false;
        if(!prepare(rb,T,q,n))return false;
        double maxrad=*std::max_element(rad,rad+n);
        if(!(gap>ROOT_TOL+2*(tight.slack+maxrad)))return false;
        return match(q,h,raw,n,tight.slack)==0 && match(q,h,tight,n,tight.slack)==0;
    }
};
} // namespace reuse47

#include "cross.h"
// At a real pose both Dixon null vectors are real monomial arrays
// (c^2,cs,s^2) x (d,e), in opposite index orders. Four independent
// equations suffice if a product identity cannot hold in their null space.
// Verify that obstruction over the whole residual angular band, not just
// at its centre. No estimate of the actual rank or nullity is required.
namespace dixon_real {
inline bool side(const double A[6][6],const double Ax[6][6],int left,double band,double coeff) {
    double M[6][6],W[6][6]={};
    int p[6]={0,1,2,3,4,5};
    for(int i=0;i<6;++i){
        W[i][i]=1;
        for(int j=0;j<6;++j)M[i][j]=left?A[j][i]:A[i][j];
    }
    for(int k=0;k<4;++k){
        double best=0;
        int a=k,b=k;
        for(int i=k;i<6;++i)for(int j=k;j<6;++j)if(std::abs(M[i][p[j]])>best){
            best=std::abs(M[i][p[j]]);a=i;b=j;
        }
        if(!(best>1.e-10*coeff))return false;
        if(a!=k){std::swap(M[k],M[a]);std::swap(W[k],W[a]);}
        std::swap(p[k],p[b]);
        double inv=1./M[k][p[k]];
        for(int j=k+1;j<6;++j)M[k][p[j]]*=inv;
        for(double& v:W[k])v*=inv;
        for(int i=0;i<6;++i)if(i!=k){
            const double t=M[i][p[k]];
            for(int j=k+1;j<6;++j)M[i][p[j]]-=t*M[k][p[j]];
            for(int j=0;j<6;++j)W[i][j]-=t*W[k][j];
        }
    }
    // At the centre W A approximates [I | -L]. For unit v satisfying the
    // nearby equations, v = F z + e where z consists of the free coordinates
    // and ||e|| is bounded by residual + slope*radius + curvature*radius^2.
    double F[6][2]={};
    double err=0,slope=0,norm=0;
    for(int i=0;i<4;++i) {
        double r[6]={},d[6]={};
        r[p[i]]=-1;
        for(int j=0;j<2;++j)r[p[4+j]]=F[p[i]][j]=-M[i][p[4+j]];
        for(int j=0;j<6;++j){
            norm+=W[i][j]*W[i][j];
            for(int l=0;l<6;++l){
                r[l]+=W[i][j]*(left?A[l][j]:A[j][l]);
                d[l]+=W[i][j]*(left?Ax[l][j]:Ax[j][l]);
            }
        }
        for(int j=0;j<6;++j){err+=r[j]*r[j];slope+=d[j]*d[j];}
    }
    // Each coefficient monomial contains four half-angle factors.
    // The second derivative of each is <= 4, so Taylor remainder <=
    // 2 sqrt(5) * ||D||_F * band^2 in Frobenius norm.
    const double eps=std::sqrt(err)+band*std::sqrt(slope)+std::sqrt(norm)*coeff*(4.5*band*band+1.e-10)+1.e-10;
    if(!(eps>=0 && eps<.15))return false;
    F[p[4]][0]=F[p[5]][1]=1.;
    double x=0,y=0,z=0;
    for(auto& f:F){x+=f[0]*f[0];y+=f[0]*f[1];z+=f[1]*f[1];}
    const double margin=eps*(2+eps)/((1-eps)*(1-eps))+1.e-10;
    // The symmetric matrix for each identity has operator norm <=1.
    // If either sign of F'QF dominates margin F'F, v'Qv cannot vanish.
    static constexpr int terms[6][4]={{0,3,1,2},{0,5,1,4},{2,5,3,4},{2,2,0,4},{3,3,1,5},{2,3,0,5}};
    static constexpr int transpose[6]={0,3,1,4,2,5};
    for(auto& ids:terms){
        auto f=[&](int i){int j=ids[i];return F[left?transpose[j]:j];};
        const double *a=f(0),*b=f(1),*c=f(2),*d=f(3);
        double u=a[0]*b[0]-c[0]*d[0],v=.5*(a[0]*b[1]+a[1]*b[0]-c[0]*d[1]-c[1]*d[0]),w=a[1]*b[1]-c[1]*d[1];
        if(u<0){u=-u;v=-v;w=-w;}
        u-=margin*x;v-=margin*y;w-=margin*z;
        if(u>0 && w>0 && u*w>v*v+1.e-12*x*z)return true;
    }
    return false;
}
inline bool exclude(const DixonLoop& dl,double angle,double band) {
    if(!(band>=0 && band<NEAR_SIGMA))return false;
    const double c=std::cos(.5*angle),s=std::sin(.5*angle);
    double v[5]={c*c*c*c,c*c*c*s,c*c*s*s,c*s*s*s,s*s*s*s};
    double A[6][6]={},Ax[6][6]={},sum=0;
    for(int k=0;k<5;++k){
        const double slope=.5*((k?k*v[k-1]:0)-(k<4?(4-k)*v[k+1]:0));
        for(int i=0;i<36;++i){
            const double a=dl.D[k][i];
            A[i/6][i%6]+=a*v[k];
            Ax[i/6][i%6]+=a*slope;
            sum+=a*a;
        }
    }
    if(!(sum>0 && std::isfinite(sum)))return false;
    return side(A,Ax,0,band,std::sqrt(sum)) || side(A,Ax,1,band,std::sqrt(sum));
}
// Use the same angular scale as the Dixon real-angle deduplication.
    // Complex conjugate slots that are already split vertically retain the
    // original recovery, regularity check and projection learning.
inline bool repeated(const RootSpectrum& s,int count) {
    if (!(count>0 && count<=16))return false;
    for(int k=0;k<count;k++) {
        const double a=s.wr[k], b=s.wi[k],c=s.wb[k];
        if(!(2*std::abs(b*c)<=1.e-9*(a*a+b*b+c*c)))return false;
    }
    return true;
}
inline bool account(const Robot& rb,const double* T,const double* Q,int n,int hid,
        const DixonLoop& dl, const RootSpectrum& spectrum,int slots){
    if(n<0 || slots<=n || slots>16 || !near_bound::rigid_links(rb))return false;
    joint_check::Arcs unused;
    if(!unused.get(spectrum,slots,hid,Q,n))return false;
    for(int i=0;i<unused.n;++i)
        if(!exclude(dl,unused.angle[i],unused.tol))return false;
    double rad[16];
    for(int i=0;i<n;++i) {
        rad[i]=fold::radius(rb,T,Q+6*i,fold::RootKind::Normal);
        if(!fold::disjoint(Q,rad,i))return false;
    }
    return true;
}
}

// Real-angle interval check on D(theta). Use two-sided conditioning
// to keep weak rows and weak columns isolated from the others.
namespace real_band {
inline bool empty(const DixonLoop& dl,double x,double band) {
    if(!(band>0 && band<NEAR_SIGMA))return false;
    const double t=std::tan(.5*band), c=std::cos(.5*x),s=std::sin(.5*x);
    const double m[9]={0,0,c*c*c*c,c*c*c*s,c*c*s*s,c*s*s*s,s*s*s*s,0,0};
    double A[3][36]={},q=0;
    for(int k=0;k<5;++k){
        const double* v=m+2+k;
        // D(x+delta)*(1+u^2)^2 has monomials
        // (c-us)^(4-k)(s+uc)^k with u=tan(delta/2).
        const double a=v[0], b=k*v[-1]-(4-k)*v[1];
        const double f=.5*(k*(k-1)*v[-2]-2*k*(4-k)*v[0]+(4-k)*(3-k)*v[2]);
        for(int j=0;j<36;j++){
            const double d=dl.D[k][j];q+=d*d;
            A[0][j]+=a*d; A[1][j]+=b*d; A[2][j]+=f*d;
        }
    }
    if(!(q>0 && std::isfinite(q)))return false;
    double M[6][6], W[6][6]={}, V[6][6]={};
    std::memcpy(M,A[0],sizeof(M));
    for(int i=0;i<6;++i)V[i][i]=W[i][i]=1;
    for(int k=0;k<6;k++) {
        int a=k,b=k;double best=0;
        for(int i=k;i<6;i++)for(int j=k;j<6;j++)
            if(std::abs(M[i][j])>best){best=std::abs(M[i][j]);a=i;b=j;}
        if(!(best*best>q*1.e-28))return false;
        if(a!=k){std::swap(M[k],M[a]);std::swap(W[k],W[a]);}
        if(b!=k){
            std::swap(V[k],V[b]);
            for(int i=k;i<6;i++)std::swap(M[i][k],M[i][b]);
        }
        const double g=1./M[k][k];
        for(int i=k+1;i<6;i++) {
            const double l=M[i][k]*g,h=M[k][i]*g;
            for(int j=k+1;j<6;j++)M[i][j]-=l*M[k][j];
            for(int j=0;j<6;j++){W[i][j]-=l*W[k][j];V[i][j]-=h*V[k][j];}
        }
        for(double& v:W[k])v*=g;
    }
    // Recompute W A V^T independently. Cubic and quartic coefficients
    // of each monomial have magnitudes at most 4 and 1 respectively.
    const double rem=std::sqrt(q)*(1.e-12+11*t*t*t);
    double E[6][6],nv[6]={};
    for(int i=0;i<6;i++){
        for(double a:V[i])nv[i]+=a*a;
        nv[i]=std::sqrt(nv[i]);
    }
    for(int i=0;i<6;i++){
        double u[3][6]={},n=0;
        for(int k=0;k<6;k++){
            n+=W[i][k]*W[i][k];
            for(int a=0;a<3;a++)for(int j=0;j<6;j++)u[a][j]+=W[i][k]*A[a][6*k+j];
        }
        const double w=rem*std::sqrt(n);
        for(int j=0;j<6;j++){
            double a=i==j?-1.:0,b=0,f=0;
            for(int k=0;k<6;k++){
                a+=u[0][k]*V[j][k];b+=u[1][k]*V[j][k];f+=u[2][k]*V[j][k];
            }
            E[i][j]=std::abs(a)+t*(std::abs(b)+t*std::abs(f))+w*nv[j];
        }
    }
    // A positive vector with E y<y proves invertibility by the
    // induced infinity norm in the scaled coordinates.
    double y[6]={1,1,1,1,1,1};
    for(int it=0;it<8;it++) {
        bool ok=true;
        for(int i=0;i<6;i++){
            double z=0;
            for(int j=0;j<6;j++)z+=E[i][j]*y[j];
            if(!(z<.98*y[i])){y[i]=z*1.12;ok=false;}
        }
        if(ok)return true;
    }
    return false;
}
inline bool possible(const RootSpectrum& s,int count){
    if(!(s.slack>=0 && s.slack<NEAR_SIGMA))return false;
    int complex=0;
    for(int i=0;i<count;i++)if(s.wi[i]!=0) {
        double a=s.wr[i],b=s.wi[i],c=s.wb[i];
        if(!(2*std::abs(b*c)>std::max(s.slack,double(std::numeric_limits<float>::epsilon()))*(a*a+b*b+c*c)))return false;
        ++complex;
    }
    return complex>=4 && complex<count;
}
inline bool account(const Robot& rb,const double* T,const double* Q,int n,int hid,
                    const DixonLoop& dl,const RootSpectrum& spectrum,int slots) {
    if(n<1 || slots<=n || slots>16 || !near_bound::rigid_links(rb))return false;
    joint_check::Arcs unused;
    if(!unused.get(spectrum,slots,hid,Q,n))return false;
    for(int i=0;i<unused.n;++i)
        if(!empty(dl,unused.angle[i],unused.tol))return false;
    double rad[16];
    for(int i=0;i<n;++i){
        rad[i]=fold::radius(rb,T,Q+6*i,fold::RootKind::Normal);
        if(!fold::disjoint(Q,rad,i))return false;
    }
    return true;
}
}



namespace real_band {
inline bool leftover(const Robot& rb,const double* T,const double* Q,int n,int hid,
                     const DixonLoop& dl,const RootSpectrum& spectrum,int slots) {
    if(n<=0 || n>=slots || slots>16 || !near_bound::rigid_links(rb))return false;
    joint_check::Arcs arcs;
    if(!arcs.get(spectrum,slots,hid,Q,n))return false;
    for(int i=0;i<arcs.n;i++)
        if(!dixon_real::exclude(dl,arcs.angle[i],arcs.tol) &&
           !empty(dl,arcs.angle[i],arcs.tol))return false;
    double rad[16];
    for(int i=0;i<n;i++){
        const double* row=Q+6*i;
        rad[i]=fold::radius(rb,T,row,near_singular(rb,row)?fold::RootKind::NearSimple:fold::RootKind::Normal);
        if(!fold::disjoint(Q,rad,i))return false;
    }
    return true;
}
}
#include "bivar.h"
#include "axes.h"
namespace paired_octic {
namespace bivar {
struct Zero47 {
    double q5,q6,r;
    bool isolate(const Split& s,double start){
        double v[3];
        cross_at(s,std::cos(start),std::sin(start),v);
        if(!(std::abs(v[0])>1.e-13))return false;
        q5=std::atan2(v[2]/v[0],v[1]/v[0]);
        q6=start;
        for (int it=0;it<4;it++){
            const double x=std::cos(q5),y=std::sin(q5),c=std::cos(q6),z=std::sin(q6);
            double a[2],b[2],u[2];
            for(int i=0;i<2;i++){
                double l[3],m[3];
                for(int j=0;j<3;j++){
                    const double* g=s.even[i]+3*j;
                    l[j]=g[0]+g[1]*c+g[2]*z;
                    m[j]=g[2]*c-g[1]*z;
                }
                u[i]=l[0]+l[1]*x+l[2]*y;
                a[i]=l[2]*x-l[1]*y;
                b[i]=m[0]+m[1]*x+m[2]*y;
            }
            const double det=a[0]*b[1]-a[1]*b[0];
            if(!(std::abs(det)>1.e-17))return false;
            const double h=(b[0]*u[1]-b[1]*u[0])/det,k=(a[1]*u[0]-a[0]*u[1])/det;
            const double step=std::max(std::abs(h),std::abs(k));
            if(!(step<.04))return false;
            const double m=std::max(std::abs(b[0])+std::abs(b[1]),std::abs(a[0])+std::abs(a[1]))/std::abs(det);
            // Angular infinity norm. The two even rows have unit norm.
            // Each second partial is bounded by sqrt(2), or by 1 if mixed.
            // Thus ||DF(z)-DF(center)||_inf <= 4.83 r.  Check that the
            // fixed-Jacobian Newton map takes the box strictly into itself.
            r=std::max(2.e-9,2.1*(step+2.e-12*m));
            if(r<1.e-4 && 4.84*m*r<.49 && std::abs(q6-start)<1.e-5) return true;
            if(!(step>1.e-15))return false;
            q5+=h; q6+=k;
        }
        return false;
    }
};
inline bool complex47(const Split& s,const Roots8& a,int nr){
    Cone disks;
    for(int i=0;i<8;i++){
        const double x=a.re[i],y=a.im[i];
        if(y==0)continue;
        const double h=2*y/(1+x*x+y*y);
        if(!(std::abs(h)>0. && std::abs(h)<1))return false;
        const double beta=h/(1+std::sqrt(1-h*h)),az=std::abs(beta);
        const double delta=std::atan2(2*x,1-x*x-y*y);
        double p[9]={},vn[5];
        local_coeff(s,a.shift+delta,p,vn);
        double vr=p[8],vi=0,dr=0,di=0,mag=std::abs(vr),dm=0,hh=0;
        for(int j=7;j>=0;--j){
            double u=vr-di*beta;di=dr*beta+vi;dr=u;
            u=p[j]-vi*beta;vi=vr*beta;vr=u;
            hh=hh*az+dm;dm=dm*az+mag;mag=mag*az+std::abs(p[j]);
        }
        const double cap=.01*az,rho=az+cap,t=(1+rho)*(1+rho);
        const double err=2.e-13*t*t;
        double V=0;
        for(int j=4;j>=0;--j)V=V*rho+vn[j];
        const double slope=std::hypot(dr,di);
        const double res=std::hypot(vr,vi)+1.e-13*mag+err*(2*V+err);
        const double r=4*res/slope;
        if(!(0<r && r<cap && res+1.062*hh*r*r<slope*r && 4*r*hh<slope))return false;
        // Map t=i*beta back via (sn+cs*t)/(cs-sn*t). Bound the
        // displacement on the disk with the smallest denominator.
        const double sn=std::sin(.5*delta),cs=std::cos(.5*delta);
        const double den2=cs*cs+sn*sn*beta*beta, den=std::sqrt(den2);
        if(!(den>std::abs(sn)*r+1.e-6))return false;
        const double ox=sn*cs*(1-beta*beta)/den2,oy=beta/den2;
        const double rad=r/(den*(den-std::abs(sn)*r))+2.e-13/den2;
        if(!(std::abs(oy)>rad && disks.insert(ox,oy,rad)))return false;
    }
    return disks.used+nr==8;
}


// A complete octic census without requiring q6 to resolve an entire cluster.
// The real 2D boxes are certified in either projection. Complex pairs must
// have disjoint disks strictly away from the real line in the same chart.
inline int angles47(const Robot& rb,const double* T,const Split& s,const Split& t,
                    const Roots8& a,bool reversed,double* Q){
    if(!a.valid)return -1;
    int nr=0;
    for(int i=0;i<8;i++)nr+=a.im[i]==0;
    if(nr<=0 || !complex47(t,a,nr))return -1;
    Zero47 z[8]; int n=0;
    for(int i=0;i<8;i++)if(a.im[i]==0){
        if(!z[n].isolate(t,wrap(a.shift+2*std::atan(a.re[i]))))return -1;
        for(int k=0;k<n;k++)if(!(std::abs(wrap(z[n].q6-z[k].q6))>z[n].r+z[k].r))return -1;
        n++;
    }
    int out=0;
    for(int k=0;k<n;k++){
        const double u=reversed?z[k].q6:z[k].q5,v=reversed?z[k].q5:z[k].q6,r=z[k].r;
        if(axes::bound(rb,T,Arc{v,r,1},Arc{u,r,1}))continue;
        double p;
        if(!first(s,u,v,r,p))return -1;
        double* q=Q+6*out;
        if(!from_tensor(rb,T,p,u,v,q))return -1;
        bool sing=false;
        if(!(polish(rb,T,q,sing)<rb.tol)||sing)return -1;
        for(int j=0;j<6;j++)q[j]=wrap(q[j]);
        if(!partner(rb,T,q,q+6))return -1;
        for(int i=0;i<2;i++){
            const double *row=q+6*i;
            const bool near=near_singular(rb,row);
            const double rad=fold::radius(rb,T,row,near?fold::RootKind::NearSimple:fold::RootKind::Normal);
            if(!(rad>0 && std::abs(wrap(row[0]-p-i*PI))<1.e-5 &&
                 std::abs(wrap(row[4]-u))+rad<r && std::abs(wrap(row[5]-v))+rad<r))return -1;
            for(int j=0;j<out+i;j++){
                double d2=0;
                for(int l=0;l<6;l++){const double d=wrap(row[l]-Q[6*j+l]);d2+=d*d;}
                if(!(d2>1.e-10))return -1;
            }
        }
        out+=2;
    }
    return out;
}
inline int both47(const Robot& rb,const double* T,const Split& s,const Roots8& a,double* Q){
    int n=angles47(rb,T,s,s,a,false,Q);
    if(n>=0)return n;
    Split t{};t.chart=true;
    for(int i=0;i<2;i++)for(int j=0;j<3;j++)for(int k=0;k<3;k++)t.even[i][3*j+k]=s.even[i][3*k+j];
    double angles[8];Roots8 r;roots(t,angles,&r);
    return angles47(rb,T,s,t,r,true,Q);
}
}
}


// The ns solutions in Qout in their fixed order.  mg receives the margin of each solution to the joint limits (zero when the
// limits are not applied); returns the number of solutions inside the limits.
inline int order_solutions(const Robot& rb, double* Qout, int ns, double* mg, bool apply_limits) {
    int inside = ns;
    for (int i = 0; i < ns; i++) mg[i] = 0;
    if (apply_limits && rb.nlim) {
        inside = 0;
        for (int i = 0; i < ns; i++) {
            double m = 1e300;
            for (int c = 0; c < 6; c++) if (rb.lo[c] < rb.hi[c]) {
                double& a = Qout[i * 6 + c]; a += 2 * PI * std::nearbyint((0.5 * (rb.lo[c] + rb.hi[c]) - a) / (2 * PI));   // the turn nearest to the middle of the range
                m = std::min(m, std::min(a - rb.lo[c], rb.hi[c] - a) / (rb.hi[c] - rb.lo[c]));
            }
            mg[i] = m; inside += m >= 0;
        }
    }
    for (int i = 1; i < ns; i++) {                                         // a fixed order: by the margin, the largest first, then by the
        double q[6], m = mg[i]; std::memcpy(q, Qout + i * 6, sizeof q); int j = i;   // first joint angle, the second, ... (margins closer than
        auto before = [&](int k) {                                         // 1e-12 and angles closer than 1e-9 count as equal), so that the
            if (std::fabs(m - mg[k]) > 1e-12) return m > mg[k];            // list does not depend on the triple
            for (int c = 0; c < 6; c++) if (std::fabs(q[c] - Qout[k * 6 + c]) > 1e-9) return q[c] < Qout[k * 6 + c];
            return false;
        };
        while (j > 0 && before(j - 1)) { std::memcpy(Qout + j * 6, Qout + (j - 1) * 6, sizeof q); mg[j] = mg[j - 1]; j--; }
        std::memcpy(Qout + j * 6, q, sizeof q); mg[j] = m;
    }
    return inside;
}

template<bool apply_limits = true>
int finish_solutions(const Robot& rb, double* Qout, int* info, OutputOptions output, int rows, int path,
                     int kk, int n4, int nc, int ns, bool regular, bool checked = true, bool normal_only_check = false) {
    if (output.normal_checked) *output.normal_checked = regular || normal_only_check;
    double mg[32];                                                         // margin of each solution to the joint limits
    int inside = order_solutions(rb, Qout, ns, mg, apply_limits);
    if ((path == 2 || path == 4) && checked) {
        // A reduced result has already passed the near-singularity check on every row, and so has a special-group result
        // unless it says otherwise (checked = false: it holds a solution near a singularity, see group_solve).
        if (output.mask) std::fill_n(output.mask, ns, 0);
    } else if (!output.include_near || output.mask) {
        int kept = 0;
        for (int i = 0; i < ns; ++i) {
            const bool near = near_singular(rb, Qout + 6 * i);
            if (near && !output.include_near) {
                inside -= mg[i] >= 0;
                continue;
            }
            if (output.mask) output.mask[kept] = near;
            if (kept != i) std::copy_n(Qout + 6 * i, 6, Qout + 6 * kept);
            ++kept;
        }
        if (output.filtered) *output.filtered = ns - kept;
        ns = kept;
    }
    if (info) { info[0] = regular ? 1 : 0; info[1] = rows; info[2] = n4; info[3] = nc; info[4] = path; info[5] = kk; info[6] = inside; }
    return ns;
}

// The rows of Q2 (n2 rows, weak flags w2) that Qout (ns rows, weak flags weak) does not have are appended to Qout.  A row is new
// if no row lies within 1e-5 rad of it, or within 1e-3 rad when the pose is weakly determined at the row (see polish): such a
// row is accurate to less than 1e-5 rad.  Returns the new number of rows; *added is set if a row was appended.
int merge_rows(double* Qout, unsigned char* weak, int ns, const double* Q2, const unsigned char* w2, int n2, bool* added,
               const Robot* rb=nullptr, bool* conflict=nullptr) {
    for (int i = 0; i < n2 && ns < 32; i++) {
        const double radius2 = w2[i] ? 1e-6 : 1e-10;
        bool found = false;
        for (int s = 0; s < ns && !found; s++) {
            double d2 = 0; for (int j = 0; j < 6; j++) { double d = wrap(Q2[i * 6 + j] - Qout[s * 6 + j]); d2 += d * d; }
            found = d2 < radius2;
            // Check actual duplicates before discarding them. A weak
            // merge can suppress a distinct normal configuration, or
            // the two representatives can straddle the near threshold.
            if (found && rb && !*conflict) {
                const bool a=near_singular(*rb,Qout+6*s);
                const bool b=near_singular(*rb,Q2+6*i);
                if (a!=b || (!b && !(d2<1.e-10))) *conflict=true;
            }
        }
        if (!found) { std::memcpy(Qout + ns * 6, Q2 + i * 6, 6 * sizeof(double)); weak[ns] = w2[i]; ns++; *added = true; }
    }
    if (rb && ns>=32) *conflict=true;
    return ns;
}

// force16: -2 = the triple is chosen from the counts; otherwise this triple is tried (-1: none).  tally (12 ints, may be null):
// what the target says about the triples is counted there, passes in [k] and failures in [6 + k], and the counts of the robot are
// left as they are.
//
// Certificate.  Every root of the 16 x 16 problem belongs to one solution, so a triple is certified for a target if the number of
// its roots that count as real, with multiplicity, equals the number of solutions it returns: every such root has then given its
// solution.  A solution can be lost when several solutions share the hidden angle or nearly do, because the two other retained
// angles are then read at an inaccurate multiple root.  Another triple has another hidden joint, which separates these
// solutions.  The triples are therefore tried in their order, the given one first, until one is certified, and its solutions are
// returned.  The target is reported as regular only if a triple is certified.  If none is, the solutions of all triples that
// pass the rank test are returned together, with those of the 24 x 24 problem of the fallback if the given triple fails the rank
// test, and with those of the 24 x 24 problems of all six triples if none passes it.  When the caller has fixed the triple
// (settle, ufcaik_set_kept), only that one is used: its 16 x 16 problem, or the 24 x 24 path if that fails the rank test.
//
// Capture is void for ordinary calls, including batch and settle. Only the explicit
// curve query observes the pivots, and it works on the unrestricted angle torus.
template<class Capture = void>
int solve(const Robot& rb, const double* T, double* Qout, int* info, int force16 = -2, int* tally = nullptr,
          OutputOptions output = {true}, int batch_order = -1, Capture* capture = nullptr) {
    if (output.filtered) *output.filtered = 0;
    if (!rb.valid) {
        if (info) std::fill_n(info, 7, 0);
        return 0;
    }
    constexpr bool plain = std::is_void_v<Capture>;                           // an ordinary solve, not a curve query
    struct Routes { bool was; Routes(bool on) : was(t_routes) { if (on) t_routes = true; } ~Routes() { t_routes = was; } } routes(!plain);
    Work wk; Chain ch; double th4[24]; bool regular = false; int n4 = 0, kk = 0; wk.path = 16; wk.n = 0;
    double mu_t = 0;
    const int cls = target_class(rb, T, &mu_t);
    const int dcls = cls == 0 && mu_t < FIT_MIN ? 4 : cls;                    // for the Dixon loops: the pair 6-1 skew, but not far enough from coplanar
    int nc = 0;
    bool cont = false;
    ch.k = -1;
    // settle() tests one specific triple.  Batch workers instead use the same frozen hint and never update the shared order in
    // the parallel part.
    const bool may_reduce = (force16 == -2 || tally) && g_kept < 0 && g_path != 24 && g_fast && g_stage >= 5;
    if (plain && may_reduce && !output.include_near && !output.filtered) {
        double branchout[8*6];
        const int found=branch47::solve6(rb,T,branchout);
        if(found>=0){
            std::copy_n(branchout,6*found,Qout);
            return finish_solutions<plain>(rb,Qout,info,output,0,16,0,found,found,found,false,true,true);
        }
        if (near_bound::wrench(rb,T))
            return finish_solutions<plain>(rb,Qout,info,output,0,16,2,0,0,0,false,true,true);
        if (near_bound::plane(rb,T))
            return finish_solutions<plain>(rb,Qout,info,output,0,16,3,0,0,0,false,true,true);
        if (near_bound::opposite(rb,T) || near_bound::axial_reach(rb,T))
            return finish_solutions<plain>(rb,Qout,info,output,0,16,0,0,0,0,false,true,true);
        if (near_bound::only_near(rb,T) && near_bound::rigid_links(rb))
            return finish_solutions<plain>(rb,Qout,info,output,0,16,1,0,0,0,false,true,true);
    }
    // A set whose three eliminated joints are a special group: the 4 x 4 problem.  For the sets 1 .. 4 the arm alone decides
    // (found when the links were set); for the sets 0 and 5 the target joins the joints 6 and 1, and the group can be special
    // only if these two axes are coplanar and so are those of the other pair of the group.
    bool special_found = false;
    if (may_reduce && plain) {
        Chain sc;
        for (int k : KORDER) {
            if (k >= 1 && k <= 4 ? !rb.special[k] : (cls == 0 || rb.pair_kind[k == 0 ? 0 : 4] == 0)) continue;
            make_chain(rb, k, T, sc);
            int nr = 0, ncand = 0, degree = 4; bool near = false;
            const int ns = group_solve(rb, T, sc, Qout, &nr, &ncand, &degree, &near, !output.include_near && !output.filtered);
            if (ns == -2) continue;
            special_found = true;
            if (ns >= 0) return finish_solutions<plain>(rb, Qout, info, output, 4, degree, k, nr, ncand, ns, true, !near);   // 0: certainly no solution
        }
        // A special group can lower the degree or give a continuum. Its
        // existing recovery takes precedence over a half-turn symmetry.
        if (rb.paired && !special_found) {
            const bool quick=!output.include_near && !output.filtered;
            paired_octic::Roots8 saved;
            paired_octic::Split split;
            const int n = paired_octic::solve_pairs(rb,T,ch,wk,Qout,quick,&split,quick?&saved:nullptr);
            if(n<0 && saved.valid && quick && split.reliable && near_bound::rigid_links(rb)){
                // Local half-angle charts are independent of the group's learned order.
                split.chart=true;
                const int all=paired_octic::bivar::both47(rb,T,split,saved,Qout);
                if(all>=0)return finish_solutions<plain>(rb,Qout,info,output,wk.n,8,paired_octic::SET,all/2,all,all,false,true,true);
                const int count=paired_octic::cover_pairs(rb,T,ch,wk,Qout,split,saved);
                if(count>=0) return finish_solutions<plain>(rb,Qout,info,output,wk.n,8,paired_octic::SET,count/2,count,count,false,true,true);
                if(paired_octic::bivar::no_normal(rb,T,split,saved))
                    return finish_solutions<plain>(rb,Qout,info,output,wk.n,8,paired_octic::SET,0,0,0,false,true,true);
                const int covered=paired_octic::axes::mixed(rb,T,split,saved,Qout);
                if(covered>=0) return finish_solutions<plain>(rb,Qout,info,output,wk.n,8,paired_octic::SET,covered/2,covered,covered,false,true,true);
                const int shifted=paired_octic::axes::motion(rb,T,split,saved,Qout,false);
                if(shifted>=0) return finish_solutions<plain>(rb,Qout,info,output,wk.n,8,paired_octic::SET,shifted/2,shifted,shifted,false,true,true);
            }
            if (n > 0) return finish_solutions<plain>(rb, Qout, info, output, wk.n, 8, paired_octic::SET, n/2, n, n, true);
            ch.k = -1; wk.n = 0; wk.path = 16;
        }
    }
    // Leave the paired solver's learned order untouched by this bound.
    // The paired route can instead defer its own empty-set check.
    if(plain && may_reduce && !rb.paired && !output.include_near && !output.filtered && near_bound::orbit(rb,T))
        return finish_solutions<plain>(rb,Qout,info,output,0,16,2,0,0,0,false,true,true);
    // With a special group the problem has fewer than 16 solutions.  The other roots of a Dixon matrix then belong to no
    // solution, and the count of real roots cannot certify a set: the Dixon matrix is used only where no group is special.
    const bool use_dixon = plain && g_path != 24 && !rb.any_special && !special_found;
    int ord[6]; set_order(rb, dcls, use_dixon, ord);
    const int k16 = g_kept >= 0 ? g_kept : force16 >= -1 ? force16 : first_set(rb, true, ord);
    if (g_stage < 1) {                                                     // profiling: the equations of the first triple only
        kk = k16 >= 0 ? k16 : 0; make_chain(rb, kk, T, ch); build_equations(rb, ch, wk); return wk.n;
    }
    // The reduction to a quadratic or quartic read from the two write-ups serves the curve query, which observes its pivots.  It
    // is tried on the first queries of each class of target; once it has worked for a class it is always tried there, and if it
    // has not worked on RED_PROBE queries of the class it is left out.
    const bool try_reduced = may_reduce && !plain && rb.red_miss[cls].load(std::memory_order_relaxed) < RED_PROBE;
    if (try_reduced) {
        const int hint = tally ? batch_order : rb.reduced_order.load(std::memory_order_relaxed);
        const int first = hint >= 0 ? hint : std::max(0, k16);
        make_chain(rb, first, T, ch);
        equations_routes(rb, ch, wk);
        const reduction::Plan plan = reduction::predict(wk, first);
        if (plan.k >= 0) {
            // Keep the original equations when trying a different order, so
            // a failed reduction need not repeat the QR eliminations.
            Chain other_ch;
            Work other_wk;
            Chain& active = plan.k == first ? ch : other_ch;
            Work& rows = plan.k == first ? wk : other_wk;
            if (plan.k != first) {
                make_chain(rb, plan.k, T, active);
                equations_routes(rb, active, rows);
            }
            const int nr = reduction::roots(rows, plan.transpose, th4);
            if (nr > 0) {
                const int ns = recover_solutions<true>(rb, T, active, rows, th4, nr, Qout, nc, cont);
                if (ns > 0) {
                    if (!tally && hint != plan.k) rb.reduced_order.store(plan.k, std::memory_order_relaxed);
                    if (!tally) rb.red_miss[cls].store(-1, std::memory_order_relaxed);
                    return finish_solutions<std::is_void_v<Capture>>(rb, Qout, info, output, rows.n, rows.path, plan.k, nr, nc, ns, true);
                }
            }
        }
        if (!tally && hint >= 0) rb.reduced_order.store(-1, std::memory_order_relaxed);
        if (!tally) { const int m = rb.red_miss[cls].load(std::memory_order_relaxed); if (m >= 0) rb.red_miss[cls].store(m + 1, std::memory_order_relaxed); }
    }
    unsigned char weak[32];
    if (g_stage < 5 || g_path == 24) {
        // Profiling: one triple, its 16 x 16 problem or the fallback, and nothing is counted.
        if (g_path != 24 && k16 >= 0) {
            kk = k16;
            const bool possible = use_dixon && dixon_possible(rb, kk, dcls);
            bool built = ch.k == kk;
            if (!built) { make_chain(rb, kk, T, ch); if (!possible) { build_equations(rb, ch, wk); built = true; } }
            wk.path = 16;
            int nr = 0; DixonLoop dl;
            const int m = possible ? dixon_set_roots(rb, T, kk, dcls, ch, th4, &nr, dl) : -1;
            if (m >= 0) {
                if (g_stage < 3) return m;
                const int ns = recover_dixon(rb, T, ch, wk, built, dl, th4, m, Qout, nc, cont, weak);
                if (g_stage < 5) return ns;
                return finish_solutions<std::is_void_v<Capture>>(rb, Qout, info, output, built ? wk.n : 4, 16, kk, m, nc, ns, !cont);
            }
            if (!built) { build_equations(rb, ch, wk); wk.path = 16; }
            n4 = roots_q4_16(wk, th4, &regular);
        }
        if (!regular) n4 = fallback24(rb, T, ch, wk, th4, &regular, &kk, -1);
        if (g_stage < 2) return wk.n;
        if (g_stage < 3) return n4;
        if constexpr (!std::is_void_v<Capture>) { if (!regular && !n4) capture->sections(ch, wk); }
        const int ns = recover_solutions<false>(rb, T, ch, wk, th4, n4, Qout, nc, cont, capture, weak);
        if (g_stage < 5) return ns;
        return finish_solutions<std::is_void_v<Capture>>(rb, Qout, info, output, wk.n, wk.path, kk, n4, nc, ns, regular && !cont);
    }
    const bool free = (force16 == -2 || tally) && g_kept < 0;                   // other triples may be tried
    int order[6], no = 0;                                                       // the given triple, those that qualify, the others
    bool preferred[6];                                                          // read once: another solve may change the counts
    for (int j = 0; j < 6; j++) preferred[j] = qualifies(rb, j);
    if (k16 >= 0) order[no++] = k16;
    for (int pass = 0; pass < 2; pass++)
        for (int j : ord) if (j != k16 && preferred[j] == (pass == 0)) order[no++] = j;
    const int ntry = free ? no : (k16 >= 0 ? 1 : 0);
    Work w2; Chain c2; c2.k = -1;
    double Q2[32 * 6], th[24]; unsigned char wf2[32];
    // The solutions of one triple from the roots in th.  The curve query observes one problem of a solve: the 16 x 16 problem of
    // the given triple, or the 24 x 24 problem of the fallback if the given triple fails the rank test.
    const RootSpectrum* lazy_slots=nullptr;
    int lazy_roots=0;
    int suspect_group=-1,suspect_shift=-1;
    auto recover = [&](const Chain& c, const Work& w, int m4, int& nc2, bool& cont2, bool observed) {
        if constexpr (!std::is_void_v<Capture>) {
            if (observed) return recover_solutions<false>(rb, T, c, w, th, m4, Q2, nc2, cont2, capture, wf2);
        }
        return recover_solutions<false, void>(rb, T, c, w, th, m4, Q2, nc2, cont2, nullptr, wf2,nullptr,false,nullptr,nullptr,lazy_slots,lazy_roots);
    };
    int ns = 0, solved = 0, cert = -1;
    bool disagree = false, first_failed = false;
    int r_rows = 0, r_n4 = 0, r_nc = 0, r_path = 16; bool r_cont = false;       // the numbers that are reported: those of the triple
    kk = k16 >= 0 ? k16 : 0;                                                    // that is certified, else of the first one solved
    RootSpectrum spectrum;
    retry_check::Neighborhoods neighborhoods;
    int verified_prefix=0;
    auto crowded=[](const RootSpectrum& spectrum,int slots) {
        // More than two solutions at a projected angle cannot be read in
        // one call to dixon_read. Use the same angular scale as coalescing.
        double a[16];
        for(int i=0;i<slots;i++){
            const double x=spectrum.wr[i],y=spectrum.wi[i],z=spectrum.wb[i];
            a[i]=std::atan2(2*x*z,z*z-x*x-y*y);
            int count=0;
            for(int k=0;k<i;k++)if(std::abs(wrap(a[i]-a[k]))<1.e-9 && ++count==2)return true;
        }
        return false;
    };
    struct RetryProjection {
        int index=-1,count=0,m=0;
        RootSpectrum spectrum;
        double theta[24];
        DixonLoop loop;
    } memo;
    struct BandProof {
        int count=0,hidden=0,direct=0,joint=0;
        double Q[16*6];
        DixonLoop dl;
        RootSpectrum spectrum;
    } band;
    bool witnessed_fold=false;
    struct PendingCheck {
        int n=0, slots, index;
        double D[5][36];
        RootSpectrum roots;
    } pending;
    bool ambiguous_merge=false;
    // An early recovery can contain inaccurate near-singular rows.
    // Keep a second, independently certified neighborhood set for the
    // same normal results. Never replace or delete actual solution rows.
    retry_check::Neighborhoods alternate;
    double witness[16*6];
    int witness_count=0;
    auto normal_match = [&](const double* q,int n,const double* p,int m) {
        if(n<1 || m<1 || n>16 || m>16)return false;
        unsigned mask=0;
        for(int i=0;i<m;i++)if(!near_singular(rb,p+6*i))mask|=1u<<i;
        for(int i=0;i<n;i++)if(!near_singular(rb,q+6*i)){
            unsigned hits=0;
            for(int l=0;l<m;l++)if(mask&(1u<<l)){
                double d2=0;
                for(int k=0;k<6;k++){
                    const double e=wrap(q[6*i+k]-p[6*l+k]);d2+=e*e;
                }
                if(d2<1.e-10)hits|=1u<<l;
            }
            if(!hits || (hits&(hits-1)))return false;
            mask^=hits;
        }
        return !mask;
    };
    joint_check::Cache joint;
    cross_arcs::Cache extra;
    bool shared=false;
    const bool normal_only = plain && free && may_reduce && !output.include_near && !output.filtered;
    for (int i = 0; i < ntry && cert < 0; i++) {
        const int j = order[i];
        const bool own = ch.k == j;                                             // the equations of this triple are there already
        Work& w = own ? wk : w2; Chain& c = own ? ch : c2;
        // The roots of the hidden angle: from the Dixon matrix of a loop that eliminates a skew pair, if there is one and its
        // matrix is fit for this target; otherwise from the 16 x 16 problem of the eight equations.  With the Dixon matrix the
        // eight equations are built only if a root has to be read from them.
        const bool possible = use_dixon && dixon_possible(rb, j, dcls);
        bool built = own;
        if (!own) { make_chain(rb, j, T, c); if (!possible) { build_equations(rb, c, w); built = true; } }
        w.path = 16;
        bool reg = false; int nreal = 0, nc2 = 0; bool cont2 = false;
        DixonLoop dl;
        const bool normal_first = normal_only && i == 0;
        const bool retry = normal_only && i > 0 && ns > 0 && ns <= 16;
        RootSpectrum* save = normal_only ? &spectrum : nullptr;
        RootSpectrum tight;
        int tight_n=0;
        double complex_gap=1; bool unsure=true,shortlist=false; bool joint_probe=false;
        int m4 = -1;
        if(i==1 && memo.index==j) {
            m4=memo.m;
            nreal=memo.count;
            std::copy_n(memo.theta,m4,th);
            std::memcpy(&spectrum,&memo.spectrum,sizeof(spectrum));
            std::memcpy(&dl,&memo.loop,sizeof(dl));
        } else if(possible) m4=dixon_set_roots(rb,T,j,dcls,c,th,&nreal,dl,save);
        const bool by_dixon = m4 >= 0;
        if (by_dixon) reg = true;
        else {
            if (!built) { build_equations(rb, c, w); w.path = 16; built = true; }
            // Only the fifth-angle bound can close by itself. The first
            // three direction errors enter its bound even at zero width.
            const bool probe=normal_only && j==1 &&
                near_bound::xy(near_bound::col(rb.F[2],2))+near_bound::xy(near_bound::col(rb.F[1],2))<NEAR_SIGMA;
            joint_probe=probe;
            const bool recheck = normal_only && solved==0 && !probe;
            int warning=-1;
            m4 = roots_q4_16(w, th, &reg, &nreal, save,(probe||recheck)?&tight:nullptr,&tight_n,recheck?&complex_gap:nullptr,
                             plain && may_reduce && free && suspect_group<0 ? &warning:nullptr);
            if (reg && warning>=0) {suspect_group=j;suspect_shift=warning;}
        }
        if (!reg) { if (j == k16) first_failed = true; continue; }
        // Until 0.6.3 a verified pair could bypass the usual retry only while that could not change the learned order of
        // the triples.  The order is fixed since 0.6.4 (see learn), so the condition holds whenever a triple is tried.
        auto stable_order = [&]() { return k16 >= 0; };
        Replay47 local;
        if(by_dixon && normal_only && nreal>m4)dl.replay=&local;
        const bool try_pairs = normal_first && by_dixon && nreal >= 3 && (stable_order() || (rb.paired && k16>=0 && qualifies(rb,k16) && qualifies_after_failure(rb,k16)));
        auto normal_result = [&](int n, int roots, int candidates, bool excluded_pair) {
            if (excluded_pair) {
                if (tally) ++tally[6 + k16];
                else learn(rb, k16, false);
            }
            std::copy_n(Q2, 6 * n, Qout);
            // This only accounts for normal rows. The number of real rows
            // in a fold, and hence the full regular flag, remain unknown.
            return finish_solutions<plain>(rb, Qout, info, output, built ? w.n : 4, 16, j, roots, candidates,
                                           n, false, true, true);
        };
        if (normal_only && by_dixon && !solved && nreal>m4 && nreal<=16 && real_band::possible(spectrum,nreal)) {
            band.count=nreal;
            band.hidden=(j+3)%6;
            std::memcpy(&band.spectrum,&spectrum,sizeof(spectrum));
            std::memcpy(&band.dl.D,&dl.D,sizeof(dl.D));
        }
        // Prioritize hard cases where even double occupancy by each
        // directly readable solution cannot account for every real slot.
        // Real projections with overlapping uncertainty intervals can
        // send every recovered row to several other slots. Try the next
        // projection before expanding any ambiguous eigenvectors.
        if(normal_first && by_dixon && m4>=3 && nreal<=16 && nreal>=m4 &&
           ntry>1 && dixon_possible(rb,order[1],dcls)){
            int coll=0;
            for(int i=1;i<m4;i++)coll+=std::abs(th[i]-th[i-1])<=2*spectrum.slack;
            if(coll>=2 && nreal>m4+1){
                const int j2=order[1];
                Chain probe;make_chain(rb,j2,T,probe);
                int m=dixon_set_roots(rb,T,j2,dcls,probe,memo.theta,&memo.count,memo.loop,&memo.spectrum);
                if(m>0){memo.index=j2;memo.m=m;}
                if(m==nreal && (memo.count==nreal || memo.count<0)){
                    int raw=0;bool cc=false,ready=false,deferred=false;
                    Work work;work.path=16;
                    const int count=recover_dixon(rb,T,probe,work,ready,memo.loop,memo.theta,m,Q2,raw,cc,wf2,true,&memo.spectrum,nreal,nullptr,&deferred);
                    bool isolated=count==nreal && !cc && !deferred && check_lift(rb,Q2,count,nreal,j,spectrum);
                    if(isolated && memo.count<0){
                        // Only the first projection certifies the count.
                        // Require disjoint local roots for all second-set proposals.
                        double rad[16];
                        for(int l=0;l<count && isolated;l++){
                            rad[l]=fold::radius(rb,T,Q2+6*l,near_singular(rb,Q2+6*l)?fold::RootKind::NearSimple:fold::RootKind::Normal);
                            isolated=fold::disjoint(Q2,rad,l);
                        }
                    }else if(isolated)isolated=check_lift(rb,Q2,count,nreal,j2,memo.spectrum);
                    if(isolated){
                        std::copy_n(Q2,6*count,Qout);std::copy_n(wf2,count,weak);
                        ns=count; cert=kk=j;
                        r_rows=4;r_n4=m4;r_nc=raw;r_cont=false;
                        break;
                    }
                }
            }
        }
        if (try_pairs && band.count && nreal>2*(2*m4-nreal) && stable_order()) {
            int raw=0; bool cont=false,skip=false;
            int count=recover_dixon(rb,T,c,w,built,dl,th,m4,Q2,raw,cont,wf2,true,&spectrum,nreal,nullptr,&skip);
            if(skip && !cont && nreal>2*count && count>0 && ntry>1 &&
               dixon_possible(rb,order[1],dcls)) {
                // Use the actual retry spectrum so that a successful solve
                // also counts a pass for the group that completes it.
                const int next=order[1];
                Chain second; make_chain(rb,next,T,second);
                double theta[24]; DixonLoop lp; int slots=0; RootSpectrum s;
                int m=dixon_set_roots(rb,T,next,dcls,second,theta,&slots,lp,&s);
                if(m>0 && retry_check::isolated(rb,Q2,wf2,count,(next+3)%6,s,slots,theta,m)) {
                    std::copy_n(Q2,6*count,Qout);
                    cert=kk=next;r_rows=4;r_n4=m;r_nc=0;ns=count;r_cont=false;
                    break;
                }
            }
        }
        // A direct Dixon read returns at most two solutions per angle.
        // If at least three slots project together, try another projection
        // before expanding the underdetermined linear system. The slot
        // multiplicity is only a proposal; acceptance requires a full proof.
        if(normal_first && by_dixon && nreal>m4+1 && nreal<=16 && ntry>1 &&
           memo.index<0 && dixon_possible(rb,order[1],dcls) &&
           dixon_real::repeated(spectrum,nreal) && [&]() {
                // If the inexpensive q3/q5 back substitution already supplies
                // a candidate per repeated slot, keep the original path.
                // A deficit only changes the order of work, not the proof.
                double angle[16];
                for(int l=0;l<nreal;l++) {
                    const double a=spectrum.wr[l],b=spectrum.wi[l],z=spectrum.wb[l];
                    angle[l]=spectrum.offset+std::atan2(2*a*z,z*z-a*a-b*b);
                }
                for(int h=0;h<m4;++h) {
                    int mult=0;
                    for(int k=0;k<nreal;k++)mult+=std::abs(wrap(angle[k]-th[h]))<1.e-9;
                    if(mult<3)continue;
                    if(!built) {build_equations(rb,c,w);w.path=16;built=true;}
                    double t3[MAXSOL+1],t5[MAXSOL+1];
                    bool cont=false;
                    if(local.pairs(rb,w,th[h],t3,t5,cont)<mult && !cont)return true;
                }
                return false;
           }()) {
            int next=order[1];
            Chain ch2;make_chain(rb,next,T,ch2);
            int m=dixon_set_roots(rb,T,next,dcls,ch2,memo.theta,&memo.count,memo.loop,&memo.spectrum);
            if(m>0 && memo.count>=m && memo.count<=16) {
                memo.index=next;memo.m=m;
                // If the next projection adds even more slots, try reversing
                // the loop for a normal-only proof. A full retry certificate
                // must still follow the original group order.
                if(memo.count>nreal && (j+3)%6!=next && dixon_possible(rb,(j+3)%6,dcls)) {
                    for(int k=2;k<ntry;k++)if(order[k]==(j+3)%6){
                        next=order[k];
                        make_chain(rb,next,T,ch2);
                        memo.index=-1;
                        memo.count=0;
                        m=dixon_set_roots(rb,T,next,dcls,ch2,memo.theta,&memo.count,memo.loop,&memo.spectrum);
                        break;
                    }
                }
                const int slots=memo.count;
                if(m>0 && slots>=m && slots<=nreal && m<nreal && dixon_real::repeated(memo.spectrum,slots) &&
                   !crowded(memo.spectrum,slots)) {
                    bool ready=false,pend=false,skip=false,mixed=false;int raw=0;
                    Work tmp;
                    int n=recover_dixon(rb,T,ch2,tmp,ready,memo.loop,memo.theta,m,Q2,raw,mixed,
                        wf2,true,&memo.spectrum,slots,&pend,&skip);
                    if(n>0 && n<nreal && !mixed && n==slots && next==order[1] && !skip &&
                       check_lift(rb,Q2,n,slots,next,memo.spectrum)){
                        std::copy_n(Q2,6*n,Qout); std::copy_n(wf2,n,weak);
                        cert=kk=next;r_rows=4;r_n4=m;r_nc=raw;ns=n;r_cont=false;
                        break;
                    }
                    if(n>0 && n<slots && !mixed &&
                       dixon_real::account(rb,T,Q2,n,(next+3)%6,memo.loop,memo.spectrum,slots)) {
                        std::copy_n(Q2,6*n,Qout);
                        return finish_solutions<plain>(rb,Qout,info,output,4,16,next,m,raw,n,false,true,true);
                    }
                }
            }
        }
        if (normal_first && by_dixon && j==4 && nreal>m4) {
            bool poles=rb.paired;
            const int n = joint2_47::attempt(rb,T,c,w,built,dl,spectrum,nreal,Q2,poles);
            if(n>0) {
                if(poles)return normal_result(n,m4,n,false);
                band.joint=n;
                std::copy_n(Q2,6*n,band.Q);
            }
        }
        // Mixed spectrum with multiple unresolved pairs. Recover only the
        // purely real slots as proposals, and certify the entire set with
        // the next standard projection. Failure preserves every original slot.
        if (try_pairs && nreal<=16 && nreal-m4>=2 && i+1<ntry &&
                dixon_possible(rb, order[i+1], dcls)) {
            int n=0;
            double x[16];
            for(int l=0;l<nreal;l++)if(spectrum.wi[l]==0)
                x[n++]=wrap(spectrum.offset+2*std::atan2(spectrum.wr[l],spectrum.wb[l]));
            dixon_check::ReducedSpectrum rd;
            if(n>0 && n+4<=nreal && dixon_check::reduce(dl.D,spectrum,nreal,1,rd)>n) {
                std::sort(x,x+n);
                int nc=0;bool cont=false;
                int recovered=recover_dixon(rb,T,c,w,built,dl,x,n,Q2,nc,cont,wf2,true);
                if(recovered==n && !cont){
                    int next=order[i+1];
                    Chain probe;DixonLoop loop;
                    make_chain(rb,next,T,probe);
                    int slots=0;RootSpectrum candidate;
                    int count=dixon_set_roots(rb,T,next,dcls,probe,x,&slots,loop,&candidate);
                    if(count==n && retry_check::isolated(rb,Q2,wf2,n,(next+3)%6,candidate,slots,x,count)){
                        std::copy_n(Q2,n*6,Qout);
                        std::copy_n(wf2,n,weak);
                        ns=n;cert=kk=next;
                        r_rows=4;r_n4=count;r_nc=0;r_cont=false;
                        break;
                    }
                }
            }
        }

        if (try_pairs) {
            int roots = 0, candidates = 0;
            int mixed=0;
            const int n = dixon_check::try_early(rb, T, c, w, built, dl, spectrum, nreal, Q2, roots, candidates,&mixed);
            if (n > 0) return normal_result(n, roots, candidates, true);
            if (mixed)
                return normal_result(mixed,roots,candidates,false);
        }
        // In a paired chain, compare projections only if the first set
        // contains unresolved slots. A pair in the second set must resolve
        // into exactly two disjoint verified rows in the original chain.
        if(normal_first && by_dixon && rb.paired && j==4 && nreal>m4 && nreal<=16 && !stable_order() &&
           ntry>1 && order[1]==1 && dixon_possible(rb,1,dcls)) {
            // A full initial spectrum with a smaller second count, or
            // repeated slots with just one directly readable row each.
            double p[2][6];
            bool simple=true;
            for(int l=0;l<m4;l++) if(dixon_read(dl,th[l],p)!=1){simple=false;break;}
            if(simple || nreal==16){
            Chain probe; DixonLoop loop; double x[24];
            make_chain(rb,1,T,probe);
            int slots=0;RootSpectrum candidate;
            int count=dixon_set_roots(rb,T,1,dcls,probe,x,&slots,loop,&candidate);
            if(count>0 && slots==2*count && (simple ? slots==nreal : slots<nreal)){
                bool direct=true;

                for(int k=0;k<count;k++) if(dixon_read(loop,x[k],p)!=2){direct=false;break;}
                if(direct){
                    int nc=0;bool cont=false,filled=false;Work rows;
                    const int k=recover_dixon(rb,T,probe,rows,filled,loop,x,count,Q2,nc,cont,wf2,true);
                    double radii[16],zero[16]={};
                    bool valid=k==slots && !cont && !filled && nc==k &&
                        candidate.covers(Q2,k,k,4,zero);
                    for(int l=0;valid && l<k;l++) {
                        bool near=false;
                        radii[l]=fold::radius(rb,T,Q2+6*l,fold::RootKind::Normal,&near);
                        valid=fold::disjoint(Q2,radii,l);
                    }
                    if(valid) {
                        std::copy_n(Q2,k*6,Qout);
                        std::copy_n(wf2,k,weak);
                        ns=k;cert=kk=1;
                        r_rows=4;r_n4=count;r_nc=nc;r_cont=false;
                        break;
                    }
                }
            }
            }
        }

        if (normal_only && !ambiguous_merge && ns>0 && (joint.covers(rb,T,Qout,ns,(j+3)%6,spectrum,nreal) ||
                (joint_probe && tight_n && joint.covers(rb,T,Qout,ns,(j+3)%6,tight,tight_n))))
            return finish_solutions<plain>(rb,Qout,info,output,built?w.n:4,16,j,m4,0,ns,false,true,true);

        if (retry && !ambiguous_merge && nreal >= ns && nreal <= 16) {
            const int hidden = (j + 3) % 6;
            // The previous rows are still in Qout. A mixed local check only
            // establishes the count of normal solutions. Do not claim regularity.
            // A validated spectral assignment is useful even while the
            // preferred order is changing. Defer reporting it then, so
            // the normal learning updates and any full certificate survive.
            if(by_dixon && nreal==ns+2 && nreal==m4+1 && i+1<ntry &&
               real_band::account(rb,T,Qout,ns,hidden,dl,spectrum,nreal)) {
                verified_prefix=ns;
                continue;
            }
            if (by_dixon && nreal>ns && nreal>m4 && dixon_real::repeated(spectrum,nreal) && dixon_real::account(rb,T,Qout,ns,hidden,dl,spectrum,nreal))
                return finish_solutions<plain>(rb,Qout,info,output,built?w.n:4,16,j,m4,0,ns,false,true,true);
            if (neighborhoods.covers(rb,T,Qout,ns,hidden,spectrum,nreal,by_dixon?&dl:nullptr)) {
                if (stable_order())
                    return finish_solutions<plain>(rb, Qout, info, output, built ? w.n : 4, 16, j, m4, 0, ns, false, true, true);
                verified_prefix=ns;
            }
            if (witness_count==ns && !ambiguous_merge && !verified_prefix &&
                alternate.covers(rb,T,witness,ns,hidden,spectrum,nreal,by_dixon?&dl:nullptr))
                verified_prefix=ns;
            // Here every row is normal and has its own isolated real root.
            // Use the usual certified-triple bookkeeping, including learning.
            if(!verified_prefix && nreal>ns && extra.check(rb,T,ns,Qout,hidden,spectrum,nreal,c)){
                if(shared)
                    return finish_solutions<plain>(rb,Qout,info,output,built?w.n:4,16,j,m4,0,ns,false,true,true);
                verified_prefix=ns;
            }
            if(nreal==ns && ns>m4 && !verified_prefix && spectrum.slack>=0 &&
               spectrum.slack<NEAR_SIGMA && near_bound::rigid_links(rb)){
                double radii[16]={},zero[16]={};
                bool ready=spectrum.covers(Qout,ns,nreal,hidden,zero);
                for(int k=0;ready && k<ns;k++){
                    radii[k]=fold::radius(rb,T,Qout+6*k,fold::RootKind::Normal);
                    ready=fold::disjoint(Qout,radii,k);
                }
                if(ready){
                    cert = kk = j;
                    r_rows = built ? w.n : 4;
                    r_n4 = m4;
                    r_nc = 0;
                    r_cont = false;
                    break;
                }
            }
            if (retry_check::isolated(rb, Qout, weak, ns, hidden, spectrum, nreal, th, m4)) {
                cert = kk = j;
                r_rows = built ? w.n : 4;
                r_n4 = m4;
                r_nc = 0;
                r_cont = false;
                break;
            }
        }
        int n2;
        lazy_slots=normal_only && nreal>=1 && nreal<=16 ? &spectrum : nullptr;
        lazy_roots=lazy_slots?nreal:0;
        if(normal_first && by_dixon && thin47(rb,T,c,w,built,dl,spectrum,nreal,th,m4,Q2,wf2,nc2,local)) {
            n2=nreal;
        } else if (by_dixon) {
            const bool test=normal_only && !solved && nreal>m4 && dixon_real::repeated(spectrum,nreal);
            bool pending_read=false, delayed=false;
            const bool probe=normal_first && !test && nreal>m4 && nreal<=16 &&
                    ntry>1 && dixon_possible(rb,order[1],dcls);
            n2 = recover_dixon(rb, T, c, w, built, dl, th, m4, Q2, nc2, cont2, wf2, normal_only,lazy_slots,lazy_roots,test?&pending_read:nullptr,probe?&delayed:nullptr);
            if(delayed && !cont2 && n2>0 && n2<nreal) {
                // When every row is weak, an entirely excluded spectrum
                // permits a normal-only answer without a ranking update.
                bool all_weak=true;
                for(int l=0;l<n2 && all_weak;l++)all_weak=near_singular(rb,Q2+6*l);
                if(all_weak && real_band::leftover(rb,T,Q2,n2,(j+3)%6,dl,spectrum,nreal))
                    return normal_result(n2,m4,nc2,false);
                // A band proof can establish normal coverage without revealing
                // which group would give a full certificate. Preserve learning:
                // revisit it only if the unchanged recovery stays uncertified.
                if(!band.count) {
                    band.count=nreal;
                    band.hidden=(j+3)%6;
                    std::memcpy(&band.spectrum,&spectrum,sizeof(spectrum));
                    std::memcpy(&band.dl.D,&dl.D,sizeof(dl.D));
                }
                if(!band.joint) {
                    band.direct=n2;
                    std::copy_n(Q2,6*n2,band.Q);
                }
                // Fresh second projection with the original multiplicities.
                // Accept only when each slot has its own isolated normal row.
                const int next=order[1];
                Chain second; make_chain(rb,next,T,second);
                int m=dixon_set_roots(rb,T,next,dcls,second,memo.theta,&memo.count,memo.loop,&memo.spectrum);
                if(m>0) {
                    memo.index=next;
                    memo.m=m;
                }
                if(m>0 && retry_check::isolated(rb,Q2,wf2,n2,(next+3)%6,memo.spectrum,memo.count,memo.theta,m)) {
                    std::copy_n(Q2,6*n2,Qout);
                    cert=kk=next;r_rows=4;r_n4=m;r_nc=0;ns=n2;r_cont=false;
                    break;
                }
            }
            unsigned skip=0;
            if(normal_first && cont2 && nreal==n2+1 && fold47::one_more(rb,T,Q2,n2,j,spectrum,skip)){
                // The proof already classified every original row. Compact
                // before sorting and avoid reevaluating the same Jacobians.
                int kept=0;
                for(int k=0;k<n2;k++)if(!(skip>>k&1u)){
                    if(k!=kept)std::copy_n(Q2+6*k,6,Q2+6*kept);
                    ++kept;
                }
                output.include_near=true;
                return normal_result(kept,m4,nc2,false);
            }
            if(test && nreal>n2 && dixon_real::account(rb,T,Q2,n2,(j+3)%6,dl,spectrum,nreal))
                return normal_result(n2,m4,nc2,false);
            // A one-sided read can already supply both rows sharing a
            // projected angle. Never drop the ordinary recovery unless the
            // polished, distinct rows exhaust the original spectrum and the
            // normal/near decision is outside the ambiguity guard.
            if(pending_read && n2==nreal && !cont2 &&
               check_lift(rb,Q2,n2,nreal,j,spectrum))pending_read=false;
            if(delayed && !cont2 && nreal==n2+2 && nreal==m4+1 &&
               real_band::account(rb,T,Q2,n2,(j+3)%6,dl,spectrum,nreal)) delayed=false;
            if(pending_read || delayed)
                n2 = recover_dixon(rb, T, c, w, built, dl, th, m4, Q2, nc2, cont2, wf2, normal_only,lazy_slots,lazy_roots);
        } else if (normal_only && solved==0 && nreal<0 && near_bound::rigid_links(rb) && tight_n==m4 && tight_n>0 && complex_gap<1 &&
                   real_slots_disjoint(spectrum,m4) && real_slots_disjoint(tight,m4)) {
            n2 = recover_solutions<false,void>(rb,T,c,w,th,m4,Q2,nc2,cont2,nullptr,wf2,nullptr,false,&unsure,&shortlist);
        } else if (normal_first && nreal > 0 && m4 == nreal) {
            bool used_lift = false;
            n2 = recover_solutions<false, void>(rb, T, c, w, th, m4, Q2, nc2, cont2, nullptr, wf2, &used_lift, normal_only,nullptr,nullptr,lazy_slots,lazy_roots);
            if (used_lift && !check_lift(rb, Q2, n2, nreal, j, spectrum))
                n2 = recover(c, w, m4, nc2, cont2, j == k16);
        } else {
            n2 = recover(c, w, m4, nc2, cont2, j == k16);
        }
        lazy_slots=nullptr;lazy_roots=0;
        if (!built) w.n = 4;                                                    // the four equations of the loop
        solved++;
        // An uncertain root count from an inverse-based first spectrum can
        // still be checked when the QZ spectrum is unambiguous. Both paths
        // must supply the same real roots, each with one polished row.
        auto verify_tight = [&](){
        if (normal_only && solved==1 && (!cont2 || !unsure) && nreal<0 && tight_n==n2 && n2==m4 && n2>0 &&
            complex_gap<1 && verify_real_rows(Q2,n2,(j+3)%6,spectrum,tight,complex_gap)) {
            double radii[16];bool isolated=true,directed=false;
            for (int l=0; l<n2; ++l) {
                const double* q=Q2+6*l;
                radii[l]=fold::radius(rb,T,q,near_singular(rb,q)?fold::RootKind::NearSimple:fold::RootKind::Normal);
                if(!(radii[l]>0) && !unsure && near_singular(rb,q)) {radii[l]=fold::radius(rb,T,q,fold::RootKind::Directed);directed=true;}
                if (!fold::disjoint(Q2,radii,l)) { isolated=false;break; }
            }
            if(isolated&&((!directed&&!cont2&&!shortlist)||verify_real_rows(Q2,n2,(j+3)%6,spectrum,tight,complex_gap,radii)))return true;
        }
            return false;
        };
        if(normal_only && solved==1 && nreal<0 && tight_n==n2 && n2>0 && !shortlist &&
           reuse47::Pool{}.tight_rows(rb,T,Q2,n2,(j+3)%6,spectrum,tight,tight_n,complex_gap))
            verified_prefix=n2;
        if (verify_tight()) return normal_result(n2,m4,nc2,false);
        if (shortlist) {
            n2=recover(c,w,m4,nc2,cont2,j==k16);
            if (verify_tight()) return normal_result(n2,m4,nc2,false);
        }
        if (normal_first && nreal > n2 && n2 > 0) {
            double radii[16] = {};
            if (nreal <= 2 * n2 && fold::check(rb, T, Q2, n2, nreal, j, th, m4, radii) &&
                spectrum.covers(Q2, n2, nreal, (j + 3) % 6, radii))
                return normal_result(n2, m4, nc2, false);
            if (try_pairs && dixon_check::after_recovery(rb, T, Q2, n2, nreal, j, dl.D, spectrum))
                return normal_result(n2, m4, nc2, true);
        }
        if (try_pairs && n2+2==nreal && dixon_check::local_pair(rb,T,Q2,n2,j,dl.D,spectrum))
            return normal_result(n2,m4,nc2,false);
        if (normal_only && solved==1 && n2!=nreal && n2>0 &&
            (joint.covers(rb,T,Q2,n2,(j+3)%6,spectrum,nreal) ||
              (joint_probe && tight_n && joint.covers(rb,T,Q2,n2,(j+3)%6,tight,tight_n))))
            return normal_result(n2,m4,nc2,false);
        // Distinct real rows may be two members of the same verified fold.
        // Pair weak rows only for proposing two checks. Both witnesses
        // retain every normal row, use disjoint neighborhoods and must
        // independently exhaust the original unreduced spectrum.
        if(normal_only && solved==1 && n2==nreal && n2>2 && n2<=16 && cont2) {
            unsigned lo=0; int m=0;
            double wq[2][16*6];
            for(int k=0;k<n2;++k) {
                if(near_singular(rb,Q2+6*k))lo|=1u<<k;
                else {
                    for(auto& q:wq)std::copy_n(Q2+6*k,6,q+6*m);
                    ++m;
                }
            }
            if (m>0 && m<n2 && !((n2-m)&1)) {
                for(int k=0;k<n2;k++) if(lo&(1u<<k)) {
                    int peer=-1; double best=ROOT_TOL*ROOT_TOL;
                    for(int l=k+1;l<n2;l++) if(lo&(1u<<l)){
                        double d2=0;
                        for(int z=0;z<6;z++){
                            double delta=wrap(Q2[6*k+z]-Q2[6*l+z]);
                            d2+=delta*delta;
                        }
                        if(d2<best){peer=l;best=d2;}
                    }
                    if(peer<0)break;
                    std::copy_n(Q2+6*k,6,wq[0]+6*m);
                    std::copy_n(Q2+6*peer,6,wq[1]+6*m);
                    ++m;
                    lo^=(1u<<k)|(1u<<peer);
                }
                auto matched=[&](double* q){
                    double radii[16]={};
                    return fold::check(rb,T,q,m,nreal,j,th,m4,radii) &&
                            spectrum.covers(q,m,nreal,(j+3)%6,radii);
                };
                witnessed_fold=!lo && matched(wq[0]) && matched(wq[1]);
            }
        }



        if (n2 == nreal) {
            if(normal_only && !witnessed_fold && !ambiguous_merge && cont2 &&
               fold47::cover(rb,T,Q2,n2,j,spectrum))witnessed_fold=true;
            // If the local enclosures failed to separate, an independent
            // regular recovery may still witness the very same normal set.
            if(normal_only && !witnessed_fold && !ambiguous_merge && cont2 && by_dixon && normal_first &&
               n2>0 && n2<=16 && ntry>1 && dixon_possible(rb,order[1],dcls)){
                const int other=order[1];
                Chain cc;make_chain(rb,other,T,cc);
                double theta[24],temp[32*6]; DixonLoop next; RootSpectrum spec;
                int cnt=0, nc=0; bool built2=false, cont=false;
                const int m=dixon_set_roots(rb,T,other,dcls,cc,theta,&cnt,next,&spec);
                if(m>0 && cnt>0 && cnt<=16) {
                    Work ww;ww.path=16;
                    unsigned char flags[32];
                    int n=recover_dixon(rb,T,cc,ww,built2,next,theta,m,temp,nc,cont,flags,true);
                    if(n==cnt && !cont && check_lift(rb,temp,n,cnt,other,spec) && normal_match(Q2,n2,temp,n))
                        witnessed_fold=true;
                }
            }
            // Certified.  A row that an earlier triple has found and this one has not is kept, and the target is then not
            // reported as regular.
            double P[32 * 6]; unsigned char pw[32]; const int np0 = ns;
            std::memcpy(P, Qout, (size_t)np0 * 6 * sizeof(double)); std::copy_n(weak, np0, pw);
            std::memcpy(Qout, Q2, (size_t)n2 * 6 * sizeof(double)); std::copy_n(wf2, n2, weak);
            ns = merge_rows(Qout, weak, n2, P, pw, np0, &disagree);
            cert = j; kk = j; r_rows = w.n; r_n4 = m4; r_nc = nc2; r_cont = cont2;
        } else {
            bool added = false;
            ns = merge_rows(Qout, weak, ns, Q2, wf2, n2, &added,normal_only?&rb:nullptr,&ambiguous_merge);
            if(normal_only && !ambiguous_merge && ns>0 && ns<=16 && n2>0){
                if(!added && !witness_count && !verified_prefix && ns==n2 &&
                   neighborhoods.rows==ns && !neighborhoods.slots && !ambiguous_merge){
                    alternate.update(rb,T,Q2,n2);
                    if(alternate.slots && normal_match(Q2,n2,Qout,ns)){
                        std::copy_n(Q2,n2*6,witness);
                        witness_count=n2;
                    }
                }
            }
            if (normal_only && added && !ambiguous_merge && nreal>ns && nreal>m4)
                {extra.store(ns,(j+3)%6,Qout,spectrum,nreal); shared=ns>m4 && nreal==ns+2;}
            // This group itself may have supplied rows needed for the
            // spectral test. Earlier rows remain unchanged after a merge.
            if (normal_only && !ambiguous_merge && added && ns>0 && nreal>=ns && nreal<=16 &&
                neighborhoods.covers(rb,T,Qout,ns,(j+3)%6,spectrum,nreal,by_dixon?&dl:nullptr))
                verified_prefix=ns;
            if(normal_first && j==k16 && cont2 && ns && ns==n2 && n2>m4 && verified_prefix==ns && !ambiguous_merge)
                return finish_solutions<plain>(rb,Qout,info,output,w.n,16,j,m4,nc2,ns,false,true,true);
            // Save the first Dixon spectrum. A subsequent count certificate
            // makes a second proof redundant. Rows are append-only until then.
            if (normal_first && by_dixon && !try_pairs && !ambiguous_merge &&
                !verified_prefix && ns==n2 && n2>0 && nreal>=n2+2 && nreal<=16) {
                pending.n=n2; pending.slots=nreal; pending.index=j;
                std::memcpy(pending.D,dl.D,sizeof(pending.D));
                std::memcpy(&pending.roots,&spectrum,sizeof(spectrum));
            }
            if (solved == 1) { kk = j; r_rows = w.n; r_n4 = m4; r_nc = nc2; r_cont = cont2; }
        }
    }
    if (pending.n && cert<0 && !verified_prefix && !ambiguous_merge &&
        pending.n<=ns && ns<=16 && dixon_check::after_recovery(
            rb,T,Qout,pending.n,pending.slots,pending.index,pending.D,pending.roots))
        verified_prefix=pending.n;
    bool regular_out = cert >= 0 && !r_cont && !disagree;
    const bool unsolved = first_failed || k16 < 0;                              // the given triple has not been solved
    const int failed16 = first_failed && !tally ? k16 : -1;
    if (cert >= 0) {
        if constexpr (!std::is_void_v<Capture>) {
            // The curve query observes the 24 x 24 problem of the fallback; its solutions are not used.
            if (free && unsolved) {
                bool reg24 = false; int k24 = 0, nc24 = 0; bool cont24 = false;
                const int m24 = fallback24(rb, T, ch, wk, th4, &reg24, &k24, failed16);
                if (!reg24 && !m24) capture->sections(ch, wk);
                recover_solutions<false>(rb, T, ch, wk, th4, m24, Q2, nc24, cont24, capture, wf2);
            }
        }
    } else if (free) {
        // At this point no set was certified. Further 24x24 solves can only
        // add rows, never change regular_out. A whole-loop bound can avoid
        // that work only when neither those rows nor their count was requested.
        if (plain && may_reduce && unsolved && !output.include_near && !output.filtered &&
            near_bound::only_near(rb, T)) {
            bool consistent = true;
            for (int i = 0; i < ns; ++i) if (!near_singular(rb, Qout + 6*i)) { consistent = false; break; }
            if (consistent) return finish_solutions<plain>(rb, Qout, info, output, r_rows, 16, kk, r_n4, r_nc, 0, false);
        }
        // No triple is certified, and the target is not reported as regular.  If the given triple fails the rank test, the
        // 24 x 24 problem that the fallback chooses is solved too.  If no 16 x 16 problem passes the rank test, so are the
        // 24 x 24 problems of the five other triples.  All solutions are returned together.
        if (unsolved) {
            bool reg24 = false, added = false; int k24 = 0, nc24 = 0; bool cont24 = false;
            const int m24 = fallback24(rb, T, ch, wk, th4, &reg24, &k24, failed16);
            if constexpr (!std::is_void_v<Capture>) { if (!reg24 && !m24) capture->sections(ch, wk); }
            const int n24 = recover_solutions<false>(rb, T, ch, wk, th4, m24, Q2, nc24, cont24, capture, wf2);
            ns = merge_rows(Qout, weak, ns, Q2, wf2, n24, &added,normal_only?&rb:nullptr,&ambiguous_merge);
            if (solved == 0) {
                kk = k24; r_rows = wk.n; r_n4 = m24; r_nc = nc24; r_path = 24; r_cont = cont24;
                for (int i = 0; i < no; i++) {
                    const int j = order[i];
                    if (j == k24) continue;
                    make_chain(rb, j, T, c2); build_equations(rb, c2, w2); w2.path = 24;
                    bool reg = false; int nc2 = 0; bool cont2 = false;
                    const int m4 = roots_q4(rb, w2, th, &reg);
                    const int n2 = recover(c2, w2, m4, nc2, cont2, false);
                    ns = merge_rows(Qout, weak, ns, Q2, wf2, n2, &added,normal_only?&rb:nullptr,&ambiguous_merge);
                }
            }
        }
    } else if (solved == 0) {
        // One triple only may be used, and its 16 x 16 problem fails the rank test (or none is to be tried): the 24 x 24 path.
        n4 = fallback24(rb, T, ch, wk, th4, &regular, &kk, failed16);
        if constexpr (!std::is_void_v<Capture>) { if (!regular && !n4) capture->sections(ch, wk); }
        ns = recover_solutions<false>(rb, T, ch, wk, th4, n4, Qout, nc, cont, capture, weak);
        r_rows = wk.n; r_n4 = n4; r_nc = nc; r_path = 24; r_cont = cont;
        regular_out = regular && !cont;
    }
    // What the target says about the triples is counted only when it is clear: a pass for the triple that is certified, and a
    // failure for the given one if another is certified (or, when no other may be tried, if the target is regular all the same).
    // A degenerate target says nothing about the triple that was tried.
    if (g_kept < 0) {
        auto count = [&](int k, bool passed) { if (tally) tally[passed ? k : 6 + k]++; else learn(rb, k, passed); };
        if (cert >= 0) {
            count(cert, true);
            if (k16 >= 0 && cert != k16) count(k16, false);
        } else if (!free && k16 >= 0 && !r_cont && (r_path == 16 || regular_out)) count(k16, false);
    }
    // Until cert >= 0 the pool is append-only. A newly discovered
    // normal row contradicts an earlier check and cancels that check.
    bool verified=cert<0 && verified_prefix>0 && ns<=16 && !ambiguous_merge;
    for(int j=verified_prefix;verified && j<ns;j++)
        if(!near_singular(rb,Qout+6*j))verified=false;
    // R can be ill-conditioned even if every diagonal is nonzero.
    // Only revisit an unresolved solve. Keep the previous rows, and require
    // an independent count on the second projection before claiming coverage.
    if (suspect_group>=0 && cert<0 && !verified && ns<32) {
        make_chain(rb,suspect_group,T,c2);build_equations(rb,c2,w2);w2.path=16;
        int count=0, nc2=0;bool pass=false,cc=false;
        RootSpectrum other;
        int m=roots_q4_16(w2,th,&pass,&count,&other,nullptr,nullptr,nullptr,nullptr,suspect_shift);
        if(pass && m>0) {
            if(normal_only && !ambiguous_merge && ns>0 && ns<=count && count<=16){
                reuse47::Pool pool;
                int h=(suspect_group+3)%6;
                double spare[16];
                if(pool.prepare(rb,T,Qout,ns)){
                    const int extra=pool.match(Qout,h,other,count,other.slack,spare);
                    if(extra==0)return finish_solutions<plain>(rb,Qout,info,output,r_rows,r_path,kk,r_n4,r_nc,ns,false,true,true);
                    if(extra>0 && extra<m && count==m){
                        const int more=recover_solutions<false,void>(rb,T,c2,w2,spare,extra,Q2,nc2,cc,nullptr,wf2);
                        if(more==count-ns){
                            double trial[96];
                            std::copy_n(Qout,6*ns,trial);
                            std::copy_n(Q2,6*more,trial+6*ns);
                            if(pool.prepare(rb,T,trial,count) && pool.match(trial,h,other,count,other.slack)==0){
                                std::copy_n(trial,6*count,Qout);
                                return finish_solutions<plain>(rb,Qout,info,output,r_rows,r_path,kk,r_n4,r_nc,count,false,true,true);
                            }
                        }
                    }
                }
            }
            int n=recover_solutions<false,void>(rb,T,c2,w2,th,m,Q2,nc2,cc,nullptr,wf2);
            bool added=false;
            // The extra shift repairs missing normal rows. Do not change
            // the number of weak rows in an existing full/filtered result.
            if(!normal_only){
                int kept=0;
                for(int i=0;i<n;i++)if(!near_singular(rb,Q2+6*i)){
                    if(kept!=i){std::copy_n(Q2+6*i,6,Q2+6*kept);wf2[kept]=wf2[i];}
                    ++kept;
                }
                n=kept;
            }
            ns=merge_rows(Qout,weak,ns,Q2,wf2,n,&added,&rb,&ambiguous_merge);
            if(normal_only && n>0 && n==count && n<=16 && !cc && !ambiguous_merge &&
               normal_match(Qout,ns,Q2,n) && check_lift(rb,Q2,n,count,suspect_group,other)) {
                verified=true;
            }
        }
    }
    if (band.joint && !verified && cert<0 && !ambiguous_merge && ns>0 &&
        normal_match(Qout,ns,band.Q,band.joint)) verified=true;
    if (band.direct && !verified && cert<0 && !ambiguous_merge && ns>0 &&
        normal_match(Qout,ns,band.Q,band.direct) &&
        real_band::leftover(rb,T,band.Q,band.direct,band.hidden,band.dl,band.spectrum,band.count))
        verified=true;
    if (band.count>ns && !verified && cert<0 && !ambiguous_merge && ns>0 &&
        real_band::account(rb,T,Qout,ns,band.hidden,band.dl,band.spectrum,band.count))
        verified=true;
    return finish_solutions<std::is_void_v<Capture>>(rb, Qout, info, output, r_rows, r_path, kk, r_n4, r_nc, ns, regular_out,true,verified || (witnessed_fold && cert>=0 && !disagree && !ambiguous_merge));
}
}  // namespace

API int ufcaik_robot_size() { return (int)sizeof(Robot); }

namespace {
const char LENGTH_WARNING[] = "Warning: UFCA-IK requires lengths in meters. The six link offsets total more than 50 m. Check the model and target units.\n";

// the links of the robot and everything that follows from them alone
bool set_links(Robot& rb, const double* B, const double* Fs) {
    double size = 0;                                                           // the size of the arm: the sum of the lengths of the
    for (int i = 0; i < 6; i++) { const double* t = Fs + 16 * i; size += std::sqrt(t[3] * t[3] + t[7] * t[7] + t[11] * t[11]); }   // six link offsets, which no reach can exceed
    rb.reduced_order.store(-1, std::memory_order_relaxed);
    if (!g_keep_red) for (auto& m : rb.red_miss) m.store(0, std::memory_order_relaxed);
    rb.size = 1;
    rb.valid = size <= 50;
    if (!rb.valid) return false;
    // Every computation is made with lengths in units of the size of the arm: the links here, each target where it enters
    // (unit_target).  The tests then mean the same for a small and a large arm, and for any unit of length.
    if (size > 0) rb.size = size;
    auto unit = [&](const double* M, double* o) { std::memcpy(o, M, 16 * sizeof(double)); o[3] /= rb.size; o[7] /= rb.size; o[11] /= rb.size; };
    unit(B, rb.B);
    rb.tol = 1e-12;
    inv_rigid(rb.B, rb.Bi);
    for (int i = 0; i < 6; i++) {
        unit(Fs + 16 * i, rb.F[i]);
        inv_rigid(rb.F[i], rb.Fi[i]);
        dq_from44(rb.F[i], rb.gF[i]);
    }
    for (int p = 0; p < 5; p++) { rb.pair_kind[p] = (unsigned char)link_kind(rb.F[p]); rb.pair_mu[p] = rb.pair_kind[p] ? 0 : link_moment(rb.F[p]); }
    for (int g = 0; g < 4; g++) rb.group_tau[g] = group_measure(rb.gF[g + 1], rb.gF[g]);
    for (int g = 0; g < 4; g++) rb.fold_tau[g] = fold_measure(rb.gF[g], rb.gF[g + 1]);
    for (int k = 0; k < 6; k++) {                                             // the hidden joint of set k is the joint k + 4, index (k + 3) % 6
        rb.fold_ok[k] = true; const int h = (k + 3) % 6;
        for (int g = 0; g < 4; g++) if (rb.fold_tau[g] < FOLD_NEAR && h != g && h != g + 2) rb.fold_ok[k] = false;
    }
    rb.special[0] = rb.special[5] = false;                                     // these two groups hold the pair that the target joins
    rb.any_special = false;
    for (int k = 1; k <= 4; k++) { rb.special[k] = rb.pair_kind[k - 1] && rb.pair_kind[k] && group_special(rb.gF[k], rb.gF[k - 1]); rb.any_special |= rb.special[k]; }
    rb.paired = !rb.any_special && paired_octic::initialize(rb);
    return true;                                                               // the equations need nothing more from the links
}

// The first counts, from three random targets of the arm itself: the triple that a solve would try is tried on them until it has
// three counted tries (a triple that fails twice gives way to the next one on the way).  Afterwards the choice of a solve
// rests on at least three tries, and it does not depend on the targets of the caller.  Does nothing if that is the case already.
// Until 0.6.3 this made the first counts with three random targets of the arm.  Nothing is counted since 0.6.4 (see learn),
// so there is nothing to settle.  The function is kept for callers of earlier versions.
void settle(const Robot&) {}
}  // namespace

API int ufcaik_try_init(const double* B, const double* Fs, void* robot) {
    Robot& rb = *new (robot) Robot;
    for (int a = 0; a < 3; a++) { rb.CG[a] = std::cos(2 * PI * a / 3); rb.SG[a] = std::sin(2 * PI * a / 3); rb.D3[a] = 1.0 / 3; rb.D3[3 + a] = 2 * rb.CG[a] / 3; rb.D3[6 + a] = 2 * rb.SG[a] / 3; }
    unsigned long long st = 88172645463325252ULL;                             // xorshift: generic fixed matrices
    auto rnd = [&]() { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return (double)(st >> 11) / 9007199254740992.0 * 2 - 1; };
    for (double& x : rb.G) x = rnd();
    for (double& x : rb.G3) x = rnd();
    for (int k = 0; k < 6; k++) { rb.np[k].store(0, std::memory_order_relaxed); rb.nf[k].store(0, std::memory_order_relaxed); }   // nothing is known yet
    for (int c = 0; c < 6; c++) rb.lo[c] = rb.hi[c] = 0;                       // no joint limits
    rb.nlim = 0;
    rb.stale.store(0, std::memory_order_relaxed);
    for (auto& m : rb.red_miss) m.store(0, std::memory_order_relaxed);
    return set_links(rb, B, Fs);
}

API void ufcaik_init(const double* B, const double* Fs, void* robot) {
    if (!ufcaik_try_init(B, Fs, robot)) std::fputs(LENGTH_WARNING, stderr);
}

// New links for a robot that was initialized: the counts of the six kept triples are kept.  For a family of arms that differ
// in the shape of a link only (one joint of a longer chain held at different angles), each of which is solved once.
API int ufcaik_try_relink(const double* B, const double* Fs, void* robot) { return set_links(*(Robot*)robot, B, Fs); }
API void ufcaik_relink(const double* B, const double* Fs, void* robot) {
    if (!ufcaik_try_relink(B, Fs, robot)) std::fputs(LENGTH_WARNING, stderr);
}

API void ufcaik_settle(const void* robot) { settle(*(const Robot*)robot); }

// Joint limits [rad], six lower and six upper ones; a joint with lo[c] >= hi[c] has none.  They change the form and the order of
// the returned solutions (see the head of this file), never their number.  ufcaik_relink keeps them.
API void ufcaik_set_limits(void* robot, const double* lo, const double* hi) {
    Robot& rb = *(Robot*)robot; rb.nlim = 0;
    for (int c = 0; c < 6; c++) { rb.lo[c] = lo[c]; rb.hi[c] = hi[c]; rb.nlim += lo[c] < hi[c]; }
}
// The margin of each of n joint vectors Q (n x 6, as ufcaik_solve returns them): the distance of an angle from its nearer limit,
// as a share of the range, for the joint where this is smallest.  Positive inside the limits, negative outside; infinite if the
// robot has no joint limits.
API void ufcaik_margins(const void* robot, const double* Q, int n, double* margin) {
    const Robot& rb = *(const Robot*)robot;
    for (int i = 0; i < n; i++) {
        double m = INFINITY;
        for (int c = 0; c < 6; c++) if (rb.lo[c] < rb.hi[c]) m = std::min(m, std::min(Q[i * 6 + c] - rb.lo[c], rb.hi[c] - Q[i * 6 + c]) / (rb.hi[c] - rb.lo[c]));
        margin[i] = m;
    }
}

namespace {
// The target as it is solved.  P = T when the rotation part of T is orthonormal to 1e-14.  A rotation part that differs from a
// rotation matrix by rounding (a pose read from a file, a float32 matrix) is replaced by the nearest rotation matrix, the
// orthogonal factor of its polar decomposition (Newton iteration X <- (X + X^-T) / 2).  False if T is not a rigid transform:
// an entry is not finite, the last row is not (0, 0, 0, 1), the determinant of the rotation part is not positive, or an entry
// of R^T R - I exceeds 1e-2.
bool rigid_target(const double* T, double* P) {
    for (int i = 0; i < 16; ++i) if (!std::isfinite(T[i])) return false;
    for (int i = 0; i < 4; ++i) if (std::fabs(T[12 + i] - (i == 3)) > 1e-8) return false;
    double dev = 0;
    for (int i = 0; i < 3; ++i) for (int j = 0; j <= i; ++j)
        dev = std::max(dev, std::fabs(T[i] * T[j] + T[i + 4] * T[j + 4] + T[i + 8] * T[j + 8] - (i == j)));
    double X[9] = {T[0], T[1], T[2], T[4], T[5], T[6], T[8], T[9], T[10]}, C[9];
    auto cofactors = [&]() {                                               // C = det(X) X^-T; returns det(X)
        C[0] = X[4] * X[8] - X[5] * X[7]; C[1] = X[5] * X[6] - X[3] * X[8]; C[2] = X[3] * X[7] - X[4] * X[6];
        C[3] = X[2] * X[7] - X[1] * X[8]; C[4] = X[0] * X[8] - X[2] * X[6]; C[5] = X[1] * X[6] - X[0] * X[7];
        C[6] = X[1] * X[5] - X[2] * X[4]; C[7] = X[2] * X[3] - X[0] * X[5]; C[8] = X[0] * X[4] - X[1] * X[3];
        return X[0] * C[0] + X[1] * C[1] + X[2] * C[2];
    };
    if (!(dev <= 1e-2) || !(cofactors() > 0)) return false;
    std::copy_n(T, 12, P); P[12] = P[13] = P[14] = 0; P[15] = 1;
    if (dev <= 1e-14) return true;
    for (int it = 0; it < 8; ++it) {
        const double det = cofactors(); double change = 0;
        for (int i = 0; i < 9; ++i) { const double y = 0.5 * (X[i] + C[i] / det); change = std::max(change, std::fabs(y - X[i])); X[i] = y; }
        if (change < 1e-16) break;
    }
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) P[4 * i + j] = X[3 * i + j];
    return true;
}
// The target as it is solved, with lengths in units of the size of the arm.  False if T is not a rigid transform.
bool unit_target(const Robot& rb, const double* T, double* P) {
    if (!rigid_target(T, P)) return false;
    P[3] /= rb.size; P[7] /= rb.size; P[11] /= rb.size;
    return true;
}
}  // namespace

// The target P that the solver uses for T (see rigid_target), in the unit of length of T; returns 0 if T is not a rigid
// transform, and P is then not written.
API int ufcaik_target(const double* T, double* P) { return rigid_target(T, P) ? 1 : 0; }

// The n joint vectors Q (n x 6) put into the form and the fixed order of ufcaik_solve: with joint limits, every angle of a joint
// with a limit in the turn nearest to the middle of its range, and the rows by their margin; returns the number of rows inside
// the limits.
API int ufcaik_order(const void* robot, double* Q, int n) {
    std::vector<double> margin((size_t)std::max(n, 1));
    return order_solutions(*(const Robot*)robot, Q, n, margin.data(), true);
}

// info: the seven entries of ufcaik_solve.  mask (32 bytes, one per row) and filtered (rows removed) may each be null.
// For a normal-only solve, pass filtered to request the full recovery and an exact count of the discarded rows.
// Returns -1, with info set to zero, if T is not a rigid transform.
API int ufcaik_solve_ex(const void* robot, const double* T, double* Q, int* info, int include_near_singular,
                        unsigned char* mask, int* filtered) {
    double P[16];
    if (!unit_target(*(const Robot*)robot, T, P)) {
        if (info) std::fill_n(info, 7, 0);
        if (filtered) *filtered = 0;
        return -1;
    }
    return solve(*(const Robot*)robot, P, Q, info, -2, nullptr, {include_near_singular != 0, mask, filtered});
}
API int ufcaik_solve(const void* robot, const double* T, double* Q, int* info) {
    return ufcaik_solve_ex(robot, T, Q, info, 1, nullptr, nullptr);
}

// Normal rows only. Both outputs are optional. checked is the numerical
// root-count check for normal rows, info[0] retains its all-rows meaning.
API int ufcaik_solve_normal(const void* robot, const double* T, double* Q, int* info, int* checked) {
    if (checked) *checked = 0;
    double P[16];
    if (!unit_target(*(const Robot*)robot, T, P)) {
        if (info) std::fill_n(info, 7, 0);
        return -1;
    }
    return solve(*(const Robot*)robot, P, Q, info, -2, nullptr, {false, nullptr, nullptr, checked});
}

// 1 if one of the n joint vectors Q is near singular, else 0.  mask (n bytes) flags each row; with mask null the test stops
// at the first flagged row.
API int ufcaik_near_singular(const void* robot, const double* Q, int n, unsigned char* mask) {
    const Robot& rb = *(const Robot*)robot;
    bool any = false;
    for (int i = 0; i < n; ++i) {
        const bool flag = rb.valid && near_singular(rb, Q + 6 * i);
        if (mask) mask[i] = flag;
        else if (flag) return 1;
        any |= flag;
    }
    return any;
}

API double ufcaik_bench_ex(const void* robot, const double* Ts, int n, int reps, long long* nsol, int include_near_singular) {
    const Robot& rb = *(const Robot*)robot; double Q[32 * 6]; long long tot = 0;
    if (!rb.valid) { if (nsol) *nsol = 0; return 0; }
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; r++) for (int i = 0; i < n; i++)
        tot += std::max(0, ufcaik_solve_ex(robot, Ts + 16 * i, Q, nullptr, include_near_singular, nullptr, nullptr));
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (nsol) *nsol = tot;
    return dt;
}
API double ufcaik_bench(const void* robot, const double* Ts, int n, int reps, long long* nsol) {
    return ufcaik_bench_ex(robot, Ts, n, reps, nsol, 1);
}

// n targets on nthreads threads: Q[i*32*6 ...] and cnt[i] per target; returns the seconds spent.  cnt[i] is -1 for a target
// that is not a rigid transform.
API double ufcaik_solve_batch_ex(const void* robot, const double* Ts, int n, double* Q, int* cnt, int nthreads,
                                 int include_near_singular) {
    const Robot& rb = *(const Robot*)robot; auto t0 = std::chrono::steady_clock::now();
    if (!rb.valid) { std::fill_n(cnt, n, 0); return 0; }
    // The triples are tried in a fixed order (see learn), so nothing is learned from the first targets and the threads have
    // nothing to add to the robot.  The result does not depend on the number of threads or on their timing.
    const OutputOptions output{include_near_singular != 0};
    const int n0 = std::min(n, 64);
    for (int i = 0; i < n0; i++) {
        double P[16];
        cnt[i] = unit_target(rb, Ts + 16 * i, P) ? solve(rb, P, Q + (size_t)i * 32 * 6, nullptr, -2, nullptr, output) : -1;
    }
    int ord[6]; set_order(rb, 0, !rb.any_special, ord);
    const int k = first_set(rb, false, ord), m = n - n0, nt = std::max(1, nthreads); std::vector<int> tally((size_t)nt * 12, 0);
    const int batch_order = rb.reduced_order.load(std::memory_order_relaxed);
    auto work = [&](int t, int a, int b) {
        for (int i = a; i < b; i++) {
            double P[16];
            cnt[i] = unit_target(rb, Ts + 16 * i, P)
                ? solve(rb, P, Q + (size_t)i * 32 * 6, nullptr, k, &tally[(size_t)t * 12], output, batch_order) : -1;
        }
    };
    if (nt == 1) work(0, n0, n);
    else {
        std::vector<std::thread> th;
        for (int t = 0; t < nt; t++) th.emplace_back(work, t, n0 + (int)((long long)m * t / nt), n0 + (int)((long long)m * (t + 1) / nt));
        for (auto& x : th) x.join();
    }
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

API double ufcaik_solve_batch(const void* robot, const double* Ts, int n, double* Q, int* cnt, int nthreads) {
    return ufcaik_solve_batch_ex(robot, Ts, n, Q, cnt, nthreads, 1);
}

API void ufcaik_set_stage(int s) { g_stage = s; }
API void ufcaik_set_fast(int f) { g_fast = f; }
API void ufcaik_set_path(int p) { g_path = p; }
API void ufcaik_set_kept(int k) { g_kept = k; }
API void ufcaik_set_keep_red(int v) { g_keep_red = v; }
// the kept triples that qualify at present, in the order in which they would be tried (the first one is tried by the next
// solve); if none qualifies, the one that is tried all the same, if any.  counts: passes [k] and failures [6 + k] of each triple.
API int ufcaik_triples(const void* robot, int* ks) {
    const Robot& rb = *(const Robot*)robot; int n = 0;
    if (!rb.valid) return 0;
    int ord[6]; set_order(rb, 0, !rb.any_special, ord);
    for (int i = 0; i < 6; i++) if (qualifies(rb, ord[i])) ks[n++] = ord[i];
    if (n == 0) { const int k = first_set(rb, false, ord); if (k >= 0) ks[n++] = k; }
    return n;
}
API void ufcaik_counts(const void* robot, int* c) { const Robot& rb = *(const Robot*)robot; for (int k = 0; k < 6; k++) { c[k] = rb.np[k].load(); c[6 + k] = rb.nf[k].load(); } }

API int ufcaik_qz_eigvals(const double* A, const double* B, int n, double* ar, double* ai, double* be) {   // for testing the QZ routine, n <= 16
    double a[256], b[256];
    if (n < 1 || n > 16) return 0;
    std::memcpy(a, A, sizeof(double) * n * n); std::memcpy(b, B, sizeof(double) * n * n);
    return qz_eigvals(a, b, n, ar, ai, be) ? 1 : 0;
}
API int ufcaik_eigvals(const double* A, int n, double* wr, double* wi) {         // for testing the eigenvalue routine
    double a[576]; std::memcpy(a, A, sizeof(double) * n * n); balanc(a, n); elmhes(a, n); return hqr(a, n, wr, wi) ? 1 : 0;
}

// A host that embeds only the point solver (or distributes just its .cpp)
// does not need either of the curve headers or the extra exported functions.
#if !defined(UFCA_IK_EMBEDDED) && __has_include("curve_trace.h") && __has_include("curve_entries.h")
namespace {
#include "curve_trace.h"
#include "curve_entries.h"
} // namespace

// Solve once on the unrestricted torus. The owned result outlives the robot.
// counts[0..5]: point count, curve count, total samples, unresolved count,
// validated seed count and the accepted scalar IK path. All counts are in rows.
// A null handle means invalid input or a native failure. An empty result still
// owns a valid handle. No exceptions may escape through the C interface.
API void* ufcaik_curves(const void* robot, const double* T, double step, int* counts) noexcept {
    if (!counts) return nullptr;
    std::fill_n(counts, 6, 0);
    if (!robot || !T || !std::isfinite(step) || step <= 0. || g_stage < 5) return nullptr;
    const Robot& rb = *static_cast<const Robot*>(robot);
    double P[16];
    if (!rb.valid || !unit_target(rb, T, P)) return nullptr;
    T = P;
    try {
        curve_entries::Collector capture(rb, T);
        double Qout[32 * 6];
        int info[7] = {};
        const int n = solve(rb, T, Qout, info, -2, nullptr, {true}, -1, &capture);
        if (n < 0 || n > 32) return nullptr;
        std::vector<curve_trace::Q> points(n);
        for (int i = 0; i < n; ++i) {
            std::copy_n(Qout + 6*i, 6, points[i].data());
            // A returned point can itself witness a family even when no
            // circular null factor was visible in the chosen projection.
            if (near_singular(rb, points[i].data())) capture.add(points[i]);
        }
        auto result = curve_trace::run(rb, T, points, capture.seeds, step);
        constexpr std::size_t limit = (std::numeric_limits<int>::max)();
        if (result.points.size() > limit || result.curves.size() >= limit ||
            result.unresolved.size() > limit || capture.seeds.size() > limit) return nullptr;
        std::size_t samples = 0;
        for (const auto& curve : result.curves) {
            if (curve.size() > limit - samples) return nullptr;
            samples += curve.size();
        }
        auto* owned = new curve_trace::Result(std::move(result));
        counts[0] = static_cast<int>(owned->points.size());
        counts[1] = static_cast<int>(owned->curves.size());
        counts[2] = static_cast<int>(samples);
        counts[3] = static_cast<int>(owned->unresolved.size());
        counts[4] = static_cast<int>(capture.seeds.size());
        counts[5] = info[4];
        return owned;
    } catch (...) {
        return nullptr;
    }
}

// Each output may be null. Otherwise the caller supplies storage according
// to counts. offsets has ncurves + 1 integers, beginning at zero.
API void ufcaik_curves_copy(const void* result, double* points, double* curves, int* offsets,
                            double* unresolved) noexcept {
    if (!result) return;
    const auto& out = *static_cast<const curve_trace::Result*>(result);
    auto copy = [](const std::vector<curve_trace::Q>& rows, double* dest) {
        for (const auto& q : rows) dest = std::copy_n(q.data(), 6, dest);
    };
    if (points) copy(out.points, points);
    if (unresolved) copy(out.unresolved, unresolved);
    std::size_t start = 0;
    if (offsets) offsets[0] = 0;
    for (std::size_t i = 0; i < out.curves.size(); ++i) {
        if (curves) copy(out.curves[i], curves + 6*start);
        start += out.curves[i].size();
        if (offsets) offsets[i+1] = static_cast<int>(start);
    }
}

API void ufcaik_curves_free(void* result) noexcept {
    delete static_cast<curve_trace::Result*>(result);
}

#if __has_include("algebraic_family.h")
#include "algebraic_family.h"

namespace {
bool family_counts(const families::Result& r, int* counts) {
    constexpr std::size_t limit = (std::numeric_limits<int>::max)();
    if (r.points.size() > limit || r.f.size() > limit || r.pending.size() > limit) return false;
    counts[0] = static_cast<int>(r.points.size());
    counts[1] = static_cast<int>(r.f.size());
    counts[2] = static_cast<int>(r.pending.size());
    counts[3] = r.path;
    counts[4] = r.pivot;
    counts[5] = r.rejected;
    counts[6] = r.dropped;
    counts[7] = r.nranges;
    counts[8] = r.multi ? (r.multi->ch.k + 3) % 6 : -1;
    return true;
}

} // namespace

// Q must hold 32*6 doubles and counts must hold 9 ints. A null return
// with counts[0]>=0 means that the target is regular and has no curve: Q
// holds counts[0] rows exactly as ufcaik_solve returns them (turns, order),
// counts[1] is the number of rows inside the joint limits, counts[3] the
// path. With clip!=0 only the rows inside the limits are counted in
// counts[0]. Negative counts[0] report invalid T (-2) or failure (-1).
// A non-null return is unrestricted and uses exactly the
// build/copy/many/free protocol below. In that case ignore Q and apply
// limits after classifying curves and isolated singular solutions.
API void* ufcaik_family_query(const void* robot, const double* T, double* Q,
                              int* counts, int clip) noexcept {
    if (!counts) return nullptr;
    std::fill_n(counts, 9, 0);
    counts[0] = counts[8] = -1;
    if (!robot || !T || !Q || g_stage < 5) return nullptr;
    double P[16];
    const auto& rb = *static_cast<const Robot*>(robot);
    if (!rigid_target(T, P)) { counts[0] = -2; return nullptr; }
    if (!rb.valid) return nullptr;
    P[3] /= rb.size; P[7] /= rb.size; P[11] /= rb.size;                    // lengths in units of the size of the arm
    T = P;
    try {
        families::Result res{};
        const int n = families::build_into(rb,T,res,Q);
        if (n >= 0) {
            double margin[32];
            const int inside = order_solutions(rb, Q, n, margin, true);
            counts[0] = clip ? inside : n;
            counts[1] = inside;
            counts[3] = res.path;
            return nullptr;
        }
        auto r = std::make_unique<families::Result>(std::move(res));
        if (!family_counts(*r, counts)) return nullptr;
        return r.release();
    } catch (...) {
        counts[0] = -1;
        return nullptr;
    }
}

// Build the formulas on the unrestricted joint torus, including isolated
// near-singular points. The handle owns its coefficients and stays valid
// across relink, subsequent IK calls and destruction of the original robot.
// The caller supplies counts[9]. Its entries are the numbers of points,
// ordered loops and unresolved witnesses, scalar IK path, rank-one attempts,
// rejected attempts, suppressed duplicates, projection intervals and the
// projection axis (zero-based, or -1). Null indicates an error. Even empty
// successful results must be released once with ufcaik_family_free.
API void* ufcaik_family_build(const void* robot, const double* T, int* counts) noexcept {
    if (!counts) return nullptr;
    std::fill_n(counts, 9, 0);
    if (!robot || !T || g_stage < 5) return nullptr;
    const auto& rb = *static_cast<const Robot*>(robot);
    double P[16];
    if (!rb.valid || !unit_target(rb, T, P)) return nullptr;
    T = P;
    try {
        auto r = std::make_unique<families::Result>();
        families::build(rb, T, *r);
        if (!family_counts(*r, counts)) return nullptr;
        return r.release();
    } catch (...) {
        return nullptr;
    }
}

// Omit any output by passing null. The row-major buffers are points
// [counts[0],6], pending [counts[2],6] and forms [counts[1],26].
// A formula row contains kind, axis, lo, hi, middle, origin[6], velocity[6]
// and nine auxiliary coefficients. Kind 0 gives origin+(2*pi*u-pi)*velocity
// modulo 2*pi. Other kinds need the additional data owned by the handle.
API void ufcaik_family_copy(const void* h, double* points, double* pending, double* forms) noexcept {
    if (!h) return;
    const auto& r = *static_cast<const families::Result*>(h);
    if (points) for (const auto& q : r.points) points = std::copy_n(q.data(), 6, points);
    if (pending) for (const auto& q : r.pending) pending = std::copy_n(q.data(), 6, pending);
    if (forms) for (const auto& f : r.f) {
        *forms++ = f.kind;
        *forms++ = f.axis;
        *forms++ = f.lo;
        *forms++ = f.hi;
        *forms++ = f.middle;
        forms = std::copy_n(f.origin.data(), 6, forms);
        forms = std::copy_n(f.velocity.data(), 6, forms);
        forms = std::copy_n(f.M.data(), 9, forms);
    }
}

// Evaluate loop j at n independent phases in [0,1), in any order. Writes
// n rows of six angles in radians. Allocation-free and read-only. A return
// value of 0 indicates invalid arguments or a failed lift, in which case
// discard all rows. A valid zero-size query returns 1.
API int ufcaik_family_many(const void* h, int j, const double* params, int n, double* output) noexcept {
    if (!h || j < 0 || n < 0 || (n && (!params || !output))) return 0;
    const auto& r = *static_cast<const families::Result*>(h);
    if (static_cast<std::size_t>(j) >= r.f.size()) return 0;
    const auto& f = r.f[j];
    for (int i = 0; i < n; ++i) {
        const double u = params[i];
        curve_trace::Q q;
        if (!(u >= 0. && u < 1.) || !r.eval(f, u, q)) return 0;
        for (double a : q) {
            if (!std::isfinite(a)) return 0;
            *output++ = std::abs(a) > PI ? wrap(a) : a;
        }
    }
    return 1;
}

// Nonzero if the full elimination pencil was singular. This flag alone
// does not prove that a real one-dimensional component exists.
// 1 if the solve behind this family reported the target as regular (the entry info[0] of ufcaik_solve), else 0.
API int ufcaik_family_regular(const void* h) noexcept {
    return h && static_cast<const families::Result*>(h)->regular;
}

API int ufcaik_family_singular_pencil(const void* h) noexcept {
    return h && static_cast<const families::Result*>(h)->singular_pencil;
}

API void ufcaik_family_free(void* h) noexcept {
    delete static_cast<families::Result*>(h);
}
#endif
#endif

#ifdef UFCA_IK_EMBEDDED
} // namespace ufca_ik_embedded
#undef API
#endif
