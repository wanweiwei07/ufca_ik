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
            nc = complete(ch, ch.Gi[5], t3, wrap(tq), t5, cand, nc, &cont);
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
struct DixonLoop { int alt; double C[4][16], Bq[4][16], Rinv[16], D[5][36]; };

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
inline int dixon_read(const DixonLoop& dl, double th, double (*q)[6], double tol = 1e-6) {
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
    const bool simple = piv4 > 1e-9 * piv0 && std::fabs(U[5][5]) < 1e-4 * std::fabs(U[4][4]);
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
        if (!(std::fabs(m[0] * m[3] - m[1] * m[2]) < 1e-4 * mm)) return false;   // (c6, s6) x (c5, s5), index 2e + f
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
        double qa, qbr, qb, qc;
        right(v, qa, qbr); left(w, qb, qc);
        if (!(std::fabs(wrap(qb - qbr)) < 1e-3)) return 0;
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
    if (!split(V[0], V[1], 2, 1, Vs) || !split(W[0], W[1], 1, 3, Ws)) return 0;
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
