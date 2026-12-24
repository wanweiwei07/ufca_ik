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
    bool covers(const double* Q, int n, int count, int hid, const double* radius) const {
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
            const double r = radius[i] > 0 ? radius[i] : 1e-7;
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
