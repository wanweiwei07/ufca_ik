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

inline double radius(const Robot& rb, const double* T, const double* q, RootKind kind) {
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
    if (kind == RootKind::NearSimple) {
        for (double sigma = NEAR_SIGMA * .5; sigma >= 1e-8; sigma *= .5) {
            const double r = 2 * err / sigma;
            if (!(r < 9.9e-8 && err + (C2 + C3 * r) * r * r < sigma * r)) return 0;
            if (!near_singular(rb, q, sigma))
                return near_singular(rb, q, NEAR_SIGMA - lip * r) ? 1.001 * r : 0;
        }
        return 0;
    }
    // Linear dominance gives one simple solution. Also require the whole
    // neighborhood of that solution to lie above the filtering threshold.
    if (kind == RootKind::Normal) {
        const double r = 2 * err / NEAR_SIGMA;
        if (!(r < 1e-7 && err + (C2 + C3 * r) * r * r < NEAR_SIGMA * r)) return 0;
        return near_singular(rb, q, NEAR_SIGMA + lip * r) ? 0 : 1.001 * r;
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
        for(double r=1.3*err/s;r<.001;r*=1.45){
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

// Speculative recovery uses its own angle array. A failure leaves th and
// the first-set multiplicities untouched for the ordinary recovery.
inline int try_early(const Robot& rb, const double* T, const Chain& ch, Work& w, bool& built, const DixonLoop& dl,
                     const RootSpectrum& input, int nreal, double* out, int& nr, int& nc) {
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
    if (!worth) return 0;
    ReducedSpectrum reduced;
    int k = reduce(dl.D, input, nreal, 1, reduced);
    if (k < 1) return 0;
    double th[16];
    angles(reduced, k, th);
    std::sort(th, th + k);
    nr = 0;
    for (int i = 0; i < k; i++)
        if (!nr || th[i] - th[nr - 1] > 1e-9) th[nr++] = th[i];
    bool cont = false;
    int n = recover_dixon(rb, T, ch, w, built, dl, th, nr, out, nc, cont, nullptr);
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
