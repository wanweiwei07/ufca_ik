// Included inside the solver's anonymous namespace after curve_trace.h.
// Each explicit curves() call owns one collector. The scalar IK path does not
// allocate storage for curve searches or depend on a per-thread output slot.
namespace curve_entries {
using curve_trace::Q;

inline double sq(const double* a) {
    return a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
}
// Two general values, a quarter turn apart, for an angle that may be chosen
// freely. Zero is not used: a posture with a joint at zero is often a special
// one of the arm, at which the Jacobian loses more rank than along the curve,
// and from such a posture the curve can be neither built nor followed.
static const double FREE_ANGLE[2] = {1., 1. + .5 * PI};
inline void cross3(const double* a, const double* b, double* c) {
    for (int i = 0; i < 3; ++i) c[i] = a[(i + 1) % 3] * b[(i + 2) % 3] - a[(i + 2) % 3] * b[(i + 1) % 3];
}
// Orthogonality to all supplied rows with z=(1,cos t,sin t).
inline int circle_null(const double a[][3], int n, double* t) {
    int k = 0;
    for (int j = 1; j < n; ++j)
        if (sq(a[j]) > sq(a[k])) k = j;
    const double* p = a[k];
    const double s = sq(p);
    if (!(s > 1.e-25)) return 0;
    double u[3] = {}, best = 0.;
    for (int j = 0; j < n; ++j) {
        double v[3];
        cross3(p, a[j], v);
        if (sq(v) > best) {
            best = sq(v);
            std::copy_n(v, 3, u);
        }
    }
    if (best > 1.e-18 * s * s) {
        if (!(std::abs(2 * u[0] * u[0] - best) < 1.e-7 * best)) return 0;
        for (int j = 0; j < n; ++j) {
            const double d = u[0] * a[j][0] + u[1] * a[j][1] + u[2] * a[j][2];
            if (d * d > 1.e-14 * best * s) return 0;
        }
        t[0] = std::atan2(u[2] / u[0], u[1] / u[0]);
        return 1;
    }
    const double r = p[1] * p[1] + p[2] * p[2], d = r - p[0] * p[0];
    if (!(r > 0.) || d < -1.e-12 * s) return 0;
    // At a tangency a small discriminant error otherwise produces two
    // spurious roots separated by the square root of that error.
    const double b = d > 64. * std::numeric_limits<double>::epsilon() * s ? std::sqrt(d) : 0.;
    for (int i = 0; i < 2; ++i) {
        double h = i ? b : -b;
        t[i] = std::atan2(-p[0] * p[2] + h * p[1], -p[0] * p[1] - h * p[2]);
    }
    return b > 0. ? 2 : 1;
}
// Find maxima of the order-two discriminant on the circle.
// Choose a half-angle chart to keep the quartic leading term large.
inline int maxima(const double h[9], double* xs) {
    auto g = [&](int i, int j) { return -h[i] * h[j] + h[i + 1] * h[j + 1] + h[i + 2] * h[j + 2]; };
    // d/dx D(x) = a cos x + b sin x + c cos(2x) + d sin(2x)
    const double a = 2 * g(0, 6), b = -2 * g(0, 3), c = 2 * g(3, 6), d = g(6, 6) - g(3, 3);
    const double scale = std::max({std::abs(a), std::abs(b), std::abs(c), std::abs(d)});
    if (scale < 1.e-14) {                                              // the discriminant is constant: any angle
        xs[0] = FREE_ANGLE[0];
        xs[1] = FREE_ANGLE[1];
        return 2;
    }
    double shift = 0., p[5] = {};
    for (int i = 0; i < 8; ++i) {
        const double t = i * (PI / 4), u = std::cos(t), v = std::sin(t), w = u * u - v * v, z = 2 * u * v;
        const double A = a * u + b * v, B = b * u - a * v, C = c * w + d * z, D = d * w - c * z;
        if (std::abs(C - A) <= std::abs(p[4])) continue;
        shift = t;
        p[0] = A + C;
        p[1] = 2 * B + 4 * D;
        p[2] = -6 * C;
        p[3] = 2 * B - 4 * D;
        p[4] = C - A;
    }
    if (!(std::abs(p[4]) > .1 * scale)) return 0;
    double m[16] = {}, re[4], im[4];
    for (int i = 0; i < 4; ++i) {
        if (i) m[4 * i + i - 1] = 1.;
        m[4 * i + 3] = -p[i] / p[4];
    }
    balanc(m, 4);
    if (!hqr(m, 4, re, im)) return 0;
    int count = 0;
    for (int j = 0; j < 4; ++j) {
        if (std::abs(im[j]) > 1.e-6) continue;
        const double x = wrap(shift + 2 * std::atan(re[j])), u = std::cos(x), v = std::sin(x);
        if (-a * v + b * u - 4 * c * u * v + 2 * d * (u * u - v * v) > 1.e-10 * scale) continue;
        xs[count++] = x;
    }
    return count;
}

// Correct in independent columns, leaving local parameters unchanged.
// Recheck all pose coordinates rather than accepting a five-equation fit.
inline bool refine(const Robot& rb, const double* T, double* q) {
    for (int it = 0; it <= 3; ++it) {
        double M[16], z[6][3], p[6][3], tmp[16], A[6][7] = {};
        std::copy_n(rb.B, 16, M);
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 3; ++j) {
                z[i][j] = M[4 * j + 2];
                p[i][j] = M[4 * j + 3];
            }
            rz_left(std::cos(q[i]), std::sin(q[i]), rb.F[i], tmp);
            mul44(M, tmp, M);
        }
        double e = 0.;
        for (int j = 0; j < 12; ++j) {
            const double d = std::abs(M[j] - T[j]);
            if (!(d < 1.e-5)) return false;
            e = std::max(e, d);
        }
        for (int j = 0; j < 6; ++j) {
            double b[3], v[3];
            for (int k = 0; k < 3; ++k) b[k] = M[4 * k + 3] - p[j][k];
            cross3(z[j], b, v);
            for (int k = 0; k < 3; ++k) {
                A[k][j] = v[k];
                A[3 + k][j] = z[j][k];
            }
        }
        for (int j = 0; j < 3; ++j) {
            int a = 4 * ((j + 1) % 3), b = 4 * ((j + 2) % 3);
            A[j][6] = T[4 * j + 3] - M[4 * j + 3];
            for (int h = 0; h < 3; ++h) A[3 + j][6] += .5 * (T[b + h] * M[a + h] - T[a + h] * M[b + h]);
        }
        int col[6] = {0, 1, 2, 3, 4, 5};
        double scale = 0.;
        int n = 5;
        for (int k = 0; k < 5; ++k) {
            double maxv = 0.;
            int r = k, c = k;
            for (int i = k; i < 6; ++i)
                for (int j = k; j < 6; ++j)
                    if (std::abs(A[i][j]) > maxv) {
                        maxv = std::abs(A[i][j]);
                        r = i;
                        c = j;
                    }
            if (!k) scale = maxv;
            // Preserve a higher-corank witness for the second-order test.
            // At a double tangency, use the four independent columns only.
            if (!(maxv > 1.e-7 * scale)) {
                // A tiny loop may have a weak fifth pivot. Keep a pose
                // already accurate to roundoff for the full rank test in run().
                if (e < rb.tol) return maxv < 1.e-10 * scale || e < 5.e-14;
                if (k != 4 || maxv >= 1.e-10 * scale || it == 3) return false;
                n = k;
                break;
            }
            if (r != k)
                for (int j = k; j < 7; ++j) std::swap(A[k][j], A[r][j]);
            if (c != k) {
                for (int i = 0; i < 6; ++i) std::swap(A[i][k], A[i][c]);
                std::swap(col[k], col[c]);
            }
            for (int i = k + 1; i < 6; ++i) {
                const double a = A[i][k] / A[k][k];
                for (int j = k + 1; j < 7; ++j) A[i][j] -= a * A[k][j];
            }
        }
        if (n == 5 && e < 5.e-14 && std::abs(A[5][5]) < 1.e-10 * scale) return true;
        if (it == 3 || (n == 5 && std::abs(A[5][5]) > 1.e-4 * scale)) return false;
        double step[5];
        for (int k = n - 1; k >= 0; --k) {
            double v = A[k][6];
            for (int j = k + 1; j < n; ++j) v -= A[k][j] * step[j];
            step[k] = v / A[k][k];
            if (!(std::abs(step[k]) < .001)) return false;
            q[col[k]] = wrap(q[col[k]] + step[k]);
        }
    }
    return false;
}

// One linearized correction in the original uncompressed equations, at fixed t4.
static void correct_pair(const Work& w, double t, double& a, double& b) {
    const double ca = std::cos(a), sa = std::sin(a), cb = std::cos(b), sb = std::sin(b);
    const double ct = std::cos(t), st = std::sin(t);
    const double x[3] = {1, ca, sa}, y[3] = {1, cb, sb}, dx[3] = {0, -sa, ca}, dy[3] = {0, -sb, cb};
    double aa = 0, ab = 0, bb = 0, ar = 0, br = 0;
    for (int i = 0; i < w.n; i++) {
        double f = 0, u = 0, v = 0;
        for (int j = 0; j < 3; j++)
            for (int k = 0; k < 3; k++) {
                const double* r = w.R + 27 * i + 9 * j + k;
                const double h = r[0] + ct * r[3] + st * r[6];
                f += h * x[j] * y[k];
                u += h * dx[j] * y[k];
                v += h * x[j] * dy[k];
            }
        aa += u * u;
        ab += u * v;
        bb += v * v;
        ar += u * f;
        br += v * f;
    }
    const double det = aa * bb - ab * ab;
    if (det > 1e-12 * (aa + bb) * (aa + bb)) {
        a -= (bb * ar - ab * br) / det;
        b -= (aa * br - ab * ar) / det;
    }
}

// Gauss-Newton steps on the merged equations with one outer angle held (the
// first one, a, if hold_first, else the second one, b): the hidden angle t and
// the other outer angle are corrected. At a multiple root the hidden angle and
// the angle read from the kernel are not accurate, and a target can be
// degenerate without being exactly of the kind "one angle fixed, the other
// free": the other joints then cannot be completed from the uncorrected
// angles. The angles are changed only if the steps settle; false otherwise,
// or if the two unknowns are not determined at the held angle.
static bool correct_held(const Work& w, bool hold_first, double& a, double& t, double& b) {
    double p = a, h = t, q = b, last = 1.;
    for (int it = 0; it < 6 && last > 1.e-14; ++it) {
        const double x[3] = {1, std::cos(p), std::sin(p)}, dx[3] = {0, -x[2], x[1]};
        const double m[3] = {1, std::cos(h), std::sin(h)}, dm[3] = {0, -m[2], m[1]};
        const double y[3] = {1, std::cos(q), std::sin(q)}, dy[3] = {0, -y[2], y[1]};
        double uu = 0, uv = 0, vv = 0, ur = 0, vr = 0;
        for (int i = 0; i < w.n; i++) {
            double f = 0, u = 0, v = 0;                                    // an equation and its derivatives by t and by the other angle
            for (int j = 0; j < 3; j++)
                for (int l = 0; l < 3; l++)
                    for (int k = 0; k < 3; k++) {
                        const double r = w.R[27 * i + 9 * j + 3 * l + k];
                        f += r * x[j] * m[l] * y[k];
                        u += r * x[j] * dm[l] * y[k];
                        v += r * (hold_first ? x[j] * m[l] * dy[k] : dx[j] * m[l] * y[k]);
                    }
            uu += u * u; uv += u * v; vv += v * v; ur += u * f; vr += v * f;
        }
        const double det = uu * vv - uv * uv;
        if (!(det > 1.e-12 * (uu + vv) * (uu + vv))) return false;
        const double dt = (vv * ur - uv * vr) / det, dother = (uu * vr - uv * ur) / det;
        last = std::max(std::abs(dt), std::abs(dother));
        if (!(last < 1.e-2)) return false;                                 // the angles of the kernel are close to the solution
        h -= dt;
        (hold_first ? q : p) -= dother;
    }
    if (last > 1.e-10) return false;
    a = p; t = h; b = q;
    return true;
}

// At rank one, all 2x2 minors of H(t) vanish. Correct the hidden
// angle once using minors through the largest pivot, before taking a
// square root of the discriminant near a tangent intersection.
inline void correct_one(const Work& wk, int col, double& t, double* row) {
    const double c = std::cos(t), s = std::sin(t);
    auto coeff = [&](int i, int j) { return wk.R + 27 * i + 9 * (j / 3) + (j % 3); };
    auto h = [&](int i, int j) {
        auto a = coeff(i, j);
        return a[0] + c * a[3] + s * a[6];
    };
    auto dh = [&](int i, int j) {
        auto a = coeff(i, j);
        return c * a[6] - s * a[3];
    };
    int k = 0;
    for (int i = 1; i < wk.n; ++i)
        if (std::abs(h(i, col)) > std::abs(h(k, col))) k = i;
    const double p = h(k, col), dp = dh(k, col);
    double rr = 0, dr = 0, dd = 0;
    for (int i = 0; i < wk.n; ++i)
        if (i != k) {
            const double u = h(i, col), du = dh(i, col);
            for (int j = 0; j < 9; ++j)
                if (j != col) {
                    const double r = p * h(i, j) - u * h(k, j);
                    const double d = dp * h(i, j) + p * dh(i, j) - du * h(k, j) - u * dh(k, j);
                    rr += r * r;
                    dr += r * d;
                    dd += d * d;
                }
        }
    // Require a predicted reduction of more than half the squared residual.
    if (!(dd > 0 && std::abs(dr) < 1.e-6 * dd && dr * dr > .5 * rr * dd)) return;
    const double a = t - dr / dd, ca = std::cos(a), sa = std::sin(a);
    auto new_h = [&](int j) {
        const double* v = coeff(k, j);
        return v[0] + ca * v[3] + sa * v[6];
    };
    const double pivot = new_h(col);
    if (!(std::abs(pivot) > .5 * std::abs(p))) return;
    t = a;
    for (int j = 0; j < 9; ++j) row[j] = new_h(j) / pivot;
}

struct Collector {
    const Robot& robot;
    const double* target;
    std::vector<Q> seeds;

    Collector(const Robot& rb, const double* T) : robot(rb), target(T) {}

    void add(Q q) {
        if (!refine(robot, target, q.data())) return;
        for (const auto& old : seeds) {
            double d2 = 0.;
            for (int j = 0; j < 6; ++j) {
                const double d = wrap(q[j] - old[j]);
                d2 += d * d;
            }
            if (d2 < 1.e-16) return;
        }
        seeds.push_back(q);
    }

    void lift(const Chain& ch, const Work& wk, double a, double t, double b) {
        double local[12];
        bool cont = false;
        const int n = complete(ch, wk.W, a, t, b, local, 0, &cont);
        if (n == 2) {
            // A second tangency may occur in the two remaining q2 roots.
            // Test their circular midpoint only when indistinguishable at
            // the square-root scale of floating-point roundoff.
            Q mid;
            double span = 0.;
            for (int j = 0; j < 6; ++j) {
                double d = wrap(local[6 + j] - local[j]);
                span = std::max(span, std::abs(d));
                mid[(j + ch.k) % 6] = wrap(local[j] + .5 * d);
            }
            if (span < 1.e-6) add(mid);
        }
        for (int i = 0; i < n; ++i) {
            Q q;
            for (int j = 0; j < 6; ++j) q[(j + ch.k) % 6] = wrap(local[6 * i + j]);
            add(q);
        }
    }

    // H is already pivoted. Entries below its diagonal are stale. Undo the
    // column permutation and keep only independent, normalized equations.
    void low(const Chain& chain, const Work& wk, double t, int rank, const double* H, const int* cp) {
        if (rank < 1 || rank > 6) return;
        double row[6][9] = {};
        for (int i = 0; i < rank; ++i)
            for (int j = i; j < 9; ++j) row[i][cp[j]] = H[9 * i + j] / H[9 * i + i];

        if (rank == 1) {
            correct_one(wk, cp[0], t, row[0]);
            // At stationary maxima of the discriminant of the remaining
            // angle, intersect its linear equation with the unit circle.
            double xs[4], ys[2];
            const int n = maxima(row[0], xs);
            for (int i = 0; i < n; ++i) {
                const double c = std::cos(xs[i]), s = std::sin(xs[i]);
                double A[1][3];
                for (int j = 0; j < 3; ++j) A[0][j] = row[0][j] + c * row[0][3 + j] + s * row[0][6 + j];
                const int m = circle_null(A, 1, ys);
                for (int j = 0; j < m; ++j) lift(chain, wk, xs[i], t, ys[j]);
            }
            return;
        }

        // Test both tensor factors for a common circular null vector. The
        // angle of the other factor is then free: a witness is made at each
        // of two general values of it, from the angles corrected with the
        // free angle held and from the uncorrected ones.
        for (bool transpose : {false, true}) {
            double A[18][3], angles[2];
            for (int i = 0; i < rank; ++i)
                for (int j = 0; j < 3; ++j)
                    for (int k = 0; k < 3; ++k) A[i * 3 + j][k] = row[i][transpose ? 3 * k + j : 3 * j + k];
            const int n = circle_null(A, rank * 3, angles);
            for (int j = 0; j < n; ++j)
                for (double free : FREE_ANGLE) {
                    double a = transpose ? angles[j] : free, b = transpose ? free : angles[j], hidden = t;
                    if (correct_held(wk, !transpose, a, hidden, b)) lift(chain, wk, a, hidden, b);
                    lift(chain, wk, transpose ? angles[j] : free, t, transpose ? free : angles[j]);
                }
        }
    }

    // When the hidden angle can vary along a component, its pencil may be
    // singular at every angle. Try the phase of the first harmonic of
    // ||H(t)||_F^2 and the antipode. These two sections do not certify coverage.
    void sections(const Chain& ch, const Work& wk) {
        double x = 0., y = 0.;
        for (int i = 0; i < wk.n; ++i)
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) {
                    const double* v = wk.R + 27 * i + 9 * a + b;
                    x += v[0] * v[3];
                    y += v[0] * v[6];
                }
        const double phase = std::atan2(y, x);
        for (double t : {phase, phase + PI}) {
            bool cont = false;
            double a[MAXSOL], b[MAXSOL];
            const int n = roots_q3q5(robot, wk, t, a, b, &cont);
            for (int i = 0; i < n; ++i) {
                correct_pair(wk, t, a[i], b[i]);
                lift(ch, wk, a[i], t, b[i]);
            }
        }
    }
};
} // namespace curve_entries
