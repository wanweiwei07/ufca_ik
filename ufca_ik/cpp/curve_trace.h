// Included inside ufca_ik.cpp's anonymous namespace. All joints live on S^1.
// This is a numerical test for closed one-dimensional solution components.
// A failed continuation cannot exclude the existence of such a component.
namespace curve_trace {
using Q = std::array<double, 6>;
using Matrix = std::array<Q, 6>;
struct Result {
    std::vector<Q> points, unresolved;
    std::vector<std::vector<Q>> curves;
};

inline double dot(const Q& x, const Q& y) {
    double a = 0.;
    for (int i = 0; i < 6; ++i) a += x[i] * y[i];
    return a;
}
inline double sq(const Q& x) { return dot(x, x); }
inline Q add(Q q, double h, const Q& v) {
    for (int i = 0; i < 6; ++i) q[i] += h * v[i];
    return q;
}
inline Q delta(Q q, const Q& base) {
    for (int i = 0; i < 6; ++i) {
        double d = q[i] - base[i];
        q[i] = std::abs(d) > PI ? wrap(d) : d;
    }
    return q;
}
inline Q principal(Q q) {
    for (double& x : q) if (std::abs(x) > PI) x = wrap(x);
    return q;
}
inline void cross_add(double* out, const double* a, const double* b) {
    out[0] += a[1] * b[2] - a[2] * b[1];
    out[1] += a[2] * b[0] - a[0] * b[2];
    out[2] += a[0] * b[1] - a[1] * b[0];
}

struct System {
    Matrix J;
    Q error;
    double residual;

    // Geometric Jacobian at the tool point, in the original base frame.
    // The skew part of the rotation error is used only in local corrections.
    // Every acceptance test checks the original twelve FK entries.
    void evaluate(const Robot& rb, const double* T, const Q& q) {
        double M[16], tmp[16], origins[6][3], axes[6][3];
        std::memcpy(M, rb.B, sizeof M);
        for (int j = 0; j < 6; ++j) {
            for (int i = 0; i < 3; ++i) {
                axes[j][i] = M[4*i+2];
                origins[j][i] = M[4*i+3];
            }
            rz_left(std::cos(q[j]), std::sin(q[j]), rb.F[j], tmp);
            mul44(M, tmp, M);
        }
        residual = 0.;
        for (int i = 0; i < 12; ++i) {
            double diff = std::abs(T[i] - M[i]);
            if (!std::isfinite(diff)) { residual = 1e300; return; }
            residual = std::max(residual, diff);
        }
        for (int j = 0; j < 6; ++j) {
            double r[3], v[3] = {};
            for (int i = 0; i < 3; ++i) r[i] = M[4*i+3] - origins[j][i];
            cross_add(v, axes[j], r);
            for (int i = 0; i < 3; ++i) {
                J[i][j] = v[i];
                J[i+3][j] = axes[j][i];
            }
        }
        for (int i = 0; i < 3; ++i) {
            int a = 4*((i+1)%3), b = 4*((i+2)%3);
            double e = 0.;
            for (int j = 0; j < 3; ++j) e += T[b+j]*M[a+j] - T[a+j]*M[b+j];
            error[i] = T[4*i+3] - M[4*i+3];
            error[i+3] = .5*e;
        }
    }
};

// Complete pivoting on J itself. Squaring the condition number via J^T J
// would conceal small singular values near a wrist alignment.
inline int kernel(Matrix A, Matrix& basis, double tol) {
    int perm[6] = {0,1,2,3,4,5};
    int r = 0;
    for (; r < 6; ++r) {
        int i0 = r, j0 = r;
        double pivot = 0.;
        for (int i = r; i < 6; ++i) for (int j = r; j < 6; ++j) {
            double v = std::abs(A[i][j]);
            if (v > pivot) { pivot = v; i0 = i; j0 = j; }
        }
        if (!r) tol *= pivot;
        if (pivot <= tol) break;
        if (i0 != r) std::swap(A[r], A[i0]);
        if (j0 != r) {
            for (Q& row : A) std::swap(row[r], row[j0]);
            std::swap(perm[r], perm[j0]);
        }
        for (int i = r+1; i < 6; ++i) {
            double f = A[i][r] / A[r][r];
            for (int j = r+1; j < 6; ++j) A[i][j] -= f*A[r][j];
        }
    }
    for (int k = r; k < 6; ++k) {
        Q v{};
        v[perm[k]] = 1.;
        for (int i = r-1; i >= 0; --i) {
            double s = A[i][k];
            for (int j = i+1; j < r; ++j) s += A[i][j]*v[perm[j]];
            v[perm[i]] = -s/A[i][i];
        }
        for (int j = 0; j < k-r; ++j) v = add(v, -dot(v, basis[j]), basis[j]);
        basis[k-r] = add(Q{}, 1./std::sqrt(sq(v)), v);
    }
    return r;
}

// DJ(q)[v] v. The first and last triples are tip and angular velocities.
inline Q acceleration(const Matrix& J, const Q& v) {
    Q a{}, sum{};
    for (int j = 0; j < 6; ++j) {
        Q z;
        for (int i = 0; i < 6; ++i) z[i] = J[i][j]*v[j];
        cross_add(a.data(), sum.data()+3, z.data());
        cross_add(a.data(), sum.data(), z.data()+3);
        cross_add(a.data()+3, sum.data()+3, z.data()+3);
        sum = add(sum, 1., z);
    }
    cross_add(a.data(), sum.data()+3, sum.data());
    return a;
}

// On a differentiable family every null velocity v must satisfy
// L^T DJ[v]v = 0 for a basis L of ker(J^T). A single definite quadratic
// combination suffices to rule out all such velocities at this point.
inline bool blocked(const Matrix& J, const Matrix& N, int r) {
    Matrix JT, L;
    for (int i = 0; i < 6; ++i) for (int j = 0; j < 6; ++j) JT[i][j] = J[j][i];
    if (kernel(JT, L, 1e-10) != r) return false;
    int d = 6-r;
    Q a[6], sum{}, left{};
    for (int i = 0; i < d; ++i) {
        a[i] = acceleration(J, N[i]);
        sum = add(sum, 1., a[i]);
    }
    for (int i = 0; i < d; ++i) left = add(left, dot(sum,L[i]), L[i]);
    double size = std::sqrt(sq(left));
    if (!(size > 1e-6)) return false;
    left = add(Q{}, 1./size, left);
    Matrix C{};
    for (int i = 0; i < d; ++i) for (int j = 0; j <= i; ++j) {
        double x;
        if (i == j) x = dot(left,a[i]) - 1e-6;
        else {
            Q mixed = acceleration(J, add(N[i], 1., N[j]));
            x = .5*(dot(left,mixed) - dot(left,a[i]) - dot(left,a[j]));
        }
        for (int k = 0; k < j; ++k) x -= C[i][k]*C[j][k];
        if (i == j) {
            if (!(x > 0.)) return false;
            C[i][i] = std::sqrt(x);
        } else C[i][j] = x/C[j][j];
    }
    return true;
}

// Intersect the solution with a transverse plane. Work in one local lift
// of the torus until correction finishes; no wrapping within a Newton step.
inline bool correct(const Robot& rb, const double* T, Q& q, const Q& p, const Q& normal,
                    System& sys, double tol = 1e-13) {
    for (int it = 0; it < 9; ++it) {
        sys.evaluate(rb,T,q);
        double gap = dot(add(p,-1.,q),normal);
        if (sys.residual < tol && std::abs(gap) < 1e-12) return true;
        if (sys.residual > .5 || it == 8) return false;
        double A[12][6] = {}, b[12] = {};
        for (int i = 0; i < 6; ++i) {
            std::copy_n(sys.J[i].data(), 6, A[i]);
            b[i] = sys.error[i];
        }
        std::copy_n(normal.data(), 6, A[6]);
        b[6] = gap;
        Q dq;
        if (!qr_step(A,b,dq.data()) || sq(dq) > .15*.15) return false;
        q = add(q,1.,dq);
    }
    return false;
}

// Recheck widely separated poses at roundoff precision. At the ordinary
// corrector tolerance an ill-conditioned isolated root can look like a
// curve over a full turn. At difficult poses a single pivot is inconclusive,
// so require consistent evidence from several sections of the orbit.
inline bool verify(const Robot& rb, const double* T, const std::vector<Q>& path) {
    constexpr int samples = 8;
    constexpr double eps = std::numeric_limits<double>::epsilon();
    double scale = std::max({1.,std::abs(T[3]),std::abs(T[7]),std::abs(T[11])});
    int good = 0;
    for (int i = 0; i < samples; ++i) {
        size_t j = (2*i+1)*path.size()/(2*samples);
        Q tangent = delta(path[(j+1)%path.size()],path[(j+path.size()-1)%path.size()]);
        double len = std::sqrt(sq(tangent));
        if (!(len > 0.)) continue;
        tangent = add(Q{},1./len,tangent);
        Q x = path[j];
        System sys;
        Matrix N;
        if (correct(rb,T,x,path[j],tangent,sys,12.*eps*scale) &&
            kernel(sys.J,N,64.*eps) == 5) ++good;
        if (i+1-good > 2) return false;
    }
    return good >= 6;
}

inline int max_steps(double step) {
    return static_cast<int>(std::min(200000.,std::max(2048.,128./step)));
}

inline bool trace(const Robot& rb, const double* T, const Q& start, const Q& first,
                  double step, std::vector<Q>& path) {
    Q q = start, t = first;
    path.reserve(180);
    path.push_back(q);
    const int limit = max_steps(step);
    for (int it = 0; it < limit; ++it) {
        Q z, next;
        double h = step;
        bool accepted = false;
        for (int retry = 0; retry < 21; ++retry, h *= .5) {
            Q p = add(q,h,t);
            z = p;
            System sys;
            if (!correct(rb,T,z,p,t,sys) || sq(add(z,-1.,p)) > .04*h*h) continue;
            Matrix N;
            if (kernel(sys.J,N,1e-8) != 5) continue;
            double cosine = dot(N[0],t);
            if (std::abs(cosine) < .95) continue;
            next = cosine < 0. ? add(Q{},-1.,N[0]) : N[0];
            accepted = true;
            break;
        }
        if (!accepted) return false;
        // A crossing of the *initial* section in the original direction.
        // Independently solve the section again before accepting closure.
        if (path.size() > 10 && dot(first,next) > .9) {
            Q from = delta(q,start), to = delta(z,start);
            double a = dot(from,first), b = dot(to,first);
            if (a <= 0. && b > 0. && std::max(sq(from),sq(to)) < 2.25*h*h) {
                Q x = add(add(start,1.,from),-a,first);
                System sys;
                if (correct(rb,T,x,start,first,sys) && sq(add(x,-1.,start)) < 1e-16)
                    return verify(rb,T,path);
            }
        }
        t = next;
        q = principal(z);
        path.push_back(q);
    }
    return false;
}

// Only suppress a nearby seed after a whole loop was accepted. Require a
// matching local intersection too, since different branches can be close.
inline bool covered(const Robot& rb, const double* T, const Q& q,
                    const std::vector<std::vector<Q>>& curves, double step) {
    for (const auto& c : curves) {
        size_t j = 0;
        double best = 1e300;
        for (size_t i = 0; i < c.size(); ++i) {
            double dist = sq(delta(c[i],q));
            if (dist < best) { best = dist; j = i; }
        }
        if (best < 1e-18) return true;
        if (best > step*step) continue;
        Q dir = delta(c[(j+1)%c.size()], c[(j+c.size()-1)%c.size()]);
        double len = std::sqrt(sq(dir));
        if (!(len > 0.)) continue;
        dir = add(Q{},1./len,dir);
        Q x = add(q,1.,delta(c[j],q));
        x = add(x,-dot(add(x,-1.,q),dir),dir);
        System sys;
        if (correct(rb,T,x,q,dir,sys) && sq(add(x,-1.,q)) < 1e-14) return true;
    }
    return false;
}

inline bool contains(const std::vector<Q>& rows, const Q& q) {
    for (const auto& p : rows) if (sq(delta(p,q)) < 1e-10) return true;
    return false;
}

inline Result run(const Robot& rb, const double* T, const std::vector<Q>& points,
                  const std::vector<Q>& seeds, double step) {
    Result result;
    // Keep the fast deterministic IK list intact until a witness has been
    // classified. An unresolved seed must not suppress other attempts.
    std::vector<Q> pending, isolated;
    auto examine = [&](const Q& raw) {
        Q q = principal(raw);
        if (covered(rb,T,q,result.curves,step)) return;
        System sys;
        sys.evaluate(rb,T,q);
        if (!(sys.residual < 1e-12)) return;
        Matrix N;
        int r = kernel(sys.J,N,1e-10);
        if (r == 6) return;
        if (blocked(sys.J,N,r)) {
            if (!contains(points,q) && !contains(isolated,q)) isolated.push_back(q);
            return;
        }
        std::vector<Q> path;
        if (r == 5) {
            bool closed = trace(rb,T,q,N[0],step,path);
            // A narrow turn can send a predictor to a neighbouring arc.
            // If the trace exhausted its budget, try the other direction
            // once at half the step. Failed paths never enter the result.
            if (!closed && path.size() > static_cast<size_t>(max_steps(step))) {
                path.clear();
                closed = trace(rb,T,q,add(Q{},-1.,N[0]),step*.5,path);
            }
            if (closed) {
                result.curves.push_back(std::move(path));
                return;
            }
        }
        // The loose entry test deliberately admits ill-conditioned regular
        // points. Recheck a failed witness against roundoff before moving
        // an existing isolated solution to the unresolved list.
        constexpr double noise = 64. * std::numeric_limits<double>::epsilon();
        if (kernel(sys.J,N,noise) < 6) pending.push_back(q);
    };
    for (const Q& seed : seeds) examine(seed);
    for (const Q& p : points) {
        if (!contains(seeds,p) && near_singular(rb,p.data())) examine(p);
    }
    for (const Q& p : pending) {
        if (!covered(rb,T,p,result.curves,step) && !contains(result.unresolved,p))
            result.unresolved.push_back(p);
    }
    for (const Q& p : points) {
        if (!covered(rb,T,p,result.curves,step) && !contains(result.unresolved,p))
            result.points.push_back(p);
    }
    for (const Q& p : isolated) {
        if (!covered(rb,T,p,result.curves,step) && !contains(result.points,p))
            result.points.push_back(p);
    }
    return result;
}
} // namespace curve_trace

