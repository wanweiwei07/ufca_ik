// Sufficient upper bound on sigma_min over the entire inverse image.
// z,u,v,n,e,f denote the six joint directions. All signs are allowed.
// Project displacement onto a force through O1-(l/3)n, where l is the
// fourth-axis component of the two displacements associated with n,e.
namespace near_bound {
inline bool wrench(const Robot& rb, const double* T) {
    const auto& L=rb.F;
    // Cheap necessary tests for making the following bound useful.
    if (!(std::abs(L[2][11])>.01 || xy(col(L[2],3))>.01)) return false;
    const double l=dot(col(L[2],3),col(L[2],2)), h=dot(col(L[3],3),col(L[3],2));
    const double a=norm(col(L[1],3)), b=std::abs(l), c=std::abs(h);
    if (!(a>.05 && b>.05 && c>.01)) return false;
    double H[16]; mul44(T,rb.Fi[5],H);
    const Vec o=col(rb.B,3), z=col(rb.B,2), f=col(H,2), P=add(col(H,3),o,-1);
    const double pf=dot(P,f), pp=std::abs(pf);
    if (!(pp>a+b-.002 && norm(o)<2 && norm(P)<2 && rigid_links(rb))) return false;

    // W=R+l*n, with R the 2->3 displacement of length a. Replace e
    // by the unit e' perpendicular to f and absorb all errors into err.
    // P=W+h*e'+residual. Axis f from T differs from the FK axis by <= pad.
    const double pad=4e-11;
    const double ab=norm(col(L[0],3))+pad;
    const double cd=norm(add(col(L[2],3),col(L[2],2),-l))+pad;
    const double de=norm(add(col(L[3],3),col(L[3],2),-h))+pad;
    const double ef=norm(col(L[4],3))+pad;
    const double eerr=1.415*(std::abs(L[4][10])+pad);
    const double err=ab+cd+de+ef+c*eerr+pad;
    const double lo=pp-err, hi=pp+err;
    const double gap=a+b-lo;
    if (!(gap>=0 && gap<.002 && lo>.1)) return false;
    const double tilt=std::sqrt(2*gap/b)+pad; // n close to +/- f
    const double un=xy(col(L[1],2))+std::abs(L[2][10])+pad;
    const double en=std::abs(L[3][10])+eerr+pad;
    const double uz=std::abs(L[0][10])+pad;
    const double uw=std::abs(L[1][11])+b*un+pad;

    // Write Y=|n x W|, K=|W x f|, s=|W|.
    // Y^2=F(s^2), F(t)=t-((t+b^2-a^2)/(2b))^2.
    // F is concave. Its tangent at lo^2 majorizes it for all s.
    auto F=[&](double t) { double u=(t+b*b-a*a)/(2*b); return t-u*u; };
    const double slope=(lo*lo-a*a-b*b)/(2*b*b)-pad;
    const double y02=F(lo*lo)+pad, y0=std::sqrt(std::max(0.,y02));
    if (!(slope>0 && y02>=0)) return false;
    // Z=|z.(n x W)|. The part of n x W perpendicular to u has norm
    // <= |u.n|*s + |u.W|, and its parallel part costs at most uz*Y.
    const double Z=uz*y0+un*(a+b)+uw+pad;
    // Test J^T on (W, (o-l*n/3) x W). The six residuals without
    // errors are bounded by (0,b*Y/3,2b*Y/3,0,b*Y/3,c*K).
    // Add the residual errors by triangle inequality, divided by s.
    const double smax=a+b+pad;
    const double E=b*Z/3+smax*(5*ab+3*cd+2*de+ef)+b*tilt*y0/3+pad;
    const double target=NEAR_SIGMA*.999*lo-E, coef=2*b*b/3;
    if (!(target>0 && slope*coef>c*c+pad)) return false;
    const double rem=coef*y02-target*target+pad;
    if (rem<0) return true;

    // If a normal solution exists, then K <= Kmax by the previous line.
    // This implies Y >= ymin. Use the scalar triple product constraint
    // to rule out this last region even when the directional gap alone
    // would be insufficient.
    const double kmax=std::sqrt(rem/(slope*coef-c*c))+pad;
    const double ym2=F(hi*hi+kmax*kmax)-pad;
    if (!(ym2>0)) return false;
    const double ym=std::sqrt(ym2);
    const Vec v=add(P,f,-pf);
    const double V=norm(v), k=kmax+err+pad;
    if (!(V>.01 && k<V)) return false;
    const double R=std::sqrt(V*V-k*k);
    if (!(R>c+pad && c>y0+en*smax+err)) return false;
    const double zv=std::abs(dot(z,v))/V;
    const double zw=std::abs(z.x*(f.y*v.z-f.z*v.y)+z.y*(f.z*v.x-f.x*v.z)+z.z*(f.x*v.y-f.y*v.x))/V;
    const double D=cross_norm(z,f)+tilt+pad;
    // For j=|P.(f x e')|<=k, r=|P.e'|=sqrt(V^2-j^2)>=c.
    // h and P.e' must have the same sign. Project e' onto the orthogonal
    // basis n, W_perp/Y, (n x W)/Y. This gives
    // Y*|e'.z| <= Z + en*Y + D*(r-c+err+en*smax).
    // Also V*|e'.z| >= zv*r-zw*j.
    const double A=V*D-ym*zv, B=ym*zw;
    const double tol=Z+en*y0+D*(err+en*smax)+pad;
    if (!(A>=0)) return false;
    const double maxval=B*R>A*k ? A*R+B*k : V*std::sqrt(A*A+B*B);
    return V*(D*c-tol)>maxval+pad;
}
} // namespace near_bound
