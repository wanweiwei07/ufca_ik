// A sufficient bound on the distance of opposite spatial twists A,D.
// z=A, u=B, n=D, e=E, f=F.  _h denotes projection normal to z.
// All link lengths and dot products below are in arm units.
namespace near_bound {
inline bool rigid_links(const Robot& rb) {
    for (int i=-1; i<6; i++) {
        const auto M = i<0 ? rb.B : rb.F[i];
        for (int j=0;j<3;j++) for(int k=0;k<=j;k++)
            if (!(std::abs(dot(col(M,j),col(M,k))-(j==k))<1e-14)) return false;
        if (M[12]!=0 || M[13]!=0 || M[14]!=0 || M[15]!=1) return false;
    }
    return true;
}
inline bool opposite(const Robot& rb, const double* T) {
    // P = t_F - t_A - k*f = R + l*n + h*e + error.
    // R is the B->C translation; the residual includes all other offsets.
    const auto& L = rb.F;
    if (std::abs(L[0][10]) > .1 || xy(col(L[1],2)) > .1 || std::abs(L[2][10]) > .1) return false;
    double H[16];
    mul44(T,rb.Fi[5],H);
    const Vec a0 = col(rb.B,3), z = col(rb.B,2), f = col(H,2);
    const double tilt = cross_norm(f,z);
    if (!(tilt < .01 && norm(a0) < 2. && norm(col(H,3)) < 4.)) return false;
    // Require rigid links. Rigid targets have been projected in unit_target.
    if (!rigid_links(rb)) return false;
    const double pad=4e-11; // FK acceptance 1e-12 plus accumulated roundoff.
    const double k=dot(col(L[4],3),col(L[4],2));
    const double h=xy(col(L[3],2))>.1 ? (L[3][3]*L[3][2]+L[3][7]*L[3][6])/
                            (L[3][2]*L[3][2]+L[3][6]*L[3][6]) : 0;
    const double l=L[3][11]-h*L[3][10], b=std::abs(l), c=std::abs(h), a=norm(col(L[1],3));
    if (!(a>.01 && b>.01 && b<2 && c>.01 && c<2)) return false;
    const Vec p=add(add(col(H,3),a0,-1),f,-k);
    const double ph=cross_norm(p,z), pz=std::abs(dot(p,z));
    const double de=std::abs(L[3][10])+pad, ez=std::abs(L[4][10])+tilt+pad;
    const double end=xy(add(col(L[3],3),col(L[3],2),-h))+norm(add(col(L[4],3),col(L[4],2),-k))+pad;
    const double err=end+norm(col(L[0],3))+norm(col(L[2],3))+pad;
    if (!(err<a && ez<.1)) return false;
    // W = P - h*e, x = |W_h|, y = |W.z|, d = |n_h|. The projection
    // of u onto z-perp, normalized, is nearly orthogonal to both W_h,n_h.
    const double ylo=pz-c*ez-pad, yhi=pz+c*ez+pad, xmax=ph+c+pad;
    if (!(ylo>.001)) return false;
    const double uz=std::abs(L[0][10])+pad;
    const double nu=std::abs(L[2][10])+xy(col(L[1],2))+pad;
    const double scale=1/std::sqrt(1-uz*uz);
    const double alpha=scale*(nu+uz), beta=scale*(std::abs(L[1][11])+b*nu+err+uz*yhi);
    // Thus |det(n_h,W_h)| <= alpha*x + beta*d, and |n_h.e_h| <= de + ez.
    // Use 2h W_h.e_h = |P_h|^2 - x^2 - h^2 |e_h|^2.
    // d*x^2 <= A*x + B*d, hence d*x <= A + sqrt(B)*d.
    const double A=2*c*(de+ez+alpha)+pad;
    const double B=std::sqrt(std::max(0.,ph*ph-c*c*(1-ez*ez)+2*c*beta+pad));
    // a-err <= |W-l*n| <= a+err implies
    // b*yhi*d^2 <= x^2 + (b+yhi)^2 -(a-err)^2 + 2*b*d*x.
    // Bound the product d*x and solve a quadratic in d^2.
    const double lo=(a-err)*(a-err), hi=(a+err)*(a+err);
    // Since e.f is known, c |e.z| <= (|p_H.f_H|+c|e.f|+x sin(z,f))/|z.f|.
    // Insert this after the original direction bound. Keep both upper bounds.
    const double fz=std::abs(dot(f,z))-pad;
    if (!(fz>.98)) return false;
    const double a0z=(std::abs(dot(p,f)-dot(p,z)*dot(f,z))+c*std::abs(L[4][10])+pad)/fz;
    const double slope=(tilt+pad)/fz;
    const double A0=2*(c*(de+alpha)+a0z)+pad;
    double d=1, x=xmax, prod=xmax+pad;
    for(int i=0;i<16;++i) {
        // All tightened bounds apply to any remaining solution, independently of its branch.
        const double cz=std::min(c*ez,a0z+slope*x+pad);
        const double yu=std::min(yhi,pz+cz+pad), yl=std::max(ylo,pz-cz-pad);
        prod=std::min({prod,A+B*d,A0+2*slope*x+B*d,d*x+pad});
        const double by2=b*yu;
        const double C=std::max(0.,(b+yu)*(b+yu)-lo+2*b*prod+pad);
        d=std::min(d,std::sqrt((C+std::sqrt(C*C+4*by2*prod*prod))/(2*by2))+pad);
        if (!(lo>xmax*xmax+yu*yu+b*b+2*b*prod+pad)) continue;
        // The axial components of W and l*n must point in opposite directions.
        const double ct=std::sqrt(std::max(0.,1-d*d)), diff=d*std::sqrt(2/(1+ct));
        x=std::min(x,std::sqrt(std::max(0.,hi-yl*yl-b*b-2*b*yl*ct+2*b*prod+pad))+pad);
        const double m=norm(a0)*diff+x+yu*d+end+pad;
        if (m*m+diff*diff < 1.99*NEAR_SIGMA*NEAR_SIGMA) return true;
    }
    // Split by the unknown tilt of the fourth axis. Both regions must pass.
    // Use a difference of axes 1 and 4 for small tilts, a combination of
    // 1,6,2,3 elsewhere. Each coefficient vector has norm >= sqrt(2).
    const double split=NEAR_SIGMA*.5;
    if (!(d>split && d<.01 && alpha<split && 2*slope<split)) return false;
    const double cz=std::min(c*ez,a0z+slope*x+pad);
    const double yu=pz+cz+pad, yl=pz-cz-pad;
    if (!(lo>xmax*xmax+yu*yu+b*b+2*b*prod+pad)) return false;
    // For d_actual <= split, use x^2 <= hi-(yl+b)^2
    // + 2*b*yl*(1-sqrt(1-split^2)) + 2*b*split*x.
    const double cs=std::sqrt(1-split*split);
    const double xs=std::min(x,b*split+std::sqrt(std::max(0.,
            hi-yl*yl-b*b-2*b*yl*cs+b*b*split*split+pad))+pad);
    const double ds=split*std::sqrt(2/(1+cs));
    const double ms=norm(a0)*ds+xs+yu*split+end+pad;
    if (!(ms*ms+ds*ds<1.99*NEAR_SIGMA*NEAR_SIGMA)) return false;

    // For d_actual >= split, (1-2*slope/split) x^2 <= A0*x/split+B^2.
    const double coef=1-2*slope/split, lin=A0/split;
    const double xl=std::min(x,(lin+std::sqrt(lin*lin+4*coef*B*B))/(2*coef)+pad);
    const double czl=std::min(cz,a0z+slope*xl+pad);
    // U is the normalized horizontal projection of u. Since |n_H.U|<=alpha
    // and |n_H.e_H|<=de+|e.z|, bound the component of p_H perpendicular to U.
    const double side=xl+(c*(de+alpha)+czl)/std::sqrt(split*split-alpha*alpha)+pad;
    const double rh=xl+b*d+err+pad, rz=yl+b*std::sqrt(1-d*d)-err-pad;
    if (!(rz>0)) return false;
    // Subtract a multiple of the difference of twists 3 and 2 to cancel
    // the component along z x U in p x z. R is the link from 2 to 3.
    const double coeff=ph*scale/rz+pad;
    const double df=norm(add(f,z,dot(f,z)>0?-1:1))+pad;
    const double dv=norm(add(col(L[1],2),Vec{0,0,1},L[1][10]>0?-1:1))+pad;
    const double w=df+coeff*dv+pad;
    const double mom=side+(norm(a0)+norm(p))*df+
                      coeff*(rh+(norm(a0)+norm(col(L[0],3))+a)*dv)+pad;
    return w*w+mom*mom < 1.99*NEAR_SIGMA*NEAR_SIGMA;
}
} // namespace near_bound

namespace near_bound {
// Project the first four displacements onto the known direction of axis 6.
// Near maximal reach the total directional deficit bounds *every* partial sum.
// Bound the distance between two Jacobian columns, up to a sign.
inline bool axial_reach(const Robot& rb, const double* T) {
    const auto& L=rb.F;
    double H[16]; mul44(T,rb.Fi[5],H);
    const Vec f=col(H,2), origin=col(rb.B,3);
    double a[4], total=0;
    for(int i=0;i<4;++i) { a[i]=norm(col(L[i],3)); total+=a[i]; }
    // The fifth displacement has a fixed projection on axis 6.
    const double projection=dot(add(col(H,3),origin,-1),f)-dot(col(L[4],3),col(L[4],2));
    // Generous allowance for the accepted FK residual and rigid-link roundoff.
    const double pad=1.e-10;
    const double gap=total-std::abs(projection)+pad;
    if (!(gap>=0 && gap<NEAR_SIGMA*NEAR_SIGMA && norm(origin)<2 &&
          norm(col(H,3))<4 && rigid_links(rb))) return false;
    const Vec z=col(rb.B,2);
    const double tilt=norm(add(z,f,dot(z,f)>0?-1:1))+pad;
    if (!(tilt<1.42*NEAR_SIGMA)) return false;
    double prefix=a[0];
    for (int i=1;i<4;prefix+=a[i++]) {
        if (!(a[i]>pad)) continue;
        const Vec t=col(L[i],3);
        // After choosing signs, ||axis_i - f|| <= chord(axis_i,t_i)
        // + chord(t_i,f), with t_i normalized in the latter expression.
        const double dz=std::abs(t.z)-a[i];
        const double dir=std::sqrt(t.x*t.x+t.y*t.y+dz*dz)/a[i]+std::sqrt(2*gap/a[i])+pad;
        const double w=tilt+dir;
        if (!(w<1.42*NEAR_SIGMA)) continue;
        // The prefix displacement has transverse norm <= sqrt(2*prefix*gap).
        const double moment=norm(origin)*w+prefix*dir+std::sqrt(2*prefix*gap)+pad;
        if (moment*moment+w*w<1.99*NEAR_SIGMA*NEAR_SIGMA) return true;
    }
    return false;
}
} // namespace near_bound
