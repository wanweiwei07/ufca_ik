// Eliminate the fourth-axis direction using its common plane with the
// 1->4 displacement and axis 1. Certify a single small arc for axis 5.
namespace near_bound {
inline Vec cross3(Vec a,Vec b) {
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
inline Vec unit3(Vec a) { return add({},a,1/norm(a)); }
inline bool plane(const Robot& rb, const double* T) {
    const auto& L=rb.F;
    if (!(std::abs(L[2][11])>.01 || xy(col(L[2],3))>.01)) return false;
    const double l=dot(col(L[2],3),col(L[2],2)), h=dot(col(L[3],3),col(L[3],2));
    const double a=norm(col(L[1],3)), b=std::abs(l), c=std::abs(h);
    if (!(a>.1 && b>.1 && c>.05)) return false;
    const double pad=2e-11;
    double H[16]; mul44(T,rb.Fi[5],H);
    const Vec o=col(rb.B,3), z=col(rb.B,2), f=col(H,2), P=add(col(H,3),o,-1);
    const double pf=dot(P,f), pz=dot(P,z), pp=norm(P);
    // e0 estimates the center of a possible cluster.
    const double sa=pz>0?a:-a, sb=pf>0?b:-b;
    const Vec base=add(add(P,z,-sa),f,-sb);
    if (!(std::abs(norm(base)-c)<.001 && std::abs(dot(base,f))<.001 &&
          norm(o)<2 && pp<1.01 && rigid_links(rb))) return false;
    const Vec e0=unit3(add({},add(base,f,-dot(base,f)),h>0?1:-1)), g=cross3(f,e0);
    const double ab=norm(col(L[0],3)), cd=norm(add(col(L[2],3),col(L[2],2),-l));
    const double de=norm(add(col(L[3],3),col(L[3],2),-h)), ef=norm(col(L[4],3));
    const double eerr=1.415*(std::abs(L[4][10])+pad);
    const double err=ab+cd+de+ef+c*eerr+pad;
    const double un=xy(col(L[1],2))+std::abs(L[2][10])+1.e-12;
    const double en=std::abs(L[3][10])+eerr+1.e-12;
    const double uz=std::abs(L[0][10])+1.e-12;
    const double uw=std::abs(L[1][11])+b*un+1.e-12;
    if (!(err<1.e-5 && un<1.e-5 && en<1.e-5 && uw<1.e-5)) return false;

    // e(t)=((1-t^2)e0+2t g)/(1+t^2). W=P-h*e, m=e x (z x W),
    // S=(W.W+b^2-a^2)/(2b). If n is parallel to m and W=R+l*n,
    // then G=S^2*m.m-(W.m)^2 vanishes. Clear (1+t^2)^4.
    const Vec e[3]={e0,add({},g,2),add({},e0,-1)}, zp=cross3(z,P);
    double d[3]={1,0,1}, w2[3], wz[3], we[3], ze[3], ep[3], s[3];
    double m2[5]={}, wm[5]={}, ss[5]={}, poly[9]={};
    for(int i=0;i<3;i++) {
        const double pe=dot(P,e[i]); ze[i]=dot(z,e[i]); ep[i]=dot(zp,e[i]);
        w2[i]=(dot(P,P)+h*h)*d[i]-2*h*pe;
        wz[i]=pz*d[i]-h*ze[i]; we[i]=pe-h*d[i];
        s[i]=(w2[i]+(b*b-a*a)*d[i])/(2*b);
    }
    for(int i=0;i<3;i++) for(int j=0;j<3;j++) {
        m2[i+j]+=w2[i]*d[j]-wz[i]*wz[j]-ep[i]*ep[j];
        wm[i+j]+=wz[i]*we[j]-w2[i]*ze[j];
        ss[i+j]+=s[i]*s[j];
    }
    for(int i=0;i<5;i++) for(int j=0;j<5;j++)
        poly[i+j]+=ss[i]*m2[j]-wm[i]*wm[j];

    const Vec W0=add(P,e0,-h), m0=cross3(e0,cross3(z,W0));
    const double M0=norm(m0), sw=norm(W0), swz=cross_norm(z,W0);
    if (!(M0>.001 && sw<1.01)) return false;
    const double smax=a+b+err;
    const double ds=err*(1+smax/b)+1e-12;
    double delta=2;
    for(int rep=0;rep<4;rep++) {
        const double dm=delta*(swz+c)+1e-13, M=std::min(smax,M0+dm);
        // |n x m| bounded by near-coplanarity plus error in e.n.
        const double Z=uz*a+un*(a+b)+uw+err+1e-12;
        const double nm=Z+(swz+c*delta)*en;
        const double eta=1.415*smax*nm;
        const double slo=std::max(0.,sw-c*delta-err);
        const double Y=std::min(a,std::sqrt(std::max(0.,a*(a+b-slo)*2*(a+b)/b))+1.e-10);
        // |W x m| <= M*|W x n| + eta. This avoids large cancellation
        // in G near a multiple real root.
        const double allowance=(2*M*(Y+err)+eta)*eta+(2*smax+ds)*ds*M*M+4e-14;
        // Subtract allowance*(1+t^2)^4 and absorb odd powers by squares.
        const double p8=poly[8]-allowance, p6=poly[6]-4*allowance, p4=poly[4]-6*allowance;
        const double p2=poly[2]-4*allowance;
        if (!(p8>0 && p2>0)) return false;
        const double c6=p6-poly[7]*poly[7]/(4*p8);
        if (!(c6>0)) return false;
        const double c4=p4-poly[5]*poly[5]/(4*c6);
        if (!(c4>0)) return false;
        const double c2=p2-poly[3]*poly[3]/(4*c4);
        if (!(c2>1e-8)) return false;
        const double linear=std::abs(poly[1]);
        const double rad=(linear+std::sqrt(linear*linear+4*c2*std::max(0.,allowance-poly[0])))/(2*c2);
        const double next=2*rad+1.e-11;
        if (!(next<delta)) return false;
        delta=next;
        const double dn=1.415*(nm+delta*(swz+c))/M0+1.e-10;
        // n has the sign matching W.n=(|W|^2+b^2-a^2)/(2*l).
        if (!(dn<.02 && sw-c*delta-err>a)) continue;
        const Vec n0=add({},m0,(dot(W0,m0)*l>0?1:-1)/M0);
        if (!(std::abs(dot(W0,n0))>dn*sw+c*delta+err)) continue;
        const double tilt=cross_norm(n0,f)+dn+pad;
        if (!(tilt<.01)) continue;
        const double df=tilt*std::sqrt(2/(1+std::sqrt(1-tilt*tilt)))+pad;
        const double rh=cross_norm(z,add(W0,n0,-l))+dn*b+c*delta+err;
        // A force through O3, perpendicular to R x u and n x e_actual.
        // Always choose a unit force. Columns 2 and 3 vanish. Column 1
        // costs at most rh+ab, column 6 at most (b+c)*df plus offsets.
        const double base_err=cd+de+ef+pad;
        if (std::sqrt((rh+ab)*(rh+ab)+(b+c)*(b+c)*df*df)+3*base_err<.999*NEAR_SIGMA) return true;
    }
    return false;
}
} // namespace near_bound
