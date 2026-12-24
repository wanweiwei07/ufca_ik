// A fixed point attached to the tool at the current joint-6 value can
// only touch a reach sphere near the minimum of its last-joint circle.
// This bounds all six derivatives without inverting a projected polynomial.
namespace near_bound {
inline bool orbit(const Robot& rb,const double* T,double* diag=nullptr) {
    const auto& l=rb.F;
    // Decompose each offset into two axis components plus a residual.
    // A large residual only weakens the reach bound. Never snap geometry.
    double s[5],t[5],res=0.;
    const Vec Z{0,0,1};
    const double sign=l[1][10]<0?-1.:1.;
    const double bc=norm(add(col(l[1],2),Z,-sign));

    for(int i:{0,2,3,4}){
        const Vec z=col(l[i],2),p=col(l[i],3);
        const double den=z.x*z.x+z.y*z.y;
        if(!(den>.01))return false;
        t[i]=(z.x*p.x+z.y*p.y)/den;
        s[i]=p.z-t[i]*z.z;
        if(!(std::abs(s[i])<1. && std::abs(t[i])<1.))return false;
        res+=norm(add(add(p,z,-t[i]),Z,-s[i]));
    }
    const double b=t[0]+l[1][11]+sign*s[2], a=xy(col(l[1],3));
    const double d=t[2]+s[3],e=t[3]+s[4],k=t[4];
    res+=std::abs(s[2])*bc;
    const double along=a+std::abs(d);
    const double radius=std::sqrt(b*b+along*along+
                            2*std::abs(b*d)*(bc+std::abs(l[2][10])))+res;
    // H=A0+s0*A, P=O6-k*F-H. Actual S=P-e*E=b*B+a*X+d*D+error.
    double end[16];mul44(T,rb.Fi[5],end);
    const Vec H=add(col(rb.B,3),col(rb.B,2),s[0]),F=col(end,2);
    const Vec P=add(add(col(end,3),H,-1.),F,-k);
    // E lies on the circle E.F=cos(phi). Compute min |P-e*E|^2.
    const double v=dot(P,F)-e*l[4][10];
    const double w=cross_norm(P,F)-std::abs(e)*xy(col(l[4],2));
    const double pad=1.e-10;
    const double m=v*v+w*w-pad;
    const double gap=radius*radius-m+pad;
    if(!(m>1.e-4 && gap>=0. && gap<1.e-6 && norm(col(rb.B,3))<2. &&
         norm(P)<3. && rb.tol<=1.e-12 && rigid_links(rb)))return false;
    // For each joint i=2..5, |S|^2 is a sinusoid of amplitude at most
    // 2 |Oi-H| |O6-kF-eE-Oi|, bounded by normalized chain lengths.
    // Its derivative squared is at most twice its amplitude times gap.
    // Joint 1 is a rotation around H. Joint 6 rotates the virtual tool
    // point around F and its circle minimum is m (up to the pad).
    const double amp=2*(1+std::abs(s[0]))*(1+std::abs(k)+std::abs(e));
    const double last=2*std::abs(e)*(norm(P)+pad);
    const double upper=gap*(4*amp+last)/(2*m);
    if(diag){diag[0]=radius;diag[1]=m;diag[2]=gap;diag[3]=upper;diag[4]=amp;diag[5]=last;}
    return upper<.99*NEAR_SIGMA*NEAR_SIGMA;
}
}
