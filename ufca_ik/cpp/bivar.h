// Independent real-root check. A real isolated zero of the two even
// equations gives a real zero of the q6 eliminant. Distinct q6 intervals
// give distinct slots. Require all eight slots, including the disjoint
// non-real disks, before using the result. Rank loss in the 2x3 even
// rows would make all three minors vanish, hence a multiple q6 zero.
namespace paired_octic {
namespace bivar {
struct Zero {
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
            r=2.1*(step+2.e-12*m);
            if(r<1.e-4 && 4.84*m*r<.49 && std::abs(q6-start)<1.e-5) return true;
            if(!(step>1.e-15))return false;
            q5+=h; q6+=k;
        }
        return false;
    }
};
inline bool first(const Split& s,double q5,double q6,double r,double& q1) {
    double c=std::cos(q6),z=std::sin(q6),x=std::cos(q5),y=std::sin(q5);
    const double p[9]={1,c,z,x,x*c,x*z,y,y*c,y*z};
    double best=0, u=0,v=0;
    for (int i=0;i<6;i++){
        double a=0,b=0;
        for(int j=0;j<9;j++){
            a+=s.odd[i][2*j]*p[j]; b+=s.odd[i][2*j+1]*p[j];
        }
        double m=a*a+b*b;
        if(m>best){best=m;u=a;v=b;}
    }
    // A nonzero odd row determines q1 modulo pi throughout the box.
    if(!(std::sqrt(best)>3*r+1.e-10))return false;
    q1=std::atan2(u,-v);return true;
}
// Recenter each non-real disk before evaluating the octic. A real shift
// of the angle is a fractional linear change of half-angle coordinate;
// the root in the local chart is purely imaginary. This keeps the error
// allowance from being dominated by cancellation at the original pole.
inline bool complex_slots(const Split& s,const Roots8& a,int nr){
    Cone disks;
    for(int i=0;i<8;i++){
        const double x=a.re[i],y=a.im[i];
        if(y==0)continue;
        const double h=2*y/(1+x*x+y*y);
        if(!(std::abs(h)>ROOT_TOL && std::abs(h)<1))return false;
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

inline bool no_normal(const Robot& rb,const double* T,const Split& s,const Roots8& a) {
    // This secondary test only serves separated near-only cases.
    const int nr=a.separated;
    if(nr<=0 || nr>4 || !complex_slots(s,a,nr))return false;
    Zero z[8];
    int count=0;
    for(int j=0;j<8;j++)if(a.im[j]==0){
        if(!z[count].isolate(s,wrap(a.shift+2*std::atan(a.re[j]))))return false;
        for(int k=0;k<count;k++){
            const double diff=std::abs(wrap(z[count].q6-z[k].q6));
            if(!(diff>z[count].r+z[k].r))return false;
        }
        ++count;
    }
    if(count!=nr)return false;
    for(int i=0;i<nr;i++){
        const double q5=z[i].q5,q6=z[i].q6,radius=z[i].r;
        if(cover_rect(rb,T,Arc{q6,radius,1},q5,0,radius)) continue;
        double q1; bool singular=false;
        if(!first(s,q5,q6,radius,q1))return false;
        double q[12];
        if(!from_tensor(rb,T,q1,q5,q6,q))return false;
        if(!(polish(rb,T,q,singular)<rb.tol) || singular)return false;
        for(int j=0;j<6;j++)q[j]=wrap(q[j]);
        if(!partner(rb,T,q,q+6))return false;
        for(int k=0;k<2;k++){
            double* row=q+6*k;
            if(!(std::abs(wrap(row[5]-q6))<=radius && std::abs(wrap(row[4]-q5))<=radius &&
                 std::abs(wrap(row[0]-q1-k*PI))<=1.e-5))return false;
            const double gap=fold::radius(rb,T,row,fold::RootKind::NearSimple);
            if(!(gap>0 && gap+std::abs(wrap(row[5]-q6))<radius &&
                          gap+std::abs(wrap(row[4]-q5))<radius))return false;
        }
    }
    return true;
}
} // namespace bivar
} // namespace paired_octic
