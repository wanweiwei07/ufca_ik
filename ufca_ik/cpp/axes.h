// Certify a bound on the complete spatial Jacobian using only q5 and q6 boxes.
// The signs chosen on B and C only flip the associated columns.
namespace paired_octic {
namespace axes {
inline bool bound(const Robot& rb,const double* T,const Arc& v,const Arc& u) {
    auto len=[](const double* a){return std::sqrt(a[3]*a[3]+a[7]*a[7]+a[11]*a[11]);};
    const auto f=rb.F;
    const double l1=len(f[0]),l3=len(f[2]),l4=len(rb.Fi[3]),l5=len(rb.Fi[4]);
    const double ab=std::abs(f[0][10]),bc=1.415*std::hypot(f[1][2],f[1][6]);
    const auto O=rb.B;
    const double base=len(O);
    if(!(base<4 && l1+l3+bc+ab+std::abs(f[1][11])<.005))return false;
    double h6[16],h5[16],h4[16],M[16];
    auto back=[&](double q,const double* H,int i,double* G){
        rz_left(std::cos(q),-std::sin(q),rb.Fi[i],M);mul44(H,M,G);
    };
    mul44(T,rb.Fi[5],h6); back(v.q,h6,4,h5);back(u.q,h5,3,h4);
    const double dz=l5*v.r+5.e-11,dy=dz+l4*(u.r+v.r)+5.e-11;
    const double dr=u.r+v.r+5.e-11;
    double B[16]={},C[16]={},J[6][6],err[6]={};
    double best=10;
    // The second axis B is almost perpendicular to A, to D, and to Y-O
    // where Y is the fourth joint origin. Bound its projection on their span.
    for(int mode=0; mode<2; ++mode){
        double S[3],q[3],n=0,m=0;
        for(int i=0;i<3;++i){S[i]=mode?h4[4*i+2]:h4[4*i+3]-O[4*i+3];m+=S[i]*S[i];}
        for(int i=0;i<3;++i){
            const int j=(i+1)%3,k=(i+2)%3;
            q[i]=O[4*j+2]*S[k]-O[4*k+2]*S[j]; n+=q[i]*q[i];
        }
        const double rho=std::sqrt(n);
        if(!(rho>1.e-5))continue;
        const double proj=mode?dr+bc+std::abs(f[2][10]):dy+l1+l3+std::abs(f[1][11]);
        const double diff=1.415*(ab+(proj+ab*std::sqrt(m)+1.e-10)/(rho-1.e-10))+1.e-9;
        if(diff<best){best=diff;for(int i=0;i<3;i++)B[4*i+2]=C[4*i+2]=q[i]/rho;}
    }
    if(!(best<.1))return false;
    for(int i=0;i<3;i++){ B[4*i+3]=O[4*i+3]; C[4*i+3]=h4[4*i+3]; }
    err[1]=l1+best*std::hypot(1.,base);
    err[2]=l3+dy+(best+bc)*std::hypot(1.,len(h4));
    err[3]=dy+dr*std::hypot(1.,len(h4));
    err[4]=dz+(v.r+5.e-11)*std::hypot(1.,len(h5));
    err[5]=1.e-9;
    auto twist=[](const double* a,double* b){
        b[0]=a[7]*a[10]-a[11]*a[6]; b[1]=a[11]*a[2]-a[3]*a[10]; b[2]=a[3]*a[6]-a[7]*a[2];
        b[3]=a[2];b[4]=a[6];b[5]=a[10];
    };
    twist(O,J[0]);twist(B,J[1]);twist(C,J[2]);twist(h4,J[3]);twist(h5,J[4]);twist(h6,J[5]);
    // A weighted null direction is only a proposal. Check the resulting
    // fixed combination directly, including the error of each column.
    double H[6][6],X[6][6]={};
    for(int i=0;i<6;i++){
        for(int j=0;j<=i;j++){
            double a=0;for(int k=0;k<6;k++)a+=J[i][k]*J[j][k];
            for(int k=0;k<j;k++)a-=H[i][k]*H[j][k];
            if(i==j){a+=1.e-13+err[i]*err[i];if(!(a>0))return false;H[i][i]=1/std::sqrt(a);}
            else H[i][j]=a*H[j][j];
        }
    }
    for(int t=5;t>0;t--){
        double* x=X[t];double n=0,e=0;
        for(int i=t;i>=0;i--){
            double a=i==t?1.:0.;for(int j=i+1;j<=t;j++)a-=H[j][i]*x[j];
            x[i]=a*H[i][i];n+=x[i]*x[i];e+=std::abs(x[i])*err[i];
        }
        double m=(NEAR_SIGMA-1.e-8)*std::sqrt(n)-e;
        if(!(m>0))continue;
        double d=0;
        for(int k=0;k<6;k++){double a=0;for(int i=0;i<=t;i++)a+=x[i]*J[i][k];d+=a*a;}
        if(d<m*m)return true;
    }
    return false;
}
// Exclude an impossible Cartesian product with the signed first derivatives
// of each unit-norm even equation and a second order remainder.
inline bool impossible(const Split& s,const Arc& v,const Arc& u){
    const double x=std::cos(u.q),y=std::sin(u.q),c=std::cos(v.q),z=std::sin(v.q);
    for(int i=0;i<2;i++){
        double l[3],m[3];
        for(int j=0;j<3;j++){
            const double* g=s.even[i]+3*j;
            l[j]=g[0]+g[1]*c+g[2]*z;
            m[j]=g[2]*c-g[1]*z;
        }
        const double val=l[0]+l[1]*x+l[2]*y;
        const double a=l[2]*x-l[1]*y,b=m[0]+m[1]*x+m[2]*y;
        if(std::abs(val)>std::abs(a)*u.r+std::abs(b)*v.r+(u.r+v.r)*(u.r+v.r)+2.e-11)return true;
    }
    return false;
}
inline bool reverse(const Split& s,Cone& c){
    Split t{}; t.chart=s.chart;
    for(int i=0;i<2;i++)for(int j=0;j<3;j++)for(int k=0;k<3;k++)t.even[i][3*j+k]=s.even[i][3*k+j];
    double angles[8];Roots8 a;roots(t,angles,&a);
    if(c.census(t,a,.00055,1.e-8)&&c.n>0)return true;
    c.used=c.n=0;
    return c.census(t,a,.0025,1.e-8)&&c.n>0;
}
// The q6 eliminant has a cluster that contains a possibly regular
// configuration. Re-check every slot instead using q5 as the hidden angle.
// Keep q6 *and* q5 intervals for covering the multiple q5 slots.
inline int mirrored(const Robot& rb,const double* T,const Split& s,const Cone& c,const Cone& r,double* Q){
    Split t{}; t.chart=s.chart;
    for(int j=0;j<3;j++)for(int k=0;k<3;k++){
        for(int i=0;i<2;i++)t.even[i][3*j+k]=s.even[i][3*k+j];
        for(int i=0;i<6;i++)for(int d=0;d<2;d++)
            t.odd[i][2*(3*j+k)+d]=s.odd[i][2*(3*k+j)+d];
    }
    t.reliable=s.reliable;
    bool excluded=false;
    for(int i=0;i<r.n;i++){
        const Arc& u=r.arc[i];
        if(u.n==1)continue;
        bool feasible=false;
        for(int j=0;j<c.n;j++){
            const Arc& v=c.arc[j];
            if(impossible(s,v,u))continue;
            if(!bound(rb,T,v,u)&&!cover_rect(rb,T,v,u.q,0.,u.r))return -1;
            feasible=true;
        }
        if(!feasible)return -1;
        excluded=true;
    }
    int n=0;
    for(int i=0;i<r.n;i++){
        const Arc& u=r.arc[i]; if(u.n!=1)continue;
        const double inner=2*std::atan(.5*(u.r-2.e-13))-2.e-13;
        bivar::Zero b;
        if(b.isolate(t,u.q) && std::abs(wrap(b.q6-u.q))+b.r<inner &&
           bound(rb,T,Arc{b.q5,b.r,1},Arc{b.q6,b.r,1})){
            excluded=true;continue;
        }
        double q6,q1;
        if(!lift(t,u.q,q6,q1))return -1;
        double* q=Q+6*n; bool singular=false;
        if(!from_tensor(rb,T,q1,u.q,q6,q))return -1;
        if(!(polish(rb,T,q,singular)<rb.tol)||singular)return -1;
        for(int j=0;j<6;j++)q[j]=wrap(q[j]);
        if(!partner(rb,T,q,q+6))return -1;
        for(int k=0;k<2;k++){
            const double* row=q+6*k;
            if(!(std::abs(wrap(row[0]-q1-k*PI))<1.e-5 && std::abs(wrap(row[5]-q6))<1.e-5))return -1;
            const bool near=near_singular(rb,row);
            const double rad=fold::radius(rb,T,row,near?fold::RootKind::NearSimple:fold::RootKind::Normal);
            double angle;
            if(!(rad>0 && rad+std::abs(wrap(row[4]-u.q))<inner &&
                 bivar::first(s,row[4],row[5],rad,angle)))return -1;
            // A simple inverse-projection root must also fit an admissible
            // arc of the forward projection. Fail closed on disagreement.
            bool fits=false;
            for(int l=0;l<c.n;l++){
                const Arc& v=c.arc[l];
                if(std::abs(wrap(row[5]-v.q))<=v.r+rad && !impossible(s,v,u)){
                    fits=true;break;
                }
            }
            if(!fits)return -1;
            for(int j=0;j<n+k;j++){
                double d=0;
                for(int l=0;l<6;l++){double v=wrap(row[l]-Q[6*j+l]);d+=v*v;}
                if(!(d>1.e-10))return -1;
            }
        }
        n+=2;
    }
    return excluded?n:-1;
}


constexpr int choose(int n,int i){
    if(i<0||i>n)return 0;
    int v=1;for(int k=1;k<=i;k++)v=v*(n-k+1)/k;
    return v;
}
struct Transform {
    int a[9][9]={};
    constexpr Transform(){
        for(int k=0;k<=8;++k) for(int i=0;i<=k;++i)for(int j=0;j<=8-k;++j)
            a[i+j][k]+=((k-i)%2?-1:1)*choose(k,i)*choose(8-k,j);
    }
};
constexpr Transform basis{};
int sign_bound(const paired_octic::Split& split,double center,double half){
    double p[9]={},v[5],b[9],e[9]={};
    paired_octic::local_coeff(split,center,p,v);
    const double a=std::tan(half*.5)+1.e-13;
    for(int i=0;i<5;++i)for(int j=0;j<5;++j)
        e[i+j]+=1.e-12*choose(4,i)*(2*v[j]+1.e-12*choose(4,j));
    double power=1;
    for(int i=0;i<9;i++){
        b[i]=p[i]*power;
        e[i]=(e[i]+1.e-12*std::abs(p[i]))*power;
        power*=a;
    }
    int direction=0;
    for(int i=0;i<9;i++){
        double c=0,err=0;
        for(int k=0;k<9;k++){
            c+=basis.a[i][k]*b[k];
            err+=std::abs(basis.a[i][k])*e[k];
        }
        if(!std::isfinite(c+err))return 8;
        // Only a zero upper bound is useful. Demand one strict
        // common sign over all coefficient uncertainty intervals.
        const int sign=c>err?1:(c< -err?-1:0);
        if(!sign || (direction && sign!=direction))return 8;
        direction=sign;
    }
    return 0;
}


// A unit spatial twist perturbation of length step preserves all paths
// starting with sigma>=tau. Each continuation moves by at most drift.
// sign_bound counts ALL roots in the expanded arc, regardless of multiplicity.
inline bool gone(const Robot& rb, const double* T, const Arc& v){
    if(!(v.r>0 && v.r<.01 && v.n>=2))return false;
    double R=1.0000001+std::sqrt(rb.B[3]*rb.B[3]+rb.B[7]*rb.B[7]+rb.B[11]*rb.B[11]);
    double C=std::sqrt(15*(1+R*R));
    for(int sign : {-1,1,2}){
        const double step=sign==2?4.e-8:1.e-8, length=step+1.e-13,tau=NEAR_SIGMA-1.e-7;
        if(!(tau*tau>2*C*length))continue;
        const double drift=2*length/(tau+std::sqrt(tau*tau-2*C*length));
        const double half=v.r+drift+5.e-12;
        double U[16]; std::copy_n(T,16,U);
        if(sign==2)U[11]+=step;else U[7]+=sign*step;
        Chain ch;Work w;Split t;
        make_chain(rb,SET,U,ch);
        build_equations(rb,ch,w);
        if(!split(w,t)||!t.reliable)continue;
        if(!sign_bound(t,v.q,half))return true;
        if(sign==2 && !sign_bound(t,v.q-.5*half,.5*half+2e-12) && !sign_bound(t,v.q+.5*half,.5*half+2.e-12))return true;
    }
    return false;
}

inline int motion(const Robot& rb,const double* T,const Split& s,const Roots8& a,double* Q,bool only_empty){
    // Do not re-polish ordinary separated rows. This branch is for a
    // multiple real slot or a small separated near-only spectrum.
    if(a.separated==0)return -1;
    if(!(rb.B[3]*rb.B[3]+rb.B[7]*rb.B[7]+rb.B[11]*rb.B[11]<16))return -1;
    Split alt=s; alt.chart=true;
    Cone c;
    if(!c.census(alt,a,.00055,1.e-8)||!c.n){
        c.used=c.n=0;
        if(!c.census(alt,a,.0025,1.e-8)||!c.n)return -1;
    }

    // Discharge all multiple arcs before spending time on simple roots.
    if(c.n>3 || (only_empty && (c.n!=1 || c.arc[0].n!=2)))return -1;
    unsigned omitted=0;
    int read=0;
    for(int i=0;i<c.n;i++){
        const Arc& v=c.arc[i];
        if(v.n!=1)continue;
        const double inner=2*std::atan(.5*(v.r-2.e-13))-2.e-13;
        bivar::Zero b;
        if(b.isolate(s,v.q) && std::abs(wrap(b.q6-v.q))+b.r<inner &&
           bound(rb,T,Arc{b.q6,b.r,1},Arc{b.q5,b.r,1})){
            omitted|=1u<<i;
        }else if(++read>1)return -1;
    }
    int many=0;
    for(int i=0;i<c.n;i++){
        const Arc& v=c.arc[i];
        if(v.n==1)continue;
        ++many;
        if(v.n!=2)return -1;
        if(!gone(rb,T,v))return -1;
    }
    if(!many)return -1;
    int n=0;
    for(int i=0;i<c.n;i++){
        const Arc& v=c.arc[i];
        if(v.n==1){
            const double inner=2*std::atan(.5*(v.r-2.e-13))-2.e-13;
            if(omitted & (1u<<i))continue;
            double q5,q1;
            if(lift(s,v.q,q5,q1)){
                double* q=Q+6*n;bool singular=false;
                if(!from_tensor(rb,T,q1,q5,v.q,q))return -1;
                if(!(polish(rb,T,q,singular)<rb.tol)||singular)return -1;
                for(int j=0;j<6;j++)q[j]=wrap(q[j]);
                if(!partner(rb,T,q,q+6))return -1;
                for(int k=0;k<2;k++){
                    double* row=q+6*k;
                    if(!(std::abs(wrap(row[0]-q1-k*PI))<1.e-5 && std::abs(wrap(row[4]-q5))<1.e-5))return -1;
                    const bool near=near_singular(rb,row);
                    const double rad=fold::radius(rb,T,row,near?fold::RootKind::NearSimple:fold::RootKind::Normal);
                    double angle;
                    if(!(rad>0 && rad+std::abs(wrap(row[5]-v.q))<inner &&
                         bivar::first(s,row[4],row[5],rad,angle)))return -1;
                    for(int j=0;j<n+k;j++){
                        double d=0;
                        for(int l=0;l<6;l++){double t=wrap(row[l]-Q[6*j+l]);d+=t*t;}
                        if(!(d>1.e-10))return -1;
                    }
                }
                n+=2;continue;
            }
            return -1;
        }
    }
    return n<=2?n:-1;
}

// If a complex pair cannot be separated, propose a larger disk on the real
// line. Census still proves the requested multiplicities by coefficient
// dominance and checks every disk against all the others in the same chart.
inline bool reverse4(const Split& s,Cone& c) {
    Split t{}; t.chart=true;
    for(int i=0;i<2;i++)for(int j=0;j<3;j++)for(int k=0;k<3;k++)t.even[i][3*j+k]=s.even[i][3*k+j];
    double angles[8];Roots8 a;roots(t,angles,&a);
    if(c.census(t,a,.00055,1.e-8)&&c.n>0)return true;
    c.used=c.n=0;
    if(c.census(t,a,.0025,1.e-8)&&c.n>0)return true;
    if(!a.valid)return false;
    c.used=c.n=0;
    for(int i=0;i<8;i++)if(2*std::abs(a.im[i]) < .009*(1+a.re[i]*a.re[i]))a.im[i]=0;
    return c.census(t,a,.009,1.e-8)&&c.n>0;
}
// Contract both coordinate intervals against the first-order necessary
// conditions, retaining the entire Taylor remainder and equation error.
inline bool contract_box(const Robot& rb,const double* T,const Split& s,Arc v,Arc u){
    for(int it=0;it<3;it++){
        const double x=std::cos(u.q),y=std::sin(u.q),c=std::cos(v.q),z=std::sin(v.q);
        const double err=(u.r+v.r)*(u.r+v.r)+2.e-11;
        double ul=-u.r,uh=u.r,vl=-v.r,vh=v.r;
        for(int i=0;i<2;i++){
            double l[3],m[3];
            for(int j=0;j<3;j++){
                const double* g=s.even[i]+3*j;
                l[j]=g[0]+g[1]*c+g[2]*z;
                m[j]=g[2]*c-g[1]*z;
            }
            const double val=l[0]+l[1]*x+l[2]*y;
            const double a=l[2]*x-l[1]*y,b=m[0]+m[1]*x+m[2]*y;
            if(!std::isfinite(val+a+b))return false;
            if(std::abs(val)>std::abs(a)*u.r+std::abs(b)*v.r+err)return true;
            auto shrink=[&](double p,double t,double& lo,double& hi){
                if(std::abs(p)<1.e-10)return;
                const double w=-val/p,h=(t+err)/std::abs(p)+1.e-12;
                lo=std::max(lo,w-h);hi=std::min(hi,w+h);
            };
            shrink(a,std::abs(b)*v.r,ul,uh);
            shrink(b,std::abs(a)*u.r,vl,vh);
        }
        if(ul>uh||vl>vh)return true;
        const double old=v.r+u.r;
        v.r=.5*(vh-vl)+1.e-13;v.q+=.5*(vh+vl);
        u.r=.5*(uh-ul)+1.e-13;u.q+=.5*(uh+ul);
        if(v.r+u.r>.85*old)break;
    }
    if(bound(rb,T,v,u)||cover_rect(rb,T,v,u.q,0.,u.r))return true;
    return false;
}

inline int mixed(const Robot& rb,const double* T,const Split& s,const Roots8& a,double* Q){
    // Do not re-polish ordinary separated rows. This branch is for a
    // multiple real slot or a small separated near-only spectrum.
    if(a.separated==0)return -1;
    if(!(rb.B[3]*rb.B[3]+rb.B[7]*rb.B[7]+rb.B[11]*rb.B[11]<16))return -1;
    Cone c;
    if(!c.census(s,a,.00055,1.e-8)||!c.n){
        c.used=c.n=0;
        if(!c.census(s,a,.0025,1.e-8)||!c.n)return -1;
    }
    if(a.separated<0 || a.separated>2){
        int k=0;
        for(int i=0;i<c.n;i++)if(c.arc[i].n>1)std::swap(c.arc[k++],c.arc[i]);
        if(!k)return -1;
    }
    bool excluded=false,got=false;
    Cone r;
    int n=0;
    for(int i=0;i<c.n;i++){
        const Arc& v=c.arc[i];
        if(v.n==1){
            const double inner=2*std::atan(.5*(v.r-2.e-13))-2.e-13;
            bivar::Zero b;
            if(b.isolate(s,v.q) && std::abs(wrap(b.q6-v.q))+b.r<inner &&
               bound(rb,T,Arc{b.q6,b.r,1},Arc{b.q5,b.r,1})){
                excluded=true;continue;
            }
            if(a.separated>0 && a.separated<=2)return -1;
            double q5,q1;
            if(lift(s,v.q,q5,q1)){
                double* q=Q+6*n;bool singular=false;
                if(!from_tensor(rb,T,q1,q5,v.q,q))return -1;
                if(!(polish(rb,T,q,singular)<rb.tol)||singular)return -1;
                for(int j=0;j<6;j++)q[j]=wrap(q[j]);
                if(!partner(rb,T,q,q+6))return -1;
                for(int k=0;k<2;k++){
                    double* row=q+6*k;
                    if(!(std::abs(wrap(row[0]-q1-k*PI))<1.e-5 && std::abs(wrap(row[4]-q5))<1.e-5))return -1;
                    const bool near=near_singular(rb,row);
                    const double rad=fold::radius(rb,T,row,near?fold::RootKind::NearSimple:fold::RootKind::Normal);
                    double angle;
                    if(!(rad>0 && rad+std::abs(wrap(row[5]-v.q))<inner &&
                         bivar::first(s,row[4],row[5],rad,angle)))return -1;
                    for(int j=0;j<n+k;j++){
                        double d=0;
                        for(int l=0;l<6;l++){double t=wrap(row[l]-Q[6*j+l]);d+=t*t;}
                        if(!(d>1.e-10))return -1;
                    }
                }
                n+=2;continue;
            }
        }
        if(!got){if(!(v.n==4?reverse4(s,r):reverse(s,r)))return -1;got=true;}
        bool feasible=false;
        for(int k=0;k<r.n;k++){
            const auto& u=r.arc[k];
            if(impossible(s,v,u))continue;
            if(!bound(rb,T,v,u)&&!cover_rect(rb,T,v,u.q,0.,u.r)&&!(v.n>=2&&contract_box(rb,T,s,v,u))){
                // A simple root of the other projection may own the normal
                // pair in a triple. Verify every slot, in both projections.
                if(v.n==3 && u.n==1 && r.n>=2)
                    return mirrored(rb,T,s,c,r,Q);
                if(v.n>3 && u.n==1)for(int j=0;j<r.n;++j)if(r.arc[j].n>=2 && !impossible(s,v,r.arc[j])){
                    // Reserve additional work for targets with a separate near-only simple root.
                    for(int h=0;h<c.n;++h)if(c.arc[h].n==1)
                        for(int z=0;z<r.n;++z)if(r.arc[z].n==1 && !impossible(s,c.arc[h],r.arc[z]) &&
                            bound(rb,T,c.arc[h],r.arc[z]))return mirrored(rb,T,s,c,r,Q);
                    return -1;
                }
                return -1;
            }
            feasible=true;
        }
        if(!feasible && !(v.n==2 && gone(rb,T,v)))return -1;
        excluded=true;
    }
    return excluded?n:-1;
}
}
}
