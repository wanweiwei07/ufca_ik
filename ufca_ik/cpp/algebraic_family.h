#pragma once
// Algebraic families for ufca_ik.cpp. The result owns all chart and lift
// data and keeps no borrow of Robot or the target after construction.
#include <memory>
namespace {
#include "implicit_chart.h"
namespace families {
using namespace curve_trace;
const double TAU=2.*PI;
using Row=std::array<double,9>;
#include "branch_graph.h"
#include "variable_factors.h"

struct Formula {
    // 0: torus line, 1: two sheets joined at endpoints, +/-2: full circle,
    // +/-3: fixed middle angle with a mixed factor, 4: ordered graph cycle.
    int kind=0, axis=0;
    double lo=-PI, hi=PI, middle=0.;
    Q origin{},velocity{};
    Row M{};
    double discr(double u) const {
        double c=std::cos(u),s=std::sin(u),v[3];
        for(int j=0;j<3;j++) v[j]=M[j]+c*M[3+j]+s*M[6+j];
        return v[1]*v[1]+v[2]*v[2]-v[0]*v[0];
    }
    // D(x) is a second harmonic. Form the half-angle quartic after shifting
    // the chart so the root at infinity is well separated.
    bool cuts(std::vector<double>& angles) const {
        double best=0., shift=0.;
        for(int i=0;i<8;i++) {
            const double u=PI*i/4., d=std::abs(discr(u+PI));
            if(d>best) {best=d; shift=u;}
        }
        if(best<1.e-14) return false;
        double coef[5]={}, c=std::cos(shift), s=std::sin(shift);
        for(int j=0;j<3;j++) {
            const double a=c*M[3+j]+s*M[6+j], b=c*M[6+j]-s*M[3+j];
            const double p[]={M[j]+a,2.*b,M[j]-a};
            for(int k=0;k<3;k++)for(int l=0;l<3;l++)coef[k+l]+=(j?1.:-1.)*p[k]*p[l];
        }
        if(std::abs(coef[4])<.5*best) return false;
        double mat[16]={},re[4],im[4];
        for(int i=0;i<4;i++) {
            if(i) mat[i*4+i-1]=1.;
            mat[i*4+3]=-coef[i]/coef[4];
        }
        balanc(mat,4);
        if(!hqr(mat,4,re,im)) return false;
        for(int i=0;i<4;i++) {
            if(std::abs(im[i])>1.e-6*(1+std::abs(re[i]))) continue;
            const double u=wrap(shift+2.*std::atan(re[i]));
            if(std::abs(discr(u))>1.e-10*best) return false;
            angles.push_back(u);
        }
        std::sort(angles.begin(),angles.end());
        if(angles.size()%2) return false;
        for(size_t i=1;i<angles.size();i++)
            if(angles[i]-angles[i-1]<1.e-7) return false;
        return true;
    }
};

bool lift_unique(const Chain& ch, const double* W, double t3, double t4, double t5, Q& dest) {
    double X[16], V[16], tmp[16];
    rz_left(std::cos(t5), std::sin(t5), ch.G[4], X); mul44(ch.G[3], X, tmp);
    rz_left(std::cos(t4), std::sin(t4), tmp, X); mul44(ch.G[2], X, tmp);
    rz_left(std::cos(t3), std::sin(t3), tmp, X); mul44(ch.G[1], X, V);       // G2 Rz(q3) G3 Rz(q4) G4 Rz(q5) G5
    const double* F1 = ch.G[0];
    double vu[3] = {V[2], V[6], V[10]}, vp[3] = {V[3], V[7], V[11]}, wu[3] = {W[2], W[6], W[10]}, wp[3] = {W[3], W[7], W[11]};
    double t1[3] = {F1[3], F1[7], F1[11]}, f3[3] = {F1[8], F1[9], F1[10]}, g[3];
    for (int j = 0; j < 3; j++) g[j] = t1[0] * F1[j] + t1[1] * F1[4 + j] + t1[2] * F1[8 + j];
    double A[5][2], b[5];
    auto row = [](const double* h, const double* v, double* o) { o[0] = h[0] * v[0] + h[1] * v[1]; o[1] = h[1] * v[0] - h[0] * v[1]; };
    double g2[3] = {2 * g[0], 2 * g[1], 2 * g[2]};
    row(f3, vu, A[0]); row(f3, vp, A[1]); row(g2, vp, A[2]); row(g, vu, A[3]);
    double dot = [](const double* x, const double* y) { return x[0] * y[0] + x[1] * y[1] + x[2] * y[2]; }(wp, wp);
    b[0] = wu[2] - f3[2] * vu[2];
    b[1] = wp[2] - t1[2] - f3[2] * vp[2];
    b[2] = dot - (vp[0] * vp[0] + vp[1] * vp[1] + vp[2] * vp[2]) - (t1[0] * t1[0] + t1[1] * t1[1] + t1[2] * t1[2]) - 2 * g[2] * vp[2];
    b[3] = (wp[0] * wu[0] + wp[1] * wu[1] + wp[2] * wu[2]) - (vp[0] * vu[0] + vp[1] * vu[1] + vp[2] * vu[2]) - g[2] * vu[2];
    // The z-component of the oriented area of (yu,yp) is invariant
    // under Rz(q1). Use it in addition to their projected Gram matrix.
    double cross[3], f[3], aux[2];
    curve_entries::cross3(vu,vp,cross);
    for(int j=0;j<3;j++)f[j]=t1[1]*F1[j]-t1[0]*F1[4+j];
    row(f3,cross,A[4]);row(f,vu,aux);
    A[4][0]+=aux[0];A[4][1]+=aux[1];
    b[4]=wu[0]*wp[1]-wu[1]*wp[0]-f3[2]*cross[2]-f[2]*vu[2];
    // Largest minor of the resulting 5x2 linear system, without squaring
    // the condition number. If no minor separates the two roots, abstain.
    int r=0,l=1;double det=0.,scale=0.;
    for(int i=0;i<5;i++){
        scale=std::max(scale,std::max(std::abs(A[i][0]),std::abs(A[i][1])));
        for(int j=i+1;j<5;j++){
            double v=A[i][0]*A[j][1]-A[i][1]*A[j][0];
            if(std::abs(v)>std::abs(det)){det=v;r=i;l=j;}
        }
    }
    if(!(std::abs(det)>1.e-13*scale*scale))return false;
    double c=(A[l][1]*b[r]-A[r][1]*b[l])/det, s=(A[r][0]*b[l]-A[l][0]*b[r])/det;
    // When the rows are nearly parallel, the larger circle constraint
    // resolves the angle more accurately than division by a small minor.
    // Its sign comes from the second row. No iterative IK correction.
    if(std::abs(det)<.05*scale*scale){
        int k=0;double w=0.;
        for(int i=0;i<5;i++){
            double v=A[i][0]*A[i][0]+A[i][1]*A[i][1]-b[i]*b[i];
            if(v>w){k=i;w=v;}
        }
        if(w*scale*scale>det*det){
            double f=A[k][0],g=A[k][1],v=std::copysign(std::sqrt(w),f*s-g*c);
            c=b[k]*f-g*v;s=b[k]*g+f*v;
            double norm=f*f+g*g;c/=norm;s/=norm;
        }
    }
    double len=std::hypot(c,s);
    if(!(std::abs(len-1.)<1.e-7))return false;
    c/=len; s/=len;
    double Y[16]; rz_left(c,s,V,tmp);mul44(F1,tmp,Y);
    double y=Y[2]*wu[1]-Y[6]*wu[0]+Y[3]*wp[1]-Y[7]*wp[0];
    double x=Y[2]*wu[0]+Y[6]*wu[1]+Y[3]*wp[0]+Y[7]*wp[1];
    if(!(std::hypot(x,y)>1.e-24))return false;
    double q1=std::atan2(y,x), Z[16];
    rz_left(std::cos(q1),std::sin(q1),Y,Z);
    double v=Z[1]*W[0]+Z[5]*W[4]+Z[9]*W[8], u=Z[0]*W[0]+Z[4]*W[4]+Z[8]*W[8];
    double a[]={q1,std::atan2(s,c),t3,t4,t5,std::atan2(v,u)};
    for(int j=0;j<6;j++)dest[(j+ch.k)%6]=a[j];
    return true;
}

#include "fixed_factors.h"
#include "motion_chart.h"
struct Result {
    Chain chain;
    std::unique_ptr<Motion> multi;
    bool singular_pencil=false;
    bool regular=false;  // the solve reported the target as regular
    int nranges=0;
    double W[16], target[16];
    std::vector<Formula> f;
    std::vector<Q> points, pending;
    int path=0, pivot=0, rejected=0, dropped=0;
    // Reconstruct one signed solution at the actual joint angle x. Retain
    // only charts where the remaining q2 solve is single-valued. When it
    // branches, the original pose test still has to decide both roots.
    bool at(const Formula& a,double x,int sign,Q& q,bool endpoint=false,bool verifying=false) const {
        if(!a.kind) { q=principal(add(a.origin,x,a.velocity));return true; }
        if(std::abs(a.kind)==3)return fixed_at(chain,W,a,x,q);
        if(a.kind==4)return false;
        double c=std::cos(x),s=std::sin(x),v[3];
        for(int j=0;j<3;j++)v[j]=a.M[j]+c*a.M[3+j]+s*a.M[6+j];
        double R=v[1]*v[1]+v[2]*v[2],d=R-v[0]*v[0];
        if(R<1.e-24 || d< -1.e-12 || (endpoint && std::abs(d)>1.e-10))return false;
        // A tangent double root can split at order sqrt(eps). Require
        // positive discriminant *above* coefficient roundoff at interior
        // verification nodes. Otherwise pass to the isolated-point test.
        if(verifying && !endpoint && d<=64.*std::numeric_limits<double>::epsilon()*(R+v[0]*v[0]))return false;
        double h=endpoint ? 0. : sign*std::sqrt(std::max(0.,d));
        double y=std::atan2(-v[0]*v[2]+h*v[1],-v[0]*v[1]-h*v[2]);
        return lift_unique(chain,W,x,a.middle,y,q);
    }
    bool eval(const Formula& a,double u,Q& q,bool verifying=false) const {
        if(a.kind==4)return multi && multi->get(int(a.M[0]),u,q);
        if(a.kind==1) {
            // Forward along one sheet and back along the other. The cosine
            // removes the square-root corner at a simple fold.
            double x=a.lo+.5*(a.hi-a.lo)*(1.-std::cos(TAU*u));
            return at(a,x,u<.5?1:-1,q,u==0.||u==.5,verifying);
        }
        return at(a,TAU*u-PI,a.kind>0?1:-1,q,false,verifying);
    }
    bool covers(const Q& q) const {
        if(multi && multi->size() && multi->contains_pose(q))return true;
        for(const auto& a:f) {
            Q x; double u=q[a.axis];
            if(a.kind==1){
                u=a.lo+std::fmod(u-a.lo+2.*TAU,TAU);
                if(u>a.hi+1.e-7)continue;
            }
            if(at(a,u,a.kind<0?-1:1,x)&&sq(delta(q,x))<1.e-14)return true;
            if(a.kind==1&&at(a,u,-1,x)&&sq(delta(q,x))<1.e-14)return true;
        }
        return false;
    }
};

struct Capture {
    const Robot& rb; const double* T;
    Result& res;
    curve_entries::Collector raw;
    bool low_rank=false;
    Capture(const Robot& r,const double* target,Result& out)
        :rb(r),T(target),res(out),raw(r,target){std::copy_n(T,16,res.target);}
    bool valid(const Q& q,double tol,bool rank=true) const {
        System e;e.evaluate(rb,T,q);
        if(!(e.residual<tol))return false;
        if(!rank)return true;
        Matrix N;
        return kernel(e.J,N,1.e-11)==5;
    }
    // A line on the torus has integer winding vector v. Recover it from
    // the witness, then check all Fourier coefficients through 2d+1 nodes.
    // Each revolute factor has degree |v_j|, hence d=sum |v_j| suffices.
    bool line(const Q& q,const Q& tangent) {
        Formula a;
        int k=0;
        for(int j=1;j<6;j++)if(std::abs(tangent[j])>std::abs(tangent[k])+1.e-10) k=j;
        int d=0;
        for(int j=0;j<6;j++) {
            double u=tangent[j]/tangent[k],b=std::round(u);
            if(std::abs(u-b)>1.e-6)return false;
            d+=int(std::abs(b));a.velocity[j]=b;
        }
        a.axis=k;a.origin=principal(add(q,-q[k],a.velocity));
        // Joint polynomial coefficients may be sensitive to a near-double
        // middle root. Correct the constant terms at two opposite phases.
        for(int pass=0;pass<2;pass++){
            double A[12][6]={}, b[12]={}, r=0.;
            for(int side=0;side<2;side++){
                System sys;sys.evaluate(rb,T,add(a.origin,PI*side,a.velocity));
                r=std::max(r,sys.residual);
                for(int i=0;i<6;i++){
                    for(int j=0;j<6;j++)if(j!=k)A[i+side*6][j]=sys.J[i][j];
                    b[i+side*6]=sys.error[i];
                }
            }
            if(r<3.e-15)break;
            for(int j=0;j<6;j++)A[11][j]=j==k;
            b[11]=0.;
            Q dq;
            if(!qr_step(A,b,dq.data())||sq(dq)>1.e-8)return false;
            a.origin=principal(add(a.origin,1.,dq));
        }
        for(int i=0;i<=2*d;i++) {
            Q x;
            if(!res.eval(a,double(i)/(2*d+1),x)||!valid(x,2.e-13,false))return false;
        }
        res.f.push_back(a);
        return true;
    }
    bool verify(const Formula& a) const {
        // Numerical guard, not an algebraic certificate of all lifts.
        // Includes the two ends for a bounded domain, and both sheets.
        for(int i=0;i<8;i++){
            Q q;
            if(!res.eval(a,double(i)/8.,q,true)||!valid(q,1.e-12))return false;
        }
        return true;
    }
    bool rank_one(const Chain& ch,const Work& wk,double t,const double* H,const int* cp) {
        Formula a;
        for(int j=0;j<9;j++) a.M[cp[j]]=H[j]/H[0];
        curve_entries::correct_one(wk,cp[0],t,a.M.data());
        // Cancelled rows of H must vanish at the recovered middle angle.
        // Checking all original coefficients rejects most near families
        // before solving for the endpoints.
        double c=std::cos(t),s=std::sin(t),err=0.,scale=0.;
        for(int i=0;i<wk.n;i++){
            auto entry=[&](int j){
                const double* r=wk.R+27*i+9*(j/3)+j%3;
                return r[0]+c*r[3]+s*r[6];
            };
            double z=entry(cp[0]);
            for(int j=0;j<9;j++) {
                double v=entry(j);
                err=std::max(err,std::abs(v-z*a.M[j]));
                scale=std::max(scale,std::abs(v));
            }
        }
        if(!(err<1.e-11*scale))return false;
        a.axis=(ch.k+2)%6; a.middle=t;
        for(const auto& b:res.f) if(b.kind&&std::abs(wrap(t-b.middle))<1.e-10)return true;
        std::vector<double> roots;
        if(!a.cuts(roots))return false;
        res.chain=ch;std::copy_n(wk.W,16,res.W);
        size_t before=res.f.size();
        if(roots.empty()) {
            if(a.discr(0.)<=0.)return false;
            for(int sign:{1,-1}){
                a.kind=2*sign;
                if(!verify(a)){res.f.resize(before);return false;}
                res.f.push_back(a);
            }
        }else{
            for(size_t i=0;i<roots.size();i++){
                a.lo=roots[i];a.hi=i+1<roots.size()?roots[i+1]:roots[0]+TAU;
                if(a.discr(.5*(a.lo+a.hi))<=0.) continue;
                a.kind=1;
                if(!verify(a)){res.f.resize(before);return false;}
                res.f.push_back(a);
            }
        }
        return res.f.size()>before;
    }
    // Near multiple roots the middle angle may be much less accurate than
    // the final formula. If one whole factor is free, all three coefficients
    // of that angle must vanish for every original row. Recover both other
    // angles from these identities rather than fitting a sampled trajectory.
    void factor(const Chain& ch,const Work& w,double t,bool swap){
        auto coeff=[&](int i,int j,int k){return w.R+27*i+(swap?j+9*k:9*j+k);};
        double a[3*MAXR][3],ct=std::cos(t),st=std::sin(t),scale=0.;int best=0;
        for(int i=0;i<w.n;i++)for(int k=0;k<3;k++){
            double* p=a[3*i+k];
            for(int j=0;j<3;j++){
                const double* r=coeff(i,j,k);p[j]=r[0]+ct*r[3]+st*r[6];
            }
            double z=curve_entries::sq(p);
            if(z>scale){best=3*i+k;scale=z;}
        }
        double cross[3]={},l=0.;
        for(int i=0;i<3*w.n;i++){
            double v[3];curve_entries::cross3(a[best],a[i],v);
            double z=curve_entries::sq(v);
            if(z>l){l=z;std::copy_n(v,3,cross);}
        }
        if(l<=1.e-18*scale*scale||std::abs(2*cross[0]*cross[0]-l)>.01*l)return;
        double x=std::atan2(cross[2]/cross[0],cross[1]/cross[0]);
        for(int it=0;it<=3;it++){
            const double c=std::cos(t),s=std::sin(t),u=std::cos(x),v=std::sin(x);
            double aa=0,ab=0,bb=0,ar=0,br=0,err=0;
            for(int i=0;i<w.n;i++)for(int k=0;k<3;k++){
                const double* r=coeff(i,0,k);const double* b=coeff(i,1,k);const double* d=coeff(i,2,k);
                double p=b[0]+c*b[3]+s*b[6],q=d[0]+c*d[3]+s*d[6];
                double f=r[0]+c*r[3]+s*r[6]+p*u+q*v;
                double dx=-v*p+u*q, dt=-s*(r[3]+u*b[3]+v*d[3])+c*(r[6]+u*b[6]+v*d[6]);
                aa+=dx*dx;ab+=dx*dt;bb+=dt*dt;ar+=dx*f;br+=dt*f;err=std::max(err,std::abs(f));
            }
            if(err<2.e-14*std::sqrt(scale)){
                for(double free:curve_entries::FREE_ANGLE)raw.lift(ch,w,swap?free:x,t,swap?x:free);
                return;
            }
            double det=aa*bb-ab*ab;
            if(det<=1.e-14*aa*bb||err>.01*std::sqrt(scale))return;
            x-=(bb*ar-ab*br)/det;t-=(aa*br-ab*ar)/det;
        }
    }
    void low(const Chain& ch,const Work& wk,double t,int rank,const double* H,const int* cp) {
        low_rank=true;
        if(rank==1) {
            res.pivot++;
            if(rank_one(ch,wk,t,H,cp))return;
            res.rejected++;
        }
        auto n=raw.seeds.size();
        raw.low(ch,wk,t,rank,H,cp);
        if(rank==2 || raw.seeds.size()==n)fixed_factors(*this,ch,wk,t,rank);
        if(rank>=2&&rank<=6&&raw.seeds.size()==n){
            factor(ch,wk,t,false);factor(ch,wk,t,true);
        }
    }
    // Try another cyclic order only on a singular pencil and a failed
    // projection. Preserve section-only output if stitching is ambiguous.
    void sections(const Chain& ch,const Work& wk){
        res.singular_pencil=true;
        // A separated chart avoids the repeated projection roots of the
        // generic quartic. Prefer it in any ordering before that fallback.
        chart6::Form probe;
        const bool has_separation=probe.init(wk);
        for(int pass=0;pass<=(has_separation?1:0);pass++)for(int order=0;order<6;order++){
            Chain other;Work w{};
            if(order){make_chain(rb,(ch.k+order)%6,T,other);equations_routes(rb,other,w);}
            for(int method=pass;method<(has_separation&&!pass?1:3);method++){
                auto a=std::make_unique<Motion>();
                if(!a->construct(order?other:ch,order?w:wk,method))continue;
                bool ok=a->join();
                int k=a->size();
                for(int j=0;j<k&&ok;j++)for(int l=0;l<8&&ok;l++){
                    Q q;
                    ok=a->get(j,(l+.37)/8.,q) && valid(q,2.e-10);
                }
                if(!ok){
                    if(!res.multi){
                        a->graph=BranchGraph{};a->direct.clear();a->rational=false;
                        res.nranges=int(a->ranges.size()/3);
                        res.multi=std::move(a);
                    }
                    continue;
                }
                for(int j=0;j<k;j++){
                    Formula f;f.kind=4;f.axis=(a->ch.k+3)%6;f.M[0]=j;
                    f.M[1]=a->separated?4:a->factor.dx;
                    f.M[2]=a->separated?4:a->factor.dt;
                    res.f.push_back(f);
                }
                res.nranges=int(a->ranges.size()/3);
                res.multi=std::move(a);return;
            }
        }
        raw.sections(ch,wk);
    }
    void classify(const Q& q){
        if(res.covers(q))return;
        System sys;sys.evaluate(rb,T,q);
        Matrix N;int rank=kernel(sys.J,N,1.e-10);
        if(rank==6||!(sys.residual<1.e-12))return;
        if(blocked(sys.J,N,rank)){
            if(!contains(res.points,q))res.points.push_back(q);
        }else if(rank!=5||!line(q,N[0])){
            if(rank==5 && fixed_univariate(*this,q,N[0]))return;
            if(kernel(sys.J,N,64.*std::numeric_limits<double>::epsilon())<6 &&
               !contains(res.pending,q))res.pending.push_back(q);
        }
    }
};
// A nonnegative return is the final, already deduplicated point count in
// Qout. Otherwise the full answer is in res, from the very same solve.
int build_into(const Robot& rb,const double* T,Result& res,double* Qout) {
    Capture c(rb,T,res);int info[7]={};
    // Passing the collector as a non-void Capture disables the native limit
    // filter on both the reduced and standard paths. Clip only after solving.
    int n=solve(rb,T,Qout,info,-2,nullptr,{true},-1,&c);
    res.path=info[4];
    res.regular=info[0]!=0;
    // recover_solutions<true> already checked every accepted row, and
    // rejects a reduced solve on a rank defect or a near-singular result.
    const bool reduced = res.path==2 || res.path==4;
    bool discrete = info[0] && !c.low_rank && !res.singular_pencil &&
                    res.f.empty() && c.raw.seeds.empty();
    for(int j=0;!reduced && j<n;j++)if(near_singular(rb,Qout+6*j)){
        discrete=false;
        Q q;std::copy_n(Qout+6*j,6,q.data());c.raw.add(q);
    }
    // When a duplicate was replaced by a more accurate candidate, two
    // retained rows can now overlap. Preserve the original second merge.
    if(discrete && info[3]>n)for(int i=1;i<n && discrete;i++){
        Q a;std::copy_n(Qout+6*i,6,a.data());
        for(int j=0;j<i;j++){
            Q b;std::copy_n(Qout+6*j,6,b.data());
            if(sq(delta(a,b))<1.e-10){discrete=false;break;}
        }
    }
    if(discrete)return n;
    for(const auto& q:c.raw.seeds)c.classify(q);
    // A posture that was left undecided before the formula of its curve was
    // built lies on that curve: it is not reported as undecided.
    res.pending.erase(std::remove_if(res.pending.begin(),res.pending.end(),
                                     [&](const Q& q){return res.covers(q);}),res.pending.end());
    for(int j=0;j<n;j++){
        Q q;std::copy_n(Qout+6*j,6,q.data());
        if(res.covers(q)||contains(res.pending,q)){res.dropped++;continue;}
        if(!contains(res.points,q))res.points.push_back(q);
    }
    return -1;
}

void build(const Robot& rb,const double* T,Result& res) {
    double q[32*6];
    const int n=build_into(rb,T,res,q);
    if(n<0)return;
    res.points.resize(n);
    for(int i=0;i<n;i++)std::copy_n(q+6*i,6,res.points[i].data());
}
} // namespace families
} // namespace
