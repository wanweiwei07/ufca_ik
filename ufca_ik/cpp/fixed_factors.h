#pragma once
// Included in namespace families, after Formula and lift_unique().
//
// A row at fixed t is bihomogeneous of degree (2,2) in the two real
// projective half-angle coordinates X=(cos(x/2),sin(x/2)), Y likewise.
// For rank >= 2 no common factor can have bidegree (2,2). Any irreducible
// factor involving BOTH coordinates is therefore (1,1), (2,1) or (1,2).
// Orient it as a(X) Y0 + b(X) Y1. The map Y=(b,-a) has no pole on RP^1
// if a and b are coprime. Single-coordinate factors start from the existing
// free-coordinate witness and use degree zero. This test concerns the retained variables;
// a nonsingular, single-valued lift of the other joints is also required.
inline bool fixed_at(const Chain& ch,const double* W,const Formula& f,double x,Q& q) {
    const double c=std::cos(.5*x),s=std::sin(.5*x);
    auto value=[&](const double* p){
        if(f.M[6]==0.)return p[0];
        return f.M[6]==1. ? p[0]*c+p[1]*s : (p[0]*c+p[1]*s)*c+p[2]*s*s;
    };
    const double a=value(f.M.data()),b=value(f.M.data()+3);
    if(!(a*a+b*b>1.e-26))return false;
    double y=std::atan2(-2.*a*b,b*b-a*a);
    if(f.kind<0)std::swap(x,y);
    return lift_unique(ch,W,x,f.middle,y,q);
}

namespace fixed6 {
// A multiple hidden root may lose several digits in the pencil. At the
// correct t the trailing Schur complement after r pivots vanishes. Differentiate
// the same elimination and correct just this scalar, before factoring H.
inline double sharpen(const Work& w,double t,int rank) {
    for(int it=0;it<2;it++){
        const double c=std::cos(t),s=std::sin(t);
        double h[MAXR][9],d[MAXR][9];
        for(int i=0;i<w.n;i++)for(int j=0;j<9;j++){
            const double* p=w.R+27*i+9*(j/3)+j%3;
            h[i][j]=p[0]+c*p[3]+s*p[6];
            d[i][j]=c*p[6]-s*p[3];
        }
        for(int k=0;k<rank;k++){
            int r=k,l=k;
            for(int i=k;i<w.n;i++)for(int j=k;j<9;j++)
                if(std::abs(h[i][j])>std::abs(h[r][l])){r=i;l=j;}
            if(!(std::abs(h[r][l])>1.e-13))return t;
            if(k!=r){std::swap(h[k],h[r]);std::swap(d[k],d[r]);}
            if(k!=l)for(int i=k;i<w.n;i++){
                std::swap(h[i][k],h[i][l]);std::swap(d[i][k],d[i][l]);
            }
            for(int i=k+1;i<w.n;i++){
                const double u=h[i][k]/h[k][k],du=(d[i][k]-u*d[k][k])/h[k][k];
                for(int j=k+1;j<9;j++){
                    h[i][j]-=u*h[k][j];
                    d[i][j]-=du*h[k][j]+u*d[k][j];
                }
            }
        }
        double rr=0.,dr=0.,dd=0.;
        for(int i=rank;i<w.n;i++)for(int j=rank;j<9;j++){
            rr+=h[i][j]*h[i][j];dr+=h[i][j]*d[i][j];dd+=d[i][j]*d[i][j];
        }
        if(!(dd>0. && std::abs(dr)<1.e-6*dd && dr*dr>.5*rr*dd))break;
        t=wrap(t-dr/dd);
        if(std::abs(dr)<1.e-10*dd)break;
    }
    return t;
}

// p[i][j] multiplies X0^(2-i) X1^i Y0^(2-j) Y1^j.
struct Poly {double p[3][3];};
inline void transform(const double* row,double c,double s,bool swap,Poly& out) {
    double tmp[3][3];
    for(int i=0;i<3;i++){
        double h[3];
        for(int j=0;j<3;j++){
            const double* p=row+(swap ? 9*j+i : 9*i+j);
            h[j]=p[0]+c*p[3]+s*p[6];
        }
        tmp[i][0]=h[0]+h[1];tmp[i][1]=2.*h[2];tmp[i][2]=h[0]-h[1];
    }
    for(int j=0;j<3;j++){
        out.p[0][j]=tmp[0][j]+tmp[1][j];
        out.p[1][j]=2.*tmp[2][j];
        out.p[2][j]=tmp[0][j]-tmp[1][j];
    }
}

// If P,Q share the linear factor then the cross product of their three
// Y coefficients is h(X)*(b^2,-ab,a^2). Recover a,b from two polynomial
// identities C0 a + C1 b = C1 a + C2 b = 0 by a small pivoted elimination.
inline bool kernel_pair(const double C[3][5],int d,double scale,Row& m) {
    double A[14][6]={};
    const int rows=2*(5+d),cols=2*(1+d);
    int col[]={0,1,2,3,4,5};
    for(int i=0;i<2;i++)for(int k=0;k<5;k++)for(int j=0;j<=d;j++){
        A[i*(5+d)+k+j][j]=C[i][k];
        A[i*(5+d)+k+j][j+1+d]=C[i+1][k];
    }
    for(int k=0;k<cols;k++){
        int r=k,l=k;
        for(int i=k;i<rows;i++)for(int j=k;j<cols;j++)
            if(std::abs(A[i][j])>std::abs(A[r][l])){r=i;l=j;}
        if(k==cols-1){if(std::abs(A[r][l])>1.e-6*scale)return false;break;}
        if(!(std::abs(A[r][l])>1.e-9*scale))return false;
        if(k!=r)std::swap(A[k],A[r]);
        if(k!=l){
            std::swap(col[k],col[l]);
            for(int i=0;i<rows;i++)std::swap(A[i][k],A[i][l]);
        }
        for(int i=k+1;i<rows;i++){
            const double z=A[i][k]/A[k][k];
            for(int j=k+1;j<cols;j++)A[i][j]-=z*A[k][j];
        }
    }
    double v[6]={};v[cols-1]=1.;
    for(int i=cols-2;i>=0;i--){
        for(int j=i+1;j<cols;j++)v[i]-=A[i][j]*v[j];
        v[i]/=A[i][i];
    }
    m={};m[6]=d;
    for(int i=0;i<cols;i++)
        m[col[i]%(d+1)+3*(col[i]/(d+1))]=v[i];
    return true;
}

inline bool primitive(const Row& m){
    const double r01=m[0]*m[4]-m[1]*m[3],r02=m[0]*m[5]-m[2]*m[3],r12=m[1]*m[5]-m[2]*m[4];
    // The homogeneous resultant includes roots at infinity.
    return std::abs(m[6]==1. ? r01 : r02*r02-r01*r12)>1.e-10;
}

// Check every coefficient after substitution, including rows not used to
// compute the syzygy. A small residual on one sampled slice is insufficient.
inline bool divides(const Poly* rows,int n,const Row& m,double scale) {
    const int d=int(m[6]);
    double v[5][3]={};
    for(int i=0;i<=d;i++)for(int j=0;j<=d;j++){
        v[i+j][0]+=m[i+3]*m[j+3];
        v[i+j][1]-=m[i]*m[j+3];
        v[i+j][2]+=m[i]*m[j];
    }
    for(int l=0;l<n;l++){
        double r[7]={};
        for(int i=0;i<=2*d;i++)for(int j=0;j<3;j++)for(int k=0;k<3;k++)
            r[i+j]+=v[i][k]*rows[l].p[j][k];
        // Work::R is scaled before forming H(t). Cancellation can make
        // H(t) tiny without reducing the absolute coefficient roundoff.
        for(double z:r)if(!(std::abs(z)<1.e-11*scale+128.*std::numeric_limits<double>::epsilon()))return false;
    }
    return true;
}

inline bool extract(const Work& w,double t,bool swap,int rank,Row& m,bool& exact){
    if(rank<2 || rank>4)return false; // at most four independent multiples of a (1,1) factor
    const double c=std::cos(t),s=std::sin(t);
    Poly rows[MAXR];int first=0;
    double scale=0.;
    for(int i=0;i<w.n;i++){
        transform(w.R+27*i,c,s,swap,rows[i]);
        for(const auto& p:rows[i].p)for(double z:p)
            if(std::abs(z)>scale){scale=std::abs(z);first=i;}
    }
    double C[3][5]={},best=0.;
    for(int i=0;i<w.n;i++)if(i!=first){
        double v[3][5]={},size=0.;
        for(int j=0;j<3;j++)for(int k=0;k<3;k++){
            double h[3];curve_entries::cross3(rows[first].p[j],rows[i].p[k],h);
            for(int l=0;l<3;l++)v[l][j+k]+=h[l];
        }
        for(const auto& r:v)for(double z:r)size=std::max(size,std::abs(z));
        if(size>best){best=size;for(int l=0;l<3;l++)std::copy_n(v[l],5,C[l]);}
    }
    if(!(best>1.e-10*scale*scale))return false;
    double disc[9]={};
    for(int j=0;j<5;j++)for(int k=0;k<5;k++)disc[j+k]+=C[0][j]*C[2][k]-C[1][j]*C[1][k];
    for(double z:disc)if(std::abs(z)>1.e-6*best*best)return false;
    for(int d=1;d<=(rank==2?2:1);d++){
        if(!kernel_pair(C,d,best,m)||!primitive(m))continue;
        exact=divides(rows,w.n,m,scale);
        if(exact||d==2||rank!=2)return true;
    }
    return false;
}

// Near cancellation, refine the coefficients and t against the original
// transform, not the ill-scaled projection. Linearize at five independent
// parameter values. QR eliminates q1,q2,q6 locally and stacks the two
// remaining conditions for one shared update (at most six unknowns).
template<class C>
bool polish_factor(C& capture,const Chain& ch,const Work& wk,Formula& f){
    const int d=int(f.M[6]),n=2*(d+1);
    int anchor=0;
    for(int j=1;j<6;j++)if(std::abs(f.M[j])>std::abs(f.M[anchor]))anchor=j;
    double A[12][6]={},rhs[12]={};Q update;
    for(int i=0;i<5;i++){
        const double x=TAU*i/5.-PI,c=std::cos(.5*x),s=std::sin(.5*x);
        Q q;
        if(!fixed_at(ch,wk.W,f,x,q))return false;
        System e;e.evaluate(capture.rb,capture.T,q);
        if(!(e.residual<1.e-7))return false;
        double J[12][6]={},b[12]={};Q dq;
        const int col[]={0,1,5,3,f.kind>0?4:2};
        for(int r=0;r<6;r++){
            for(int j=0;j<5;j++)J[r][j]=e.J[r][(ch.k+col[j])%6];
            b[r]=e.error[r];
        }
        J[6][5]=1.;
        if(!qr_step(J,b,dq.data()))return false;
        double p[]={d==1?c:c*c,d==1?s:c*s,d==1?0.:s*s};
        double a0=0.,b0=0.;
        for(int j=0;j<3;j++){a0+=p[j]*f.M[j];b0+=p[j]*f.M[3+j];}
        const double z=2./(a0*a0+b0*b0);
        for(int k=0;k<2;k++){
            const int r=2*i+k;
            for(int j=0;j<6;j++)A[r][j]=J[3+k][4]*z*p[j%3]*(j<3?-b0:a0);
            A[r][anchor]=k?0.:J[3][3];
            rhs[r]=A[r][anchor]*dq[3]+J[3+k][4]*dq[4];
        }
    }
    if(n==4){A[10][2]=1.;A[11][5]=1.;}
    if(!qr_step(A,rhs,update.data())||sq(update)>1.e-12)return false;
    f.middle=wrap(f.middle+update[anchor]);
    for(int j=0;j<6;j++)if(j!=anchor)f.M[j]+=update[j];
    if(d==1)f.M[2]=f.M[5]=0.;
    Poly rows[MAXR];double scale=0.;
    const double c=std::cos(f.middle),s=std::sin(f.middle);
    for(int i=0;i<wk.n;i++){
        transform(wk.R+27*i,c,s,f.kind<0,rows[i]);
        for(const auto& r:rows[i].p)for(double z:r)scale=std::max(scale,std::abs(z));
    }
    return primitive(f.M)&&divides(rows,wk.n,f.M,scale);
}

template<class C>
bool commit(C& capture,const Chain& ch,const Work& wk,const Formula& f){
    auto& res=capture.res;
    for(const auto& b:res.f)if(std::abs(b.kind)>=1 && std::abs(b.kind)<=3 && ch.k!=res.chain.k)
        return false; // do not replace the lift used by a different chart
    bool covered=!res.f.empty();
    for(int i=0;i<16;i++){
        Q q;
        if(!fixed_at(ch,wk.W,f,PI*i/8.-PI,q)||!capture.valid(q,1.e-12))return false;
        if(covered&&!res.covers(q))covered=false;
    }
    if(!covered){
        res.chain=ch;std::copy_n(wk.W,16,res.W);
        res.f.push_back(f);
    }
    return true;
}
} // namespace fixed6

template<class C>
bool fixed_factors(C& capture,const Chain& ch,const Work& wk,double t,int rank){
    if(rank<2)return false;
    // A slightly displaced hidden root can overestimate the pivot rank
    // when all rows nearly cancel. Retry the admissible ranks in that case.
    const double c=std::cos(t),s=std::sin(t);
    bool weak=true;
    for(int i=0;weak&&i<wk.n;i++)for(int j=0;j<9;j++){
        const double* p=wk.R+27*i+9*(j/3)+j%3;
        if(std::abs(p[0]+c*p[3]+s*p[6])>.01){weak=false;break;}
    }
    if(rank>4&&!weak)return false;
    for(int r=std::min(4,rank);r>=2;r=(r>2&&weak)?2:0){
        const double refined=fixed6::sharpen(wk,t,r);
        for(bool swap:{false,true}){
            Formula f;f.kind=swap?-3:3;f.axis=(ch.k+(swap?4:2))%6;f.middle=refined;
            bool exact=false;
            if(!fixed6::extract(wk,refined,swap,r,f.M,exact))continue;
            if(weak){
                Formula better=f;
                if(fixed6::polish_factor(capture,ch,wk,better)){f=better;exact=true;}
            }
            if(exact&&fixed6::commit(capture,ch,wk,f))return true;
        }
    }
    return false;
}

// Slow path for a non-affine rank-five witness. Two adjacent stationary
// joints in its tangent give candidate constant angles only. Require a
// polynomial identity for every row and verify the nonlinear lift as above.
template<class C>
bool fixed_univariate(C& capture,const Q& q,const Q& tangent){
    for(int j=0;j<6;j++)if(std::abs(tangent[j])<1.e-9)for(int step:{-1,1}){
        const int k=(j+step+6)%6,axis=(j-step+6)%6;
        if(std::abs(tangent[k])>=1.e-9||std::abs(tangent[axis])<=1.e-9)continue;
        Chain ch; Work wk;
        make_chain(capture.rb,(j+3)%6,capture.T,ch);
        equations_routes(capture.rb,ch,wk);
        Formula f;f.kind=3*step;f.axis=axis;f.middle=q[j];
        f.M[0]=-std::sin(.5*q[k]);f.M[3]=std::cos(.5*q[k]);
        fixed6::Poly rows[MAXR];double scale=0.;
        const double c=std::cos(q[j]),s=std::sin(q[j]);
        for(int i=0;i<wk.n;i++){
            fixed6::transform(wk.R+27*i,c,s,step<0,rows[i]);
            for(const auto& r:rows[i].p)for(double z:r)scale=std::max(scale,std::abs(z));
        }
        if(!fixed6::divides(rows,wk.n,f.M,scale))continue;
        Q check;
        if(!fixed_at(ch,wk.W,f,q[axis],check)||sq(delta(q,check))>1.e-16)continue;
        if(fixed6::commit(capture,ch,wk,f))return true;
    }
    return false;
}
