// Two different hidden angles have unused slots after certified simple rows.
// At each possible pair of residual arcs reduce the loop to four free angles.
// The two products of two dual quaternions have to agree up to an overall
// sign. Thus a nonzero 8-vector exists in the kernel of the 8x8 column matrix.
namespace cross_arcs {
inline bool exclude(const Chain& c,int h,double x,int k,double y,double band,int offset) {
    int u[4],count=0;
    for(int i=0;i<6;i++)if(i!=h && i!=k)u[count++]=i;
    double a[4][8],r[8],t[8];
    for(int i=0;i<4;i++){
        std::copy_n(c.g[(u[i]+6-c.k)%6],8,a[i]);
        int end=u[(i+1)%4];
        for(int j=(u[i]+1)%6;j!=end;j=(j+1)%6){
            const double half=.5*(j==h?x:y),co=std::cos(half),si=std::sin(half);
            dq_kright(a[i],1,t);
            for(int m=0;m<8;m++)r[m]=co*a[i][m]+si*t[m];
            dqmul(r,c.g[(j+6-c.k)%6],a[i]);
        }
    }
    // The transposed matrix suffices. Each embedded column contains
    // a subset of the normalized links. A half-angle derivative is
    // half of another such column, with that joint offset by pi.
    double M[8][8];
    for(int half=0;half<2;half++){
        const int j=offset+2*half;
        for(int l=0;l<2;l++){
            if(!l)std::copy_n(a[j],8,r);else dq_kright(a[j],1,r);
            dqmul(r,a[(j+1)%4],t);
            for(int m=0;m<2;m++){
                double* out=M[4*half+l+2*m];
                if(m)dq_kleft(t,1,r);else std::copy_n(t,8,r);
                if(half)dq_conj(r,out);else std::copy_n(r,8,out);
            }
        }
    }
    double W[8][8],X[8][8]={};
    std::memcpy(W,M,sizeof(W)); for(int i=0;i<8;i++)X[i][i]=1.;
    for(int i=0;i<8;i++){
        int p=i; for(int l=i+1;l<8;l++)if(std::abs(W[l][i])>std::abs(W[p][i]))p=l;
        if(!(std::abs(W[p][i])>1.e-11))return false;
        if(p!=i){std::swap(W[i],W[p]);std::swap(X[i],X[p]);}
        double inv=1./W[i][i];
        for(int k=i+1;k<8;k++)W[i][k]*=inv;
        for(int k=0;k<8;k++)X[i][k]*=inv;
        for(int l=0;l<8;l++)if(l!=i){
            double f=W[l][i];
            for(int k=i+1;k<8;k++)W[l][k]-=f*W[i][k];
            for(int k=0;k<8;k++)X[l][k]-=f*X[i][k];
        }
    }
    double n=0,res=0;
    for(int i=0;i<8;i++){
        double z[8]={};z[i]=-1.;
        for(int l=0;l<8;l++){
            n+=X[i][l]*X[i][l];
            for(int j=0;j<8;j++)z[j]+=X[i][l]*M[l][j];
        }
        for(double v:z)res+=v*v;
    }
    // With |T-B|<=2 the translation of a column is bounded by 3.
    // sqrt(8) * 0.5 * hypot(1,3/2) < 2.56.
    return std::sqrt(res)+std::sqrt(n)*(2.6*band+1.e-10) < .95;
}
struct Cache{
    joint_check::Arcs ar;
    int n=0,h=-1;
    void store(int m,int hid,const double* Q,const RootSpectrum& s,int nr){
        if(n==m || m<1||nr<=m||nr>16||nr>m+4)return;
        ar.n=0;
        if(ar.get(s,nr,hid,Q,m) && ar.n<=2){h=hid;n=m;}
    }
    bool check(const Robot& rb,const double* T,int m,const double* Q,int hid,
               const RootSpectrum& s,int nr,const Chain& c){
        if(m!=n||!n||h==hid||nr<=m||nr>16||nr>m+4)return false;
        joint_check::Arcs other;
        if(!other.get(s,nr,hid,Q,m) || ar.n*other.n>4)return false;
        using namespace near_bound;
        if(!(norm(add(col(T,3),col(rb.B,3),-1.))<2. && norm(col(rb.B,3))<4. && rigid_links(rb)))return false;
        for(int i=0;i<ar.n;i++)for(int k=0;k<other.n;k++){
            const double band=ar.tol+other.tol;
            if(!exclude(c,h,ar.angle[i],hid,other.angle[k],band,0)&&
               !exclude(c,h,ar.angle[i],hid,other.angle[k],band,1))return false;
        }
        double rad[16];
        for(int k=0;k<m;k++){
            rad[k]=fold::radius(rb,T,Q+6*k,fold::RootKind::Normal);
            if(!fold::disjoint(Q,rad,k))return false;
        }
        return true;
    }
};
}
