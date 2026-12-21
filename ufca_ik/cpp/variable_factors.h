#pragma once
// Variable-t elimination, included inside namespace families.
// Each 3x3 minor of K(t,x) in K(t,x) phi(y)=0 is homogeneous of degree
// six in each projective half angle. Extract their common binary form in
// x, then recover its primitive polynomial dependence on t. No joint
// samples from a traced curve, mechanical axis tests or reference IK used.
namespace elim6 {
template<int N> using Vec=std::array<double,N>;

// Full pivoting. Return nullity, with up to cap normalized right-kernel
// vectors. A zero row or an undetermined projection is never a solution.
template<std::size_t N>
int nullspace(std::array<double,N>* a,int m,int n,double tol,
              std::array<double,N>* out,int cap){
    int p[N],r=0;
    for(int i=0;i<n;i++)p[i]=i;
    double scale=0.;
    for(;r<m && r<n;r++){
        int i0=r,j0=r;double best=0.;
        for(int i=r;i<m;i++)for(int j=r;j<n;j++){
            double z=std::abs(a[i][j]);
            if(z>best){best=z;i0=i;j0=j;}
        }
        if(!r)scale=best;
        if(!(best>tol*scale))break;
        if(i0!=r)std::swap(a[r],a[i0]);
        if(j0!=r){
            for(int i=0;i<m;i++)std::swap(a[i][j0],a[i][r]);
            std::swap(p[j0],p[r]);
        }
        for(int i=r+1;i<m;i++){
            double z=a[i][r]/a[r][r];
            if(z!=0.)for(int j=r+1;j<n;j++)a[i][j]-=z*a[r][j];
        }
    }
    if(n-r>cap)return n-r;
    for(int f=r;f<n;f++){
        auto& u=out[f-r];u.fill(0.);u[p[f]]=1.;
        double norm=1.;
        for(int i=r-1;i>=0;i--){
            double z=a[i][f];
            for(int j=i+1;j<r;j++)z+=a[i][j]*u[p[j]];
            u[p[i]]=-z/a[i][i];norm+=u[p[i]]*u[p[i]];
        }
        for(int i=0;i<n;i++)u[i]/=std::sqrt(norm);
    }
    return n-r;
}

// Fast path. If the whole right kernel is a one- or two-dimensional
// tensor span, project it column-wise before forming any cubic minor.
// A plane in phi(x) is already a binary quadratic in the half angle.
inline int projected(double h[][9],int n,Vec<7>& g){
    Vec<9> h0[MAXR],z[2];
    for(int i=0;i<n;i++)std::copy_n(h[i],9,h0[i].begin());
    int d=nullspace(h0,n,9,1.e-10,z,2);
    if(d<1||d>2)return -1;
    g.fill(0.);
    if(d==1){
        auto v=z[0].data();
        if(std::abs(v[0])<.1)return -1;
        for(int i=0;i<3;i++){
            if(!i && std::abs(v[0]*v[0]-v[1]*v[1]-v[2]*v[2])>1.e-9)return -1;
            for(int j=0;j<3;j++)
                if(std::abs(v[3*i+j]*v[0]-v[3*i]*v[j])>1.e-9)return -1;
        }
        if(std::abs(v[0]*v[0]-v[3]*v[3]-v[6]*v[6])>1.e-9)return -1;
        double a=.5*std::atan2(v[6]/v[0],v[3]/v[0]);
        g[0]=-std::sin(a);g[1]=std::cos(a);
    }else{
        Vec<3> a[6],r;
        for(int i=0;i<6;i++)for(int j=0;j<3;j++)a[i][j]=z[i/3][3*j+i%3];
        if(nullspace(a,6,3,1.e-9,&r,1)!=1)return -1;
        g[0]=r[0]+r[1];g[1]=2.*r[2];g[2]=r[0]-r[1];
        double norm=std::sqrt(chart6::dotn<3>(g.data(),g.data()));
        for(int i=0;i<3;i++)g[i]/=norm;
    }
    return d;
}
// In the binary sextic ideal, the degree-11 piece consists of all
// multiples of the GCD. The orthogonal complement annihilates every
// monomial shift of that GCD, a small linear system for its coefficients.
inline int gcd6(const Work& w,double t,bool flip,Vec<7>& g){
    double c=std::cos(t),s=std::sin(t),h[MAXR][9];
    for(int i=0;i<w.n;i++)for(int j=0;j<9;j++){
        auto r=w.R+27*i+(flip?9*(j%3)+j/3:9*(j/3)+j%3);
        h[i][j]=r[0]+c*r[3]+s*r[6];
    }
    int projected_degree=projected(h,w.n,g);
    if(projected_degree>0)return projected_degree;
    int n=chart6::orth(h,w.n,8);
    if(n<3||n>8)return -1;
    double a[8][3][3];
    for(int i=0;i<n;i++)for(int j=0;j<3;j++){
        a[i][0][j]=h[i][j]+h[i][3+j];
        a[i][1][j]=2.*h[i][6+j];
        a[i][2][j]=h[i][j]-h[i][3+j];
    }
    double minors[56][7]={};int m=0;
    for(int i=0;i<n-2;i++)for(int j=i+1;j<n-1;j++){
        double cross[5][3]={};
        for(int x=0;x<3;x++)for(int y=0;y<3;y++)
            cross_add(cross[x+y],a[i][x],a[j][y]);
        for(int k=j+1;k<n;k++,m++)
            for(int l=0;l<5;l++)for(int z=0;z<3;z++)
                minors[m][l+z]+=chart6::dotn<3>(cross[l],a[k][z]);
    }
    int r=chart6::orth(minors,m,6);
    if(r<1||r>6)return -1;
    Vec<12> mac[36]={},null[4];
    for(int i=0;i<r;i++)for(int j=0;j<6;j++)
        std::copy_n(minors[i],7,mac[6*i+j].begin()+j);
    int d=nullspace(mac,6*r,12,2.e-9,null,4);
    if(d<1||d>4)return -1;
    Vec<7> test[48]={};
    int l=0;
    for(int i=0;i<d;i++)for(int j=0;j<12-d;j++)
        std::copy_n(null[i].begin()+j,d+1,test[l++].begin());
    return nullspace(test,l,d+1,2.e-8,&g,1)==1?d:-1;
}

inline void powers(double t,int n,double* p){
    double c=std::cos(t*.5),s=std::sin(t*.5);
    p[0]=1.;
    for(int i=1;i<=n;i++){
        p[i]=p[i-1]*s;
        for(int j=0;j<i;j++)p[j]*=c;
    }
}

using Poly=std::array<long double,37>;
inline Poly operator+(Poly a,const Poly& b){for(int i=0;i<37;i++)a[i]+=b[i];return a;}
inline Poly operator-(Poly a,const Poly& b){for(int i=0;i<37;i++)a[i]-=b[i];return a;}
inline Poly operator*(long double x,Poly p){for(auto& v:p)v*=x;return p;}
inline Poly operator*(const Poly& a,const Poly& b){
    Poly p={};
    for(int i=0;i<37;i++)if(a[i])for(int j=0;j+i<37;j++)p[i+j]+=a[i]*b[j];
    return p;
}
// Real roots on a compact interval by derivative isolation. Apply twice,
// reversing coefficients to cover infinity, including the periodic seam.
inline long double value(const Poly& a,int n,long double x){
    long double y=a[n];while(n)y=y*x+a[--n];return y;
}
inline int isolate(const Poly& a,int n,long double *roots){
    while(n>0 && !a[n])n--;
    if(!n)return 0;
    long double b[39],scale=0.;Poly da={};
    for(int i=0;i<=n;i++){
        scale+=std::abs(a[i]);
        if(i)da[i-1]=a[i]*i;
    }
    int k=isolate(da,n-1,b+1)+1;b[0]=-1.;b[k]=1.;
    long double last=0.,tol=scale*3.e-16L;
    int count=0;
    for(int i=0;i<=k;i++){
        auto z=value(a,n,b[i]);
        if(std::abs(z)<=tol)z=0.;
        long double x=b[i];
        if(z && z*last<0.){
            long double lo=b[i-1],hi=b[i];
            for(int j=0;j<62;j++){
                x=(lo+hi)*.5L;
                if(value(a,n,x)*last>0.)lo=x;else hi=x;
            }
        }else if(z){last=z;continue;}
        if((!count||x-roots[count-1]>1.e-14L)&&count<n)roots[count++]=x;
        last=z;
    }
    return count;
}
inline int angles(Poly p,int n,double* a){
    int m=0;
    for(int side=0;side<2;side++){
        long double r[37];
        int k=isolate(p,n,r);
        for(int i=0;i<k;i++){
            double x=wrap(2.*std::atan2(side?1.:double(r[i]),side?double(r[i]):1.));
            bool dup=false;
            for(int j=0;j<m;j++)if(std::abs(wrap(a[j]-x))<1.e-9)dup=true;
            if(!dup){if(m==n)return -1;a[m++]=x;}
        }
        std::reverse(p.begin(),p.begin()+n+1);
    }
    return m;
}
struct Factor {
    bool flip=false;
    int dx=0,dt=0;
    // coeff[i*(dt+1)+j] multiplies X0^(dx-i) X1^i T0^(dt-j) T1^j.
    Vec<35> coeff{};
    void at(double t,double* g)const{
        double v[7];powers(t,dt,v);
        for(int j=0;j<=dx;j++){
            g[j]=0.;
            for(int k=0;k<=dt;k++)g[j]+=v[k]*coeff[j*(dt+1)+k];
        }
    }
    bool init(const Work& w,bool transpose=false){
        flip=transpose;
        constexpr int n=15;
        Vec<7> g[n];double t[n];
        for(int i=0;i<n;i++){
            t[i]=TAU*(i+.327)/n-PI;
            int d=gcd6(w,t[i],flip,g[i]);
            if(d<1 || (i && d!=dx))return false;
            dx=d;
        }
        // Each node provides a projective coefficient vector, not samples
        // of a solution branch. Find the least degree consistent with all
        // vectors. The last two independent nodes are held out.
        for(dt=0;dt<=6;dt++){
            Vec<35> sys[4*n]={};
            int m=0,N=(dt+1)*(dx+1);
            for(int i=0;i<n-2;i++){
                double b[7];powers(t[i],dt,b);
                int p=0;
                for(int j=1;j<=dx;j++)if(std::abs(g[i][j])>std::abs(g[i][p]))p=j;
                for(int j=0;j<=dx;j++)if(j!=p){
                    for(int k=0;k<=dt;k++){
                        sys[m][j*(dt+1)+k]=b[k]*g[i][p];
                        sys[m][p*(dt+1)+k]=-b[k]*g[i][j];
                    }
                    m++;
                }
            }
            if(nullspace(sys,m,N,1.e-9,&coeff,1)!=1)continue;
            for(int i=0;i<n;i++){
                double v[5];at(t[i],v);
                double d=0.,e=0.,u=0.;
                for(int j=0;j<=dx;j++){d+=v[j]*g[i][j];u+=v[j]*v[j];}
                for(int j=0;j<=dx;j++)e+=std::pow(v[j]-d*g[i][j],2);
                if(!(e<1.e-16*u))return false;
            }
            return true;
        }
        return false;
    }
    bool cuts(std::vector<double>& out)const{
        if(dx==1)return true;
        Poly a[5]={};
        for(int j=0;j<=dx;j++)for(int k=0;k<=dt;k++)a[j][k]=coeff[j*(dt+1)+k];
        const auto& [A,B,C,D,E]=a;
        Poly disc;
        if(dx==2)disc=B*B-4.L*A*C;
        else if(dx==3)disc=B*B*C*C-4.L*A*C*C*C-4.L*B*B*B*D-27.L*A*A*D*D+18.L*A*B*C*D;
        else {
            auto I=12.L*A*E-3.L*B*D+C*C;
            auto J=72.L*A*C*E+9.L*B*C*D-27.L*A*D*D-27.L*B*B*E-2.L*C*C*C;
            disc=4.L*I*I*I-J*J;
        }
        int degree=dt*(2*dx-2);
        long double scale=0.;
        for(auto x:disc)scale=std::max(scale,std::abs(x));
        if(scale<1.e-17L)return false;
        double t[36];
        int n=angles(disc,degree,t);
        if(n<0)return false;
        for(int i=0;i<n;i++)if(std::abs(t[i])<PI-1.e-10)out.push_back(t[i]);
        std::sort(out.begin(),out.end());
        return true;
    }
    int roots(double t,double *x)const{
        double a[5];at(t,a);
        if(dx==1){
            if(a[0]*a[0]+a[1]*a[1]<1.e-24)return -1;
            x[0]=std::atan2(-2.*a[0]*a[1],a[1]*a[1]-a[0]*a[0]);return 1;
        }
        if(dx==2){
            double A=a[0]+a[2],B=a[0]-a[2],C=a[1],R=B*B+C*C,D=R-A*A;
            if(R+A*A<1.e-24)return -1;
            if(D< -5.e-12*(R+A*A))return 0;
            double h=D<=5.e-13*(R+A*A)?0.:std::sqrt(D);
            x[0]=std::atan2(-A*C+h*B,-A*B-h*C);
            if(!h)return 1;
            x[1]=std::atan2(-A*C-h*B,-A*B+h*C);return 2;
        }
        Poly p={};std::copy_n(a,dx+1,p.begin());
        return angles(p,dx,x);
    }
};
} // namespace elim6
