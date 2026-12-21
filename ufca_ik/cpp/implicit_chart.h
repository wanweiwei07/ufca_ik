#pragma once
// Included by algebraic_family.h for the variable middle-angle equations.
namespace chart6 {
template<int N> static double dotn(const double *a, const double *b) {
    double s=0.; for(int j=0;j<N;j++)s+=a[j]*b[j]; return s;
}
template<int N> static int orth(double a[][N],int n,int cap) {
    // Pivoted row orthogonalization. Refuse ranks above cap.
    for(int i=0;i<n;i++) {
        int best=i;double m=0.;
        for(int j=i;j<n;j++) {
            double d=dotn<N>(a[j],a[j]);
            if(d>m){m=d;best=j;}
        }
        if(m<1.e-20)return i;
        if(i==cap)return i+1;
        double inv=1./std::sqrt(m);
        if(best!=i)std::swap(a[best],a[i]);
        for(double &x:a[i])x*=inv;
        for(int j=i+1;j<n;j++){
            double d=dotn<N>(a[j],a[i]);
            for(int k=0;k<N;k++)a[j][k]-=a[i][k]*d;
        }
    }
    return n;
}
struct Form {
    double offset[3], E[2][10], O[3][4];
    double coeff[2][3][3],pole[2],disc[3];
    bool init(const Work &w) {
        double z[MAXR][27];
        for(int i=0;i<w.n;i++)std::copy_n(w.R+27*i,27,z[i]);
        if(orth(z,w.n,6)!=6)return false;
        int pos=0;
        for(int stride:{9,3,1}){
            // Going from Q to QR in the projected triplet changes the cosine
            // and sine coefficients by a rotation. An orthonormal row basis
            // gives an intrinsic direction for each of the three phases.
            double a=0.,b=0.;
            for(int i=0;i<6;i++)for(int j=0;j<27;j++)if((j/stride)%3==0){
                a+=z[i][j]*z[i][j+stride]; b+=z[i][j]*z[i][j+stride*2];
            }
            double d=std::hypot(a,b);
            if(!(d>1.e-10))return false;
            a/=d;b/=d;offset[pos++]=std::atan2(b,a);
            for(int i=0;i<6;i++)for(int j=0;j<27;j++)if((j/stride)%3==0){
                double c=z[i][j+stride],s=z[i][j+2*stride];
                z[i][j+stride]=c*a+s*b;
                z[i][j+2*stride]=s*a-c*b;
            }
        }
        const int e[5]={0,9,1,10,20},o[4]={2,11,18,19};
        double even[6][10],odd[6][8],axis[6][4];
        for(int i=0;i<6;i++){
            for(int j=0;j<5;j++){
                if(std::abs(z[i][6+e[j]])>1.e-9)return false;
                even[i][j]=z[i][e[j]];even[i][j+5]=z[i][3+e[j]];
            }
            for(int j=0;j<4;j++){
                odd[i][j]=z[i][o[j]];odd[i][j+4]=z[i][o[j]+3];
                axis[i][j]=z[i][o[j]+6];
            }
        }
        if(orth(even,6,2)!=2 || orth(axis,6,1)!=1)return false;
        for(int i=0;i<6;i++)for(int j:{0,4}){
            double d=dotn<4>(odd[i]+j,axis[0]);
            for(int k=0;k<4;k++)odd[i][k+j]-=axis[0][k]*d;
        }
        if(orth(odd,6,1)!=1)return false;
        // The six-dimensional original row space lies in the space generated
        // by the two even rows, axis*(1,cos t,sin t), and one odd row.
        // Equality of dimensions makes the separated constraints valid.
        for(int i=0;i<2;i++)std::copy_n(even[i],10,E[i]);
        std::copy_n(axis[0],4,O[0]);
        std::copy_n(odd[0],4,O[1]);std::copy_n(odd[0]+4,4,O[2]);
        return reduce();
    }


    static double det3(const double m[3][4],int skip) {
        int i=skip==0?1:0, j=skip<=1?2:1, k=skip<=2?3:2;
        return m[0][i]*(m[1][j]*m[2][k]-m[1][k]*m[2][j])
              -m[0][j]*(m[1][i]*m[2][k]-m[1][k]*m[2][i])
              +m[0][k]*(m[1][i]*m[2][j]-m[1][j]*m[2][i]);
    }
    // Also eliminate the common linear factor of the three cubic
    // coefficients of the resultant. Its root h is common iff the right
    // kernel contains (1,h,h^2,h^3). Check the division residual.
    static bool deflate(const double m[3][4],double d[3][3],double &h) {
        double z[4];for(int i=0;i<4;i++)z[i]=(i%2?-1.:1.)*det3(m,i);
        const double norm=dotn<3>(z,z),tail=dotn<3>(z+1,z+1);
        if(!(norm>0.))return false;
        const double cross=dotn<3>(z,z+1);
        h=tail>norm?tail/cross:cross/norm;
        if(!std::isfinite(h))return false;
        for(int i=0;i<3;i++){
            double rem;
            if(std::abs(h)<=1.){
                d[i][2]=m[i][3];d[i][1]=m[i][2]+h*d[i][2];d[i][0]=m[i][1]+h*d[i][1];
                rem=m[i][0]+h*d[i][0];
            }else{
                d[i][0]=-m[i][0]/h;d[i][1]=(d[i][0]-m[i][1])/h;d[i][2]=(d[i][1]-m[i][2])/h;
                rem=m[i][3]-d[i][2];
            }
            if(std::abs(rem)>1.e-8*std::sqrt(dotn<4>(m[i],m[i])))return false;
        }
        return true;
    }
    // Roots of the reduced discriminant and of u,v = +/-1 give candidate
    // changes in the real fibre. Also split at poles of the resultants.
    // Additional constraints in complete() can restrict these intervals.
    bool reduce() {
        double P[4][3]={},Q[4][2]={};
        for(int l=0;l<4;l++){
            for(int i=0;i<2;i++)for(int j=0;j<2;j++)
                P[l][i+j]+=E[0][i*5+l]*E[1][j*5+4]-E[1][i*5+l]*E[0][j*5+4];
            int x=l%2,y=2+l/2;
            for(int j=0;j<2;j++)Q[l][j]=O[0][x]*O[1+j][y]-O[0][y]*O[1+j][x];
        }
        for(int side=0;side<2;side++){
            double m[3][4]={};
            int a=1+side,b=2-side;
            for(int i=0;i<3;i++)for(int j=0;j<2;j++){
                m[0][i+j]+=P[a][i]*Q[3][j]-P[3][i]*Q[a][j];
                m[1][i+j]+=P[0][i]*Q[3][j]+P[a][i]*Q[b][j]-P[b][i]*Q[a][j]-P[3][i]*Q[0][j];
                m[2][i+j]+=P[0][i]*Q[b][j]-P[b][i]*Q[0][j];
            }
            if(!deflate(m,coeff[side],pole[side]))return false;
        }
        // D_side = (c - pole[1-side])^2 * disc(c). Keep the reduced
        // discriminant for evaluating both resultants at removable poles.
        double d[5]={};
        auto m=coeff[0];
        for(int i=0;i<3;i++)for(int j=0;j<3;j++)
            d[i+j]+=m[1][i]*m[1][j]-4.*m[0][i]*m[2][j];
        double scale=std::sqrt(dotn<5>(d,d));
        for(int n:{4,3}){
            if(std::abs(pole[1])<=1.){
                for(int j=n-1;j>=0;j--)d[j]+=pole[1]*d[j+1];
                if(std::abs(d[0])>1.e-7*scale)return false;
                for(int j=0;j<n;j++)d[j]=d[j+1];
            }else{
                d[0]=-d[0]/pole[1];
                for(int j=1;j<n;j++)d[j]=(d[j-1]-d[j])/pole[1];
                if(std::abs(d[n]-d[n-1])>1.e-7*scale)return false;
            }
        }
        std::copy_n(d,3,disc);
        return true;
    }
    int cuts(double *t) const {
        int count=0;
        auto add=[&](double v) {
            if(std::abs(v)<1.+1.e-11){
                const double u=std::acos(std::clamp(v,-1.,1.));
                for(auto z:{-u,u}){
                    auto x=wrap(offset[1]+z);
                    if(x>-PI+1.e-10 && x<PI-1.e-10)t[count++]=x;
                }
            }
        };
        auto quad=[&](const double *p) {
            double d=p[1]*p[1]-4*p[2]*p[0];
            if(d< -1.e-10*(p[1]*p[1]+std::abs(4*p[2]*p[0])))return;
            double h=-.5*(p[1]+std::copysign(std::sqrt(std::max(d,0.)),p[1]));
            if(p[2])add(h/p[2]);
            if(h)add(p[0]/h);
        };
        for(int side=0;side<2;side++){
            add(pole[side]);
            auto m=coeff[side];
            for(double sign:{-1.,1.}){
                double p[3];for(int j=0;j<3;j++)p[j]=m[0][j]+sign*m[1][j]+m[2][j];
                quad(p);
            }
            if(side==0)quad(disc);
        }
        std::sort(t,t+count);
        int n=0;
        for(int i=0;i<count;i++)if(!n||t[i]-t[n-1]>1.e-8)t[n++]=t[i];
        return n;
    }
    // Return all algebraic pairs at this t. No integration, no Newton steps.
    int pairs(double t,double *x,double *y,bool at_cut=false) const {
        double c=std::cos(t-offset[1]),o[4];
        const double *a=O[0];
        for(int i=0;i<4;i++)o[i]=O[1][i]+c*O[2][i];
        auto value=[c](const double *p){return p[0]+c*(p[1]+c*p[2]);};
        double D=value(disc);
        const double tol=3.e-13*std::sqrt(dotn<3>(disc,disc));
        if(D< -tol)return 0;
        double root=D<=tol?0.:std::sqrt(D);
        // At a common zero of the bilinear equations P,Q the derivatives
        // of the u and v resultants are det d(P,Q)/d(u,v) and its negative.
        // Use opposite *signed* square roots so the pair survives a pole.
        auto get=[&](int i,double sign){
            const auto m=coeff[i];
            double A=value(m[0]),B=value(m[1]),C=value(m[2]);
            double r=sign*(c-pole[1-i])*root;
            if(std::abs(B-r)>=std::abs(B+r))return A?(r-B)/(2.*A):2.;
            return -2.*C/(B+r);
        };
        int m=0;
        for(int j=0;j<(root?2:1);j++){
            double u=get(0,j?1.:-1.),v=get(1,j?-1.:1.);
            if(!(std::abs(u)<=1.+1.e-9 && std::abs(v)<=1.+1.e-9))continue;
            // A pair of zero sines is a fold of the simultaneous reflection.
            if(std::abs(1.-u*u)+std::abs(1.-v*v)<1.e-8){
                // A caller can supply an exact fold in a different angle
                // origin. Test the unsquared rows before taking sqrt(eps).
                double U=std::copysign(1.,u),V=std::copysign(1.,v),err=0.;
                for(auto& row:E){
                    auto f=[&](int k){return row[k]+U*row[k+1]+V*row[k+2]+U*V*row[k+3];};
                    err=std::max(err,std::abs(f(0)+c*f(5)));
                }
                if(err<(at_cut?1.e-10:1.e-13)){u=U;v=V;}
            }
            // Scale a null vector of the odd 2x2 system using the larger sine.
            double aa=a[0]+a[1]*u,bb=a[2]+a[3]*v;
            double cc=o[0]+o[1]*u,dd=o[2]+o[3]*v;
            if(cc*cc+dd*dd>aa*aa+bb*bb){aa=cc;bb=dd;}
            double sx,sy;
            if(std::abs(aa)+std::abs(bb)<1.e-13)return -1;
            if(std::abs(aa)>std::abs(bb)){
                sx=std::sqrt(std::max(0.,1-u*u));sy=-sx*bb/aa;
            } else {
                sy=std::sqrt(std::max(0.,1-v*v));sx=-sy*aa/bb;
            }
            double xv=std::atan2(sx,u),yv=std::atan2(sy,v);
            x[m]=offset[0]+xv;y[m++]=offset[2]+yv;
            if(std::abs(sx)+std::abs(sy)>1.e-13){x[m]=offset[0]-xv;y[m++]=offset[2]-yv;}
        }
        return m;
    }
};
} // namespace chart6
