#pragma once
// Included in namespace families. One projection of a mobile component.
// Motion owns all coefficients needed for random access, including W.
struct Motion {
    Chain ch;
    Work wk;
    chart6::Form form;
    elim6::Factor factor;
    bool separated=false;
    BranchGraph graph;
    std::vector<double> cuts, ranges;
    struct SignedLoop {double lo,hi;int sign;}; // 0 for a fold pair
    std::vector<SignedLoop> direct;
    bool rational=false;
    std::array<elim6::Vec<4>,6> maps{};

    void map_at(double t,Q& q)const{
        double c=std::cos(t/2.),s=std::sin(t/2.);
        for(int i=0;i<6;i++){
            auto& v=maps[i];
            double a=v[0]*c+v[1]*s,b=v[2]*c+v[3]*s;
            q[i]=std::atan2(2.*a*b,a*a-b*b);
        }
    }
    // A (1,1) projection sometimes extends to six projective linear
    // functions. Recover the additional coefficients from three exact
    // back substitutions. After clearing their positive denominators,
    // every FK entry has harmonic degree <= 6. Check 13 more phases.
    bool extend_maps(){
        double z[3][96];elim6::Vec<4> rows[3];
        for(int i=0;i<3;i++)if(evaluate(TAU*i/3.,z[i])!=1)return false;
        for(int k=0;k<6;k++){
            for(int i=0;i<3;i++){
                double c=std::cos(PI*i/3.),s=std::sin(PI*i/3.);
                double a=std::cos(z[i][k]/2),b=std::sin(z[i][k]/2);
                rows[i]={-b*c,-b*s,a*c,a*s};
            }
            auto& v=maps[k];
            if(elim6::nullspace(rows,3,4,1.e-10,&v,1)!=1||
               std::abs(v[0]*v[3]-v[1]*v[2])<1.e-8)return false;
        }
        for(int i=0;i<13;i++){
            Q q;map_at(TAU*(i+.25)/13.,q);
            if(!pose(q,1.e-11))return false;
        }
        return true;
    }

    bool pose(const Q& q,double tol=5.e-10)const{
        double a[16],b[16],r[16];
        for(int j=0;j<6;j++){
            double x=q[(j+ch.k)%6];
            rz_left(std::cos(x),std::sin(x),ch.G[j],r);
            if(!j)std::copy_n(r,16,a);
            else{mul44(a,r,b);std::copy_n(b,16,a);}
        }
        for(int j=0;j<12;j++)if(!(std::abs(a[j]-(j%5==0))<tol))return false;
        return true;
    }
    int pairs(double t,double* x,double* y,int sign=0)const{
        if(separated)return form.pairs(t,x,y,std::binary_search(cuts.begin(),cuts.end(),t));
        double xx[4],ct=std::cos(t),st=std::sin(t);
        int n=factor.roots(t,xx),m=0;
        if(n<0)return -1;
        for(int i=0;i<n;i++){
            if(sign && n==2 && i!=(sign<0))continue;
            double a[MAXR][3],c=std::cos(xx[i]),s=std::sin(xx[i]),yy[2];
            int jx=factor.flip?1:9,jy=10-jx;
            for(int j=0;j<wk.n;j++)for(int k=0;k<3;k++){
                const auto p=wk.R+27*j+k*jy;
                auto v=[&](int r){return p[r]+ct*p[r+3]+st*p[r+6];};
                a[j][k]=v(0)+c*v(jx)+s*v(2*jx);
            }
            int l=curve_entries::circle_null(a,wk.n,yy);
            for(int j=0;j<l;j++){
                x[m]=factor.flip?yy[j]:xx[i];
                y[m]=factor.flip?xx[i]:yy[j];m++;
            }
        }
        return m;
    }
    int evaluate(double t,double* out)const{
        if(rational){
            Q q;map_at(t,q);std::copy_n(q.data(),6,out);return 1;
        }
        // At a double root O(eps) drift in the fitted cut can split a
        // single pose by O(sqrt(eps)). Treat angles indistinguishable at
        // coefficient accuracy as the same endpoint for section queries.
        if(!separated && factor.dx==2)
            for(double u:cuts)if(std::abs(wrap(t-u))<1.e-12){t=u;break;}
        double x[8],y[8];int count=0;
        int n=pairs(t,x,y);
        if(n<0)return -1;
        auto append=[&](const Q& q){
            for(int i=0;i<count;i++){
                double d=0.;
                for(int j=0;j<6;j++){double a=wrap(q[j]-out[6*i+j]);d+=a*a;}
                if(d<1.e-22)return;
            }
            std::copy_n(q.data(),6,out+6*count++);
        };
        for(int i=0;i<n;i++){
            Q q;
            if(lift_unique(ch,wk.W,x[i],t,y[i],q)){
                if(pose(q,1.e-11)){append(principal(q));continue;}
                if(pose(q,1.e-5)){
                    // Occasional cancellation in the resultant. Correct
                    // the two roots once against the original rows at t.
                    double a=x[i],b=y[i];
                    curve_entries::correct_pair(wk,t,a,b);
                    if(std::abs(a-x[i])+std::abs(b-y[i])<1.e-5 &&
                       lift_unique(ch,wk.W,a,t,b,q)&&pose(q)){
                        append(principal(q));continue;
                    }
                }
            }
            // The remaining q2 lift can itself have two roots.
            double a[12];bool cont=false;
            int l=complete(ch,wk.W,x[i],t,y[i],a,0,&cont);
            if(cont)return -1;
            for(int j=0;j<l;j++){
                for(int k=0;k<6;k++)q[(k+ch.k)%6]=wrap(a[6*j+k]);
                if(pose(q))append(q);
            }
        }
        return count;
    }
    bool construct(const Chain& chain,const Work& w,int method){
        ch=chain;wk=w;
        separated=method==0;
        if(separated){
            double t[32];
            if(!form.init(w))return false;
            int n=form.cuts(t);if(n<0)return false;
            cuts.assign(t,t+n);
        }else if(!factor.init(w,method==2)||!factor.cuts(cuts))return false;
        double lo=-PI;
        for(size_t j=0;j<=cuts.size();j++){
            double hi=j==cuts.size()?PI:cuts[j],out[96];
            int n=evaluate(.5*(lo+hi),out);
            if(n<0)return false;
            if(n){
                int k=int(ranges.size());
                if(k && ranges[k-2]==lo && ranges[k-1]==n)ranges[k-2]=hi;
                else ranges.insert(ranges.end(),{lo,hi,double(n)});
            }
            lo=hi;
        }
        return !ranges.empty();
    }
    // Require one full lift for each root and retain the sign of the
    // quadratic radical. Unlike root sorting, this survives ±pi in x.
    bool sheet(double t,int sign,Q& q)const{
        double x[8],y[8];
        if(pairs(t,x,y,sign)!=1)return false;
        if(!lift_unique(ch,wk.W,x[0],t,y[0],q)||!pose(q))return false;
        q=principal(q);
        return true;
    }
    bool signed_projection(){
        if(separated||factor.dx>2)return false;
        double z[96];
        if(cuts.empty()){
            // Coefficients change sign on the seam for odd t degree.
            // A quadratic then exchanges its two real roots after one turn.
            for(int i=0;i<12;i++)if(evaluate(PI*i/6.-PI,z)!=factor.dx)return false;
            if(factor.dx==1 && factor.dt==1)rational=extend_maps();
            if(factor.dx==2 && factor.dt%2)direct.push_back({-PI,3.*PI,1});
            else{
                direct.push_back({-PI,PI,1});
                if(factor.dx==2)direct.push_back({-PI,PI,-1});
            }
        }else{
            if(cuts.size()%2)return false;
            int last=-1,first=-1;
            for(int i=0;i<int(cuts.size());i++){
                double a=cuts[i],b=i+1<int(cuts.size())?cuts[i+1]:cuts[0]+TAU;
                if(evaluate(a,z)!=1)return false;
                int n=evaluate(.5*(a+b),z);
                if((n!=0&&n!=2)||n==last)return false;
                if(!i)first=n;
                last=n;
                if(n)direct.push_back({a,b,0});
            }
            if(last==first)return false;
        }
        for(int i=0;i<int(direct.size());i++)for(int j=0;j<12;j++){
            Q q;if(!get(i,j/12.,q))return false;
        }
        return !direct.empty();
    }
    int size()const{return direct.empty()?graph.size():int(direct.size());}
    bool join(){
        if(signed_projection())return true;
        direct.clear();rational=false;
        return graph.build(cuts,[this](double t,double* out){return evaluate(t,out);});
    }
    struct Query {
        const Motion& motion;
        int operator()(double t,double* out)const{return motion.evaluate(t,out);}
        bool operator()(double t,const Q& guess,Q& q)const{
            // Projection distance bounds the full distance from below.
            // Try only the best pair when no other lift can be as close.
            if(!motion.separated)return false;
            double x[8],y[8],d=1.e100,d2=1.e100;
            int n=motion.pairs(t,x,y),i=-1;
            int a=(motion.ch.k+2)%6,b=(a+2)%6;
            for(int j=0;j<n;j++){
                double u=x[j]-guess[a],v=y[j]-guess[b];
                if(std::abs(u)>PI)u=wrap(u);
                if(std::abs(v)>PI)v=wrap(v);
                double z=u*u+v*v;
                if(z<d){d2=d;d=z;i=j;}else d2=std::min(d2,z);
            }
            if(i<0||!lift_unique(motion.ch,motion.wk.W,x[i],t,y[i],q))return false;
            q=principal(q);
            double gap=sq(delta(q,guess));
            return gap<.64 && gap<.64*d2 && motion.pose(q,1.e-11);
        }
    };
    bool get(int j,double u,Q& q)const{
        if(!direct.empty()){
            if(j<0||j>=int(direct.size()))return false;
            auto& a=direct[j];
            if(!a.sign)return sheet(a.lo+.5*(a.hi-a.lo)*(1.-std::cos(TAU*u)),u<.5?1:-1,q);
            double t=a.lo+(a.hi-a.lo)*u;
            if(rational){map_at(t,q);return true;}
            return sheet(t,a.sign,q);
        }
        return graph.at(j,u,q,Query{*this});
    }
    bool contains_pose(const Q& q)const{
        double z[96];int n=evaluate(q[(ch.k+3)%6],z);
        for(int i=0;i<n;i++){
            Q p;std::copy_n(z+i*6,6,p.data());
            if(sq(delta(p,q))<1.e-14)return true;
        }
        return false;
    }
};
