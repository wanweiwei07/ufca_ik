#pragma once
// Included in namespace families. The caller supplies all candidate critical
// values and an algebraic real-fibre evaluator. No ordering of its rows is
// assumed. A graph is usable only when all sampled sheets form disjoint cycles.
struct BranchGraph {
private:
    static constexpr int cap=16;
    struct Slice {
        double s;
        int n;
        Q q[cap];
    };
    struct Knot { double s; Q q; };
    struct Arc {
        double lo,hi;
        std::vector<Knot> knots;
        int next[2]={-1,-1};  // other endpoint, encoded as 2*arc + side
    };
    struct Vertex {
        Q q;
        int count=0;
        int port[2];
    };
    using Boundary=std::vector<Vertex>;
    std::vector<Arc> arcs;
    struct Span {
        double length;  // cumulative chord length within this cycle
        int arc,i,j;
    };
    std::vector<std::vector<Span>> cycles;
    static double angle(double lo,double hi,double s) {
        // sqrt(t-lo) and sqrt(hi-t) vary smoothly across a simple fold.
        return lo+.5*(hi-lo)*(1.-std::cos(PI*s));
    }
    template<class Eval>
    static bool section(double t,Slice& f,Eval& eval) {
        double z[cap*6];
        f.n=eval(t,z);
        if(f.n<0 || f.n>cap)return false;
        for(int i=0;i<f.n;i++)for(int k=0;k<6;k++){
            if(!std::isfinite(z[i*6+k]))return false;
            f.q[i][k]=z[i*6+k];
        }
        return true;
    }
    // The same multiple root can be returned twice with an O(sqrt(eps))
    // angular split. Never merge nearby interior solutions. Every used
    // boundary point must receive exactly two distinct incident half-edges.
    template<class Eval>
    static bool boundary(double t,Boundary& b,Eval& eval) {
        Slice f;
        if(!section(t,f,eval))return false;
        for(int i=0;i<f.n;i++){
            bool fresh=true;
            for(const auto& v:b)if(sq(delta(f.q[i],v.q))<1.e-10){fresh=false;break;}
            if(fresh)b.push_back(Vertex{f.q[i]});
        }
        return true;
    }
    template<class Eval>
    static bool interior(double lo,double hi,double s,int n,Slice& f,Eval& eval) {
        f.s=s;
        return section(angle(lo,hi,s),f,eval) && (n<0||f.n==n);
    }
    static bool opposed(const Q& a,const Q& b){
        return dot(a,b)<-.75*std::sqrt(sq(a)*sq(b));
    }
    // Identify which full 6D configuration each one-sided sheet approaches.
    // A fold may assign two sheets on the same side to one vertex.
    template<class Eval>
    bool end(double lo,double hi,int side,int base,int n,Boundary& b,
             Slice& f,Eval& eval) {
        if(b.empty())return false;
        for(double ds=.0625;ds>1.e-5;ds*=.25){
            if(!interior(lo,hi,side?1.-ds:ds,n,f,eval))return false;
            int near[cap],counts[cap]={},first[cap];
            bool ok=true;
            for(int j=0;j<n;j++){
                double d=1.e100,d2=d;
                for(int i=0;i<int(b.size());i++){
                    double a=sq(delta(f.q[j],b[i].q));
                    if(a<d){d2=d;d=a;near[j]=i;}
                    else d2=std::min(d2,a);
                }
                if(d>.16 || d>.1*d2 || ++counts[near[j]]+b[near[j]].count>2){
                    ok=false;break;
                }
                // If the fold bends sharply, a probe well inside the
                // interval may still give two directions on the same
                // side. Approach the cut more closely before deciding.
                int i=near[j];
                if(counts[i]==1)first[i]=j;
                else if(!opposed(delta(f.q[first[i]],b[i].q),delta(f.q[j],b[i].q))){
                    ok=false;break;
                }
            }
            if(!ok)continue;
            for(int j=0;j<n;j++){
                auto& v=b[near[j]];
                v.port[v.count++]=2*(base+j)+side;
            }
            return true;
        }
        return false;
    }
    // Match two unordered sections by reciprocal, well separated neighbours.
    // If labels are ambiguous, use a further independent algebraic section.
    // Knots label roots only. They are never returned as a polygonal curve.
    static bool match(const Slice& a,const Slice& b,int* perm){
        double best[cap],second[cap];
        std::fill_n(best,a.n,1.e100);
        std::fill_n(second,a.n,1.e100);
        unsigned used=0;
        for(int i=0;i<a.n;i++){
            double d=1.e100,d2=d;
            for(int j=0;j<b.n;j++){
                double z=sq(delta(a.q[i],b.q[j]));
                if(z<d){d2=d;d=z;perm[i]=j;}
                else d2=std::min(d2,z);
                if(z<best[j]){second[j]=best[j];best[j]=z;}
                else second[j]=std::min(second[j],z);
            }
            if(d>1.69 || d>=.5*d2 || (used&(1u<<perm[i])))return false;
            used|=1u<<perm[i];
        }
        for(int i=0;i<a.n;i++){
            int j=perm[i];
            if(best[j]>=.5*second[j] || sq(delta(a.q[i],b.q[j]))>best[j])return false;
        }
        return true;
    }
    template<class Eval>
    bool label(double lo,double hi,const Slice& a,const Slice& b,
               int* ids,int depth,Eval& eval) {
        int perm[cap],next[cap];
        if(b.s-a.s>.26 || !match(a,b,perm)){
            if(depth>=18)return false;
            Slice m;
            if(!interior(lo,hi,(a.s+b.s)*.5,a.n,m,eval))return false;
            return label(lo,hi,a,m,ids,depth+1,eval) && label(lo,hi,m,b,ids,depth+1,eval);
        }
        for(int i=0;i<a.n;i++){
            int j=perm[i];
            auto& knots=arcs[ids[i]].knots;
            if(knots.size()>=1024)return false;
            knots.push_back({b.s,b.q[j]});
            next[j]=ids[i];
        }
        std::copy_n(next,a.n,ids);
        return true;
    }
    template<class Eval>
    bool strip(double lo,double hi,Boundary& left,Boundary& right,Eval& eval) {
        Slice a,m,b;
        if(!interior(lo,hi,.5,-1,m,eval))return false;
        if(!m.n)return true;
        int base=int(arcs.size()),ids[cap];
        if(!end(lo,hi,0,base,m.n,left,a,eval) ||
           !end(lo,hi,1,base,m.n,right,b,eval))return false;
        for(int i=0;i<m.n;i++){
            arcs.push_back(Arc{lo,hi,{{0.,{}},{a.s,a.q[i]}}});
            ids[i]=base+i;
        }
        if(!label(lo,hi,a,m,ids,0,eval)||!label(lo,hi,m,b,ids,0,eval))return false;
        // The provisional right port numbers were in the independent order
        // of the right-hand probe. Relabel them after matching the interior.
        for(auto& v:right)for(int j=0;j<v.count;j++){
            int& p=v.port[j];
            if(p%2&&p/2>=base)p=2*ids[p/2-base]+1;
        }
        for(int i=0;i<m.n;i++)arcs[base+i].knots.push_back({1.,{}});
        return true;
    }
    bool connect(const Vertex& v){
        if(v.count==0)return true; // an isolated solution at the cut
        if(v.count!=2)return false;
        Q a[2];
        for(int i=0;i<2;i++){
            int p=v.port[i],side=p%2;
            Arc& edge=arcs[p/2];
            edge.next[side]=v.port[1-i];
            auto& z=edge.knots;
            (side?z.back():z.front()).q=v.q;
            a[i]=delta(z[side?z.size()-2:1].q,v.q);
        }
        // On a smooth 1D branch the two directions at a simple fold or
        // through a seam must oppose each other in the full joint space.
        return opposed(a[0],a[1]);
    }
    bool assemble(){
        std::vector<bool> visited(arcs.size(),false);
        for(int i=0;i<int(arcs.size());i++)if(!visited[i]){
            int p=2*i;
            double d=0.;
            cycles.emplace_back();
            auto& loop=cycles.back();
            do {
                if(p<0||visited[p/2])return false;
                int id=p/2,side=p%2;
                const auto& edge=arcs[id];
                int n=int(edge.knots.size());
                visited[id]=true;
                for(int j=0;j<n-1;j++){
                    int a=side?n-1-j:j,b=side?a-1:a+1;
                    double step=std::sqrt(sq(delta(edge.knots[a].q,edge.knots[b].q)));
                    if(!(step>1.e-12))return false;
                    d+=step;loop.push_back({d,id,a,b});
                }
                p=edge.next[1-side];
            }while(p!=2*i);
        }
        return !cycles.empty();
    }
public:
    int size() const {return int(cycles.size());}
    template<class Eval>
    bool build(const std::vector<double>& interiorCuts,Eval&& eval) {
        arcs.clear();cycles.clear();
        auto cuts=interiorCuts;
        for(double t:cuts)if(!(t>-PI&&t<PI))return false;
        std::sort(cuts.begin(),cuts.end());
        cuts.insert(cuts.begin(),-PI);cuts.push_back(PI);
        int n=int(cuts.size())-1;
        // The last boundary is the first boundary, with no assumed identity
        // of sheet order across the seam of the parameter circle.
        std::vector<Boundary> b(n);
        for(int i=0;i<n;i++)if(cuts[i+1]-cuts[i]<1.e-11 || !boundary(cuts[i],b[i],eval))return false;
        for(int i=0;i<n;i++)if(!strip(cuts[i],cuts[i+1],b[i],b[(i+1)%n],eval))return false;
        for(auto& v:b)for(auto& w:v)if(!connect(w))return false;
        if(!assemble()){cycles.clear();return false;}
        return true;
    }
    template<class Eval>
    bool at(int loopIndex,double u,Q& out,Eval&& eval) const {
        if(loopIndex<0||loopIndex>=size()||!std::isfinite(u))return false;
        const auto& loop=cycles[loopIndex];
        double d=(u-std::floor(u))*loop.back().length;
        auto it=std::lower_bound(loop.begin(),loop.end(),d,
                       [](const Span& s,double x){return s.length<x;});
        if(it==loop.end())return false;
        double prev=it==loop.begin()?0.:(it-1)->length;
        double w=(d-prev)/(it->length-prev);
        const auto& edge=arcs[it->arc];
        const auto& a=edge.knots[it->i];
        const auto& b=edge.knots[it->j];
        if(w<=1.e-14){out=a.q;return true;}
        if(w>=1.-1.e-14){out=b.q;return true;}
        double t=angle(edge.lo,edge.hi,a.s+(b.s-a.s)*w);
        Q guess=add(a.q,w,delta(b.q,a.q));
        if constexpr(std::is_invocable_r_v<bool,Eval,double,const Q&,Q&>){
            if(eval(t,guess,out))return true;
        }
        Slice z;
        if(!section(t,z,eval)||!z.n)return false;
        double best=1.e100,second=best;
        for(int i=0;i<z.n;i++){
            double e=sq(delta(z.q[i],guess));
            if(e<best){second=best;best=e;out=z.q[i];}
            else second=std::min(second,e);
        }
        return best<.64 && (best<.64*second||second<1.e-10);
    }
};
