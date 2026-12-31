// Search for a layout with smaller displacement ambiguity.
// Keep the 9 pilot sites from the common packet and the 24 added pairs.
// Geometry only. No field data, study ID, solver access or response labels.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
using namespace std;
struct XY{int x,y;};
constexpr int N=33,M=16;
// A unique code for displacements modulo joint sign reversal.
inline int lag(XY a,XY b){
    int x=a.x-b.x,y=a.y-b.y;
    return abs(x*225+y);
}
constexpr int D=25000;
struct Design{
    array<XY,N> points;
    array<int,D> demand{},supply{};
    array<bool,D> taken{};
    int absent=0,weak=0;
    int id(XY x)const{return (x.x+56)*112+x.y+56;}
    void change(int k,int a,int b){
        int &u=demand[k],&v=supply[k];
        absent-=u*(v==0);
        weak-=u*(v<2);
        u+=a;v+=b;
        absent+=u*(v==0);
        weak+=u*(v<2);
    }
    void place(int j,XY s,int n,int sign){
        taken[id(s)]=sign==1;
        for(int x=-2;x<2;x++)for(int y=-2;y<2;y++)
            change(lag(s,{x,y}),sign,0);
        for(int x=0;x<n;x++)if(x!=j)
            change(lag(s,points[x]),0,sign);
    }
    void move(int j,XY s){
        place(j,points[j],N,-1);
        place(j,s,N,1);
        points[j]=s;
    }
    void init(const array<XY,N>&in){
        points=in;
        for(int j=0;j<N;j++)place(j,points[j],j,1);
    }
    double energy(double weight)const{return absent+weight*weak;}
};

int main(int argc,char**argv){
    if(argc!=6)return 1;
    int g=atoi(argv[1]),bound=atoi(argv[2]),seed=atoi(argv[3]);
    int trials=atoi(argv[4]),cycles=atoi(argv[5]);
    assert(g==4||g==14);
    assert(bound<=55&&bound>=18);
    array<XY,N> start;
    for(auto &x:start)assert(scanf("%d%d",&x.x,&x.y)==2);
    std::mt19937 gen(seed);
    auto index=[&](int n){return gen()%n;};
    auto u=[&](){return (gen()+.5)/4294967296.;};
    auto ok=[&](XY s){
        int h=max(max(s.x+1,-s.x),max(s.y+1,-s.y));
        return h>=g+2 && h<=bound;
    };
    Design a;
    a.init(start);
    assert(a.absent==(g==14?509:112));
    auto emit=[&](Design &w,int t,int r){
        printf("%d %d %d %d",t,r,w.absent,w.weak);
        for(auto s:w.points)printf(" %d %d",s.x,s.y);
        printf("\n");fflush(stdout);
    };
    emit(a,-1,0);
    Design best=a;
    for(int r=0;r<cycles;r++){
        if(r%3)a=best;else {a=Design();a.init(start);}
        double weight=r%3==2?.19:.035;
        for(int t=0;t<trials;t++){
            double temp=.05+12.*exp(-5.*double(t)/trials);
            int j=9+index(N-9);
            XY x=a.points[j],s;
            int count=0;
            do{
                int rule=index(10);
                s=a.points[index(N)];
                if(rule<3)s=x;
                if(rule<6){
                    s.x+=int(index(5))-2;s.y+=int(index(5))-2;
                }else if(rule<9){
                    XY v=a.points[index(N)];
                    if(index(2)){v.x=-1-v.x;v.y=-1-v.y;}
                    s.x+=v.x+2-int(index(4));
                    s.y+=v.y+2-int(index(4));
                }else{
                    s.x=int(index(2*bound))-bound;
                    s.y=int(index(2*bound))-bound;
                }
                count++;
                if(count>60)break;
            }while(!ok(s)||a.taken[a.id(s)]);
            if(count>60)continue;
            double e=a.energy(weight);
            a.move(j,s);
            if(a.energy(weight)>e-temp*log(u()))a.move(j,x);
            if(a.absent<best.absent||(a.absent==best.absent&&a.weak<best.weak)){
                best=a;
                if(best.absent==0||t%70==0)emit(best,t,r);
            }
        }
        emit(best,trials,r);
    }
    return 0;
}
