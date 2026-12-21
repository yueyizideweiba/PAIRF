// Alternative responses paired across actions. Units m,s. No simulator state other than observed tracks.
#include <cmath>
#include <algorithm>
using namespace std;
struct Car{double x,y,v,w,c,s;};
double gap(const Car&a,const Car&b){
 double x=b.x-a.x,y=b.y-a.y, c=fabs(a.c*b.c+a.s*b.s), s=fabs(a.s*b.c-b.s*a.c);
 double hx=2.3*(1+c)+.925*s,hy=.925*(1+c)+2.3*s;
 return max(max(fabs(x*a.c+y*a.s)-hx,fabs(x*a.s-y*a.c)-hy),max(fabs(x*b.c+y*b.s)-hx,fabs(x*b.s-y*b.c)-hy));
}
double follow(double v,double vl,double x,double desired){
 double h=9+1.45*v+v*(v-vl)/8;
 double u=v/max(1.,desired),p=h/max(1.,x);
 return clamp(2.8*(1-u*u*u*u-p*p),-5.8,2.8);
}
void move(double&x,double&v,double a){double w=max(0.,v+.08*a);x+=.04*(v+w);v=w;}
inline double weight(double g){return .5*(g<=0)+.5*clamp(1.-g/1.5,0.,1.);}
extern "C" void evaluate(int n,const double* history,const double* paths,double* out, double* pairs){
 for(int row=0;row<n;row++){
  auto h=history+row*400+380; auto o=out+row*20*8;
  auto accel=[&](int i){return clamp((h[i]-h[i-100])/.2,-6.,3.);};
  bool cross=abs(cos(h[19]))>.70710678;
  double ra=accel(12),fa=accel(7),ca=accel(cross?18:17);
  double w0=abs(ca)>.6 && ca<0?.1:.42;
  double candidate[6]={},baseLoss=0.;
  for(int mode=0;mode<(cross?16:6);mode++){
   bool aware=mode>=8; int b=mode%8/2, lag=mode%2?12:4;
   double prob=(cross?(b==0?w0:(1-w0)*(b==1?.45:b==2?.30:.25)):(b==0?.48:b==1?.32:.20))*.5;
   if(cross)prob*=.5;
   for(int action=0;action<20;action++){
    Car f{h[5],h[6],h[7],0,1,0},r{h[10],h[11],h[12],0,1,0},c{h[15],h[16],h[17],h[18],cross?0.:1.,cross?1.:0.},e{h[0],h[1],h[2],h[3],1,0};
    double qa[65]={},qb[65]={},minima[6]={1e3,1e3,1e3,1e3,1e3,1e3};
    double extended[6]={1e3,1e3,1e3,1e3,1e3,1e3}; bool resume=false; double loss=0.;
    auto ep=paths+(row*20+action)*225;
    for(int j=0;j<(cross?62:37);j++){
     double t=(j+1)*.08;
     auto front=(e.x>r.x && fabs(e.y-r.y)<1.92)?e:f;
     if(!cross && c.x>r.x && c.x<front.x && fabs(c.y-r.y)<1.92)front=c;
     qa[j]=follow(r.v,front.v,front.x-r.x,max(h[12],h[12-380]));
     if(cross){
      double dx=c.x-e.x,dy=e.y-c.y;
      // Conditional alternative: follower perceives the crossing independently.
      if(aware && c.x>r.x && c.y<3.3 && c.w>.3){
        double tr=(c.x-r.x)/max(.5,r.v),tc=-c.y/c.w;
        if(tr<2.45 && fabs(tc-tr)<.9)
           qa[j]=min(qa[j],-min(5.,r.v*r.v/max(1.,2*(c.x-r.x-4))));
      }
      bool near=dx>-4&&dy>3.5&&dx/max(.25,e.v)<dy/max(.25,c.w)+.3;
      if(b==2 && e.v<h[2]-.7 && dy>0 && dx>0)resume=true;
      qb[j]=near&&b>0&&!resume?-min(5.5,c.w*c.w/max(2*(dy-3.5),.2)):min(2.2,max(0.,max(h[18-380],h[18])-c.w));
      if(b==3) {
         // Temporary deceleration, then renewed progress. No ground-truth release time.
         qb[j]=(t<.64 && dy>3.5)?-2.5:clamp((max(h[18-380],h[18])-c.w)/.4,0.,2.7);
      }
     }else{
      auto lead=(e.x>c.x && fabs(c.y-e.y)<2.55)?e:f;
      qb[j]=(c.y<2.6||lead.x==e.x)?follow(c.v,lead.v,lead.x-c.x,max(h[17],h[17-380])):0.;
      if(b==1 && c.y<1.2)qb[j]=min(qb[j],-3.2);
     }
     move(f.x,f.v,t<1.4?fa:0.);
     double was=r.v; move(r.x,r.v,j>=lag?qa[j-lag]:ra); loss+=max(0.,was-r.v);
     if(cross)move(c.y,c.w,j>=lag?qb[j-lag]:ca);
     else{
      move(c.x,c.v,j>=lag?qb[j-lag]:ca);
      // Hermite lateral path ending on the chosen lane center.
      double end=(b==2||h[18]>.25)?3.65:0.;
      double dur=clamp(1.5*fabs(h[16]-end)/max(1.,fabs(h[18])),.85,2.65);
      double u=min(1.,t/dur);
      c.y=h[16]+(end-h[16])*u*u*(3-2*u)+h[18]*dur*u*(1-u)*(1-u);
      c.w=(end-h[16])*6*u*(1-u)/dur+h[18]*(1-u)*(1-3*u);
      double a=atan2(c.w,c.v);c.c=cos(a);c.s=sin(a);
     }
     double xx=j>=37?e.x+.08*e.v:ep[2*j+1]+h[0],yy=j>=37?e.y:ep[75+2*j+1]+h[1],a=j>=37?0.:ep[150+2*j+1];
     e={xx,yy,(xx-e.x)/.08,(yy-e.y)/.08,cos(a),sin(a)};
     double d[6]={gap(e,f),gap(e,r),gap(e,c),gap(f,r),gap(f,c),gap(r,c)};
     for(int z=0;z<6;z++)extended[z]=min(extended[z],d[z]);
     for(int z=j<37?0:3;z<6;z++)minima[z]=min(minima[z],d[z]);
    }
    double E=0,G=0,H=0,P=0;
    for(int z=0;z<6;z++){
     double q=weight(minima[z]);if(!action)candidate[z]=q;
     double* rowp=pairs+((row*16+mode)*20+action)*13;rowp[0]=prob*(cross?(aware?.6:1.4):1.);rowp[z+1]=q;rowp[z+7]=weight(extended[z]);
     double add=max(0.,q-candidate[z]);
     if(z<3){E=max(E,q);H=max(H,add);}else{G=max(G,q);P=max(P,add);}
    }
    double* v=o+action*8;
    v[0]+=prob*E;v[1]+=prob*H;if(!aware){v[2]+=prob*(cross?2:1)*G;v[3]+=prob*(cross?2:1)*P;}else{v[4]+=prob*2*G;v[5]+=prob*2*P;}
    v[7]+=prob*(H>0.5);
    if(!action)baseLoss=loss; v[6]+=prob*min(1.,max(0.,loss-baseLoss)/6.);
   }
  }
 }
}
