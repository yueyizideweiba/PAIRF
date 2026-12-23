from pathlib import Path
p=Path(__file__).resolve().parent
for name in ('complete','joint','arrival','clearance','independent'):
 src=(p.parent/name/'trial.cpp').read_text()
 pre=src[:src.index('  array<Run,modes> runs;')]
 ext="""  for(int h=0;h<=10;h+=5){
    const auto &s=init.obs.back();
    double de=d-s[E].x,dc=-axial(s[C],g),dr=d-s[R].x;
    cout<<seed<<","<<suite<<","<<id<<","<<h<<","<<de<<","<<dc<<","<<dr<<","<<s[E].v<<","<<s[C].v<<","<<s[R].v<<","<<s[F].v<<","<<s[F].x-s[E].x<<","<<init.cmd.d*dt<<","<<g.theta;
    for(int a:{R,C})for(int t:{1,2,5,10,15,20})cout<<","<<(s[a].v-init.obs[init.obs.size()-t-1][a].v)/(dt*t);
    cout<<"\\n";
    for(int j=h;j<h+5;j++){
      auto a=z.traffic(cars,g);init.q.push_back(a);
      cars[R].step(init.q[20+j-z.lr].r,0);cars[E].step(0,0);
      cars[F].step(-z.brake*(j*dt>=z.on&&j*dt<z.on+z.dur),0);
      cars[C].step(init.q[20+j-z.lc].c,g.theta);
      init.obs.push_back(cars);
    }
  }
 }
}
"""
 (p/(name+'.cpp')).write_text(pre[:pre.index(' cout<<setprecision')]+' cout<<setprecision(15);\n'+pre[pre.index(' for(int id=0;'):]+ext)
