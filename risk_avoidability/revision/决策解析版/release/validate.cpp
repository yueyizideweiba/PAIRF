#include "policy.hpp"
#include <iostream>
int main(){
 Forest f("forest.txt");std::ifstream in("features.check");
 Features x;double err=0;int m=0;
 while(in>>x[0]){
  for(int i=1;i<27;i++)if(!(in>>x[i]))return 1;
  for(double q:f.run(x)){double z;if(!(in>>z))return 1;err=max(err,abs(z-q));}
  m++;
 }
 std::cout<<m<<" comparisons, max error "<<err<<"\n";
 return m<100||err>1e-12;
}
