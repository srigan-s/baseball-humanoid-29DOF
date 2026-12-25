#include "wbc_core.h"
#include <chrono>
#include <iostream>
int main() {
  constexpr int count=1000000;
  double state[]={.01,.02}, gain[]={-4,-1.2}, bounds[]={-.12,.12}, command=0;
  int clipped=0; double checksum=0;
  auto start=std::chrono::steady_clock::now();
  for (int i=0;i<count;++i) {
    state[0]=.01+1e-8*(i%100);
    if(wbc_cop(state,0,gain,bounds,&command,&clipped)!=0) return 1;
    checksum+=command;
  }
  double ns=std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-start).count()/count;
  std::cout << "{\"calls\":"<<count<<",\"native_mean_ns\":"<<ns<<",\"checksum\":"<<checksum<<"}\n";
}
