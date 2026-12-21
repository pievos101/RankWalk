#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdint>
#include <immintrin.h>
extern "C" double loss48(int n,const float* z, int m,const long* src,const long* dst,const float* weights,const long* neg,float* grad){
 double total=0;
 for(int a=0;a<m;a++){
  const auto i=src[a]; const float *x=z+i*48;
  __m512 x0=_mm512_loadu_ps(x), x1=_mm512_loadu_ps(x+16), x2=_mm512_loadu_ps(x+32);
  int indices[21];float s[21];indices[0]=dst[a];
  for(int j=1;j<=20;j++)indices[j]=neg[a*20+j-1];
  for(int j=0;j<=20;j++){
    const float* y=z+indices[j]*48;
    auto v=_mm512_mul_ps(x0,_mm512_loadu_ps(y));
    v=_mm512_fmadd_ps(x1,_mm512_loadu_ps(y+16),v);
    v=_mm512_fmadd_ps(x2,_mm512_loadu_ps(y+32),v);
    s[j]=2*_mm512_reduce_add_ps(v);
  }
  float pos=s[0],sum=1e-8f;
  for(int j=0;j<=20;j++){s[j]=expf(s[j]);sum+=s[j];}
  float weight=std::max(weights[a],0.05f);
  total+=weight*(logf(sum)-pos);
  auto a0=_mm512_setzero_ps(),a1=a0,a2=a0;
  for(int j=0;j<=20;j++){
    auto w=_mm512_set1_ps((2*weight/m)*(s[j]/sum-float(j==0)));
    const float* y=z+indices[j]*48;float* dy=grad+indices[j]*48;
    a0=_mm512_fmadd_ps(w,_mm512_loadu_ps(y),a0);
    a1=_mm512_fmadd_ps(w,_mm512_loadu_ps(y+16),a1);
    a2=_mm512_fmadd_ps(w,_mm512_loadu_ps(y+32),a2);
    _mm512_storeu_ps(dy,_mm512_fmadd_ps(w,x0,_mm512_loadu_ps(dy)));
    _mm512_storeu_ps(dy+16,_mm512_fmadd_ps(w,x1,_mm512_loadu_ps(dy+16)));
    _mm512_storeu_ps(dy+32,_mm512_fmadd_ps(w,x2,_mm512_loadu_ps(dy+32)));
  }
  float* dx=grad+i*48;
  _mm512_storeu_ps(dx,_mm512_add_ps(a0,_mm512_loadu_ps(dx)));
  _mm512_storeu_ps(dx+16,_mm512_add_ps(a1,_mm512_loadu_ps(dx+16)));
  _mm512_storeu_ps(dx+32,_mm512_add_ps(a2,_mm512_loadu_ps(dx+32)));
 }
 return total/m;
}
