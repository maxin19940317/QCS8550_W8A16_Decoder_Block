#include <stdio.h>
#include <math.h>
#include <stdint.h>
#include "fixed_kernels.h"
#include "fixed_prefill_softmax.h"
int main(void){
 uint16_t x[896], y[896]; double g[896],b[896]; struct fixed_encoding in={.0334948,-3852},out={.001073,-28632};
 double sum=0; for(int i=0;i<896;i++){x[i]=10000;g[i]=32.19000000037954;b[i]=0; double v=((double)x[i]+in.offset)*in.scale;sum+=v*v;}
 double root=sqrt(sum/896+1e-6), newroot=sqrt((double)(896LL*6148*6148)*(in.scale*in.scale)/896+1e-6);
 double base=30000.0*out.scale*root/(((double)x[0]+in.offset)*in.scale); double gg=base; for(int j=0;j<30;j++)gg=nextafter(gg,-INFINITY); for(int j=0;j<61;j++,gg=nextafter(gg,INFINITY)){double a=((double)x[0]+in.offset)*in.scale/root*gg/out.scale-out.offset; double bcode=((double)x[0]+in.offset)*in.scale/newroot*gg/out.scale-out.offset; if(floor(a)!=floor(bcode)){for(int i=0;i<896;i++)g[i]=gg;printf("gamma=%.17g exact=%.17g new=%.17g\n",gg,a,bcode);break;}} int rc=fixed_rmsnorm(x,in,g,b,896,1e-6,out,y);double code=((double)x[0]+in.offset)*in.scale/newroot*g[0]/out.scale-out.offset;
 printf("rms rc=%d oracle_root=%.17g new_root=%.17g oracle=%u fallback_floor=%.0f\n",rc,root,newroot,y[0],floor(code));
 uint16_t scores[64]={0},table[65536],p[64];scores[0]=65535;size_t n=fixed_prefill_exp_table(.00231513,table,65536);rc=fixed_prefill_softmax(scores,64,table,n,0,p);unsigned ps=0;for(int i=0;i<64;i++)ps+=p[i];printf("softmax rc=%d entries=%zu p0=%u scalar_sum=%u model_vector_words_sum=65536 packed_sum=65535\n",rc,n,p[0],ps);
 // Value code=zero point, all other probabilities zero, true centered dot=0. Bad sum adds 128-134=-6, then >>8 becomes -1.
 double m=(1.0/65536)*.0436175/.000116358; printf("av zero centered: correct=%u bad=%u multiplier=%.17g\n",fixed_product_code(0,0,0,m,(struct fixed_encoding){.000116358,-34090}),fixed_product_code(-6,0,0,m,(struct fixed_encoding){.000116358,-34090}),m);
}
