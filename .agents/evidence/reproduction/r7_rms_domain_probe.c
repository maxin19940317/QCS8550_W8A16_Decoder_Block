/* R7 review: real scalar oracle + illustrative saturated-binary32 model.
 * No HVX execution. The first intermediate exceeds FLT_MAX even though
 * row_scale and gamma_f are normal. Use V73 SIM/real target to decide actual behavior.
 * Build from bundle root:
 * cc -O2 -fno-fast-math -ffp-contract=off -ffunction-sections -fdata-sections \
 *   -Isrc/fixed/dsp r7_rms_domain_probe.c src/fixed/dsp/fixed_kernels.c \
 *   -Wl,--gc-sections -lm -o /tmp/r7_rms_domain_probe
 */
#include <stdio.h>
#include <stdint.h>
#include <float.h>
#include <math.h>
#include "fixed_kernels.h"
int main(void) {
    enum { N=896 }; uint16_t x[N], y[N]; double g[N], b[N];
    const struct fixed_encoding in={1.0,0},out={1e-40,-30000};
    const double eps=1e-6;
    double sum=0;
    for(int i=0;i<N;i++){x[i]=65535;g[i]=1.001e-37;b[i]=0;sum+=(double)x[i]*x[i];}
    int rc=fixed_rmsnorm(x,in,g,b,N,eps,out,y);
    if(rc)return 1;
    const double root=sqrt(sum/N+eps);
    const float row_scale=(float)((in.scale/root)/out.scale), gamma=(float)g[0];
    const double wide=(double)x[0]*row_scale;
    /* Deliberately model saturation at the first IEEE FP32 conversion.
       Exact Hexagon conversion/saturation is NOT asserted here. */
    const float first=(float)fmin(wide,FLT_MAX);
    const float est=first*gamma, err=0x1.8p-20f*fabsf(est)+0x1p-12f;
    const float frac=est-floorf(est);
    const int accept=err<.25f && frac>err && frac<1.f-err &&
        est>-30000.f+err+0x1p-6f && est<35535.f-err-0x1p-6f;
    const unsigned modeled=(unsigned)(floorf(est)+30000.f);
    printf("oracle=%u row_scale=%.9g gamma_f=%.9g normal=%d wide_first=%.17g FLT_MAX=%.9g\n",y[0],row_scale,gamma,isnormal(row_scale)&&isnormal(gamma),wide,(double)FLT_MAX);
    printf("SATURATED_FLOAT_MODEL est=%.9g err=%.9g frac=%.9g accept=%d code=%u mismatch=%d\n",est,err,frac,accept,modeled,modeled!=y[0]);
    return 0;
}
