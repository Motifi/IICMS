/* Independent real SPD Toeplitz solver for the three co-pilot RHSs.
 * All arithmetic, including the reflection coefficients, uses doubles.
 * This development benchmark does not change the study predictor. */
#include <math.h>
#include <stddef.h>
#if defined(_WIN32)
# define API __declspec(dllexport)
#else
# define API __attribute__((visibility("default")))
#endif

/* c is [batch,n], h and x are [batch,3,n]. The input and output buffers
 * must be disjoint. c[0] is the variance, c[k] is lag k. */
API int solve_three(int batch, int n, const double *restrict columns,
                    const double *restrict rhs, double *restrict answers)
{
    enum { MAX_N = 256 };
    if (n < 1 || n > MAX_N || batch < 1 || !columns || !rhs || !answers)
        return -1;
    for (int k=0; k<batch; ++k) {
        const double *c = columns + (size_t)k*n;
        const double *r0 = rhs + (size_t)k*3*n;
        const double *r1 = r0 + n, *r2 = r1 + n;
        double *x0 = answers + (size_t)k*3*n;
        double *x1 = x0 + n, *x2 = x1 + n;
        double f0[MAX_N], f1[MAX_N], *f = f0, *g = f1;
        double variance = c[0];
        if (!(variance > 0.) || !isfinite(variance))
            return k+1;
        x0[0]=r0[0]/variance;
        x1[0]=r1[0]/variance;
        x2[0]=r2[0]/variance;
        for (int m=1; m<n; ++m) {
            /* f is the order-(m-1) one-step predictor. Make the
             * order-m prediction coefficients and innovation variance. */
            double v=c[m];
            for (int j=0; j<m-1; ++j)
                v-=f[j]*c[m-1-j];
            double reflection=v/variance;
            for (int j=0; j<m-1; ++j)
                g[j]=f[j]-reflection*f[m-2-j];
            g[m-1]=reflection;
            variance *= (1.-reflection*reflection);
            if (!(variance>0.) || !isfinite(variance))
                return k+1;
            /* Border the previous solution. Reverse(g) equals the old
             * inverse covariance times the incoming covariance column. */
            double v0=r0[m], v1=r1[m], v2=r2[m];
            for (int j=0; j<m; ++j) {
                const double lag=c[m-j];
                v0-=lag*x0[j];
                v1-=lag*x1[j];
                v2-=lag*x2[j];
            }
            double u0=v0/variance, u1=v1/variance, u2=v2/variance;
            for (int j=0; j<m; ++j) {
                const double z=g[m-1-j];
                x0[j]-=u0*z;
                x1[j]-=u1*z;
                x2[j]-=u2*z;
            }
            x0[m]=u0;
            x1[m]=u1;
            x2[m]=u2;
            double *tmp=f; f=g; g=tmp;
        }
    }
    return 0;
}
