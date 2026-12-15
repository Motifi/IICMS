/* Apply three real temporal filters to a common complex pilot history.
 * The last dimension contains I,Q for four AP antennas. The tap loop
 * preserves chronological summation order. Compile with -ffp-contract=off.
 */
#include <stddef.h>
#if defined(_WIN32)
# define API __declspec(dllexport)
#else
# define API __attribute__((visibility("default")))
#endif

/* history [n,links,4,2], weights [links,3,n], result [3,links,4,2]. */
API int apply_three(int links, int n, const float *restrict weights,
                    const float *restrict history, float *restrict result)
{
    if (links<1 || n<1 || n>256 || !weights || !history || !result)
        return -1;
    size_t stride=(size_t)links*8;
    for (int k=0; k<links; ++k) {
        float a[8]={0}, b[8]={0}, d[8]={0};
        const float *w=weights+(size_t)k*3*n;
        for (int j=0; j<n; ++j) {
            const float *y=history+stride*j+8*(size_t)k;
            for (int i=0; i<8; ++i) {
                a[i]+=w[j]*y[i];
                b[i]+=w[n+j]*y[i];
                d[i]+=w[2*n+j]*y[i];
            }
        }
        float *z=result+8*(size_t)k;
        for (int i=0; i<8; ++i) {
            z[i]=a[i];
            z[stride+i]=b[i];
            z[2*stride+i]=d[i];
        }
    }
    return 0;
}
