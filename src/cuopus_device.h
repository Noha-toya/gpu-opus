/* cuopus phase 2: DEVICE-macro shim for the mechanical libopus port.
 *
 * Every ported function is prefixed CUOPUS_DEVFN and every ported file-scope
 * table CUOPUS_DEVDATA by device/port_silk.py. Compiling with -DCUOPUS_CUDA
 * under nvcc turns those into __device__; compiling without (plain host cc)
 * leaves the sources byte-equivalent to a normal libopus build of the same
 * translation units.
 */
#ifndef CUOPUS_DEVICE_H
#define CUOPUS_DEVICE_H

#include <stddef.h>
#include <stdint.h>

/* Precomputed parallel pitch + subharmonic correlation packet for CELT run_prefilter */
struct CuopusPitchPrecomp {
    int16_t valid;
    int16_t T0;
    float   xx;
    float   xy0;
    float   yy0;
    float   xy_cand[14]; /* k = 2..15 */
    float   yy_cand[14]; /* k = 2..15 */
    float   xc_m1[15];   /* k = 0..14 (k_sub = 1..15): lag Tk - 1 */
    float   xc_0[15];    /* k = 0..14 (k_sub = 1..15): lag Tk     */
    float   xc_p1[15];   /* k = 0..14 (k_sub = 1..15): lag Tk + 1 */
};

#if defined(CUOPUS_CUDA) && defined(__CUDACC__)
#define CUOPUS_DEVFN __device__
/* .c-file (out-of-line) functions: noinline preserves libopus's TU
 * boundaries and keeps the device inliner from exploding (see port_silk.py) */
#define CUOPUS_DEVFN_NOINL __device__ __noinline__
/* perf pass: hot leaf functions (HOT_FNS in port_silk.py) are force-inlined
 * into their callers — per-symbol range-decoder calls dominated warp time.
 * Overridable: build with -DCUOPUS_DEVFN_HOT='__device__ __noinline__' to get
 * device code identical to the phase-3-gated build (e.g. while the
 * bit-exactness gate for the inlined build has not run yet). */
#ifndef CUOPUS_DEVFN_HOT
#define CUOPUS_DEVFN_HOT __device__ __forceinline__
#endif
#define CUOPUS_DEVDATA __device__

__device__ static __forceinline__ float cuopus_exp2f(float x)
{
    float r;
    asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

/* CUDA device code has memcpy/memset builtins but no memmove; the ported
 * sources' silk_memmove/OPUS_MOVE are redirected here (see port_silk.py).
 * Fast 32-bit word path handles aligned float/int32 buffers (decode_mem, prefilter_mem). */
__device__ static __forceinline__ void *cuopus_memmove(void *dst, const void *src, size_t n)
{
    if (dst == src || n == 0) return dst;
    if ((((uintptr_t)dst | (uintptr_t)src | n) & 3u) == 0u) {
        uint32_t *d32 = (uint32_t *)dst;
        const uint32_t *s32 = (const uint32_t *)src;
        size_t nw = n >> 2;
        if (d32 < s32) {
            size_t i = 0;
            for (; i + 4 <= nw; i += 4) {
                uint32_t a = s32[i], b = s32[i + 1], c = s32[i + 2], e = s32[i + 3];
                d32[i] = a; d32[i + 1] = b; d32[i + 2] = c; d32[i + 3] = e;
            }
            for (; i < nw; i++) d32[i] = s32[i];
        } else {
            size_t i = nw;
            while (i >= 4) {
                i -= 4;
                uint32_t a = s32[i], b = s32[i + 1], c = s32[i + 2], e = s32[i + 3];
                d32[i + 3] = e; d32[i + 2] = c; d32[i + 1] = b; d32[i] = a;
            }
            while (i-- > 0) d32[i] = s32[i];
        }
        return dst;
    }
    char *d = (char *)dst;
    const char *s = (const char *)src;
    if (d < s) {
        for (size_t i = 0; i < n; i++) d[i] = s[i];
    } else {
        for (size_t i = n; i-- > 0;) d[i] = s[i];
    }
    return dst;
}
#else
#define CUOPUS_DEVFN
#define CUOPUS_DEVFN_NOINL
#define CUOPUS_DEVFN_HOT
#define CUOPUS_DEVDATA
#endif

#endif /* CUOPUS_DEVICE_H */
