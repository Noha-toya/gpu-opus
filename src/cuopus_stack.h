/* Windows x64 (LLP64) & Linux x64 whole-program (-rdc=false) per-thread arena.
 * Uses __constant__ configuration + pure __global__ pointers so nvcc emits direct
 * LDG/STG instructions with 0 bytes stack frame and 0 generic-address overhead. */
#ifndef CUOPUS_STACK_H
#define CUOPUS_STACK_H

#include <stddef.h>
#include <stdint.h>

struct CuopusArenaCfg {
    char    *base;
    char   **tops;
    int     *ovf;
    size_t   per_thread;
    unsigned stride;
    unsigned mask;   /* stride - 1 when power-of-2 */
    int      shift;  /* log2(stride) when power-of-2, else -1 */
    int      pad;
};

static inline CuopusArenaCfg cuopus_make_arena_cfg(
    char *base, char **tops, int *ovf, size_t per_thread, unsigned stride)
{
    CuopusArenaCfg c;
    c.base = base;
    c.tops = tops;
    c.ovf  = ovf;
    c.per_thread = per_thread;
    c.stride = stride ? stride : 1u;
    if ((c.stride & (c.stride - 1u)) == 0u) {
        int sh = 0;
        unsigned s = c.stride;
        while (s > 1u) { s >>= 1; sh++; }
        c.shift = sh;
        c.mask  = c.stride - 1u;
    } else {
        c.shift = -1;
        c.mask  = 0u;
    }
    c.pad = 0;
    return c;
}

#if defined(CUOPUS_CUDA) && defined(__CUDACC__)
__constant__ CuopusArenaCfg cuopus_arena_cfg;

__device__ static __forceinline__ int cuopus_lane_slot(int *out_t)
{
    unsigned gt = blockIdx.x * blockDim.x + threadIdx.x;
    int sh = cuopus_arena_cfg.shift;
    if (sh >= 0) {
        if ((gt & cuopus_arena_cfg.mask) != 0u) return 0;
        *out_t = (int)(gt >> sh);
        return 1;
    }
    unsigned st = cuopus_arena_cfg.stride;
    if ((gt % st) != 0u) return 0;
    *out_t = (int)(gt / st);
    return 1;
}

__device__ static __forceinline__ unsigned cuopus_tid(void)
{
    unsigned gt = blockIdx.x * blockDim.x + threadIdx.x;
    int sh = cuopus_arena_cfg.shift;
    return (sh >= 0) ? (gt >> sh) : (gt / cuopus_arena_cfg.stride);
}

__device__ static __forceinline__ void cuopus_stack_reset(void)
{
    size_t t = (size_t)cuopus_tid();
    cuopus_arena_cfg.tops[t] = cuopus_arena_cfg.base + t * cuopus_arena_cfg.per_thread;
    cuopus_arena_cfg.ovf[t]  = 0;
}

__device__ static __forceinline__ char **cuopus_cur_stack(void)
{
    return &cuopus_arena_cfg.tops[cuopus_tid()];
}

__device__ static __forceinline__ int cuopus_get_ovf(void)
{
    return cuopus_arena_cfg.ovf[cuopus_tid()];
}

__device__ static __forceinline__ void *cuopus_stack_alloc(size_t n)
{
    size_t t = (size_t)cuopus_tid();
    size_t pt = cuopus_arena_cfg.per_thread;
    char *base = cuopus_arena_cfg.base + t * pt;
    char *p = cuopus_arena_cfg.tops[t];
    n = (n + 15u) & ~(size_t)15u;
    if (p + n > base + pt) {
        cuopus_arena_cfg.ovf[t] = 1;
        p = base;
    }
    cuopus_arena_cfg.tops[t] = p + n;
    return p;
}

#define VARDECL(type, var) type *var
#define ALLOC(var, size, type) ((var) = (type*)cuopus_stack_alloc(sizeof(type)*(size)))
#define SAVE_STACK char *_cuopus_saved_stack = *cuopus_cur_stack()
#define RESTORE_STACK (*cuopus_cur_stack() = _cuopus_saved_stack)
#define ALLOC_STACK SAVE_STACK
#define ALLOC_NONE 1
#endif /* CUOPUS_CUDA */

#endif /* CUOPUS_STACK_H */
