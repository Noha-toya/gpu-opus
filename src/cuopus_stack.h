/* Windows x64 (LLP64) safe override of cuopus_stack.h:
 * Uses size_t (64-bit on both Windows x64 and Linux x64) instead of unsigned long
 * (which is 32-bit on Windows MSVC x64). */
#ifndef CUOPUS_STACK_H
#define CUOPUS_STACK_H

#include <stddef.h>
#include <stdint.h>

extern __device__ char     *cuopus_arena_base;
extern __device__ size_t    cuopus_arena_per_thread;
extern __device__ char    **cuopus_arena_tops;
extern __device__ int      *cuopus_arena_ovf;
extern __device__ size_t    cuopus_arena_stride;

__device__ static inline unsigned cuopus_tid(void)
{
    return (unsigned)((size_t)(blockIdx.x * blockDim.x + threadIdx.x) / cuopus_arena_stride);
}

__device__ static inline void cuopus_stack_reset(void)
{
    size_t t = (size_t)cuopus_tid();
    cuopus_arena_tops[t] = cuopus_arena_base + t * cuopus_arena_per_thread;
    cuopus_arena_ovf[t] = 0;
}

__device__ static inline char **cuopus_cur_stack(void)
{
    return &cuopus_arena_tops[cuopus_tid()];
}

__device__ static inline void *cuopus_stack_alloc(size_t n)
{
    size_t t = (size_t)cuopus_tid();
    char *base = cuopus_arena_base + t * cuopus_arena_per_thread;
    char *lim  = base + cuopus_arena_per_thread;
    char *p = cuopus_arena_tops[t];
    n = (n + 15) & ~(size_t)15;
    if (p + n > lim) {
        cuopus_arena_ovf[t] = 1;
        p = base;
    }
    cuopus_arena_tops[t] = p + n;
    return p;
}

#define VARDECL(type, var) type *var
#define ALLOC(var, size, type) ((var) = (type*)cuopus_stack_alloc(sizeof(type)*(size)))
#define SAVE_STACK char *_cuopus_saved_stack = *cuopus_cur_stack()
#define RESTORE_STACK (*cuopus_cur_stack() = _cuopus_saved_stack)
#define ALLOC_STACK SAVE_STACK
#define ALLOC_NONE 1

#endif /* CUOPUS_STACK_H */
