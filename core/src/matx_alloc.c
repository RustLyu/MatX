#include <stdlib.h>

#include "matx/matx_func.h"
#include "matx/matx_types.h"

static void* matx_std_malloc(size_t size, void* user)
{
    (void) user;
    void* ptr = malloc(size);
    return ptr;
}

static void matx_std_free(void* ptr, void* user)
{
    (void) user;
    free(ptr);
}

matx_alloc_t matx_alloc_default(void)
{
    matx_alloc_t a;
    a.malloc_fn = &matx_std_malloc;
    a.free_fn = &matx_std_free;
    a.user = NULL;
    return a;
}

void* matx_malloc(const matx_alloc_t* a, size_t size)
{
    if (!a || !a->malloc_fn || !a->free_fn)
        return NULL;
    return a->malloc_fn(size, a->user);
}

void matx_free(const matx_alloc_t* a, void* ptr)
{
    if (!ptr || !a || !a->free_fn)
        return;
    a->free_fn(ptr, a->user);
}

/* An explicit allocator preserves compatibility with existing free callbacks. */
static void* aligned_malloc_64(size_t size, void* user)
{
    (void)user;
    if (!size || size > SIZE_MAX - 63 - sizeof(void*)) return NULL;
    void* base = malloc(size + 63 + sizeof(void*));
    if (!base) return NULL;
    uintptr_t addr = ((uintptr_t)base + sizeof(void*) + 63) & ~(uintptr_t)63;
    ((void**)addr)[-1] = base;
    return (void*)addr;
}

static void aligned_free_64(void* ptr, void* user)
{
    (void)user;
    if (ptr) free(((void**)ptr)[-1]);
}

matx_alloc_t matx_alloc_aligned64(void)
{
    return (matx_alloc_t){aligned_malloc_64, aligned_free_64, NULL};
}
