#include "matx/matx_func.h"
#include "matx/matx_log.h"
#include "matx/matx_sparse_compute.h"
#include "matx/matx_tm.h"
#include "matx/matx_types.h"
#include "matx/matx_types_internal.h"
#include "matx_sparse_internal.h"

#include "GraphBLAS.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>

static matx_bool grb_init_ok = false;

static void do_grb_init(void)
{
#if MATX_ENABLE_GRAPHBLAS
    GrB_Info info = GrB_init(GrB_NONBLOCKING);
    if (info != GrB_SUCCESS) {
        MATX_ERROR("GraphBLAS initialization failed with error code %d", info);
    } else {
#ifdef _WIN32
        // The Windows SDK cannot assume a POSIX shell or runtime C compiler.
        GxB_Global_Option_set_INT32(GxB_JIT_C_CONTROL, GxB_JIT_OFF);
#endif
        grb_init_ok = true;
    }
#endif
}
#ifdef _WIN32
#include <windows.h>
static INIT_ONCE grb_init_flag = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK do_grb_init_win(PINIT_ONCE InitOnce, PVOID Parameter, PVOID* Context)
{
    (void) InitOnce;
    (void) Parameter;
    (void) Context;
    do_grb_init();
    return TRUE;
}
#define matx_call_once(flag, func) InitOnceExecuteOnce(flag, do_grb_init_win, NULL, NULL)
#else
#include <threads.h>
static once_flag grb_init_flag = ONCE_FLAG_INIT;
#define matx_call_once(flag, func) call_once(flag, func)
#endif

void matx_register_graphblas(matx_sparse_backend_t* b)
{
    matx_call_once(&grb_init_flag, do_grb_init);
    if (!grb_init_ok) return;
    b->kind = MATX_SPARSE_BACKEND_GRAPHBLAS;
}
