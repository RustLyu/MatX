#include <mutex>
#include <dmumps_c.h>
#include <zmumps_c.h>

// Sequential MUMPS uses shared Fortran and MPI emulation state. Only
// serialize entry into that runtime, leaving other solver families free.
static std::mutex mumps_mutex;

extern "C" void matx_dmumps_call(DMUMPS_STRUC_C* ctx)
{
    std::lock_guard<std::mutex> lock(mumps_mutex);
    dmumps_c(ctx);
}

extern "C" void matx_zmumps_call(ZMUMPS_STRUC_C* ctx)
{
    std::lock_guard<std::mutex> lock(mumps_mutex);
    zmumps_c(ctx);
}
