## MatX

MatX is a modular linear algebra and numerical compute library written in **C17** (core) with **C++20** build support (tools/io/tests). It uses CMake 3.20+ and targets Windows/Linux.

Existing third-party dependencies are fetched through CMake **FetchContent** or
found with CMake package discovery. When enabled, the iterative solver
backends build pinned upstream releases from source: Ginkgo and hypre are CMake
subprojects, and PETSc's upstream `configure`/`make install` process is wrapped
by CMake `ExternalProject`. Dependency sources and build products stay below
the selected build directory; nothing is installed system-wide by default.

## Module layout

- `types`: exported ABI types, version info, public opaque handle definitions.
- `tools`: logging and timing utilities (`spdlog` based).
- `core`: allocators, dense/sparse/vector container create/destroy/wrap/dup/fill.
- `io`: matrix/vector MTX-format print and read helpers.
- `vec_blas`: vector compute wrappers (`scal/copy/swap/dot/nrm2/asum/iamax/axpy/norm`) with vtable backend dispatch.
- `dense_blas`: dense compute wrappers (`gemm/gemv/geadd/ger/trsv/trsm/syrk/herk/transpose/conj_transpose/norm`) with vtable backend dispatch.
- `sparse_blas`: COO, CSR and CSC operations with compile-time provider selection and native fallback.
- `dense_solve`: dense linear factor + solve APIs (f64/c64), backed by the selected LAPACK provider.
- `sparse_solve`: sparse direct factor + solve APIs (f64/c64), plus optional iterative APIs backed by Ginkgo, PETSc KSP, and hypre.
- `tests`: unit tests using the local test harness.
- `cmake/`: CMake module files for platform detection, options, CPU vendor auto-detection, backend validation, and dependency discovery/fetching.

### Module Dependency Graph

Arrows point from each module to the services it uses.

```mermaid
flowchart TD
    API[MatX C API] --> vec_blas & dense_blas & sparse_blas & dense_solve & sparse_solve & io
    vec_blas & dense_blas & sparse_blas & dense_solve & sparse_solve & io --> core
    core --> types
    core --> tools
    vec_blas & dense_blas --> BLAS[MatX::BLAS]
    dense_solve & dense_blas --> LAPACK[MatX::LAPACK]
    sparse_solve --> dense_solve
    dense_solve --> dense_blas
    LAPACK --> BLAS
    BLAS --> provider{One provider and integer ABI per build}
    provider -.-> OpenBLAS
    provider -.-> AOCL[BLIS + libFLAME]
    provider -.-> Netlib
    sparse_blas --> sparse_ops[COO / CSR / CSC / BSR]
    sparse_ops --> sparse_provider{One sparse provider per build}
    sparse_provider -.-> GraphBLAS
    sparse_provider -.-> AOCL_Sparse[AOCL-Sparse]
    sparse_provider -.-> Native
    sparse_ops --> Native[Native kernels and fallback]
    sparse_solve --> direct[SuiteSparse / SuperLU / MUMPS]
    sparse_solve --> iterative[Ginkgo / PETSc / hypre]
```

### Build compatibility

Recompile consumers when upgrading. Sparse factor handles now store their owner and factor family.
Keep headers, archives and runtime dependencies from the same installation.

### Code Conventions

- **Commit messages**: lowercase, terse English sentence fragments
- **Branch naming**: lowercase with underscores (e.g., `del_3party`)
- **Core is pure C**, tools/io are C++ (for spdlog integration), tests use the local C++ harness
- Public API functions follow `matx_<module>_<op>_<precision>` naming (e.g., `matx_gemm_d`)
- Public API declarations: all headers under `include/matx/`

## Architecture

### Opaque Handle + Vtable Dispatch

Public types are **opaque pointers** (`typedef struct *_opaque_t*`). Concrete structs live in internal headers. Each compute module uses a **vtable dispatch** pattern:

- A `*_backend_kind_t` enum (`REFERENCE`, `OPENBLAS`, `BLIS`, etc.)
- A vtable struct of function pointers for every operation (separate `_d_i8` and `_z_i8` variants)
- Factory: `matx_*_default()` auto-selects; `matx_*_by_type(kind)` for explicit choice
- Public API functions take a `const matx_*_backend_t*` and dispatch through the vtable

### Numeric Types

Most operations support `_d` (double real) and `_z` (double complex) with either integer width. Complex type is defined as an aligned `{double real, imag}` struct — not `double _Complex`.

### Memory Layout

Column-major is the default/optimized layout for solve and most compute paths. Set at object creation time via `MATX_COL_MAJOR` / `MATX_ROW_MAJOR`.

### Allocator System

`matx_alloc_t` provides custom malloc/free with user-data pointer. All object creation accepts an optional allocator for user-controlled memory management.

## Open-source backend selection

Configure one preset per output directory. Each SDK binds one dense BLAS and
LAPACK pair. Select the SDK at build or deployment time. A loaded library
keeps its provider for its lifetime. Sparse kernels and sparse solver choices
are independent of this selection.

| Ninja preset | Provider | Requirements |
|---|---|---|
| `openblas` | OpenBLAS | Default |
| `amd_aocl` | BLIS and libFLAME with AOCL-Sparse | Linux |
| `netlib` | Netlib BLAS and LAPACK | Set the `MATX_NETLIB_ROOT` environment variable to a matching LP64 or ILP64 installation including CBLAS and LAPACKE |
| `auto` | AMD AOCL on native AMD Linux, OpenBLAS elsewhere | Resolved at configure time |

```sh
cmake --preset openblas
cmake --build --preset openblas
ctest --preset openblas
cmake --install build/openblas
```

The default install destination is `build/<preset>/install`. Build other
presets independently. The Netlib SDK requires the matching external
`-DMATX_NETLIB_ROOT=...` when configuring a consumer. A native configure checks CBLAS dimensions and
LAPACK pivots. Cross builds need an emulator or an independently verified
Netlib installation with `MATX_NETLIB_ASSUME_MATCHING_ABI=ON`.

### Sparse BLAS

Choose sparse kernels separately from the dense provider. For example,

```sh
cmake -S . -B build_i4/aocl-static -G Ninja -DMATX_BACKEND=OPENBLAS -DMATX_INTEGER_SIZE=32 -DMATX_SPARSE_BLAS_BACKEND=AOCL_SPARSE
```

Use a separate build and install directory per combination. In `AUTO`,
AMD_AOCL or the legacy `MATX_ENABLE_AOCL_SPARSE=ON` selects AOCL-Sparse.
Other builds use GraphBLAS if enabled with SuiteSparse, otherwise native kernels.
The SDK exports `MatX_SPARSE_BLAS_BACKEND`. At runtime inspect
`matx_sparse_backend_name(matx_sparse_default().kind)`.

The AOCL-Sparse 5.3 build uses AMD sparse kernels and the AOCL-Utils CPU
detector. It omits AMD iterative solvers to avoid bringing BLIS and libFLAME
into an OpenBLAS or Netlib build. It requires an x86-64 target with AVX2,
FMA, BMI and BMI2, and a GNU-compatible compiler. The sparse solver selection is independent.

The table shows the preferred implementation for each operator family.
All three builds include the native kernels for real and complex double precision.

| Operation | GRAPHBLAS | AOCL_SPARSE | NATIVE |
| --- | --- | --- | --- |
| COO, CSR and CSC SpMV, SpMM, SpGEMM | GraphBLAS | AOCL-Sparse | Native |
| COO sparse product with dense output | GraphBLAS | AOCL-Sparse | Native |
| COO SpAdd | GraphBLAS | AOCL-Sparse for beta = 1 | Native |
| COO SpTRSV and SpTRSM | Native | AOCL-Sparse | Native |
| Compressed Hadamard product, Kronecker product and selection | GraphBLAS | Native | Native |
| Transpose, conjugate transpose, norms, diagonal, row and column statistics and scaling | Native | Native | Native |

Use `matx_sparse_kernel_provider(&backend, op)` to query the preferred provider.
Individual calls may use native kernels depending on shape, stride, layout and
coefficients. GraphBLAS uses direct kernels for unprepared COO SpMV and SpMM
up to 3 million entries and 50 million scalar products. GraphBLAS JIT is
disabled on Windows. Use `matx_sparse_by_type(MATX_SPARSE_BACKEND_REFERENCE)`
to select native kernels explicitly for operations that take a backend.
Compressed products have a separate CSR policy. CSC still uses the configured
provider when eligible.

### CSR product selection

Each calling thread can choose a policy separately for SpMV, SpMM and SpGEMM.
Real and complex calls share that policy. This never loads a second vendor library.
Use the neutral names below with both i4 and i8.

```c
matx_csr_set_policy(MATX_SPARSE_OP_SPMV, MATX_CSR_PROVIDER);
matx_status_t rc = matx_spmv_csr_d(1.0, A, x, 0.0, y);
if (rc == MATX_OK) {
    matx_sparse_backend_kind_t used = matx_csr_last_provider();
    /* Log matx_sparse_backend_name(used) here, before the next CSR product. */
    (void)used;
}
matx_csr_set_policy(MATX_SPARSE_OP_SPMV, MATX_CSR_AUTO);
```

- `MATX_CSR_NATIVE` always uses the built-in kernel. `MATX_CSR_PROVIDER`
  requests the configured provider with normal fallback for unsupported inputs.
  `matx_csr_last_provider()` reports the last successful CSR product on this
  thread, initially `MATX_SPARSE_BACKEND_REFERENCE`. A failed call leaves it unchanged.
- `MATX_CSR_AUTO` is the default. For up to 16 entries per row on average
  and at most 16 dense columns, GraphBLAS builds use native CSR SpMV and
  SpMM to avoid conversion costs. AOCL-Sparse builds prefer the vendor for
  serial work and native rows when the heuristic selects multiple threads.
  For SpGEMM, AUTO selects native accumulation when both operands average
  at most 16 entries per row and the result has at most 2,000,000 columns.
  These heuristics target low-degree networks. Benchmark representative
  inputs before overriding either policy.
- Native CSR products partition contiguous rows by cumulative row and
  nonzero counts. Thread teams are capped at eight and respect the OpenMP
  maximum. Small products and calls inside active OpenMP regions run serially.
  Configure with `-DMATX_SPARSE_OPENMP=OFF` to disable this path. If C++
  OpenMP is unavailable the native path stays serial. A static SDK built with
  this feature needs the OpenMP C++ runtime in the downstream CMake project.

### Native SpGEMM and fixed CSR patterns

The ordinary CSR/CSC product keeps its existing output contract, including
removal of exact zeros. Native products divide whole rows (columns for CSC)
by the number of scalar products they require. Each worker has its own
accumulator. Large scratch requirements reduce the team size.

For repeated evaluations of C = A B with unchanged topology, use the Native
symbolic plan. This path works in every sparse build, independently of the
CSR policy. It accepts zero-based raw CSR, including duplicates, explicit
zeros, empty rows and unsorted column indices. Input row offsets must have
rows+1 entries, start at zero and end at nnz.

```c
#include <matx/matx_sparse_compute.h>
#include <stdlib.h>

matx_int_t ptr[] = {0, 2, 3}, col[] = {0, 1, 1};
matx_csr_pattern_t a = {2, 2, 3, ptr, col}, c;
matx_spgemm_plan_t plan = NULL;
double values[] = {1, 2, -1};
matx_status_t rc = matx_spgemm_analyze(&a, &a, &plan);
if (rc == MATX_OK) rc = matx_spgemm_pattern(plan, &c);
if (rc == MATX_OK) {
    double *out = calloc((size_t)c.nnz, sizeof(double));
    if (!out && c.nnz) rc = MATX_ERR_OUT_OF_MEMORY;
    for (int step = 0; rc == MATX_OK && step < 2; ++step) {
        values[2] = step ? 1.0 : -1.0;
        rc = matx_spgemm_numeric_d(plan, 3, values, 3, values, c.nnz, out);
        /* On success consume c.offsets, c.indices and out here.
           The (0,1) slot changes from 0 to 4. */
    }
    free(out);
}
matx_spgemm_plan_destroy(&plan);
```

- Create with a null handle. The plan copies the required input structure.
  Rebuild if either pattern or entry order changes. Pass values in their
  original CSR order. The same plan supports `matx_spgemm_numeric_z`.
- Output indices are sorted and unique. Structural entries stay in the
  output even when their numerical value is zero. The returned pattern
  pointers are read-only and valid until plan destruction.
- Numeric evaluation overwrites caller storage, which must match the output
  nnz and must not overlap either input. Input arrays may be shared. The
  plan is immutable after analysis. Concurrent evaluations require separate
  outputs. Destroy only after all calls have finished.
- For a result usable by the compressed BLAS API, initialize
  `matx_compressed_d_t csr = NULL;` once and call
  `matx_spgemm_numeric_csr_d(plan, na, av, nb, bv, &csr)` for each step.
  The complex variant is `matx_spgemm_numeric_csr_z`. Both read the current
  value arrays directly and retain structural zeros. The result owns its
  storage and can outlive the plan. Pass the same exclusive output handle
  to reuse its storage. A different plan or a cached vendor representation
  can require replacement. Release the final handle with
  `matx_compressed_d_destroy(&csr)` or `matx_compressed_z_destroy(&csr)`.
- Symbolic analysis partitions rows by the number of scalar products,
  counts distinct columns and fills independent slices in parallel when
  OpenMP is available and the problem is large enough. A single worker
  can append sorted rows in one pass for bounded row workloads. Each destination
  is an offset within its output row. Plans use one byte per destination
  up to 256 entries in the widest row, two up to 65536, and the configured
  index width above that. Public CSR indices always retain the selected ABI.
- The plan keeps one destination index per scalar product plus row offsets
  and structural indices. Highly connected products can require substantially
  more memory than the final matrix. Prefer ordinary SpGEMM for a single
  product or when the plan would exceed the available memory.

### Persistent teams for native SpGEMM

Include matx/matx_spgemm_team.h and link MatX::sparse_blas. For repeated
products, call matx_spgemm_run_team(threads, cpu_ids, spin_us, job, context)
once around a loop. The job receives context on the calling thread and
returns a matx_status_t. Its return status propagates to the caller.
The default APIs outside this scope continue to use normal scheduling.

- The team includes the caller. Choose 1 to 8 threads within the OpenMP
  thread limit. Multiple threads require MATX_SPARSE_OPENMP and OpenMP.
  Explicit teams are independent of OpenMP dynamic team sizing. Nested
  teams and calls from an active OpenMP parallel region are unsupported.
- Pass NULL for normal placement or one distinct allowed logical CPU per
  rank. Affinity applies throughout the callback, including unrelated work
  on the calling thread. Restoration is best effort. Finish the callback
  normally to join all workers and restore the previous scheduling policy.
  Changing the thread policy inside the callback returns an error.
- Set spin_us to zero for passive waiting. Values 1 to 10000 bound the
  initial busy wait per handoff in microseconds before parking. Short waits
  can reduce wakeups at the cost of CPU time. After two consecutive idle
  waits exceed their spin windows by at least 1 ms, the worker limits its next idle spin
  to one eighth of the budget (rounded up). The first short handoff
  restores the full budget. Completion waits retain the configured limit.
  This provides no deadline guarantee. Amortize startup over several calls
  and avoid oversubscribing the machine with concurrent teams.
- A rank keeps the same row range across repeated evaluations for a given
  plan and team size. Numeric partition cuts prefer multiples of eight
  output entries within eight rows and 1% of nominal per-rank work.
  Actual cache-line alignment depends on the supplied output address.

### Native SpGEMM scheduling and memory

- Native products and symbolic analysis use insertion sort for rows of up
  to 16 distinct columns and skip sorting already ordered longer rows.
  Ordinary multiplication initializes each touched entry on first use.
  Fixed patterns with exactly one contribution per output skip clearing
  the output. With collisions each partition clears its range in 128-row blocks.
  Both paths preserve contribution order. Complex multiplication falls
  back to the standard library if either component evaluates to NaN.
- The public CSR pattern always uses matx_int_t. Plans use signed 32-bit
  traversal indices when both input nonzero counts and the right row
  count fit. Larger inputs keep the ABI width. Only partition start
  cursors survive analysis, so changing team size needs no reanalysis.

- `matx_spgemm_set_threads(0, NULL)` (default) picks a team by workload.
  A value from 1 through 8 requests a team for this calling thread, including
  ordinary CSR/CSC products, symbolic analysis and numeric evaluation. It can
  override the automatic threshold and OpenMP default team size. Runtime
  limits, nested regions and scratch space limits still apply. No other
  BLAS or solver thread settings are changed.
- Pass an optional array of distinct logical CPU IDs of the requested
  length to opt into scoped binding on Windows (current processor group)
  and Linux. The library copies the list and attempts to restore each
  worker's mask on leaving the region. Binding is best effort and has a
  per-region cost. Check the return status before use. Leave this disabled
  when the application or OpenMP runtime manages thread placement.
- Ordinary products retain per-partition accumulators and temporary
  vectors on the calling thread, shared across successive calls. The
  default retention limit is 96 MiB per calling thread across both scalar
  types. Exceeding the limit releases the scratch buffers after the call.
  `matx_spgemm_workspace_bytes()` reports retained vector capacities.
  `matx_spgemm_set_workspace_limit(0)` disables retention and
  `matx_spgemm_release_workspace()` frees cached storage without changing
  the limit. Neither limits temporary peak memory or includes output
  matrices, plan storage or OpenMP runtime allocations.
- Plans cache complete row partitions for teams of one through eight.
  `matx_spgemm_numeric_batch_d` and `matx_spgemm_numeric_batch_z` evaluate
  independent value sets in one parallel region. Each worker owns its rows
  for the whole batch. There is no synchronization between individual
  products. Use separate calls if a step depends on the preceding result.

```c
/* Four independent A[k] * B products, all using the same plan.
   av contains 4 * na elements, bv contains nb, cv holds 4 * nc.
   na, nb and nc are the nonzero counts of the three patterns. */
matx_status_t rc = matx_spgemm_numeric_batch_d(
    plan, 4, na, av, na, nb, bv, 0, nc, cv, nc);
```

Strides count elements. Zero broadcasts an input. Other strides must
cover a full matrix. Output ranges, including padding, must be disjoint
from inputs. Use a separate output buffer per concurrent caller.

### Sparse matrix preparation

- Call `matx_sparse_optimize_d` or `matx_sparse_optimize_z` to prepare a COO
  matrix for repeated use. Compressed matrices cache their own handles on demand.
- Use `matx_sparse_update_values_d` or `matx_sparse_update_values_z` with the
  original COO entry order and current entry count. This invalidates cached
  handles. The next preparation rebuilds them. Recompress separately to
  refresh an existing CSR or CSC snapshot.
- Use `matx_sptrsm_coo_d` or `matx_sptrsm_coo_z` to solve multiple right-hand
  sides in place. Each column of the dense matrix is one right-hand side.
- Allocate a separate COO output for transpose, SpAdd and SpGEMM. Its initial
  entry count sets the capacity. A smaller result preserves that capacity for
  reuse. Insufficient space returns `MATX_ERR_INVALID_ARG`.
- Row and column counts and absolute sums use stored entries. Diagonal
  extraction and matrix products sum duplicate coordinates.

### Integer width

Each build selects one BLAS provider and one integer ABI. The default is
`MATX_INTEGER_SIZE=64` (ILP64, `_i8`). For 32-bit dimensions, indices and
pivots use `MATX_INTEGER_SIZE=32` (LP64, `_i4`). Every provider preset has
an `-i4` variant. For example, run

```sh
cmake --preset openblas-i4
cmake --build --preset openblas-i4
ctest --preset openblas-i4
cmake --install build/openblas-i4
```

Use separate build, dependency and installation directories for each ABI.
Use the same MatX CMake targets and recompile consumers against the chosen
SDK. After `find_package(MatX CONFIG REQUIRED)`, `MatX_INTEGER_SIZE` reports
the SDK width. Setting `MATX_INTEGER_SIZE` in a consumer requires a match.

For portable C/C++ code use `matx_int_t` for indices, `matx_blas_int_t` for
BLAS integers and width-independent names such as `matx_coo_d_t` and
`matx_gemm_d`. The generated header maps these to the selected ABI.
The 32-bit header also remaps legacy `_i8` names to `_i4`. Replace explicit
`matx_int64_t` index arrays in existing code before rebuilding for LP64.
Floating-point precision and pointer width are unchanged. In LP64,
dimensions, nonzero counts, dense storage counts including padding and
vector offsets must fit in a signed 32-bit integer (maximum 2,147,483,647).

SuperLU uses 32-bit matrix indices in both builds. It calls LP64 BLAS
directly and uses a private adapter for double real and double complex
operations with ILP64 BLAS.

Include `matx/matx_backend.h` for `matx_backend_get_info()` and feature queries.
Set the process-wide BLAS thread count before concurrent use. With
`MATX_BATCH_OPENMP=ON`, `matx_set_dynamic_threads` controls outer parallelism
for independent strided GEMMs when BLAS reports one thread. Input stride zero
broadcasts a matrix. Output matrices must be disjoint. Strides count elements.
Use `matx_set_small_gemm_limit(0)` to disable the small GEMM paths. The initial limit is 4 for OpenBLAS and 16 elsewhere.
Build the matx_tune_gemm benchmark to estimate a cutoff for square, column-major
real products on your CPU. Apply its suggestion explicitly in the application.
Check status values for unavailable features.

## CMake options

| Option | Default | Purpose |
|--------|---------|---------|
| `-DMATX_INTEGER_SIZE` | `64` | Index and BLAS integer width in bits, `32` or `64` |
| `-DMATX_BACKEND` | `OPENBLAS` | Dense BLAS backend: `OPENBLAS` / `AMD_AOCL` / `NETLIB` / `AUTO` |
| `-DMATX_ARCH` | `GENERIC` | GENERIC, NATIVE, AVX2 or AVX512 |
| `-DMATX_ENABLE_LTO` | `OFF` | Release link-time optimization on supported compilers |
| `-DMATX_BATCH_OPENMP` | `OFF` | Parallel strided GEMM |
| `-DMATX_ENABLE_GINKGO_HIP` | `OFF` | Requires Ginkgo and AMD HIP. Select MATX_ITERATIVE_EXECUTOR_HIP for device 0 |
| `-DMATX_BUILD_TESTS` | `ON` | Build the unit test executable |
| `-DMATX_ENABLE_SUITESPARSE` | `ON` | SuiteSparse including KLU and CHOLMOD |
| `-DMATX_ENABLE_UMFPACK` | `ON` | UMFPACK, requires SuiteSparse |
| `-DMATX_ENABLE_CXSPARSE` | `ON` | CXSparse, requires SuiteSparse |
| `-DMATX_ENABLE_SUPERLU` | `ON` | Build the adapted SuperLU |
| `-DMATX_ENABLE_MUMPS` | `ON` | Sequential MUMPS with the selected integer width |
| `-DMATX_MUMPS_ROOT` | empty | Optional dedicated sequential MUMPS prefix using the same BLAS integer ABI. Otherwise build from source with a Fortran compiler |
| `-DMATX_SPARSE_BLAS_BACKEND` | `AUTO` | `GRAPHBLAS`, `AOCL_SPARSE` or `NATIVE` |
| `-DMATX_SPARSE_OPENMP` | `ON` | Use optional OpenMP for native CSR SpMV and SpMM |
| `-DMATX_ENABLE_GRAPHBLAS` | `ON` | Allow GraphBLAS in automatic selection |
| `-DMATX_ENABLE_GINKGO` | `OFF` | Ginkgo iterative sparse solver backend |
| `-DMATX_ENABLE_PETSC` | `OFF` | PETSc KSP iterative sparse solver backend |
| `-DMATX_ENABLE_HYPRE` | `OFF` | hypre iterative sparse solver backend |
| `-DMATX_ENABLE_PETSC_HYPRE` | `OFF` | PETSc BoomerAMG preconditioner (PETSc must include hypre) |
| `-DMATX_BUILD_GINKGO_FROM_SOURCE` | `ON` | Build Ginkgo v1.11.0 from upstream source when enabled |
| `-DMATX_BUILD_PETSC_FROM_SOURCE` | `ON` | Build PETSc v3.26.0 from upstream source when enabled |
| `-DMATX_BUILD_HYPRE_FROM_SOURCE` | `ON` | Build hypre v2.33.0 from upstream source when enabled |
| `-DMATX_BUILD_ITERATIVE_BENCHMARKS` | `OFF` | Build Ginkgo/PETSc/hypre comparison benchmark |
| `-DBUILD_SHARED_LIBS` | `OFF` | Build shared libraries instead of static |

## Build and test

**Windows (Visual Studio x64, PowerShell):**

```powershell
cmake -S . -B build -A x64 -DCMAKE_BUILD_TYPE=Release -DMATX_BUILD_TESTS=ON
cmake --build build --config Release -- /m
ctest --test-dir build -C Release --output-on-failure
```

**Linux:**

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMATX_BUILD_TESTS=ON
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
```

To build, install, and benchmark the three iterative backends from source:

```bash
cmake -S . -B build-iterative -DCMAKE_BUILD_TYPE=Release \
  -DMATX_BUILD_TESTS=ON \
  -DMATX_ENABLE_GINKGO=ON -DMATX_ENABLE_PETSC=ON -DMATX_ENABLE_HYPRE=ON \
  -DMATX_BUILD_ITERATIVE_BENCHMARKS=ON
cmake --build build-iterative -j$(nproc)
cmake --install build-iterative
MATX_TEST_FILTER=sparse_iterative ./build-iterative/tests/matx_tests
OMP_NUM_THREADS=4 OMP_PROC_BIND=close OMP_PLACES=cores \
  ./build-iterative/matx_sparse_iterative_benchmarks --size 100000 --repeats 3 \
  > build-iterative/sparse-solvers-100000.csv
```

`--size` sets the exact number of unknowns on a near-square 2D grid. Each
backend factors or prepares the same matrix once, then solves multiple
different right-hand sides. `setup_ms` reports setup separately;
`median_solve_ms` covers only the repeated solves after one warm-up.

The default install prefix is `build-iterative/install`. Ginkgo enables its
reference and OpenMP CPU executors; hypre builds serially with OpenMP; PETSc
builds serially with real double precision. Pass a corresponding
`MATX_BUILD_*_FROM_SOURCE=OFF` option to use an existing package instead.
Source-built PETSc receives the selected BLAS/LAPACK paths.
Check the ABI and transitive dependencies of externally supplied solver packages
before linking them into the same process.

**Run a single test:** use `ctest -R <filter>` or set `MATX_TEST_FILTER` to a
substring of the test name. For example:

```sh
MATX_TEST_FILTER=sparse_iterative ./build/tests/matx_tests
```

See [benchmarks/README.md](benchmarks/README.md#iterative-sparse-solver-comparison)
for optional iterative backend correctness and performance runs.

## Public API snapshot

### Dense compute

Raw-buffer single precision GEMM uses `matx_gemm_s` and `matx_gemm_c`.
Double precision adds pointer-array GEMM/GEMV, strided GEMM, banded and packed operations.

`matx_gemm_*`, `matx_gemv_*`, `matx_geadd_*`, `matx_ger_*`, `matx_zgerc_*`, `matx_trsv_*`, `matx_trsm_*`, `matx_syrk_*`, `matx_dsyr2k_*`, `matx_herk_*`, `matx_zher2k_*`, `matx_hadamard_*`, `matx_transpose_*`, `matx_conj_transpose_*`, `matx_mat_norm*`, `matx_inv_dense_*`, `matx_expm_dense_d`, `matx_diag_create_*`, `matx_get_diag_*`
### Dense element-wise math
`matx_dense_*_{exp,log,sqrt,sin,cos,abs,pow}`, `matx_dense_*_{add,sub,mul,div}`, `matx_dense_*_add_scalar`, `matx_dense_*_mul_scalar`

### Vector compute
`matx_vec_scal_*`, `matx_vec_copy_*`, `matx_vec_swap_*`, `matx_vec_dot_*`, `matx_vec_nrm2_*`, `matx_vec_asum_*`, `matx_vec_iamax_*`, `matx_vec_axpy_*`, `matx_vec_norm1_*`, `matx_vec_norm2_*`, `matx_vec_norminf_*`, `matx_vec_cross_*`
### Vector element-wise math
`matx_vec_*_{exp,log,sqrt,sin,cos,abs,pow}`, `matx_vec_*_{add,sub,mul,div}`, `matx_vec_*_add_scalar`, `matx_vec_*_mul_scalar`, `matx_vec_*_cumsum`

### Sparse compute

`matx_compress_{d,z}` copies COO into a reusable CSR or CSC handle,
combines duplicates and removes zeros. Use the matching SpMV, SpMM and
SpGEMM routines, selection, Hadamard and Kronecker products. Release with
`matx_compressed_{d,z}_destroy`.

`matx_spmv_*`, `matx_spmm_*`, `matx_dsp2md_*`, `matx_zsp2md_*`, sparse-sparse to dense, transpose/conjugate, sparse matrix norms, sparse addition, row/column NNZ counts (`spnnz_rows`, `spnnz_cols`), row/column sums (`sprowsums`, `spcolsums`), diagonal extraction (`spdiag`), row/column scaling (`scale_rows`, `scale_cols`), COO helpers (`matx_coo_*_get_row`, `matx_coo_*_get_col`, `matx_coo_*_to_dense`)

### Simulation math interfaces

The following C headers use the selected integer ABI. Use the width-neutral
names below. Link the corresponding installed MatX targets.

| Header | Target | Operations |
| --- | --- | --- |
| `matx/matx_phasor.h` | `MatX::matx_vec_blas` | Polar and Cartesian conversion, phase, squared magnitude, conjugated products, wrapping, gathering and scattering |
| `matx/matx_sparse_edit.h` | `MatX::matx_sparse_blas` | Fixed-pattern updates, COO blocks, permutations, transpose-aware products and real block conversion |
| `matx/matx_operator.h` | `MatX::matx_sparse_solve` | Callback and COO operators, composition, sums, scaling, Schur complements and block solves |
| `matx/matx_eigs.h` | `MatX::matx_sparse_solve` | Partial standard and generalized eigenpairs with real or complex inputs |

#### Vectors and sparse assembly

Angles are in radians. Wrapping uses `[-pi, pi)`. For a phasor vector use
`matx_vec_polar_d(magnitude, angle, voltage)` and
`matx_vec_mul_conj_z(voltage, current, power)`. Real block conversion stacks
real parts above imaginary parts. The corresponding matrix is
`[[Re(A), -Im(A)], [Im(A), Re(A)]]`.

Indices start at zero. Gather reads one index per destination, scatter reads
one per source. Repeated writes use the final value and scatter-add sums all
contributions. Vector operations honor strides and snapshot inputs for aliasing.
For permutation, `out(i,j) = in(rows[i],cols[j])`. A null permutation preserves
that axis. Block placement uses row and column offsets. Overlapping blocks in
`matx_sparse_bmat_d` are summed. Supply a COO output with sufficient capacity.
Use `matx_spmv_ex_d`, `matx_spmm_ex_d` and `matx_spgemm_ex_d` or their complex
variants with `MATX_NO_TRANS`, `MATX_TRANS` or `MATX_CONJ_TRANS`. Standard
products can dispatch to the sparse backend. Transposed products and sparse
products with a nonzero output coefficient use portable kernels.

For repeated simulation steps, coalesce duplicate coordinates before creating
a lookup table. Preserve explicit zeros if those entries can change later.

```c
/* A is an existing real COO matrix. The caller owns the slots array. */
matx_sparse_pattern_t pattern = NULL;
matx_status_t rc = matx_sparse_sum_duplicates_d(A);
if (rc == MATX_OK) rc = matx_sparse_pattern_create_d(A, &pattern);
if (rc == MATX_OK) rc = matx_sparse_find_positions(pattern, count, rows, cols, slots);
matx_sparse_pattern_destroy(&pattern);
/* Repeat this line with new values while the COO order is unchanged. */
if (rc == MATX_OK) rc = matx_sparse_update_indexed_d(A, count, slots, values);
```

Recompute slots after sorting, removing entries or any structural edit.
Updates invalidate optimized handles. Refresh compressed snapshots separately
and refactor any affected LU factors before solving again.

#### Operators and Schur complements

Initialize handles to NULL. Operators borrow matrix storage, callback contexts,
solvers and factors. Keep these alive with fixed dimensions until the last
dependent operator is destroyed. Composed operators copy the expression, so
intermediate operator handles may be released. Raw arrays use column-major order.

Given blocks A, B, C, D and an existing LU factor of D,
`matx_sparse_schur_operator_d(A, B, C, &solver, &factor_D, &op)` represents
`S = A - B inv(D) C`. Use `matx_operator_apply_d(op, MATX_NO_TRANS, x, y)`
for a single action or `matx_operator_materialize_d(op, buffer)` for all columns.
`matx_sparse_block_solve_d` takes both the D and S factors and returns both
blocks of the solution. Release the handle with `matx_operator_destroy_d(&op)`.

#### Partial eigenpairs

`matx_eigs_d` and `matx_eigs_z` solve `A v = lambda B v`. Pass NULL for B
in a standard problem. A restarted Krylov projection uses two-pass
orthogonalization and a dense eigensolve on the projected matrix. Storage
grows with the subspace size m as O(n m + m^2), plus any LU storage.
Choose k < m <= n, or k = m = n for a full projection on small problems.
LM/SM, LR/SR and LI/SI order by magnitude, real part and imaginary part.
TARGET orders by distance to the complex shift.

```c
/* n >= 24, A and B are n-by-n real COO matrices. */
matx_eigs_options_t options = {2, 24, 50, 1e-9, MATX_EIG_TARGET, {-0.1, 6.28}, false};
matx_eigs_result_t info = {0};
matx_complex_d_t lambda[2];
double residual[2];
matx_status_t rc = matx_eigs_d(&solver, A, B, &options, lambda, NULL, residual, &info);
```

Generalized problems require a solver with complex LU and multi-RHS support.
The default transform factors B. For singular B use TARGET with a nonsingular
`A - shift B`. The solver factors this matrix once and searches for finite modes.
Use `left = true` to solve the adjoint problem and report the original eigenvalues.
An optional eigenvector buffer holds n*k complex entries. Residuals measure
the original equation, scaled by max(||Av|| + |lambda| ||Bv||, min(1, scale)).
The bounded floor accommodates zero modes without allowing distant large
eigenvalues to dominate the convergence test. Only the
first `info.converged` entries are valid. Exhausting restarts returns
`MATX_ERR_INTERNAL`. A small residual checks each returned pair and does
not certify that all modes in a region have been found.
`matx_operator_eigs_d` and `matx_operator_eigs_z` accept standard operators.
They reject TARGET because a general callback provides no shifted solve.

### Sparse analysis and time integration

Both headers below ship with `MatX::matx_sparse_solve`. Include
`<matx/matx_sparse_analysis.h>` for linear algebra and
`<matx/matx_simulation.h>` for nonlinear systems and time integration.
Use `matx_int_t` for dimensions, indices, counters and callback arguments.
The same source works with the 32-bit and 64-bit index SDKs. Raw matrices,
multiple right-hand sides and Jacobians use column-major order.

#### Analysis of a sparse system

| Task | API and contract |
| --- | --- |
| Entries of the inverse | `matx_sparse_inverse_selected_d` groups queries by column and solves once per distinct column. `matx_sparse_inverse_diag_d` uses n solves and linear extra storage. `matx_sparse_inverse_columns_d` uses a multiple-RHS solve. |
| Low-rank correction | `matx_solve_low_rank_update_d` solves (A + alpha U V^H)x = b given LU(A) and two n by k arrays. Use negative alpha for subtraction. The original factor is unchanged. |
| Scaling and accuracy | `matx_sparse_equilibrate_d` returns row factors and then column factors based on row-scaled maxima. Zero axes use 1. `matx_sparse_residual_d` returns b - Ax and the maximum componentwise backward error. |
| Exponential action | `matx_sparse_expm_multiply_d` and `matx_operator_expm_multiply_d` compute exp(t A)x using adaptive Taylor substeps. The tolerance controls the tail estimate. The step budget includes retries. |
| Reusable sparse factors | `matx_sparse_qr_factor_d` uses CXSparse for full-column-rank least squares with m >= n. `matx_sparse_ldl_factor_d` uses CHOLMOD on the lower triangle of a symmetric or Hermitian matrix. Use `matx_sparse_factor_solve_d` and release with `matx_sparse_decomp_destroy_d`. |

Each row also has complex `_z` variants. The low-rank routine uses conjugate
transpose for complex V. Selected inverse and update routines require a solver
with multi-RHS support. The solver checks the coupling between the corrected
solution and the small Woodbury system and refines it using the same small LU.
If the correction fails to converge or the small system is singular, the solve
fails and the original LU remains usable. For ill-conditioned corrections
check the residual against the updated system and refactor explicitly when needed.
The LDL path uses scalar pivots. A zero pivot can fail even for nonsingular
indefinite systems. `matx_sparse_inertia_d` counts pivot signs after successful
factorization. Initialize all decomposition handles to NULL.

`matx_pattern_view_t` borrows zero-based COO indices. Every stored entry,
including an explicit zero, contributes to the pattern. A directed edge goes
from its row to its column. Weak and strong components and reverse Cuthill-McKee
ordering run without an external graph library. `matx_sparse_order` also
accepts AMD and COLAMD with SuiteSparse. CXSparse supplies maximum matching,
structural rank, Dulmage-Mendelsohn decomposition and block triangular form.
BTF requires a structurally full-rank square pattern. Unmatched vertices have
index -1. Optional operations return `MATX_ERR_NOT_SUPPORTED` when unavailable.

#### Jacobians and real nonlinear systems

Use `matx_nonlinear_options_default` before adjusting tolerances or the method.
The stopping test uses the infinity norm and the threshold
`atol + rtol * initial_norm`. On failure the input state is preserved.
Callbacks return a MatX status and fill their entire output. For complex
nonlinear equations stack the real and imaginary parts in a real system.

- `matx_jacobian_fd_d` and `matx_jacobian_vector_product_d` use centered
  differences. Set the relative step to 0 for automatic scaling. Directional
  derivatives use max_i |v_i| / max(1, |x_i|) to scale the perturbation.
  Automatic mode compares two step sizes, using four residual evaluations.
  `matx_jacobian_check_d` returns the largest absolute difference divided by
  max(1, magnitudes of both entries), and the corresponding row and column.
- `matx_sparse_jacobian_fd_d` and `matx_sparse_newton_d` require the complete
  possible Jacobian pattern with unique coordinates. Their COO values are
  scratch space. Coloring groups independent columns for two residual calls
  per color. Sparse Newton reuses the coloring and attempts LU refactorization
  before falling back to a fresh factorization.
- `matx_nonlinear_solve_d` takes F(x) for Newton, damped Newton, Broyden and
  Newton-Krylov. The Krylov path uses finite-difference products and bounded
  GMRES. The other three use dense Jacobians. Fixed-point and depth-one
  Anderson iteration take the map g(x) instead. `matx_continuation_d` solves
  at equally spaced parameter values, starting with the initial parameter.

#### Repeated sparse Newton solves

For fixed topology, create one plan per simultaneous solve. Creation copies
the square COO coordinates and solver, and computes the column coloring.
The input matrix can then be released. Keep the allocator context alive.
The plan retains work vectors and LU symbolic information across calls.
Every correction uses a fresh numeric Jacobian and tries refactorization
when available. If that fails, it retries with a full factorization.

```c
matx_sparse_newton_plan_d_t plan = NULL;
matx_nonlinear_result_t info;
matx_status_t status = matx_sparse_newton_plan_create_d(&solver, pattern, &plan);
for (int k = 0; status == MATX_OK && k < steps; ++k) {
    status = matx_sparse_newton_plan_solve_d(plan, residual, NULL,
                                            &loads[k], x, NULL, &info);
}
matx_sparse_newton_plan_destroy_d(&plan);
```

Pass a `matx_sparse_jacobian_d_t` instead of the first `NULL` to supply
analytic derivatives. Fill all `nnz` values in the original COO order,
including explicit zeros. The residual and Jacobian share the context.
Use Newton or damped Newton. A failed step leaves `x` unchanged. Rebuild
the plan if the coordinates change. See [newton_steps.cpp](benchmarks/newton_steps.cpp)
for a complete example with changing active power injections.

#### ODE and DAE steps

```c
#include <matx/matx_simulation.h>

static matx_status_t decay(void* ctx, matx_int_t n, double t,
                           const double* x, double* rate)
{
    (void)ctx;
    (void)n;
    (void)t;
    rate[0] = -x[0];
    return MATX_OK;
}

matx_status_t step_decay(double* x)
{
    matx_step_options_t step;
    matx_step_options_default(&step);
    step.method = MATX_TRAPEZOID;
    return matx_ode_step_d(1, decay, NULL, 0.0, 0.01, NULL, 0.0, x, &step);
}
```

For implicit equations supply F(t,x,xdot) = 0. The optional stage Jacobian
is Fx + cj Fxdot. `matx_dae_consistent_d` solves for derivatives at differential
indices and states at algebraic indices. It holds the complementary entries fixed.
`matx_dae_step_d` accepts backward Euler, trapezoidal, theta, variable-step BDF2,
TR-BDF2 and two-stage Radau IIA. Radau uses a coupled numerical stage solve.
`matx_ode_step_d` also supports RK4 and Rosenbrock-Euler. For BDF2 keep a copy
of the preceding accepted state and its step size. Pass NULL to start or restart
with backward Euler after a discontinuity. Single-step routines update the caller
only on success.

`matx_dae_integrate_d` compares one full step with two half steps and keeps
the half-step solution. Failed error tests and internal nonlinear failures
shrink the step and retry within the trial budget. Callback errors propagate
immediately. On failure the last accepted state and time are preserved. Rejected
trials and event localization can evaluate callbacks more than once. Keep
callbacks free of irreversible state changes. A single optional scalar event
stops integration at a detected zero or sign change using bisection. Crossings
within one half step that leave both endpoint signs unchanged may be missed.
Use a suitable maximum integration interval for closely spaced events.
For a separate absolute event bracket tolerance use `matx_dae_integrate_ex_d`.
Pass `event_xtol` after `rtol`, before the step limit. Zero selects refinement
to floating point resolution. Integration error also affects the crossing time.

### Control, signals, optimization and reduction

Use width-neutral function names with `matx_int_t` dimensions. All raw matrix
arguments below use column-major order except the interiors of BSR blocks.
The new interfaces are installed with their owning modules.

| Header under `matx/` | Link target | Purpose |
| --- | --- | --- |
| `matx_control.h` | `MatX::matx_dense_solve` | Control equations, matrix functions, frequency response and balanced truncation |
| `matx_optimization.h` | `MatX::matx_dense_solve` | Real linear and nonlinear least squares, bounded minimization |
| `matx_signal.h` | `MatX::matx_vec_blas` | FFT, interpolation, roots, quadrature and structured matrices |
| `matx_reduction.h` | `MatX::matx_sparse_solve` | Krylov bases, projection, iterative least squares, truncated SVD and sensitivities |
| `matx_block_sparse.h` | `MatX::matx_sparse_blas` | Block sparse row storage and products |

#### Control equations and frequency response

The control routines accept real (`_d`) or complex (`_z`) data. H denotes
conjugate transpose. Matrix square roots, logarithms and frequency responses
always return complex values.

| Function family | Equation or output |
| --- | --- |
| `matx_sylvester` | AX + XB = C, with X of shape m by n |
| `matx_lyapunov` | AX + XA^H + Q = 0 |
| `matx_discrete_lyapunov` | AXA^H - X + Q = 0 |
| `matx_care` | A^H X + XA - XB inv(R) B^H X + Q = 0 |
| `matx_dare` | A^H XA - X - A^H XB inv(R + B^H XB) B^H XA + Q = 0 |
| `matx_frequency_response` | C inv(i omega E - A) B + D |
| `matx_sqrtm`, `matx_logm` | Schur-based square root and principal logarithm |

For n states, m inputs and p outputs, A and E are n by n, B is n by m,
C is p by n and D is p by m. Use NULL for identity E or zero D. Frequencies
are angular frequencies in rad/s. Output is a sequence of p by m matrices
in input frequency order. A singular shifted system fails the whole call.

```c
#include <matx/matx_control.h>

matx_status_t sweep(matx_complex_d_t response[3])
{
    double a = -2.0, b = 1.0, c = 2.0;
    double omega[] = {0.0, 2.0, 20.0};
    return matx_frequency_response_d(1, 1, 1, &a, &b, &c, NULL, NULL,
                                     3, omega, response);
}
```

Riccati routines require Hermitian Q and positive definite R. They use the
stable invariant subspace of a Hamiltonian matrix or a symplectic pencil,
return X and an m by n gain K for feedback u = -Kx, and check the residual
and closed-loop spectrum. The principal logarithm excludes eigenvalues on
the nonpositive real axis. Square root evaluation can fail for a singular
triangular recurrence.

For a stable continuous-time system, `matx_balanced_truncation_d` computes
both Gramians, returns n Hankel singular values in descending order and fills
Ar (r by r), Br (r by m) and Cr (p by r). Keep D unchanged. Choose r no
larger than the numerical Hankel rank. This path uses dense storage.

#### Krylov and operator routines

Pass an operator created by `matx_operator_from_coo_d`, a Schur operator or
a callback. The following functions also support complex operators.

- Arnoldi accepts a square operator. Lanczos assumes a Hermitian operator.
  Both use reorthogonalization. The returned actual dimension may be smaller
  than the requested order at invariant subspace breakdown. The projected
  matrix retains the requested leading dimension. Use the first actual basis
  columns in `matx_project_model_d` to compute V^H A V, V^H B and C V.
- LSQR and LSMR accept rectangular operators. Supply transpose actions for
  real data and adjoint actions for complex data. Both start at zero and
  report the norms of r = Ax - b and A^H r. Either residual reaching its
  relative threshold is sufficient for convergence. Both solvers use power-of-two
  scaling and check explicit residuals every eight iterations, on predicted
  convergence and at the iteration limit. Reported norms use original units
  and may exceed the representable range even for a finite solution.
- `matx_svds_d` uses block subspace iteration and a projected SVD. Choose
  k <= subspace <= min(m,n). It returns the largest k positive singular
  values, columns of U and V, and relative two-sided residuals. Clustered
  spectra may need additional basis vectors or iterations.
- `matx_operator_phi_multiply_d` applies phi_k(tA) to a vector via a
  normalized series for small arguments and a weighted augmented exponential
  otherwise. At zero time the result is x/k!. Order zero gives the exponential
  action. COO actions use an induced norm tail bound. Callback operators
  without such a bound use a degree-48 tail estimate.
- `matx_solve_sensitivity_d` solves A dx = db - dA x using an existing LU
  and a derivative operator. NULL db means zero. `matx_solve_adjoint_d`
  solves A^H y = g. The LU backend must support the requested solve mode.

#### Optimization and signal processing

Weighted least squares minimizes the sum of w_i times squared residuals.
Supply nonnegative weights or NULL for unit weights. The SVD solve reports
numerical rank. Equality-constrained least squares uses Cx = d with p
independent constraints and full column rank of the stacked system.
The BFGS and Levenberg-Marquardt interfaces take a feasible initial vector
and optional lower and upper bounds. Callbacks supply a real objective and
gradient, or m residuals and an m by n Jacobian. On success x is updated.
On iteration failure inspect the result structure for the last objective
and projected gradient norm.

FFT uses a negative forward exponent with no scaling and divides by n on
inverse. Real transforms store floor(n/2)+1 bins. DC and the even-length
Nyquist bin must have zero imaginary parts. Non-power-of-two lengths use
Bluestein convolution. Interpolation requires strictly increasing samples
and rejects out-of-domain queries. Choose linear, natural cubic or PCHIP.
Bisection and Brent require a sign bracket. Secant uses two starting points.
After finding a sign bracket it falls back to bisection on poor progress.
Quadrature offers composite trapezoid, Simpson with even panel count, and
eight-point Gauss-Legendre per panel. Toeplitz and Hankel arrays must agree
at their shared corner. Vandermonde columns start at exponent zero.

#### Block sparse matrices

`matx_bsr_create_d` converts COO into an owned snapshot. Initialize the output
handle to NULL. Duplicate entries add, edge blocks are zero padded, and each
square block is row-major. `matx_bsr_view_d` exposes borrowed offsets, column
indices and values until `matx_bsr_destroy_d`. SpMV and SpMM use portable
block kernels and support in-place right-hand sides. Multiple RHS vectors
are contiguous columns. Complex variants use the same layout.

### Dense solve
Factor + solve and one-shot solve for real and complex doubles. Eigenvalue solvers (`matx_syev_*`, `matx_geev_*`), QR factorization (`matx_qr_*`), determinant (`matx_det_dense_*`), condition number (`matx_cond_dense_*`).

### Sparse solve

The same library can keep KLU, UMFPACK, CXSparse, MUMPS, SuperLU and
CHOLMOD factors alive together. CHOLMOD uses the SuiteSparse KLU factory
with the Cholesky API. MUMPS and SuperLU can be enabled independently of SuiteSparse. Existing build trees retain cached OFF values.

Use the optional selector when you know the input size and matrix properties.
It returns a plan without changing the existing default solver. The example
assumes a square real matrix and full COO storage.

```c
matx_status_t solve_auto(matx_coo_d_t A, matx_int_t n, matx_int_t nnz,
                         bool spd, const double *b, double *x)
{
    matx_sparse_solver_plan_t plan;
    matx_status_t st = matx_sparse_solver_select(n, nnz, spd, false, &plan);
    if (st != MATX_OK) return st;
    matx_sparse_linsolve_t ls = matx_sparse_linsolve_by_type(plan.backend, matx_alloc_default());
    if (plan.family == MATX_SPARSE_FACTOR_CHOLESKY)
        return matx_solve_chol_coo_d(&ls, A, b, x);
    return matx_solve_csc_d(&ls, A, b, x);
}
```

The heuristic prefers CHOLMOD for caller-confirmed SPD/HPD inputs, KLU for
fewer than ten entries per row on average, MUMPS for larger remaining
systems (at least 100,000 rows), and UMFPACK otherwise. It falls back to
available implementations. Requesting fixed-pattern numeric updates limits
selection to KLU and UMFPACK. A plan is a recommendation, not a timing guarantee.

Zero-initialize factor handles. Keep each handle with its creating backend,
allocator and LU or Cholesky API. Mismatched solves return
`MATX_ERR_INVALID_ARG` and mismatched destroy calls leave the factor intact.
Use independent matrices and factor handles in concurrent tasks. The COO
conversion cache and per-factor solve scratch space are mutable. Entry to
sequential MUMPS is serialized across real and complex calls.


Query `matx_sparse_solver_list` and `matx_sparse_solver_available` before use.
KLU and UMFPACK support fixed-pattern numeric updates, transpose and
adjoint solves and column-major multiple right-hand sides. Sparse QR
assumes full rank. The CHOLMOD LDL path uses the lower triangle without pivoting.

Factor + solve and one-shot solve for COO/CSC pathways (LU and Cholesky). Direct backends: **KLU**, **UMFPACK**, **CXSparse**, **CHOLMOD**, **SuperLU**, **MUMPS**. Optional iterative backends and setup guidance are documented in [ITERATIVE_SOLVERS.md](sparse_solve/ITERATIVE_SOLVERS.md).

### Random
`matx_vec_rand_uniform_*`, `matx_vec_rand_normal_*`, `matx_dense_rand_uniform_*`

## Test coverage

The `tests` target covers:

- Core object lifecycle (create/destroy/dup/fill) for dense, sparse, and vector containers
- Dense compute (real + complex): gemm, gemv, geadd, ger, zgerc, trsv, trsm, syrk, dsyr2k, herk, zher2k, hadamard, transpose, conj_transpose, norms
- Vector compute (real + complex)
- Sparse compute (real + complex)
- Dense/sparse solve paths (all backends)
- Print/read roundtrip checks

Some tests allow backend-dependent `MATX_ERR_NOT_SUPPORTED` responses for optional paths.

## CI/CD

GitHub Actions runs on push/PR to all branches: configure (Release) → build. See `.github/workflows/ci.yml`.

## Known constraints

- Several solve and compute code paths assume/optimize for column-major memory layout
- Sparse solve workflows rely on COO→CSC conversion cached inside COO handle fields
- Certain complex sparse solve functions are API placeholders depending on backend availability

## License

MatX is licensed under the BSD 3-Clause License. See [LICENSE](LICENSE) for the full text.
