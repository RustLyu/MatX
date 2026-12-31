// Included by matx_compressed.cpp inside its private namespace. All vendor
// results pass through one checked representation before modifying user data.
#if MATX_HAVE_GRAPHBLAS || MATX_HAVE_AOCL_SPARSE
template <class T> struct Entries {
    std::vector<Index> rows, cols;
    std::vector<T> values;

    void append(Index r, Index c, T x)
    {
        if (x == T{})
            return;
        rows.push_back(r);
        cols.push_back(c);
        values.push_back(x);
    }
    template <class M> matx_status_t compress_into(M& result) const
    {
        return triplets(
            result,
            [&](auto put) {
                for (size_t i = 0; i < values.size(); ++i)
                    put(rows[i], cols[i], values[i]);
            },
            0);
    }
};

// Vendor products already have unique coordinates. Copy their compressed
// slices directly, sorting only unsorted slices and dropping exact zeros.
template <class M, class J, class Value>
matx_status_t compressed_slices(M& dst, const J* ptr, const J* ind, Index count, Value value)
{
    using T = typename decltype(dst.values)::value_type;
    if (!ptr || ptr[0] || ptr[dst.major()] != J(count) || (count && !ind))
        return MATX_ERR_INTERNAL;
    dst.indices.reserve(count);
    dst.values.reserve(count);
    std::vector<std::pair<Index,T>> row;
    for (Index i = 0; i < dst.major(); ++i) {
        if (ptr[i+1] < ptr[i] || ptr[i+1] > J(count)) return MATX_ERR_INTERNAL;
        const Index end = Index(ptr[i+1]);
        bool sorted = true;
        Index prev = -1;
        for (Index p = Index(ptr[i]); p < end; ++p) {
            if (uint64_t(ind[p]) >= uint64_t(dst.minor())) return MATX_ERR_INTERNAL;
            T v = value(p);
            if (v == T{}) continue;
            Index j = Index(ind[p]);
            sorted &= j > prev;
            prev = j;
            dst.indices.push_back(j);
            dst.values.push_back(v);
        }
        if (!sorted) {
            const Index first = dst.offsets[i];
            row.clear();
            for (size_t p = first; p < dst.indices.size(); ++p)
                row.emplace_back(dst.indices[p], dst.values[p]);
            std::sort(row.begin(), row.end(), [](auto& x, auto& y) { return x.first < y.first; });
            for (size_t p = 0; p < row.size(); ++p) {
                if (p && row[p-1].first == row[p].first) return MATX_ERR_INTERNAL;
                dst.indices[first+p] = row[p].first;
                dst.values[first+p] = row[p].second;
            }
        }
        dst.offsets[i+1] = Index(dst.indices.size());
    }
    return MATX_OK;
}

#if MATX_HAVE_GRAPHBLAS
using VendorHandle = GrB_Matrix;
struct GraphMatrix {
    GrB_Matrix m = nullptr;
    ~GraphMatrix() { GrB_Matrix_free(&m); }
};
template <class T> GrB_Type graph_type()
{
    return std::is_same_v<T, double> ? GrB_FP64 : GxB_FC64;
}
template <class T> GrB_Semiring ring()
{
    return std::is_same_v<T, double> ? GrB_PLUS_TIMES_SEMIRING_FP64 : GxB_PLUS_TIMES_FC64;
}
template <class T> matx_status_t extract(GrB_Matrix m, T alpha, Entries<T>& out)
{
    GrB_Index count = 0;
    if (GrB_Matrix_nvals(&count, m) != GrB_SUCCESS)
        return MATX_ERR_INTERNAL;
    if (count > MATX_INT_MAX)
        return MATX_ERR_INVALID_ARG;
    if (!count)
        return MATX_OK;
    std::vector<GrB_Index> r(count), c(count);
    std::vector<T> v(count);
    GrB_Info info;
    if constexpr (std::is_same_v<T, double>)
        info = GrB_Matrix_extractTuples_FP64(r.data(), c.data(), v.data(), &count, m);
    else
        info = GxB_Matrix_extractTuples_FC64(r.data(), c.data(), reinterpret_cast<GxB_FC64_t*>(v.data()),
                                             &count, m);
    if (info != GrB_SUCCESS)
        return MATX_ERR_INTERNAL;
    for (size_t i = 0; i < count; ++i)
        out.append(Index(r[i]), Index(c[i]), alpha * v[i]);
    return MATX_OK;
}

template <class T, class M = void>
matx_status_t compute(matx_sparse_operation_t op, VendorHandle a, VendorHandle b, Index rows, Index cols,
                      T alpha, T beta, Entries<T>& out, M* compressed = nullptr)
{
    GraphMatrix result;
    if (GrB_Matrix_new(&result.m, graph_type<T>(), rows, cols) != GrB_SUCCESS)
        return MATX_ERR_OUT_OF_MEMORY;
    constexpr bool real = std::is_same_v<T, double>;
    GrB_BinaryOp times = real ? GrB_TIMES_FP64 : GxB_TIMES_FC64;
    GrB_Info st;
    if (op == MATX_SPARSE_OP_SPADD) {
        GraphMatrix x, y;
        auto scaled = [&](GraphMatrix& dst, GrB_Matrix src, T factor) {
            if (GrB_Matrix_new(&dst.m, graph_type<T>(), rows, cols) != GrB_SUCCESS)
                return false;
            if constexpr (real)
                return GrB_Matrix_apply_BinaryOp2nd_FP64(dst.m, nullptr, nullptr, times, src, factor,
                                                         nullptr) == GrB_SUCCESS;
            else {
                GxB_FC64_t z;
                std::memcpy(&z, &factor, sizeof(z));
                return GxB_Matrix_apply_BinaryOp2nd_FC64(dst.m, nullptr, nullptr, times, src, z, nullptr) ==
                       GrB_SUCCESS;
            }
        };
        if (!scaled(x, a, alpha) || !scaled(y, b, beta))
            return MATX_ERR_INTERNAL;
        st = GrB_Matrix_eWiseAdd_BinaryOp(result.m, nullptr, nullptr, real ? GrB_PLUS_FP64 : GxB_PLUS_FC64,
                                          x.m, y.m, nullptr);
        alpha = T(1);
    } else if (op == MATX_SPARSE_OP_HADAMARD)
        st = GrB_Matrix_eWiseMult_BinaryOp(result.m, nullptr, nullptr, times, a, b, nullptr);
    else if (op == MATX_SPARSE_OP_KRON)
        st = GrB_Matrix_kronecker_BinaryOp(result.m, nullptr, nullptr, times, a, b, nullptr);
    else
        st = GrB_mxm(result.m, nullptr, nullptr, ring<T>(), a, b, nullptr);
    if (st != GrB_SUCCESS)
        return MATX_ERR_INTERNAL;
    if constexpr (!std::is_void_v<M>) {
        // MatX initializes SuiteSparse with the default allocator. Unpack
        // only the temporary result, never a cached input. NULL jumbled
        // requests sorted indices; iso matrices store just one value.
        uint64_t *ptr = nullptr, *ind = nullptr, ps = 0, js = 0, xs = 0;
        void* values = nullptr;
        bool iso = false;
        auto unpack = compressed->csr ? GxB_Matrix_unpack_CSR : GxB_Matrix_unpack_CSC;
        st = unpack(result.m, &ptr, &ind, &values, &ps, &js, &xs, &iso, nullptr, nullptr);
        std::unique_ptr<void,decltype(&std::free)> p(ptr,&std::free), j(ind,&std::free), x(values,&std::free);
        if (st != GrB_SUCCESS) return st == GrB_OUT_OF_MEMORY ? MATX_ERR_OUT_OF_MEMORY : MATX_ERR_INTERNAL;
        if (!ptr || ps / sizeof(*ptr) <= uint64_t(compressed->major())) return MATX_ERR_INTERNAL;
        uint64_t count = ptr[compressed->major()];
        if (count > MATX_INT_MAX) return MATX_ERR_INVALID_ARG;
        if (count && (!values || js / sizeof(*ind) < count || xs / sizeof(T) < (iso ? 1 : count)))
            return MATX_ERR_INTERNAL;
        return compressed_slices(*compressed,ptr,ind,Index(count),[&](Index pos) {
            T v;
            std::memcpy(&v,static_cast<const char*>(values)+(iso ? 0 : size_t(pos)*sizeof(T)),sizeof(T));
            return v;
        });
    }
    return extract(result.m, alpha, out);
}

template <class M> matx_status_t prepare(const M* a, VendorHandle& handle)
{
    using T = typename decltype(a->values)::value_type;
    std::call_once(a->prepared, [&] {
        auto b = matx_sparse_default();
        if (b.kind != MATX_SPARSE_BACKEND_GRAPHBLAS) {
            a->status = MATX_ERR_INTERNAL;
            return;
        }
        GraphMatrix owner;
        if (GrB_Matrix_new(&owner.m, graph_type<T>(), a->rows, a->cols) != GrB_SUCCESS) {
            a->status = MATX_ERR_OUT_OF_MEMORY;
            return;
        }
        if (!a->values.empty()) {
            std::vector<GrB_Index> r, c;
            r.reserve(a->values.size());
            c.reserve(a->values.size());
            a->visit([&](Index i, Index j, T) {
                r.push_back(i);
                c.push_back(j);
            });
            GrB_Info st;
            if constexpr (std::is_same_v<T, double>)
                st = GrB_Matrix_build_FP64(owner.m, r.data(), c.data(), a->values.data(), r.size(),
                                           GrB_PLUS_FP64);
            else
                st = GxB_Matrix_build_FC64(owner.m, r.data(), c.data(),
                                           reinterpret_cast<const GxB_FC64_t*>(a->values.data()), r.size(),
                                           GxB_PLUS_FC64);
            if (st != GrB_SUCCESS) {
                a->status = MATX_ERR_INTERNAL;
                return;
            }
        }
        a->handle.impl = std::exchange(owner.m, nullptr);
        a->handle.custom_free_func = [](void* p) {
            auto m = static_cast<GrB_Matrix>(p);
            GrB_Matrix_free(&m);
        };
    });
    handle = static_cast<VendorHandle>(a->handle.impl);
    return a->status;
}

template <class M>
matx_status_t provider_select(const M* a, M& result, Index nr, const Index* rows, Index nc, const Index* cols)
{
    using T = typename decltype(a->values)::value_type;
    VendorHandle x;
    auto rc = prepare(a, x);
    if (rc != MATX_OK)
        return rc;
    std::vector<GrB_Index> r(rows, rows + nr), c(cols, cols + nc);
    GraphMatrix sub;
    if (GrB_Matrix_new(&sub.m, graph_type<T>(), nr, nc) != GrB_SUCCESS ||
        GrB_Matrix_extract(sub.m, nullptr, nullptr, x, r.data(), nr, c.data(), nc, nullptr) != GrB_SUCCESS)
        return MATX_ERR_INTERNAL;
    Entries<T> data;
    rc = extract(sub.m, T(1), data);
    return rc == MATX_OK ? data.compress_into(result) : rc;
}
#else
using VendorHandle = aoclsparse_matrix;
struct AoclResult {
    VendorHandle m = nullptr;
    ~AoclResult()
    {
        if (m)
            aoclsparse_destroy(&m);
    }
};
struct Descriptor {
    aoclsparse_mat_descr d = nullptr;
    Descriptor() { aoclsparse_create_mat_descr(&d); }
    ~Descriptor()
    {
        if (d)
            aoclsparse_destroy_mat_descr(d);
    }
};
template <class T, class M = void>
matx_status_t compute(matx_sparse_operation_t op, VendorHandle a, VendorHandle b, Index rows, Index cols,
                      T alpha, T beta, Entries<T>& out, M* compressed = nullptr)
{
    constexpr bool real = std::is_same_v<T, double>;
    AoclResult result;
    Descriptor desc;
    if (!desc.d)
        return MATX_ERR_OUT_OF_MEMORY;
    const auto normal = aoclsparse_operation_none;
    aoclsparse_status st;
    if (op == MATX_SPARSE_OP_SPADD) {
        if (beta != T(1))
            return MATX_ERR_NOT_SUPPORTED;
        if constexpr (real)
            st = aoclsparse_dadd(normal, a, alpha, b, &result.m);
        else
            st = aoclsparse_zadd(normal, a, {alpha.real(), alpha.imag()}, b, &result.m);
        alpha = T(1);
    } else {
        st = aoclsparse_sp2m(normal, desc.d, a, normal, desc.d, b, aoclsparse_stage_full_computation,
                             &result.m);
    }
    if (st == aoclsparse_status_not_implemented)
        return MATX_ERR_NOT_SUPPORTED;
    if (st != aoclsparse_status_success)
        return MATX_ERR_INTERNAL;
    Index n = 0, m = 0, count = 0, *ptr = nullptr, *ind = nullptr;
    aoclsparse_index_base base;
    using U = std::conditional_t<real, double, aoclsparse_double_complex>;
    U* values = nullptr;
    if constexpr (real)
        st = aoclsparse_export_dcsr(result.m, &base, &m, &n, &count, &ptr, &ind, &values);
    else
        st = aoclsparse_export_zcsr(result.m, &base, &m, &n, &count, &ptr, &ind, &values);
    if (st != aoclsparse_status_success || rows != m || cols != n || base != aoclsparse_index_base_zero)
        return MATX_ERR_INTERNAL;
    if constexpr (!std::is_void_v<M>) {
        if (count < 0 || (count && !values)) return MATX_ERR_INTERNAL;
        if (!count) return MATX_OK;
        if (compressed->csr)
            return compressed_slices(*compressed,ptr,ind,count,[&](Index pos) {
                if constexpr (real) return values[pos];
                else return T(values[pos].real,values[pos].imag);
            });
    }
    for (Index i = 0; i < m; ++i)
        for (Index p = ptr[i]; p < ptr[i + 1]; ++p) {
            if constexpr (real)
                out.append(i, ind[p], alpha * values[p]);
            else
                out.append(i, ind[p], alpha * T(values[p].real, values[p].imag));
        }
    return MATX_OK;
}

template <class M> matx_status_t prepare(const M* a, VendorHandle& handle)
{
    using T = typename decltype(a->values)::value_type;
    std::call_once(a->prepared, [&] {
        const auto& offsets = a->offsets;
        const auto& indices = a->indices;
        Index* ptr = const_cast<Index*>(offsets.data());
        Index* ind = const_cast<Index*>(indices.data());
        T* values = const_cast<T*>(a->values.data());
        if (!a->csr) {
            // CSRMM requires CSR. Convert the immutable CSC object only once.
            auto& tmp = a->csr_cache;
            tmp.ptr.assign(size_t(a->rows) + 1, 0);
            tmp.ind.resize(indices.size());
            tmp.values.resize(indices.size());
            for (auto i : indices)
                ++tmp.ptr[i + 1];
            for (Index i = 0; i < a->rows; ++i)
                tmp.ptr[i + 1] += tmp.ptr[i];
            auto pos = tmp.ptr;
            a->visit([&](Index i, Index j, T v) {
                auto k = pos[i]++;
                tmp.ind[k] = j;
                tmp.values[k] = v;
            });
            ptr = tmp.ptr.data();
            ind = tmp.ind.data();
            values = tmp.values.data();
        }
        AoclResult owner;
        aoclsparse_status st;
        if constexpr (std::is_same_v<T, double>)
            st = aoclsparse_create_dcsr(&owner.m, aoclsparse_index_base_zero, a->rows, a->cols,
                                        Index(indices.size()), ptr, ind, values);
        else
            st = aoclsparse_create_zcsr(&owner.m, aoclsparse_index_base_zero, a->rows, a->cols,
                                        Index(indices.size()), ptr, ind,
                                        reinterpret_cast<aoclsparse_double_complex*>(values));
        if (st != aoclsparse_status_success || aoclsparse_optimize(owner.m) != aoclsparse_status_success) {
            a->status = MATX_ERR_INTERNAL;
            return;
        }
        a->handle.impl = std::exchange(owner.m, nullptr);
        a->handle.custom_free_func = [](void* p) {
            auto m = static_cast<VendorHandle>(p);
            aoclsparse_destroy(&m);
        };
    });
    handle = static_cast<VendorHandle>(a->handle.impl);
    return a->status;
}
#endif

template <class M>
matx_status_t provider_result(const M* a, const M* b, M** out, matx_sparse_operation_t op, Index rows,
                              Index cols)
{
    using T = typename decltype(a->values)::value_type;
    return assemble(out, rows, cols, a->csr, [&](M& result) {
        VendorHandle x, y;
        auto rc = prepare(a, x);
        if (rc == MATX_OK)
            rc = prepare(b, y);
        Entries<T> data;
        if (rc != MATX_OK) return rc;
#if MATX_HAVE_AOCL_SPARSE
        // AOCL exports CSR only. Keep the scatter path for CSC results.
        if (!result.csr) {
            rc = compute(op, x, y, rows, cols, T(1), T{}, data);
            return rc == MATX_OK ? data.compress_into(result) : rc;
        }
#endif
        return compute(op, x, y, rows, cols, T(1), T{}, data, &result);
    });
}

#if MATX_HAVE_GRAPHBLAS
template <bool Vector, class T, class D>
matx_status_t scatter_dense(const Entries<T>& data, Index rows, Index n, T beta, D y)
{
    auto dest = [&](Index i, Index j) -> auto& {
        if constexpr (Vector)
            return y->data[i * y->stride];
        else
            return at(y, i, j);
    };
    for (Index i = 0; i < rows; ++i)
        for (Index j = 0; j < n; ++j) {
            auto& v = dest(i, j);
            v = store(beta == T{} ? T{} : beta * load(v));
        }
    for (size_t k = 0; k < data.values.size(); ++k) {
        auto& v = dest(data.rows[k], data.cols[k]);
        v = store(load(v) + data.values[k]);
    }
    return MATX_OK;
}

struct GraphVector {
    GrB_Vector v = nullptr;
    ~GraphVector() { GrB_Vector_free(&v); }
};

// Dense destinations need no coordinate tuples. Unpack full results directly
// and use a bitmap to distinguish absent entries from stored zeros otherwise.
template <bool Vector, class T, class D>
matx_status_t graph_dense(VendorHandle h, Index rows, Index cols, T alpha, D x, T beta, D y)
{
    Index n=1;
    bool column=false;
    if constexpr (!Vector) {
        n=x->ncols;
        column=x->layout==MATX_COL_MAJOR;
    }
    if(n<=0 || cols>MATX_INT_MAX/n || rows>MATX_INT_MAX/n ||
       size_t(std::max(cols,rows))>SIZE_MAX/sizeof(T)/size_t(n))
        return MATX_ERR_INVALID_ARG;
    const size_t bytes=size_t(cols)*n*sizeof(T);
    // SuiteSparse takes ownership of the imported array. Never pass a caller buffer.
    void* buf=std::malloc(bytes);
    if(!buf) return MATX_ERR_OUT_OF_MEMORY;
    auto* input=static_cast<T*>(buf);
    if constexpr(Vector) {
        for(Index i=0;i<cols;++i) input[i]=load(x->data[i*x->stride]);
    } else if(column){
        for(Index j=0;j<n;++j)
            for(Index i=0;i<cols;++i) input[j*cols+i]=load(at(x,i,j));
    } else {
        for(Index i=0;i<cols;++i)
            for(Index j=0;j<n;++j) input[i*n+j]=load(at(x,i,j));
    }
    GrB_Info rc;
    uint64_t count=0, valueBytes=0, bitmapBytes=0;
    bool iso=false;
    void* values=nullptr;
    int8_t* bitmap=nullptr;
    if constexpr(Vector){
        GraphVector rhs,result;
        rc=GxB_Vector_import_Full(&rhs.v,graph_type<T>(),cols,&buf,bytes,false,nullptr);
        if(rc==GrB_SUCCESS) rc=GrB_Vector_new(&result.v,graph_type<T>(),rows);
        if(rc==GrB_SUCCESS) rc=GrB_mxv(result.v,nullptr,nullptr,ring<T>(),h,rhs.v,nullptr);
        if(rc==GrB_SUCCESS) rc=GrB_Vector_nvals(&count,result.v);
        if(rc==GrB_SUCCESS){
            if(count==uint64_t(rows))
                rc=GxB_Vector_unpack_Full(result.v,&values,&valueBytes,&iso,nullptr);
            else rc=GxB_Vector_unpack_Bitmap(result.v,&bitmap,&values,&bitmapBytes,&valueBytes,&iso,&count,nullptr);
        }
    } else {
        GraphMatrix rhs,result;
        auto importDense=column?GxB_Matrix_import_FullC:GxB_Matrix_import_FullR;
        rc=importDense(&rhs.m,graph_type<T>(),cols,n,&buf,bytes,false,nullptr);
        if(rc==GrB_SUCCESS) rc=GrB_Matrix_new(&result.m,graph_type<T>(),rows,n);
        if(rc==GrB_SUCCESS) rc=GrB_mxm(result.m,nullptr,nullptr,ring<T>(),h,rhs.m,nullptr);
        if(rc==GrB_SUCCESS) rc=GrB_Matrix_nvals(&count,result.m);
        if(rc==GrB_SUCCESS){
            if(count==uint64_t(rows)*n){
                auto unpack=column?GxB_Matrix_unpack_FullC:GxB_Matrix_unpack_FullR;
                rc=unpack(result.m,&values,&valueBytes,&iso,nullptr);
            } else {
                auto unpack=column?GxB_Matrix_unpack_BitmapC:GxB_Matrix_unpack_BitmapR;
                rc=unpack(result.m,&bitmap,&values,&bitmapBytes,&valueBytes,&iso,&count,nullptr);
            }
        }
    }
    // GrB_init uses the default allocator. Successful imports clear buf.
    std::free(buf);
    std::unique_ptr<void,decltype(&std::free)> owner(values,&std::free), mask(bitmap,&std::free);
    if(rc!=GrB_SUCCESS) return rc==GrB_OUT_OF_MEMORY?MATX_ERR_OUT_OF_MEMORY:MATX_ERR_INTERNAL;
    auto write=[&](Index k,auto& dest){
        T v{};
        if(!bitmap || bitmap[k]){
            std::memcpy(&v,static_cast<const char*>(values)+(iso?0:size_t(k)*sizeof(T)),sizeof(T));
            v*=alpha;
        }
        dest=store(v+(beta==T{}?T{}:beta*load(dest)));
    };
    if constexpr(Vector){
        for(Index i=0;i<rows;++i) write(i,y->data[i*y->stride]);
    } else if(column){
        for(Index j=0;j<n;++j)
            for(Index i=0;i<rows;++i) write(j*rows+i,at(y,i,j));
    } else {
        for(Index i=0;i<rows;++i)
            for(Index j=0;j<n;++j) write(i*n+j,at(y,i,j));
    }
    return MATX_OK;
}

template <class A> matx_status_t graph_handle(A a, VendorHandle& h)
{
    auto b = matx_sparse_default();
    matx_status_t rc;
    if constexpr (std::is_same_v<A, matx_coo_d_t>)
        rc = matx_sparse_optimize_d(&b, a);
    else
        rc = matx_sparse_optimize_z(&b, a);
    if (rc == MATX_OK)
        h = static_cast<VendorHandle>(MATX_HANDLE(a, MATX_HANDLE_TYPE_GRB_MATRIX)->impl);
    return rc;
}

template <bool Vector, class S, class A, class D> matx_status_t graph_coo(S alpha, A a, D x, S beta, D y)
try {
    if (!a || !x || !y || !x->data || !y->data)
        return MATX_ERR_INVALID_ARG;
    Index n = 1;
    if constexpr (Vector) {
        if (x->n != a->ncols || y->n != a->nrows || x->stride <= 0 || y->stride <= 0)
            return MATX_ERR_INVALID_ARG;
    } else {
        if (x->nrows != a->ncols || y->nrows != a->nrows || x->ncols != y->ncols || x->ncols <= 0)
            return MATX_ERR_INVALID_ARG;
        n = x->ncols;
    }
    // Keep the measured direct COO crossover until a handle has been prepared.
    if (!a->nnz || (a->nnz <= 3000000 && a->nnz <= 50000000 / n &&
                    !MATX_HANDLE(a, MATX_HANDLE_TYPE_GRB_MATRIX)->valid)) {
        auto b = matx_sparse_native();
        constexpr bool real = std::is_same_v<S, double>;
        if constexpr (Vector && real)
            return b.vt.spmv_d_i8(alpha, a, x, beta, y);
        else if constexpr (Vector)
            return b.vt.spmv_z_i8(alpha, a, x, beta, y);
        else if constexpr (real)
            return b.vt.spmm_d_i8(alpha, a, x, beta, y);
        else
            return b.vt.spmm_z_i8(alpha, a, x, beta, y);
    }
    VendorHandle h{};
    auto rc = graph_handle(a, h);
    if (rc != MATX_OK)
        return rc;
    return graph_dense<Vector>(h, a->nrows, a->ncols, load(alpha), x, load(beta), y);
} catch (const std::bad_alloc&) {
    return MATX_ERR_OUT_OF_MEMORY;
} catch (...) {
    return MATX_ERR_INTERNAL;
}

template <class S, class A, class D> matx_status_t graph_product(S alpha, A a, A b, S beta, D c)
try {
    if (!a || !b || !c || !c->data || a->ncols != b->nrows || c->nrows != a->nrows || c->ncols != b->ncols)
        return MATX_ERR_INVALID_ARG;
    Entries<decltype(load(alpha))> data;
    if (a->nnz && b->nnz) {
        VendorHandle x{}, y{};
        auto rc = graph_handle(a, x);
        if (rc == MATX_OK)
            rc = graph_handle(b, y);
        if (rc == MATX_OK)
            rc = compute(MATX_SPARSE_OP_SPGEMM, x, y, a->nrows, b->ncols, load(alpha), load(beta), data);
        if (rc != MATX_OK)
            return rc;
    }
    return scatter_dense<false>(data, a->nrows, b->ncols, load(beta), c);
} catch (const std::bad_alloc&) {
    return MATX_ERR_OUT_OF_MEMORY;
} catch (...) {
    return MATX_ERR_INTERNAL;
}
#endif

template <bool Vector, class M, class T, class D>
matx_status_t provider_multiply(const M* a, T alpha, D x, T beta, D y)
try {
    VendorHandle h;
    auto rc = prepare(a, h);
    if (rc != MATX_OK)
        return rc;
    constexpr bool real = std::is_same_v<T, double>;
#if MATX_HAVE_AOCL_SPARSE
    // Borrow the prepared handle for the duration of this call. No COO copy.
    std::conditional_t<real, matx_coo_d_i8_opaque_t, matx_coo_z_i8_opaque_t> view{};
    view.nrows = a->rows;
    view.ncols = a->cols;
    view.nnz = Index(a->values.size());
    auto* cached = MATX_HANDLE(&view, MATX_HANDLE_TYPE_AOCL_MATRIX);
    cached->impl = h;
    cached->valid = 1;
    auto b = matx_sparse_default();
    if constexpr (Vector && real)
        return b.vt.spmv_d_i8(alpha, &view, x, beta, y);
    else if constexpr (Vector)
        return b.vt.spmv_z_i8(store(alpha), &view, x, store(beta), y);
    else if constexpr (real)
        return b.vt.spmm_d_i8(alpha, &view, x, beta, y);
    else
        return b.vt.spmm_z_i8(store(alpha), &view, x, store(beta), y);
#else
    return graph_dense<Vector>(h, a->rows, a->cols, alpha, x, beta, y);
#endif
} catch (const std::bad_alloc&) {
    return MATX_ERR_OUT_OF_MEMORY;
} catch (...) {
    return MATX_ERR_INVALID_ARG;
}

template <bool Add, class S, class A> matx_status_t coo_binary(S alpha, A a, S beta, A b, A out)
try {
    using T = decltype(load(alpha));
    constexpr bool real = std::is_same_v<T, double>;
    if (!a || !b || !out || !out->rows || !out->columns || !out->values ||
        (Add ? (a->nrows != b->nrows || a->ncols != b->ncols)
             : (a->ncols != b->nrows || out->nrows != a->nrows || out->ncols != b->ncols)))
        return MATX_ERR_INVALID_ARG;
    auto fallback = [&]() {
        auto native = matx_sparse_native();
        if constexpr (Add && real)
            return native.vt.spadd_d_i8(alpha, a, beta, b, out);
        else if constexpr (Add)
            return native.vt.spadd_z_i8(alpha, a, beta, b, out);
        else if constexpr (real)
            return native.vt.spgemm_d_i8(alpha, a, b, out);
        else
            return native.vt.spgemm_z_i8(alpha, a, b, out);
    };
    if (!a->nnz || !b->nnz || load(alpha) == T{} || (Add && load(beta) == T{}))
        return fallback();
#if MATX_HAVE_AOCL_SPARSE
    if (Add && load(beta) != T(1))
        return fallback();
    constexpr auto kind = MATX_HANDLE_TYPE_AOCL_MATRIX;
#else
    constexpr auto kind = MATX_HANDLE_TYPE_GRB_MATRIX;
#endif
    auto backend = matx_sparse_default();
    for (A arg : {a, b}) {
        matx_status_t rc;
        if constexpr (real)
            rc = matx_sparse_optimize_d(&backend, arg);
        else
            rc = matx_sparse_optimize_z(&backend, arg);
        if (rc != MATX_OK)
            return rc;
    }
    auto x = static_cast<VendorHandle>(MATX_HANDLE(a, kind)->impl);
    auto y = static_cast<VendorHandle>(MATX_HANDLE(b, kind)->impl);
    Entries<T> data;
    auto rc = compute(Add ? MATX_SPARSE_OP_SPADD : MATX_SPARSE_OP_SPGEMM, x, y, a->nrows, b->ncols,
                      load(alpha), load(beta), data);
    if (rc == MATX_ERR_NOT_SUPPORTED)
        return fallback();
    if (rc != MATX_OK)
        return rc;
    if (data.values.size() > size_t(out->nnz_capacity))
        return MATX_ERR_INVALID_ARG;
    out->nrows = a->nrows;
    out->ncols = b->ncols;
    out->nnz = Index(data.values.size());
    for (Index k = 0; k < out->nnz; ++k) {
        out->rows[k] = data.rows[k];
        out->columns[k] = data.cols[k];
        out->values[k] = store(data.values[k]);
    }
    return MATX_OK;
} catch (const std::bad_alloc&) {
    return MATX_ERR_OUT_OF_MEMORY;
} catch (...) {
    return MATX_ERR_INVALID_ARG;
}

template <class S, class A> matx_status_t coo_gemm(S alpha, A a, A b, A out)
{
    return coo_binary<false>(alpha, a, S{}, b, out);
}
#endif
