#include "matx/matx_func.h"
#include "matx/matx_sparse_compute.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <omp.h>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>


#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#include "matx_spgemm.hpp"
#ifdef PTWO
#include "matx/matx_spgemm_team.h"
#endif
size_t peak(){PROCESS_MEMORY_COUNTERS mem{};if(!GetProcessMemoryInfo(GetCurrentProcess(),&mem,sizeof(mem)))throw std::runtime_error("peak");return mem.PeakWorkingSetSize;}
using namespace std;
using I = matx_int_t;
using Z = matx_complex_d_t;
using L = complex<long double>;
static_assert(numeric_limits<long double>::digits > 53 && sizeof(Z) == 16);
L val(Z z) { return {z.real, z.imag}; }
L val(double x) { return {x, 0}; }
void check(matx_status_t s) {
  if (s != MATX_OK)
    throw runtime_error("MatX status " + to_string(s));
}
template <class T> void readv(ifstream &f, vector<T> &a) {
  f.read((char *)a.data(), a.size() * sizeof(T));
}
template <bool z>
void run(string path, matx_sparse_backend_t &be, int samples, ostream &log) {
  using S = conditional_t<z, Z, double>;
  using H = conditional_t<z, matx_coo_z_t, matx_coo_d_t>;
  using V = conditional_t<z, matx_vec_z_t, matx_vec_d_t>;
  using D = conditional_t<z, matx_dense_z_t, matx_dense_d_t>;
  using M = conditional_t<z, matx_compressed_z_t, matx_compressed_d_t>;
  ifstream file(path, ios::binary);
  file.exceptions(ios::badbit | ios::failbit);
  vector<int> dims(2);
  readv(file, dims);
  I n = dims[0], nz = dims[1];
  if (n <= 0 || nz <= 0 || n > 500000 || nz > 5000000)
    throw runtime_error("size");
  vector<int> p(n + 1), j(nz);
  vector<S> a(nz);
  readv(file, p);
  readv(file, j);
  readv(file, a);
  vector<I> row(nz), col(j.begin(), j.end()), offset(p.begin(), p.end());
  if (p[0] || p[n] != nz || !is_sorted(p.begin(), p.end()) ||
      *min_element(j.begin(), j.end()) < 0 ||
      *max_element(j.begin(), j.end()) >= n)
    throw runtime_error("indices");
  for (I i = 0; i < n; ++i)
    fill(row.begin() + p[i], row.begin() + p[i + 1], i);

  constexpr I k = 8;
  vector<S> x(n * k), y(n * k);
  mt19937_64 rng(20261222);
  auto random = [&] { return double(rng() >> 11) * 0x1p-52 - 1.; };
  for (auto &t : x) {
    if constexpr (z)
      t = {random(), random()};
    else
      t = random();
  }
  S one{}, zero{};
  if constexpr (z)
    one = {1, 0};
  else
    one = 1;
  auto alloc = matx_alloc_default();
  V vx{}, vy{};
  D dx{}, dy{};
  H h{};
  M m{}, prod{};
  if constexpr (z) {
    check(matx_coo_sparse_z_create(&alloc, &h, n, n, nz, row.data(), col.data(),
                                   a.data()));
    check(matx_vec_z_wrap(&alloc, &vx, n, 1, x.data()));
    check(matx_vec_z_wrap(&alloc, &vy, n, 1, y.data()));
    check(matx_dense_z_wrap(&alloc, &dx, n, k, n, MATX_COL_MAJOR, x.data()));
    check(matx_dense_z_wrap(&alloc, &dy, n, k, n, MATX_COL_MAJOR, y.data()));
  } else {
    check(matx_coo_sparse_d_create(&alloc, &h, n, n, nz, row.data(), col.data(),
                                   a.data()));
    check(matx_vec_d_wrap(&alloc, &vx, n, 1, x.data()));
    check(matx_vec_d_wrap(&alloc, &vy, n, 1, y.data()));
    check(matx_dense_d_wrap(&alloc, &dx, n, k, n, MATX_COL_MAJOR, x.data()));
    check(matx_dense_d_wrap(&alloc, &dy, n, k, n, MATX_COL_MAJOR, y.data()));
  }
  auto compress = [&] {
    if constexpr (z)
      check(matx_compress_z(h, MATX_ROW_MAJOR, 0, &m));
    else
      check(matx_compress_d(h, MATX_ROW_MAJOR, 0, &m));
  };
  auto mm = [&](M b) {
    if constexpr (z)
      check(matx_spmm_csr_z(one, b, dx, zero, dy));
    else
      check(matx_spmm_csr_d(one, b, dx, zero, dy));
  };
  auto gemm = [&] {
    if constexpr (z)
      check(matx_spgemm_csr_z(m, m, &prod));
    else
      check(matx_spgemm_csr_d(m, m, &prod));
  };
  auto reference = [&](auto &mat, auto &b) {
    vector<L> c(n * k);
    for (I t = 0; t < k; ++t)
      for (I r = 0; r < n; ++r) {
        L s{};
        for (I q = p[r]; q < p[r + 1]; ++q)
          s += val(mat[q]) * b[n * t + j[q]];
        c[n * t + r] = s;
      }
    return c;
  };
  vector<L> input(x.size());
  transform(x.begin(), x.end(), input.begin(), [](S v) { return val(v); });

  vector<S> alt = a;
  for (I i = 0; i < nz; i++) {
    double f = 1. + .001 * (int(i % 19) - 9);
    if constexpr (z) {
      alt[i].real *= f;
      alt[i].imag *= f;
    } else
      alt[i] *= f;
  }
  auto update = [&](const vector<S> &v) {
    if constexpr (z)
      check(matx_sparse_update_values_z(h, v.data(), nz));
    else
      check(matx_sparse_update_values_d(h, v.data(), nz));
    compress();
    gemm();
  };
  auto validate = [&](string name, const vector<S> &v) {
    auto tmp = reference(v, input), ref = reference(v, tmp);
    long double err = 0, den = 0, peak = 0;
    for (I i = 0; i < k * n; i++) {
      long double e = abs(val(y[i]) - ref[i]);
      err += e * e;
      den += norm(ref[i]);
      peak = max(peak, e);
    }
    if (!(sqrt(err / den) < 1e-12))
      throw runtime_error("accuracy");
    cerr << setprecision(14) << path << ',' << name << ',' << sqrt(err / den)
         << ',' << peak << endl;
  };

  const int cap=omp_get_max_threads();
  string mode=getenv("MODE");
  bool tail=mode=="park"||mode=="resident"||mode=="bound"||mode=="tail"||mode=="pin"||mode=="fixed";
#ifdef NEW_CODE
  if(mode=="fixed")check(matx_spgemm_set_threads(4,nullptr));
  if(mode=="pin"){
    int ids[]{0,2,4,6,8,10,12,14};
    int team=matx_product::workers(n,[&]{size_t w=0;for(auto k:col)w+=p[k+1]-p[k];return w;}());
    check(matx_spgemm_set_threads(team,ids));
  }
#endif
  auto timing=[&](string op,auto fn,int reps,int warm=3){
    vector<double> t(reps);
    for(int i=0;i<warm;i++) fn(i%2);
    for(int i=0;i<reps;i++){
      if(op=="gap")Sleep(12);
      auto s=chrono::steady_clock::now();fn(i%2);
      t[i]=chrono::duration<double,micro>(chrono::steady_clock::now()-s).count();
    }
    for(int i=0;i<reps;i++)log<<op<<','<<i<<','<<t[i]<<'\n';
  };
  log<<"initial,0,"<<peak()<<endl;
  auto measure=[&](){
  if(mode=="product"||mode=="teamproduct"){
    compress();
    timing("product",[&](int){gemm();},11);
    log<<"peak,0,"<<peak()<<endl;
#ifdef NEW_CODE
    log<<"cache,0,"<<matx_spgemm_workspace_bytes()<<endl;
    matx_spgemm_release_workspace();
    if(matx_spgemm_workspace_bytes())throw runtime_error("cache");
#endif
    mm(prod);validate("product",a);
  }else{
  matx_csr_pattern_t pattern{n,n,nz,offset.data(),col.data()},cp{};
  matx_spgemm_plan_t plan{};
  timing("analyze",[&](int){check(matx_spgemm_plan_destroy(&plan));check(matx_spgemm_analyze(&pattern,&pattern,&plan));},tail?1:5,1);
  check(matx_spgemm_pattern(plan,&cp));
  size_t bytes=sizeof(*plan);
  auto add=[&](auto& v){bytes+=v.capacity()*sizeof(v[0]);};
#ifdef PONE
  add(plan->compact.left);add(plan->compact.inner);add(plan->compact.right);
  add(plan->full.left);add(plan->full.inner);add(plan->full.right);
#else
  add(plan->left);add(plan->inner);add(plan->right);add(plan->start);
#endif
  add(plan->offsets);add(plan->indices);
  add(plan->small);add(plan->medium);add(plan->wide);
  log<<"plan,0,"<<bytes<<endl;
  vector<S> output(cp.nnz);
  auto calc=[&](const S* u,S* dst){
    if constexpr(z)check(matx_spgemm_numeric_z(plan,nz,u,nz,u,cp.nnz,dst));
    else check(matx_spgemm_numeric_d(plan,nz,u,nz,u,cp.nnz,dst));
  };
  auto num=[&](int i){calc((i?alt:a).data(),output.data());};
  timing("hot",num,tail?301:31,12);
  log<<"peak,0,"<<peak()<<endl;
  if(tail){
    timing("gap",num,11,2);
    vector<S> gold(cp.nnz);
    calc(a.data(),gold.data());
    if(memcmp(gold.data(),output.data(),cp.nnz*sizeof(S)))throw runtime_error("gap");
  }else{
    constexpr int batch=4;
    vector<S> inputs(nz*batch),outputs(cp.nnz*batch);
    for(int i=0;i<batch;i++)copy_n((i%2?alt:a).data(),nz,inputs.data()+i*nz);
    auto many=[&](int){
#ifdef NEW_CODE
      auto v=inputs.data();
      if constexpr(z)check(matx_spgemm_numeric_batch_z(plan,batch,nz,v,nz,nz,v,nz,cp.nnz,outputs.data(),cp.nnz));
      else check(matx_spgemm_numeric_batch_d(plan,batch,nz,v,nz,nz,v,nz,cp.nnz,outputs.data(),cp.nnz));
#else
      for(int i=0;i<batch;i++)calc(inputs.data()+i*nz,outputs.data()+i*cp.nnz);
#endif
    };
    timing("batch4",many,11);
    log<<"batch_peak,0,"<<peak()<<endl;
    for(int i=0;i<batch;i++){
      num(i%2);
      if(memcmp(output.data(),outputs.data()+i*cp.nnz,cp.nnz*sizeof(S)))throw runtime_error("batch");
    }
    for (int state : {0, 1}) {
      num(state);
      for (I t = 0; t < k; t++)
        for (I i = 0; i < n; i++) {
          L sum{};
          for (I q = cp.offsets[i]; q < cp.offsets[i + 1]; q++)
            sum += val(output[q]) * input[t * n + cp.indices[q]];
          if constexpr (z)
            y[t * n + i] = {double(sum.real()), double(sum.imag())};
          else
            y[t * n + i] = double(sum.real());
        }
      validate(state ? "numeric_alt" : "numeric", state ? alt : a);
      uint64_t hash=14695981039346656037ULL;
      auto hash_block=[&](const void* data,size_t n){
        const auto* p=static_cast<const unsigned char*>(data);
        for(size_t k=0;k<n;k++) hash=(hash^p[k])*1099511628211ULL;
      };
      hash_block(cp.offsets,(n+1)*sizeof(I));hash_block(cp.indices,cp.nnz*sizeof(I));hash_block(output.data(),cp.nnz*sizeof(S));
      log<<(state?"digest_alt":"digest")<<",0,"<<hash<<endl;
      auto &u = state ? alt : a;
      vector<L> full(n);
      long double err = 0, den = 0;
      size_t distinct = 0;
      vector<I> mark(n, -1);
      for (I i = 0; i < n; i++) {
        for (I s = p[i]; s < p[i + 1]; s++)
          for (I q = p[j[s]]; q < p[j[s] + 1]; q++) {
            if (mark[j[q]] != i) {
              mark[j[q]] = i;
              full[j[q]] = L{};
              distinct++;
            }
            full[j[q]] += val(u[s]) * val(u[q]);
          }
        for (I q = cp.offsets[i]; q < cp.offsets[i + 1]; q++) {
          I d = cp.indices[q];
          if (mark[d] != i)
            throw runtime_error("pattern");
          mark[d] = -1;
          err += norm(full[d] - val(output[q]));
          den += norm(full[d]);
        }
      }
      if (distinct != size_t(cp.nnz) || !(sqrt(err / den) < 1e-12))
        throw runtime_error("full");
      cerr << path << ',' << (state ? "full_alt" : "full") << ','
           << sqrt(err / den) << ',' << cp.nnz << endl;
    }
  }
  check(matx_spgemm_plan_destroy(&plan));
  }
  };
#ifdef PTWO
  if(mode=="park"||mode=="resident"||mode=="bound"||mode=="teamplan"||mode=="teamproduct"){
    int ids[]{0,2,4,6,8,10,12,14};
    int team=matx_product::workers(n,[&]{size_t w=0;for(auto k:col)w+=p[k+1]-p[k];return w;}());
    auto begin=chrono::steady_clock::now();
    auto job=[&](){
      log<<"startup,0,"<<chrono::duration<double,micro>(chrono::steady_clock::now()-begin).count()<<endl;
      measure();
    };
    check(matx_spgemm_run_team(team,mode=="resident"?nullptr:ids,mode=="park"?0:200,
      [](void* ctx)->matx_status_t { (*static_cast<decltype(job)*>(ctx))(); return MATX_OK; },&job));
  }else
#endif
  measure();
  if constexpr (z) {
    matx_compressed_z_destroy(&prod);
    matx_compressed_z_destroy(&m);
    matx_coo_sparse_z_destroy(&alloc, h);
    matx_vec_z_destroy(&alloc, vx);
    matx_vec_z_destroy(&alloc, vy);
    matx_dense_z_destroy(&alloc, dx);
    matx_dense_z_destroy(&alloc, dy);
  } else {
    matx_compressed_d_destroy(&prod);
    matx_compressed_d_destroy(&m);
    matx_coo_sparse_d_destroy(&alloc, h);
    matx_vec_d_destroy(&alloc, vx);
    matx_vec_d_destroy(&alloc, vy);
    matx_dense_d_destroy(&alloc, dx);
    matx_dense_d_destroy(&alloc, dy);
  }
}
int main(int argc, char **argv) try {
  auto be = matx_sparse_default();
  ofstream out(argv[1]);
  out << "op,index,value\n";
  for (int i = 3; i < argc; ++i) {
    string path = argv[i];
    if (path.ends_with("_Y.bin"))
      run<true>(path, be, stoi(argv[2]), out);
    else
      run<false>(path, be, stoi(argv[2]), out);
  }
  check(matx_finalize(&be));
  return 0;
} catch (exception &e) {
  cerr << e.what() << endl;
  return 1;
}
