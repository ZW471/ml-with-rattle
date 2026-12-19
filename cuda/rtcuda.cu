// rtcuda.cu: the CUDA and cuBLAS shim behind the rt_tensor Rattle crate.
//
// Every entry point has a plain C signature so that Rattle can declare it in an
// `unsafe extern "C"` block. Device buffers are passed as u64 integers (the
// device address), host slices as (pointer, length) pairs, which is how Rattle
// passes a `&[f32]`. All functions return 0 on success or a CUDA error code.
// Kernels run on the legacy default stream, so calls are ordered as issued.
//
// Build: see build.sh (nvcc -> librtcuda.a).

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <vector>

#define BLOCK 256

static cublasHandle_t g_handle = nullptr;
static int g_last_error = 0;
static char g_last_msg[512] = {0};

static int record(cudaError_t e, const char *what) {
    if (e != cudaSuccess) {
        g_last_error = (int)e;
        snprintf(g_last_msg, sizeof g_last_msg, "%s: %s", what, cudaGetErrorString(e));
        return (int)e;
    }
    return 0;
}

static int record_blas(cublasStatus_t s, const char *what) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        g_last_error = 1000 + (int)s;
        snprintf(g_last_msg, sizeof g_last_msg, "%s: cublas status %d", what, (int)s);
        return g_last_error;
    }
    return 0;
}

#define CHECK(expr) do { int _r = record((expr), #expr); if (_r) return _r; } while (0)
#define CHECK_BLAS(expr) do { int _r = record_blas((expr), #expr); if (_r) return _r; } while (0)
#define LAUNCHED() record(cudaGetLastError(), "kernel launch")

static inline float *dev(uint64_t p) { return (float *)(uintptr_t)p; }
static inline const int32_t *dev_i32(uint64_t p) { return (const int32_t *)(uintptr_t)p; }

static inline unsigned grid_for(size_t n) {
    size_t g = (n + BLOCK - 1) / BLOCK;
    if (g == 0) g = 1;
    if (g > 8192) g = 8192;
    return (unsigned)g;
}

#define GRID_STRIDE(i, n) for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += (size_t)gridDim.x * blockDim.x)

// ---------------------------------------------------------------- memory pool
// cudaMalloc and cudaFree are slow and synchronizing, so freed blocks are kept
// in free lists by power-of-two size class and reused.

struct Pool {
    std::vector<std::vector<void *>> free_lists;  // index = size class
    size_t in_use_bytes = 0;
    size_t cached_bytes = 0;
    size_t peak_bytes = 0;
};
static Pool g_pool;

static int size_class(size_t bytes) {
    int c = 8;  // 256 bytes minimum
    while (((size_t)1 << c) < bytes) c++;
    return c;
}

extern "C" {

int rtc_device_count(void) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
    return n;
}

int rtc_init(int device) {
    CHECK(cudaSetDevice(device));
    CHECK(cudaFree(0));  // establish the context now
    if (g_handle == nullptr) CHECK_BLAS(cublasCreate(&g_handle));
    CHECK_BLAS(cublasSetMathMode(g_handle, CUBLAS_DEFAULT_MATH));
    if (g_pool.free_lists.empty()) g_pool.free_lists.assign(64, std::vector<void *>());
    return 0;
}

// 1 lets cuBLAS use TF32 tensor cores for SGEMM (faster, ~1e-3 relative error); 0 keeps full FP32.
int rtc_set_tf32(int enabled) {
    if (g_handle == nullptr) return -1;
    CHECK_BLAS(cublasSetMathMode(g_handle, enabled ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH));
    return 0;
}

int rtc_sync(void) {
    CHECK(cudaDeviceSynchronize());
    return 0;
}

// The last recorded error code, then clears it. 0 means none.
int rtc_last_error(void) {
    int e = g_last_error;
    g_last_error = 0;
    return e;
}

// Copies the last error message into buf (a Rattle `&mut [u8]`), returns the length written.
size_t rtc_last_message(uint8_t *buf, size_t len) {
    size_t n = strlen(g_last_msg);
    if (n > len) n = len;
    memcpy(buf, g_last_msg, n);
    return n;
}

const char *rtc_device_name(int device) {
    static cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) return "unknown";
    return prop.name;
}

// Allocates `bytes` on the device. Returns the address, or 0 on failure.
uint64_t rtc_malloc(size_t bytes) {
    if (bytes == 0) bytes = 1;
    int c = size_class(bytes);
    size_t rounded = (size_t)1 << c;
    void *p = nullptr;
    if (g_pool.free_lists.size() > (size_t)c && !g_pool.free_lists[c].empty()) {
        p = g_pool.free_lists[c].back();
        g_pool.free_lists[c].pop_back();
        g_pool.cached_bytes -= rounded;
    } else {
        cudaError_t e = cudaMalloc(&p, rounded);
        if (e != cudaSuccess) {
            // Try again after returning the cache to the driver.
            for (auto &list : g_pool.free_lists) {
                for (void *q : list) cudaFree(q);
                list.clear();
            }
            g_pool.cached_bytes = 0;
            cudaGetLastError();
            e = cudaMalloc(&p, rounded);
            if (e != cudaSuccess) {
                record(e, "cudaMalloc");
                return 0;
            }
        }
    }
    g_pool.in_use_bytes += rounded;
    if (g_pool.in_use_bytes > g_pool.peak_bytes) g_pool.peak_bytes = g_pool.in_use_bytes;
    return (uint64_t)(uintptr_t)p;
}

int rtc_free(uint64_t p, size_t bytes) {
    if (p == 0) return 0;
    if (bytes == 0) bytes = 1;
    int c = size_class(bytes);
    size_t rounded = (size_t)1 << c;
    g_pool.in_use_bytes -= rounded;
    g_pool.cached_bytes += rounded;
    if (g_pool.free_lists.size() <= (size_t)c) g_pool.free_lists.resize(c + 1);
    g_pool.free_lists[c].push_back((void *)(uintptr_t)p);
    return 0;
}

size_t rtc_bytes_in_use(void) { return g_pool.in_use_bytes; }
size_t rtc_bytes_peak(void) { return g_pool.peak_bytes; }

int rtc_upload(uint64_t dst, const float *src, size_t n) {
    CHECK(cudaMemcpy(dev(dst), src, n * sizeof(float), cudaMemcpyHostToDevice));
    return 0;
}

int rtc_upload_i32(uint64_t dst, const int32_t *src, size_t n) {
    CHECK(cudaMemcpy((void *)(uintptr_t)dst, src, n * sizeof(int32_t), cudaMemcpyHostToDevice));
    return 0;
}

int rtc_download(float *dst, size_t n, uint64_t src) {
    CHECK(cudaMemcpy(dst, dev(src), n * sizeof(float), cudaMemcpyDeviceToHost));
    return 0;
}

int rtc_copy(uint64_t dst, uint64_t src, size_t n) {
    CHECK(cudaMemcpy(dev(dst), dev(src), n * sizeof(float), cudaMemcpyDeviceToDevice));
    return 0;
}

}  // extern "C"

// ---------------------------------------------------------------- kernels

__global__ void k_fill(float *x, size_t n, float v) { GRID_STRIDE(i, n) x[i] = v; }

__device__ __forceinline__ float binop(int op, float a, float b) {
    switch (op) {
        case 0: return a + b;
        case 1: return a - b;
        case 2: return a * b;
        default: return a / b;
    }
}

__global__ void k_binary(int op, float *out, const float *a, const float *b, size_t n) {
    GRID_STRIDE(i, n) out[i] = binop(op, a[i], b[i]);
}

// a is [rows, cols], b is [cols]
__global__ void k_binary_bcast_row(int op, float *out, const float *a, const float *b, size_t rows, size_t cols) {
    size_t n = rows * cols;
    GRID_STRIDE(i, n) out[i] = binop(op, a[i], b[i % cols]);
}

// a is [rows, cols], b is [rows]
__global__ void k_binary_bcast_col(int op, float *out, const float *a, const float *b, size_t rows, size_t cols) {
    size_t n = rows * cols;
    GRID_STRIDE(i, n) out[i] = binop(op, a[i], b[i / cols]);
}

// a is [outer, mid, inner], b is [outer, inner]
__global__ void k_binary_bcast_mid(int op, float *out, const float *a, const float *b, size_t outer, size_t mid, size_t inner) {
    size_t n = outer * mid * inner;
    GRID_STRIDE(i, n) {
        size_t o = i / (mid * inner);
        size_t in = i % inner;
        out[i] = binop(op, a[i], b[o * inner + in]);
    }
}

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float unary_fwd(int op, float x, float p0, float p1) {
    switch (op) {
        case 0: return -x;
        case 1: return expf(x);
        case 2: return logf(x);
        case 3: return sqrtf(x);
        case 4: return rsqrtf(x);
        case 5: return x * x;
        case 6: return x > 0.0f ? x : 0.0f;
        case 7: return x * sigmoidf_(x);
        case 8: return tanhf(x);
        case 9: return sinf(x);
        case 10: return cosf(x);
        case 11: return x * p0;
        case 12: return x + p0;
        case 13: return powf(x, p0);
        case 14: return fminf(fmaxf(x, p0), p1);
        case 15: return fabsf(x);
        case 16: return sigmoidf_(x);
        case 17: return 1.0f / x;
        default: return x;
    }
}

// The derivative f'(x) of each unary op.
__device__ __forceinline__ float unary_deriv(int op, float x, float p0, float p1) {
    switch (op) {
        case 0: return -1.0f;
        case 1: return expf(x);
        case 2: return 1.0f / x;
        case 3: return 0.5f * rsqrtf(x);
        case 4: { float r = rsqrtf(x); return -0.5f * r * r * r; }
        case 5: return 2.0f * x;
        case 6: return x > 0.0f ? 1.0f : 0.0f;
        case 7: { float s = sigmoidf_(x); return s * (1.0f + x * (1.0f - s)); }
        case 8: { float t = tanhf(x); return 1.0f - t * t; }
        case 9: return cosf(x);
        case 10: return -sinf(x);
        case 11: return p0;
        case 12: return 1.0f;
        case 13: return p0 * powf(x, p0 - 1.0f);
        case 14: return (x >= p0 && x <= p1) ? 1.0f : 0.0f;
        case 15: return x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f);
        case 16: { float s = sigmoidf_(x); return s * (1.0f - s); }
        case 17: return -1.0f / (x * x);
        default: return 1.0f;
    }
}

__global__ void k_unary(int op, float *out, const float *x, size_t n, float p0, float p1) {
    GRID_STRIDE(i, n) out[i] = unary_fwd(op, x[i], p0, p1);
}

// dx = dout * f'(x)
__global__ void k_unary_bwd(int op, float *dx, const float *dout, const float *x, size_t n, float p0, float p1) {
    GRID_STRIDE(i, n) dx[i] = dout[i] * unary_deriv(op, x[i], p0, p1);
}

// x is [rows, 2*cols]: out[r, c] = x[r, c] * sigmoid(x[r, cols + c])
__global__ void k_glu(float *out, const float *x, size_t rows, size_t cols) {
    size_t n = rows * cols;
    GRID_STRIDE(i, n) {
        size_t r = i / cols, c = i % cols;
        float a = x[r * 2 * cols + c];
        float g = x[r * 2 * cols + cols + c];
        out[i] = a * sigmoidf_(g);
    }
}

__global__ void k_glu_bwd(float *dx, const float *dout, const float *x, size_t rows, size_t cols) {
    size_t n = rows * cols;
    GRID_STRIDE(i, n) {
        size_t r = i / cols, c = i % cols;
        float a = x[r * 2 * cols + c];
        float g = x[r * 2 * cols + cols + c];
        float s = sigmoidf_(g);
        float d = dout[i];
        dx[r * 2 * cols + c] = d * s;
        dx[r * 2 * cols + cols + c] = d * a * s * (1.0f - s);
    }
}

__global__ void k_axpy(float a, const float *x, float *y, size_t n) { GRID_STRIDE(i, n) y[i] = fmaf(a, x[i], y[i]); }

// Block-wide reductions in shared memory. blockDim.x must be a power of two <= 1024.
__device__ __forceinline__ float block_sum(float v, float *shared) {
    shared[threadIdx.x] = v;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) shared[threadIdx.x] += shared[threadIdx.x + s];
        __syncthreads();
    }
    float r = shared[0];
    __syncthreads();
    return r;
}

__device__ __forceinline__ float block_max(float v, float *shared) {
    shared[threadIdx.x] = v;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) shared[threadIdx.x] = fmaxf(shared[threadIdx.x], shared[threadIdx.x + s]);
        __syncthreads();
    }
    float r = shared[0];
    __syncthreads();
    return r;
}

// One block per row. op: 0 sum, 1 max, 2 mean, 3 sum of squares.
__global__ void k_reduce_rows(int op, float *out, const float *x, size_t rows, size_t cols) {
    __shared__ float shared[BLOCK];
    const float *row = x + (size_t)blockIdx.x * cols;
    if (op == 1) {
        float m = -INFINITY;
        for (size_t c = threadIdx.x; c < cols; c += blockDim.x) m = fmaxf(m, row[c]);
        m = block_max(m, shared);
        if (threadIdx.x == 0) out[blockIdx.x] = m;
    } else {
        float s = 0.0f;
        for (size_t c = threadIdx.x; c < cols; c += blockDim.x) {
            float v = row[c];
            s += (op == 3) ? v * v : v;
        }
        s = block_sum(s, shared);
        if (threadIdx.x == 0) out[blockIdx.x] = (op == 2) ? s / (float)cols : s;
    }
}

// out[c] = sum over rows of x[r, c]
__global__ void k_reduce_cols_sum(float *out, const float *x, size_t rows, size_t cols) {
    GRID_STRIDE(c, cols) {
        float s = 0.0f;
        for (size_t r = 0; r < rows; r++) s += x[r * cols + c];
        out[c] = s;
    }
}

// x is [outer, mid, inner]: out[o, i] = sum over mid
__global__ void k_reduce_mid_sum(float *out, const float *x, size_t outer, size_t mid, size_t inner) {
    size_t n = outer * inner;
    GRID_STRIDE(idx, n) {
        size_t o = idx / inner, in = idx % inner;
        float s = 0.0f;
        for (size_t m = 0; m < mid; m++) s += x[(o * mid + m) * inner + in];
        out[idx] = s;
    }
}

__global__ void k_partial_sums(float *partial, const float *x, size_t n) {
    __shared__ float shared[BLOCK];
    float s = 0.0f;
    GRID_STRIDE(i, n) s += x[i];
    s = block_sum(s, shared);
    if (threadIdx.x == 0) partial[blockIdx.x] = s;
}

// One block per row: out = softmax(x * scale) over the row.
__global__ void k_softmax_rows(float *out, const float *x, size_t rows, size_t cols, float scale) {
    __shared__ float shared[BLOCK];
    const float *row = x + (size_t)blockIdx.x * cols;
    float *orow = out + (size_t)blockIdx.x * cols;
    float m = -INFINITY;
    for (size_t c = threadIdx.x; c < cols; c += blockDim.x) m = fmaxf(m, row[c] * scale);
    m = block_max(m, shared);
    float s = 0.0f;
    for (size_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float e = expf(row[c] * scale - m);
        orow[c] = e;
        s += e;
    }
    s = block_sum(s, shared);
    float inv = 1.0f / s;
    for (size_t c = threadIdx.x; c < cols; c += blockDim.x) orow[c] *= inv;
}

// dx = scale * y * (dout - sum(dout * y))
__global__ void k_softmax_rows_bwd(float *dx, const float *dout, const float *y, size_t rows, size_t cols, float scale) {
    __shared__ float shared[BLOCK];
    size_t base = (size_t)blockIdx.x * cols;
    float dot = 0.0f;
    for (size_t c = threadIdx.x; c < cols; c += blockDim.x) dot += dout[base + c] * y[base + c];
    dot = block_sum(dot, shared);
    for (size_t c = threadIdx.x; c < cols; c += blockDim.x) dx[base + c] = scale * y[base + c] * (dout[base + c] - dot);
}

// One block per row: out = (x - mean) * rstd, and the two statistics are saved.
__global__ void k_layernorm_rows(float *out, float *mean, float *rstd, const float *x, size_t rows, size_t cols, float eps) {
    __shared__ float shared[BLOCK];
    size_t base = (size_t)blockIdx.x * cols;
    float s = 0.0f;
    for (size_t c = threadIdx.x; c < cols; c += blockDim.x) s += x[base + c];
    float mu = block_sum(s, shared) / (float)cols;
    float v = 0.0f;
    for (size_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float d = x[base + c] - mu;
        v += d * d;
    }
    float var = block_sum(v, shared) / (float)cols;
    float r = rsqrtf(var + eps);
    for (size_t c = threadIdx.x; c < cols; c += blockDim.x) out[base + c] = (x[base + c] - mu) * r;
    if (threadIdx.x == 0) {
        mean[blockIdx.x] = mu;
        rstd[blockIdx.x] = r;
    }
}

// dx = rstd * (dout - mean(dout) - xhat * mean(dout * xhat))
__global__ void k_layernorm_rows_bwd(float *dx, const float *dout, const float *x, const float *mean, const float *rstd, size_t rows, size_t cols) {
    __shared__ float shared[BLOCK];
    size_t base = (size_t)blockIdx.x * cols;
    float mu = mean[blockIdx.x], r = rstd[blockIdx.x];
    float s1 = 0.0f, s2 = 0.0f;
    for (size_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float xhat = (x[base + c] - mu) * r;
        float d = dout[base + c];
        s1 += d;
        s2 += d * xhat;
    }
    float m1 = block_sum(s1, shared) / (float)cols;
    float m2 = block_sum(s2, shared) / (float)cols;
    for (size_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float xhat = (x[base + c] - mu) * r;
        dx[base + c] = r * (dout[base + c] - m1 - xhat * m2);
    }
}

// x is [batch, r, c] -> out is [batch, c, r]
__global__ void k_transpose_batched(float *out, const float *x, size_t batch, size_t r, size_t c) {
    size_t n = batch * r * c;
    GRID_STRIDE(i, n) {
        size_t b = i / (r * c);
        size_t rem = i % (r * c);
        size_t ii = rem / c, jj = rem % c;
        out[b * r * c + jj * r + ii] = x[i];
    }
}

// Generic permutation of a 4-d tensor. dims are the INPUT dims; out dim j is input dim perm[j].
__global__ void k_permute4(float *out, const float *x, int d0, int d1, int d2, int d3, int p0, int p1, int p2, int p3) {
    int dims[4] = {d0, d1, d2, d3};
    int perm[4] = {p0, p1, p2, p3};
    int odims[4] = {dims[p0], dims[p1], dims[p2], dims[p3]};
    size_t in_stride[4] = {(size_t)d1 * d2 * d3, (size_t)d2 * d3, (size_t)d3, 1};
    size_t n = (size_t)d0 * d1 * d2 * d3;
    GRID_STRIDE(i, n) {
        size_t rem = i;
        int o3 = (int)(rem % odims[3]); rem /= odims[3];
        int o2 = (int)(rem % odims[2]); rem /= odims[2];
        int o1 = (int)(rem % odims[1]); rem /= odims[1];
        int o0 = (int)rem;
        int oidx[4] = {o0, o1, o2, o3};
        size_t src = 0;
        for (int j = 0; j < 4; j++) src += (size_t)oidx[j] * in_stride[perm[j]];
        out[i] = x[src];
    }
}

// out[i, :] = table[idx[i], :]
__global__ void k_gather_rows(float *out, const float *table, const int32_t *idx, size_t n, size_t cols) {
    size_t total = n * cols;
    GRID_STRIDE(i, total) {
        size_t r = i / cols, c = i % cols;
        out[i] = table[(size_t)idx[r] * cols + c];
    }
}

// dtable[idx[i], :] += dout[i, :]
__global__ void k_scatter_add_rows(float *dtable, const float *dout, const int32_t *idx, size_t n, size_t cols) {
    size_t total = n * cols;
    GRID_STRIDE(i, total) {
        size_t r = i / cols, c = i % cols;
        atomicAdd(&dtable[(size_t)idx[r] * cols + c], dout[i]);
    }
}

// Adam with decoupled weight decay. c1 = 1/(1-beta1^t), c2 = 1/(1-beta2^t).
__global__ void k_adam(float *p, const float *g, float *m, float *v, size_t n, float lr, float b1, float b2, float eps, float wd, float c1, float c2) {
    GRID_STRIDE(i, n) {
        float gi = g[i];
        float mi = b1 * m[i] + (1.0f - b1) * gi;
        float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        float update = (mi * c1) / (sqrtf(vi * c2) + eps);
        p[i] -= lr * (update + wd * p[i]);
    }
}

// img is [B, C, H, W] -> out is [B, (H/p)*(W/p), C*p*p]
__global__ void k_patchify(float *out, const float *img, size_t B, size_t C, size_t H, size_t W, size_t p) {
    size_t hp = H / p, wp = W / p;
    size_t n = B * C * H * W;
    GRID_STRIDE(i, n) {
        size_t w = i % W;
        size_t h = (i / W) % H;
        size_t c = (i / (W * H)) % C;
        size_t b = i / (W * H * C);
        size_t patch = (h / p) * wp + (w / p);
        size_t inner = c * p * p + (h % p) * p + (w % p);
        out[(b * (hp * wp) + patch) * (C * p * p) + inner] = img[i];
    }
}

__global__ void k_unpatchify(float *out, const float *patches, size_t B, size_t C, size_t H, size_t W, size_t p) {
    size_t hp = H / p, wp = W / p;
    size_t n = B * C * H * W;
    GRID_STRIDE(i, n) {
        size_t w = i % W;
        size_t h = (i / W) % H;
        size_t c = (i / (W * H)) % C;
        size_t b = i / (W * H * C);
        size_t patch = (h / p) * wp + (w / p);
        size_t inner = c * p * p + (h % p) * p + (w % p);
        out[i] = patches[(b * (hp * wp) + patch) * (C * p * p) + inner];
    }
}

// ---------------------------------------------------------------- entry points

extern "C" {

int rtc_fill(uint64_t x, size_t n, float v) {
    k_fill<<<grid_for(n), BLOCK>>>(dev(x), n, v);
    return LAUNCHED();
}

// op: 0 add, 1 sub, 2 mul, 3 div. out may alias a or b.
int rtc_binary(int op, uint64_t out, uint64_t a, uint64_t b, size_t n) {
    k_binary<<<grid_for(n), BLOCK>>>(op, dev(out), dev(a), dev(b), n);
    return LAUNCHED();
}

int rtc_binary_bcast_row(int op, uint64_t out, uint64_t a, uint64_t b, size_t rows, size_t cols) {
    k_binary_bcast_row<<<grid_for(rows * cols), BLOCK>>>(op, dev(out), dev(a), dev(b), rows, cols);
    return LAUNCHED();
}

int rtc_binary_bcast_col(int op, uint64_t out, uint64_t a, uint64_t b, size_t rows, size_t cols) {
    k_binary_bcast_col<<<grid_for(rows * cols), BLOCK>>>(op, dev(out), dev(a), dev(b), rows, cols);
    return LAUNCHED();
}

int rtc_binary_bcast_mid(int op, uint64_t out, uint64_t a, uint64_t b, size_t outer, size_t mid, size_t inner) {
    k_binary_bcast_mid<<<grid_for(outer * mid * inner), BLOCK>>>(op, dev(out), dev(a), dev(b), outer, mid, inner);
    return LAUNCHED();
}

// op codes: 0 neg, 1 exp, 2 log, 3 sqrt, 4 rsqrt, 5 square, 6 relu, 7 silu, 8 tanh, 9 sin, 10 cos,
// 11 scale by p0, 12 add p0, 13 pow p0, 14 clamp [p0, p1], 15 abs, 16 sigmoid, 17 reciprocal.
int rtc_unary(int op, uint64_t out, uint64_t x, size_t n, float p0, float p1) {
    k_unary<<<grid_for(n), BLOCK>>>(op, dev(out), dev(x), n, p0, p1);
    return LAUNCHED();
}

int rtc_unary_bwd(int op, uint64_t dx, uint64_t dout, uint64_t x, size_t n, float p0, float p1) {
    k_unary_bwd<<<grid_for(n), BLOCK>>>(op, dev(dx), dev(dout), dev(x), n, p0, p1);
    return LAUNCHED();
}

int rtc_glu(uint64_t out, uint64_t x, size_t rows, size_t cols) {
    k_glu<<<grid_for(rows * cols), BLOCK>>>(dev(out), dev(x), rows, cols);
    return LAUNCHED();
}

int rtc_glu_bwd(uint64_t dx, uint64_t dout, uint64_t x, size_t rows, size_t cols) {
    k_glu_bwd<<<grid_for(rows * cols), BLOCK>>>(dev(dx), dev(dout), dev(x), rows, cols);
    return LAUNCHED();
}

// y = a * x + y
int rtc_axpy(float a, uint64_t x, uint64_t y, size_t n) {
    k_axpy<<<grid_for(n), BLOCK>>>(a, dev(x), dev(y), n);
    return LAUNCHED();
}

// Row-major C[m, n] = alpha * op(A)[m, k] * op(B)[k, n] + beta * C. Buffers are packed:
// A is [m, k] (or [k, m] if trans_a), B is [k, n] (or [n, k] if trans_b).
int rtc_gemm(int trans_a, int trans_b, int m, int n, int k, float alpha, uint64_t A, uint64_t B, float beta, uint64_t C) {
    if (g_handle == nullptr) return -1;
    int lda = trans_a ? m : k;
    int ldb = trans_b ? k : n;
    CHECK_BLAS(cublasSgemm(g_handle, trans_b ? CUBLAS_OP_T : CUBLAS_OP_N, trans_a ? CUBLAS_OP_T : CUBLAS_OP_N,
                           n, m, k, &alpha, dev(B), ldb, dev(A), lda, &beta, dev(C), n));
    return 0;
}

// The same for `batch` matrices laid out one after another (strides in elements). A stride of 0 broadcasts.
int rtc_gemm_batched(int trans_a, int trans_b, int m, int n, int k, float alpha, uint64_t A, long long stride_a,
                     uint64_t B, long long stride_b, float beta, uint64_t C, long long stride_c, int batch) {
    if (g_handle == nullptr) return -1;
    int lda = trans_a ? m : k;
    int ldb = trans_b ? k : n;
    CHECK_BLAS(cublasSgemmStridedBatched(g_handle, trans_b ? CUBLAS_OP_T : CUBLAS_OP_N, trans_a ? CUBLAS_OP_T : CUBLAS_OP_N,
                                         n, m, k, &alpha, dev(B), ldb, stride_b, dev(A), lda, stride_a, &beta, dev(C), n, stride_c, batch));
    return 0;
}

// op: 0 sum, 1 max, 2 mean, 3 sum of squares. out has `rows` elements.
int rtc_reduce_rows(int op, uint64_t out, uint64_t x, size_t rows, size_t cols) {
    if (rows == 0) return 0;
    k_reduce_rows<<<(unsigned)rows, BLOCK>>>(op, dev(out), dev(x), rows, cols);
    return LAUNCHED();
}

int rtc_reduce_cols_sum(uint64_t out, uint64_t x, size_t rows, size_t cols) {
    k_reduce_cols_sum<<<grid_for(cols), BLOCK>>>(dev(out), dev(x), rows, cols);
    return LAUNCHED();
}

int rtc_reduce_mid_sum(uint64_t out, uint64_t x, size_t outer, size_t mid, size_t inner) {
    k_reduce_mid_sum<<<grid_for(outer * inner), BLOCK>>>(dev(out), dev(x), outer, mid, inner);
    return LAUNCHED();
}

// Sum of all elements, returned to the host (synchronizes).
int rtc_sum_all(uint64_t x, size_t n, float *result) {
    static float *partial = nullptr;
    if (partial == nullptr) CHECK(cudaMalloc(&partial, 8192 * sizeof(float)));
    unsigned grid = grid_for(n);
    k_partial_sums<<<grid, BLOCK>>>(partial, dev(x), n);
    CHECK(cudaGetLastError());
    float host[8192];
    CHECK(cudaMemcpy(host, partial, grid * sizeof(float), cudaMemcpyDeviceToHost));
    double s = 0.0;
    for (unsigned i = 0; i < grid; i++) s += host[i];
    *result = (float)s;
    return 0;
}

int rtc_softmax_rows(uint64_t out, uint64_t x, size_t rows, size_t cols, float scale) {
    if (rows == 0) return 0;
    k_softmax_rows<<<(unsigned)rows, BLOCK>>>(dev(out), dev(x), rows, cols, scale);
    return LAUNCHED();
}

int rtc_softmax_rows_bwd(uint64_t dx, uint64_t dout, uint64_t y, size_t rows, size_t cols, float scale) {
    if (rows == 0) return 0;
    k_softmax_rows_bwd<<<(unsigned)rows, BLOCK>>>(dev(dx), dev(dout), dev(y), rows, cols, scale);
    return LAUNCHED();
}

int rtc_layernorm_rows(uint64_t out, uint64_t mean, uint64_t rstd, uint64_t x, size_t rows, size_t cols, float eps) {
    if (rows == 0) return 0;
    k_layernorm_rows<<<(unsigned)rows, BLOCK>>>(dev(out), dev(mean), dev(rstd), dev(x), rows, cols, eps);
    return LAUNCHED();
}

int rtc_layernorm_rows_bwd(uint64_t dx, uint64_t dout, uint64_t x, uint64_t mean, uint64_t rstd, size_t rows, size_t cols) {
    if (rows == 0) return 0;
    k_layernorm_rows_bwd<<<(unsigned)rows, BLOCK>>>(dev(dx), dev(dout), dev(x), dev(mean), dev(rstd), rows, cols);
    return LAUNCHED();
}

int rtc_transpose_batched(uint64_t out, uint64_t x, size_t batch, size_t r, size_t c) {
    k_transpose_batched<<<grid_for(batch * r * c), BLOCK>>>(dev(out), dev(x), batch, r, c);
    return LAUNCHED();
}

// Permutes a 4-d tensor with input dims (d0, d1, d2, d3): output dim j is input dim p_j.
int rtc_permute4(uint64_t out, uint64_t x, int d0, int d1, int d2, int d3, int p0, int p1, int p2, int p3) {
    size_t n = (size_t)d0 * d1 * d2 * d3;
    k_permute4<<<grid_for(n), BLOCK>>>(dev(out), dev(x), d0, d1, d2, d3, p0, p1, p2, p3);
    return LAUNCHED();
}

int rtc_gather_rows(uint64_t out, uint64_t table, uint64_t idx, size_t n, size_t cols) {
    k_gather_rows<<<grid_for(n * cols), BLOCK>>>(dev(out), dev(table), dev_i32(idx), n, cols);
    return LAUNCHED();
}

int rtc_scatter_add_rows(uint64_t dtable, uint64_t dout, uint64_t idx, size_t n, size_t cols) {
    k_scatter_add_rows<<<grid_for(n * cols), BLOCK>>>(dev(dtable), dev(dout), dev_i32(idx), n, cols);
    return LAUNCHED();
}

int rtc_adam(uint64_t p, uint64_t g, uint64_t m, uint64_t v, size_t n, float lr, float b1, float b2, float eps, float wd, float c1, float c2) {
    k_adam<<<grid_for(n), BLOCK>>>(dev(p), dev(g), dev(m), dev(v), n, lr, b1, b2, eps, wd, c1, c2);
    return LAUNCHED();
}

int rtc_patchify(uint64_t out, uint64_t img, size_t B, size_t C, size_t H, size_t W, size_t p) {
    k_patchify<<<grid_for(B * C * H * W), BLOCK>>>(dev(out), dev(img), B, C, H, W, p);
    return LAUNCHED();
}

int rtc_unpatchify(uint64_t out, uint64_t patches, size_t B, size_t C, size_t H, size_t W, size_t p) {
    k_unpatchify<<<grid_for(B * C * H * W), BLOCK>>>(dev(out), dev(patches), B, C, H, W, p);
    return LAUNCHED();
}

}  // extern "C"
