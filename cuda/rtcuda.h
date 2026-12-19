// rtcuda.h: C declarations of the CUDA shim (see rtcuda.cu). The Rattle crate
// rt_tensor declares the same functions in an `unsafe extern "C"` block.
#ifndef RTCUDA_H
#define RTCUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int rtc_device_count(void);
int rtc_init(int device);
int rtc_set_tf32(int enabled);
int rtc_sync(void);
int rtc_last_error(void);
size_t rtc_last_message(uint8_t *buf, size_t len);
const char *rtc_device_name(int device);

uint64_t rtc_malloc(size_t bytes);
int rtc_free(uint64_t p, size_t bytes);
size_t rtc_bytes_in_use(void);
size_t rtc_bytes_peak(void);
int rtc_upload(uint64_t dst, const float *src, size_t n);
int rtc_upload_i32(uint64_t dst, const int32_t *src, size_t n);
int rtc_download(float *dst, size_t n, uint64_t src);
int rtc_copy(uint64_t dst, uint64_t src, size_t n);
int rtc_fill(uint64_t x, size_t n, float v);

int rtc_binary(int op, uint64_t out, uint64_t a, uint64_t b, size_t n);
int rtc_binary_bcast_row(int op, uint64_t out, uint64_t a, uint64_t b, size_t rows, size_t cols);
int rtc_binary_bcast_col(int op, uint64_t out, uint64_t a, uint64_t b, size_t rows, size_t cols);
int rtc_binary_bcast_mid(int op, uint64_t out, uint64_t a, uint64_t b, size_t outer, size_t mid, size_t inner);
int rtc_unary(int op, uint64_t out, uint64_t x, size_t n, float p0, float p1);
int rtc_unary_bwd(int op, uint64_t dx, uint64_t dout, uint64_t x, size_t n, float p0, float p1);
int rtc_glu(uint64_t out, uint64_t x, size_t rows, size_t cols);
int rtc_glu_bwd(uint64_t dx, uint64_t dout, uint64_t x, size_t rows, size_t cols);
int rtc_axpy(float a, uint64_t x, uint64_t y, size_t n);

int rtc_gemm(int trans_a, int trans_b, int m, int n, int k, float alpha, uint64_t A, uint64_t B, float beta, uint64_t C);
int rtc_gemm_batched(int trans_a, int trans_b, int m, int n, int k, float alpha, uint64_t A, long long stride_a,
                     uint64_t B, long long stride_b, float beta, uint64_t C, long long stride_c, int batch);

int rtc_reduce_rows(int op, uint64_t out, uint64_t x, size_t rows, size_t cols);
int rtc_reduce_cols_sum(uint64_t out, uint64_t x, size_t rows, size_t cols);
int rtc_reduce_mid_sum(uint64_t out, uint64_t x, size_t outer, size_t mid, size_t inner);
int rtc_sum_all(uint64_t x, size_t n, float *result);
int rtc_softmax_rows(uint64_t out, uint64_t x, size_t rows, size_t cols, float scale);
int rtc_softmax_rows_bwd(uint64_t dx, uint64_t dout, uint64_t y, size_t rows, size_t cols, float scale);
int rtc_layernorm_rows(uint64_t out, uint64_t mean, uint64_t rstd, uint64_t x, size_t rows, size_t cols, float eps);
int rtc_layernorm_rows_bwd(uint64_t dx, uint64_t dout, uint64_t x, uint64_t mean, uint64_t rstd, size_t rows, size_t cols);

int rtc_transpose_batched(uint64_t out, uint64_t x, size_t batch, size_t r, size_t c);
int rtc_permute4(uint64_t out, uint64_t x, int d0, int d1, int d2, int d3, int p0, int p1, int p2, int p3);
int rtc_gather_rows(uint64_t out, uint64_t table, uint64_t idx, size_t n, size_t cols);
int rtc_scatter_add_rows(uint64_t dtable, uint64_t dout, uint64_t idx, size_t n, size_t cols);
int rtc_adam(uint64_t p, uint64_t g, uint64_t m, uint64_t v, size_t n, float lr, float b1, float b2, float eps, float wd, float c1, float c2);
int rtc_patchify(uint64_t out, uint64_t img, size_t B, size_t C, size_t H, size_t W, size_t p);
int rtc_unpatchify(uint64_t out, uint64_t patches, size_t B, size_t C, size_t H, size_t W, size_t p);

int rtc_softmax_causal(uint64_t out, uint64_t x, size_t rows, size_t cols, float scale);
int rtc_sum_all_dev(uint64_t out, uint64_t x, size_t n, float factor);
int rtc_fill_from(uint64_t out, size_t n, uint64_t src, float factor);
int rtc_cross_entropy(uint64_t loss, uint64_t probs, uint64_t logits, uint64_t labels, size_t rows, size_t cols);
int rtc_cross_entropy_bwd(uint64_t dx, uint64_t probs, uint64_t labels, uint64_t dout, size_t rows, size_t cols);
int rtc_attention_fwd(uint64_t out, uint64_t weights, uint64_t qkv, size_t B, size_t T, size_t D, size_t H, float scale, int causal);
int rtc_attention_bwd(uint64_t dqkv, uint64_t dweights, uint64_t dout, uint64_t weights, uint64_t qkv, size_t B, size_t T, size_t D, size_t H, float scale);
int rtc_modulate(uint64_t out, uint64_t x, uint64_t cond, size_t B, size_t T, size_t D, size_t C, long long scale_at, long long shift_at, float base);
int rtc_modulate_bwd_cond(uint64_t dcond, uint64_t dout, uint64_t x, size_t B, size_t T, size_t D, size_t C, long long scale_at, long long shift_at);
int rtc_profile_report(void);

#ifdef __cplusplus
}
#endif

#endif
