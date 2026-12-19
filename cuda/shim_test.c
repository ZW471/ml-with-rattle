// shim_test.c: checks every rtcuda entry point against a plain C reference.
// Build and run with build.sh. Exits 0 when all checks pass.

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rtcuda.h"

static int failures = 0;
static uint32_t rng = 12345u;

static float frand(void) {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return ((rng >> 8) & 0xFFFFFF) / 16777216.0f * 2.0f - 1.0f;
}

static void fill_random(float *x, size_t n) { for (size_t i = 0; i < n; i++) x[i] = frand(); }

static uint64_t up(const float *x, size_t n) {
    uint64_t d = rtc_malloc(n * sizeof(float));
    if (d == 0) { printf("malloc failed\n"); exit(1); }
    rtc_upload(d, x, n);
    return d;
}

static void down(float *x, size_t n, uint64_t d) { rtc_download(x, n, d); }

static void check(const char *name, const float *got, const float *want, size_t n, float tol) {
    float worst = 0.0f;
    size_t at = 0;
    for (size_t i = 0; i < n; i++) {
        float e = fabsf(got[i] - want[i]) / (1.0f + fabsf(want[i]));
        if (e > worst || e != e) { worst = e; at = i; }
    }
    int ok = worst <= tol && worst == worst;
    printf("%-26s %s  (max rel err %.3g at %zu: got %g want %g)\n", name, ok ? "ok  " : "FAIL", worst, at, got[at], want[at]);
    if (!ok) failures++;
}

static void ref_gemm(int ta, int tb, int m, int n, int k, float alpha, const float *A, const float *B, float beta, float *C) {
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            double s = 0.0;
            for (int l = 0; l < k; l++) {
                float a = ta ? A[l * m + i] : A[i * k + l];
                float b = tb ? B[j * k + l] : B[l * n + j];
                s += (double)a * b;
            }
            C[i * n + j] = alpha * (float)s + beta * C[i * n + j];
        }
}

static void test_gemm(int ta, int tb) {
    int m = 37, n = 29, k = 53;
    float *A = malloc(m * k * sizeof(float)), *B = malloc(k * n * sizeof(float));
    float *C = malloc(m * n * sizeof(float)), *want = malloc(m * n * sizeof(float)), *got = malloc(m * n * sizeof(float));
    fill_random(A, m * k); fill_random(B, k * n); fill_random(C, m * n);
    memcpy(want, C, m * n * sizeof(float));
    ref_gemm(ta, tb, m, n, k, 0.7f, A, B, 0.3f, want);
    uint64_t dA = up(A, m * k), dB = up(B, k * n), dC = up(C, m * n);
    rtc_gemm(ta, tb, m, n, k, 0.7f, dA, dB, 0.3f, dC);
    down(got, m * n, dC);
    char name[64];
    snprintf(name, sizeof name, "gemm ta=%d tb=%d", ta, tb);
    check(name, got, want, m * n, 1e-4f);
    rtc_free(dA, m * k * 4); rtc_free(dB, k * n * 4); rtc_free(dC, m * n * 4);
    free(A); free(B); free(C); free(want); free(got);
}

static void test_gemm_batched(void) {
    int batch = 5, m = 12, n = 7, k = 9;
    size_t na = (size_t)batch * m * k, nb = (size_t)batch * k * n, nc = (size_t)batch * m * n;
    float *A = malloc(na * 4), *B = malloc(nb * 4), *C = calloc(nc, 4), *want = calloc(nc, 4), *got = malloc(nc * 4);
    fill_random(A, na); fill_random(B, nb);
    for (int b = 0; b < batch; b++) ref_gemm(0, 1, m, n, k, 1.0f, A + b * m * k, B + b * n * k, 0.0f, want + b * m * n);
    uint64_t dA = up(A, na), dB = up(B, nb), dC = up(C, nc);
    rtc_gemm_batched(0, 1, m, n, k, 1.0f, dA, m * k, dB, n * k, 0.0f, dC, m * n, batch);
    down(got, nc, dC);
    check("gemm batched (B^T)", got, want, nc, 1e-4f);
    // Broadcast B with stride 0.
    for (int b = 0; b < batch; b++) ref_gemm(0, 0, m, n, k, 1.0f, A + b * m * k, B, 0.0f, want + b * m * n);
    rtc_gemm_batched(0, 0, m, n, k, 1.0f, dA, m * k, dB, 0, 0.0f, dC, m * n, batch);
    down(got, nc, dC);
    check("gemm batched stride 0", got, want, nc, 1e-4f);
    rtc_free(dA, na * 4); rtc_free(dB, nb * 4); rtc_free(dC, nc * 4);
    free(A); free(B); free(C); free(want); free(got);
}

static float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

static void test_elementwise(void) {
    size_t n = 1000;
    float a[1000], b[1000], got[1000], want[1000];
    fill_random(a, n); fill_random(b, n);
    for (size_t i = 0; i < n; i++) { a[i] = a[i] * 2.0f + 2.5f; b[i] = b[i] * 0.5f + 1.5f; }  // positive, for log/sqrt
    uint64_t da = up(a, n), db = up(b, n), dout = rtc_malloc(n * 4);
    const char *names[4] = {"add", "sub", "mul", "div"};
    for (int op = 0; op < 4; op++) {
        for (size_t i = 0; i < n; i++) want[i] = op == 0 ? a[i] + b[i] : op == 1 ? a[i] - b[i] : op == 2 ? a[i] * b[i] : a[i] / b[i];
        rtc_binary(op, dout, da, db, n);
        down(got, n, dout);
        check(names[op], got, want, n, 1e-6f);
    }
    // broadcast over rows: [20, 50] op [50]
    for (size_t i = 0; i < n; i++) want[i] = a[i] * b[i % 50];
    rtc_binary_bcast_row(2, dout, da, db, 20, 50); down(got, n, dout); check("bcast row mul", got, want, n, 1e-6f);
    for (size_t i = 0; i < n; i++) want[i] = a[i] + b[i / 50];
    rtc_binary_bcast_col(0, dout, da, db, 20, 50); down(got, n, dout); check("bcast col add", got, want, n, 1e-6f);
    // [4, 25, 10] op [4, 10]
    for (size_t i = 0; i < n; i++) want[i] = a[i] - b[(i / 250) * 10 + i % 10];
    rtc_binary_bcast_mid(1, dout, da, db, 4, 25, 10); down(got, n, dout); check("bcast mid sub", got, want, n, 1e-6f);

    float eps = 1e-3f;
    for (int op = 0; op <= 17; op++) {
        float p0 = 1.7f, p1 = 3.0f;
        for (size_t i = 0; i < n; i++) {
            float x = a[i];
            switch (op) {
                case 0: want[i] = -x; break; case 1: want[i] = expf(x); break; case 2: want[i] = logf(x); break;
                case 3: want[i] = sqrtf(x); break; case 4: want[i] = 1.0f / sqrtf(x); break; case 5: want[i] = x * x; break;
                case 6: want[i] = x > 0 ? x : 0; break; case 7: want[i] = x * sigmoidf_(x); break; case 8: want[i] = tanhf(x); break;
                case 9: want[i] = sinf(x); break; case 10: want[i] = cosf(x); break; case 11: want[i] = x * p0; break;
                case 12: want[i] = x + p0; break; case 13: want[i] = powf(x, p0); break;
                case 14: want[i] = fminf(fmaxf(x, p0), p1); break; case 15: want[i] = fabsf(x); break;
                case 16: want[i] = sigmoidf_(x); break; default: want[i] = 1.0f / x; break;
            }
        }
        rtc_unary(op, dout, da, n, 1.7f, 3.0f);
        down(got, n, dout);
        char name[32]; snprintf(name, sizeof name, "unary op %d", op);
        check(name, got, want, n, 2e-5f);
        // derivative by central differences
        float ones[1000]; for (size_t i = 0; i < n; i++) ones[i] = 1.0f;
        uint64_t dones = up(ones, n);
        rtc_unary_bwd(op, dout, dones, da, n, 1.7f, 3.0f);
        down(got, n, dout);
        float plus[1000], minus[1000];
        for (size_t i = 0; i < n; i++) { plus[i] = a[i] + eps; minus[i] = a[i] - eps; }
        uint64_t dp = up(plus, n), dm = up(minus, n), fp = rtc_malloc(n * 4), fm = rtc_malloc(n * 4);
        rtc_unary(op, fp, dp, n, 1.7f, 3.0f); rtc_unary(op, fm, dm, n, 1.7f, 3.0f);
        float hp[1000], hm[1000]; down(hp, n, fp); down(hm, n, fm);
        for (size_t i = 0; i < n; i++) want[i] = (hp[i] - hm[i]) / (2 * eps);
        snprintf(name, sizeof name, "unary bwd op %d", op);
        check(name, got, want, n, op == 14 ? 1.0f : 3e-2f);  // clamp's kink makes finite differences meaningless
        rtc_free(dones, n * 4); rtc_free(dp, n * 4); rtc_free(dm, n * 4); rtc_free(fp, n * 4); rtc_free(fm, n * 4);
    }
    rtc_free(da, n * 4); rtc_free(db, n * 4); rtc_free(dout, n * 4);
}

static void test_glu(void) {
    size_t rows = 30, cols = 20;
    float x[1200], got[600], want[600], dout[600], dx_got[1200], dx_want[1200];
    fill_random(x, rows * 2 * cols); fill_random(dout, rows * cols);
    for (size_t r = 0; r < rows; r++)
        for (size_t c = 0; c < cols; c++) {
            float a = x[r * 2 * cols + c], g = x[r * 2 * cols + cols + c], s = sigmoidf_(g);
            want[r * cols + c] = a * s;
            dx_want[r * 2 * cols + c] = dout[r * cols + c] * s;
            dx_want[r * 2 * cols + cols + c] = dout[r * cols + c] * a * s * (1 - s);
        }
    uint64_t dxd = up(x, rows * 2 * cols), od = rtc_malloc(rows * cols * 4), dod = up(dout, rows * cols), dxg = rtc_malloc(rows * 2 * cols * 4);
    rtc_glu(od, dxd, rows, cols); down(got, rows * cols, od); check("glu", got, want, rows * cols, 1e-6f);
    rtc_glu_bwd(dxg, dod, dxd, rows, cols); down(dx_got, rows * 2 * cols, dxg); check("glu bwd", dx_got, dx_want, rows * 2 * cols, 1e-6f);
    rtc_free(dxd, 0); rtc_free(od, 0); rtc_free(dod, 0); rtc_free(dxg, 0);
}

static void test_reductions(void) {
    size_t rows = 33, cols = 300, n = rows * cols;
    float *x = malloc(n * 4), *got = malloc(n * 4), *want = malloc(n * 4);
    fill_random(x, n);
    uint64_t dx = up(x, n), dout = rtc_malloc(n * 4);
    for (int op = 0; op < 4; op++) {
        for (size_t r = 0; r < rows; r++) {
            double s = 0; float m = -INFINITY;
            for (size_t c = 0; c < cols; c++) { float v = x[r * cols + c]; s += op == 3 ? v * v : v; if (v > m) m = v; }
            want[r] = op == 1 ? m : op == 2 ? (float)(s / cols) : (float)s;
        }
        rtc_reduce_rows(op, dout, dx, rows, cols); down(got, rows, dout);
        char name[32]; snprintf(name, sizeof name, "reduce rows op %d", op);
        check(name, got, want, rows, 1e-5f);
    }
    for (size_t c = 0; c < cols; c++) { double s = 0; for (size_t r = 0; r < rows; r++) s += x[r * cols + c]; want[c] = (float)s; }
    rtc_reduce_cols_sum(dout, dx, rows, cols); down(got, cols, dout); check("reduce cols sum", got, want, cols, 1e-5f);
    // [3, 11, 300] -> [3, 300]
    for (size_t o = 0; o < 3; o++) for (size_t i = 0; i < 300; i++) { double s = 0; for (size_t m = 0; m < 11; m++) s += x[(o * 11 + m) * 300 + i]; want[o * 300 + i] = (float)s; }
    rtc_reduce_mid_sum(dout, dx, 3, 11, 300); down(got, 900, dout); check("reduce mid sum", got, want, 900, 1e-5f);
    double total = 0; for (size_t i = 0; i < n; i++) total += x[i];
    float r = 0; rtc_sum_all(dx, n, &r); float t = (float)total; check("sum all", &r, &t, 1, 1e-4f);
    rtc_free(dx, 0); rtc_free(dout, 0); free(x); free(got); free(want);
}

static void test_softmax_layernorm(void) {
    size_t rows = 40, cols = 64, n = rows * cols;
    float x[2560], y[2560], want[2560], got[2560], dout[2560], dxw[2560], dxg[2560], mean[40], rstd[40];
    fill_random(x, n); fill_random(dout, n);
    float scale = 0.37f;
    for (size_t r = 0; r < rows; r++) {
        float m = -INFINITY; for (size_t c = 0; c < cols; c++) m = fmaxf(m, x[r * cols + c] * scale);
        double s = 0; for (size_t c = 0; c < cols; c++) { y[r * cols + c] = expf(x[r * cols + c] * scale - m); s += y[r * cols + c]; }
        for (size_t c = 0; c < cols; c++) want[r * cols + c] = y[r * cols + c] = (float)(y[r * cols + c] / s);
        double dot = 0; for (size_t c = 0; c < cols; c++) dot += dout[r * cols + c] * y[r * cols + c];
        for (size_t c = 0; c < cols; c++) dxw[r * cols + c] = scale * y[r * cols + c] * (dout[r * cols + c] - (float)dot);
    }
    uint64_t dx = up(x, n), dy = rtc_malloc(n * 4), dd = up(dout, n), ddx = rtc_malloc(n * 4);
    rtc_softmax_rows(dy, dx, rows, cols, scale); down(got, n, dy); check("softmax rows", got, want, n, 1e-5f);
    rtc_softmax_rows_bwd(ddx, dd, dy, rows, cols, scale); down(dxg, n, ddx); check("softmax rows bwd", dxg, dxw, n, 1e-5f);
    // layernorm
    for (size_t r = 0; r < rows; r++) {
        double s = 0; for (size_t c = 0; c < cols; c++) s += x[r * cols + c];
        float mu = (float)(s / cols); double v = 0; for (size_t c = 0; c < cols; c++) { float d = x[r * cols + c] - mu; v += d * d; }
        float rs = 1.0f / sqrtf((float)(v / cols) + 1e-5f);
        mean[r] = mu; rstd[r] = rs;
        for (size_t c = 0; c < cols; c++) want[r * cols + c] = (x[r * cols + c] - mu) * rs;
        double m1 = 0, m2 = 0;
        for (size_t c = 0; c < cols; c++) { m1 += dout[r * cols + c]; m2 += dout[r * cols + c] * want[r * cols + c]; }
        m1 /= cols; m2 /= cols;
        for (size_t c = 0; c < cols; c++) dxw[r * cols + c] = rs * (dout[r * cols + c] - (float)m1 - want[r * cols + c] * (float)m2);
    }
    uint64_t dmean = rtc_malloc(rows * 4), drstd = rtc_malloc(rows * 4);
    rtc_layernorm_rows(dy, dmean, drstd, dx, rows, cols, 1e-5f); down(got, n, dy); check("layernorm rows", got, want, n, 1e-4f);
    float mg[40], rg[40]; down(mg, rows, dmean); down(rg, rows, drstd);
    check("layernorm mean", mg, mean, rows, 1e-5f); check("layernorm rstd", rg, rstd, rows, 1e-4f);
    rtc_layernorm_rows_bwd(ddx, dd, dx, dmean, drstd, rows, cols); down(dxg, n, ddx); check("layernorm rows bwd", dxg, dxw, n, 1e-4f);
    rtc_free(dx, 0); rtc_free(dy, 0); rtc_free(dd, 0); rtc_free(ddx, 0); rtc_free(dmean, 0); rtc_free(drstd, 0);
}

static void test_layout(void) {
    // transpose batched [3, 5, 7]
    float x[105], got[105], want[105];
    for (int i = 0; i < 105; i++) x[i] = (float)i;
    for (int b = 0; b < 3; b++) for (int r = 0; r < 5; r++) for (int c = 0; c < 7; c++) want[b * 35 + c * 5 + r] = x[b * 35 + r * 7 + c];
    uint64_t dx = up(x, 105), dout = rtc_malloc(105 * 4);
    rtc_transpose_batched(dout, dx, 3, 5, 7); down(got, 105, dout); check("transpose batched", got, want, 105, 0);
    // permute4 (2,3,5,7) with perm (0,2,1,3) : out[a,c,b,d] = x[a,b,c,d]
    float x4[210], g4[210], w4[210];
    for (int i = 0; i < 210; i++) x4[i] = (float)i;
    for (int a = 0; a < 2; a++) for (int b = 0; b < 3; b++) for (int c = 0; c < 5; c++) for (int d = 0; d < 7; d++)
        w4[((a * 5 + c) * 3 + b) * 7 + d] = x4[((a * 3 + b) * 5 + c) * 7 + d];
    uint64_t d4 = up(x4, 210), o4 = rtc_malloc(210 * 4);
    rtc_permute4(o4, d4, 2, 3, 5, 7, 0, 2, 1, 3); down(g4, 210, o4); check("permute4 (0,2,1,3)", g4, w4, 210, 0);
    // perm (2,0,3,1): out[c,a,d,b] = x[a,b,c,d]
    for (int a = 0; a < 2; a++) for (int b = 0; b < 3; b++) for (int c = 0; c < 5; c++) for (int d = 0; d < 7; d++)
        w4[((c * 2 + a) * 7 + d) * 3 + b] = x4[((a * 3 + b) * 5 + c) * 7 + d];
    rtc_permute4(o4, d4, 2, 3, 5, 7, 2, 0, 3, 1); down(g4, 210, o4); check("permute4 (2,0,3,1)", g4, w4, 210, 0);
    // patchify [2, 1, 8, 8] p=4 -> [2, 4, 16]
    float img[128], pg[128], pw[128], back[128];
    for (int i = 0; i < 128; i++) img[i] = (float)i;
    for (int b = 0; b < 2; b++) for (int h = 0; h < 8; h++) for (int w = 0; w < 8; w++) {
        int patch = (h / 4) * 2 + (w / 4), inner = (h % 4) * 4 + (w % 4);
        pw[(b * 4 + patch) * 16 + inner] = img[b * 64 + h * 8 + w];
    }
    uint64_t di = up(img, 128), dp = rtc_malloc(128 * 4), db = rtc_malloc(128 * 4);
    rtc_patchify(dp, di, 2, 1, 8, 8, 4); down(pg, 128, dp); check("patchify", pg, pw, 128, 0);
    rtc_unpatchify(db, dp, 2, 1, 8, 8, 4); down(back, 128, db); check("unpatchify roundtrip", back, img, 128, 0);
    // gather / scatter
    float table[5 * 3] = {0}; for (int i = 0; i < 15; i++) table[i] = (float)i;
    int32_t idx[6] = {4, 0, 2, 2, 1, 4};
    float gw[18], gg[18];
    for (int i = 0; i < 6; i++) for (int c = 0; c < 3; c++) gw[i * 3 + c] = table[idx[i] * 3 + c];
    uint64_t dt = up(table, 15), didx = rtc_malloc(6 * 4), dg = rtc_malloc(18 * 4);
    rtc_upload_i32(didx, idx, 6);
    rtc_gather_rows(dg, dt, didx, 6, 3); down(gg, 18, dg); check("gather rows", gg, gw, 18, 0);
    float dtab_w[15] = {0}, dtab_g[15];
    for (int i = 0; i < 6; i++) for (int c = 0; c < 3; c++) dtab_w[idx[i] * 3 + c] += gw[i * 3 + c];
    uint64_t ddt = rtc_malloc(15 * 4); rtc_fill(ddt, 15, 0.0f);
    rtc_scatter_add_rows(ddt, dg, didx, 6, 3); down(dtab_g, 15, ddt); check("scatter add rows", dtab_g, dtab_w, 15, 1e-6f);
    // adam
    float p[100], g[100], m[100], v[100], pw2[100], mw[100], vw[100], pg2[100], mg2[100], vg2[100];
    fill_random(p, 100); fill_random(g, 100); fill_random(m, 100); for (int i = 0; i < 100; i++) v[i] = fabsf(frand());
    float lr = 1e-3f, b1 = 0.9f, b2 = 0.999f, eps = 1e-8f, wd = 0.01f, c1 = 1.0f / (1 - powf(b1, 3)), c2 = 1.0f / (1 - powf(b2, 3));
    for (int i = 0; i < 100; i++) {
        mw[i] = b1 * m[i] + (1 - b1) * g[i]; vw[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
        pw2[i] = p[i] - lr * ((mw[i] * c1) / (sqrtf(vw[i] * c2) + eps) + wd * p[i]);
    }
    uint64_t dpp = up(p, 100), dgg = up(g, 100), dm = up(m, 100), dv = up(v, 100);
    rtc_adam(dpp, dgg, dm, dv, 100, lr, b1, b2, eps, wd, c1, c2);
    down(pg2, 100, dpp); down(mg2, 100, dm); down(vg2, 100, dv);
    check("adam p", pg2, pw2, 100, 1e-6f); check("adam m", mg2, mw, 100, 1e-6f); check("adam v", vg2, vw, 100, 1e-6f);
    // axpy, fill, copy
    float yy[100], yw[100];
    for (int i = 0; i < 100; i++) yw[i] = 0.5f * p[i] + g[i];
    uint64_t dy = up(g, 100);
    rtc_axpy(0.5f, up(p, 100), dy, 100); down(yy, 100, dy); check("axpy", yy, yw, 100, 1e-6f);
    rtc_fill(dy, 100, 3.25f); down(yy, 100, dy); for (int i = 0; i < 100; i++) yw[i] = 3.25f; check("fill", yy, yw, 100, 0);
    rtc_copy(dy, dpp, 100); down(yy, 100, dy); check("copy", yy, pg2, 100, 0);
}

static void test_pool(void) {
    // Many allocations and frees must not leak or crash.
    uint64_t keep[64];
    for (int round = 0; round < 50; round++) {
        for (int i = 0; i < 64; i++) keep[i] = rtc_malloc((size_t)(1 + (i * 7919) % 100000) * 4);
        for (int i = 0; i < 64; i++) rtc_free(keep[i], (size_t)(1 + (i * 7919) % 100000) * 4);
    }
    printf("%-26s ok   (in use %zu bytes, peak %zu bytes)\n", "pool churn", rtc_bytes_in_use(), rtc_bytes_peak());
}

int main(void) {
    printf("devices: %d\n", rtc_device_count());
    if (rtc_init(0) != 0) { printf("init failed\n"); return 1; }
    printf("device 0: %s\n", rtc_device_name(0));
    test_gemm(0, 0); test_gemm(1, 0); test_gemm(0, 1); test_gemm(1, 1);
    test_gemm_batched();
    test_elementwise();
    test_glu();
    test_reductions();
    test_softmax_layernorm();
    test_layout();
    test_pool();
    if (rtc_sync() != 0) { printf("sync failed: %d\n", rtc_last_error()); failures++; }
    int e = rtc_last_error();
    if (e) { uint8_t msg[512]; size_t n = rtc_last_message(msg, sizeof msg); printf("pending error %d: %.*s\n", e, (int)n, msg); failures++; }
    printf("%s (%d failures)\n", failures ? "FAILED" : "ALL OK", failures);
    return failures ? 1 : 0;
}
