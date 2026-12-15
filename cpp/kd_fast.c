/* Knot-derivative interpolating splines in C: assembly, power-of-two equilibration, banded LU with partial
 * pivoting (the algorithm of LAPACK's unblocked dgbtf2, written out without BLAS calls per column), fixed-precision
 * iterative refinement, local power coefficients.  The method is that of kdsplines.core.fit_kd; the per-degree
 * tables (exact rationals rounded once, kdsplines.core.kd_tables) are inputs.
 *
 * kd_fit_multi fits B splines with the same knots and boundary orders (data and boundary values differ, e.g. the
 * coordinates of a curve): the matrix depends only on the knots, so it is assembled and factorized once.
 *
 * Plain C99 (C11 for MSVC) with the C library only.  It must be compiled without contraction of a * b + c into
 * fused multiply-adds (gcc/clang: -ffp-contract=off), which would break the exact products of dd_mul.
 * Build: make libkdfast.so   (cc -O3 -ffp-contract=off -shared -fPIC kd_fast.c -lm)
 * Python: kdsplines/fast.py (ctypes). */
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* no contraction of a * b + c into fused multiply-adds (also requested by -ffp-contract=off, which gcc needs) */
#if defined(_MSC_VER)
#pragma fp_contract(off)
#elif defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#if defined(_MSC_VER)
#define KD_INLINE static __forceinline
#else
#define KD_INLINE static inline __attribute__((always_inline))
#endif

typedef struct {
    int N, kl, ku, info;   /* info: 0 ok, -1 invalid input, -2 not square, -3 out of memory, > 0 zero pivot */
    double t[5];           /* seconds: assembly, equilibration + factorization, solve, refinement, coefficients */
} kd_info;

#if defined(_WIN32)
#include <windows.h>
static double now(void) {
    LARGE_INTEGER c, f;
    QueryPerformanceCounter(&c);
    QueryPerformanceFrequency(&f);
    return (double)c.QuadPart / (double)f.QuadPart;
}
#else
#include <time.h>
static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}
#endif

/* double-double arithmetic (value hi + lo, |lo| <= ulp(hi) / 2) for the powers of the knot distances.  Products are
   exact by Veltkamp's splitting (Dekker's TwoProduct), so no fma and no long double are needed, and the result is
   the same on every platform. */
KD_INLINE void two_prod(double a, double b, double *p, double *e) {
    const double ca = 134217729.0 * a, cb = 134217729.0 * b;   /* 2^27 + 1 */
    const double ah = ca - (ca - a), al = a - ah, bh = cb - (cb - b), bl = b - bh;
    *p = a * b;
    *e = ((ah * bh - *p) + ah * bl + al * bh) + al * bl;
}

/* (hi, lo) *= (bh, bl), rounded to double-double */
KD_INLINE void dd_mul(double *hi, double *lo, double bh, double bl) {
    double p, e;
    two_prod(*hi, bh, &p, &e);
    e += *hi * bl + *lo * bh;
    *hi = p + e;
    *lo = e - (*hi - p);
}

static double pow2scale(double v) { /* power of two s with s * v in [0.5, 1) */
    int e;
    if (!(v > 0)) return 1.0;
    frexp(v, &e);
    return ldexp(1.0, -e);
}

/* ---------------------------------------------------------------------------------------------------------
 * Banded LU with partial pivoting (LAPACK band storage, column-major, ldab = 2 kl + ku + 1; A(i, j) is
 * ab[kl + ku + i - j + j * ldab]).  Same operations as dgbtf2.  Returns 0, or j + 1 for a zero pivot.
 * gbtf2_impl, gbtf2 and gbtrs are translated from the LAPACK routines DGBTF2 and DGBTRS; LAPACK's copyright notice
 * and license are in LICENSE-LAPACK. */
KD_INLINE int gbtf2_impl(int N, const int kl, int ku, double *ab, int ldab, int *ipiv) {
    const int kv = ku + kl;
    int info = 0, ju = 0;
    for (int j = 0; j < N; ++j) {
        double *cj = ab + (size_t)j * ldab + kv; /* cj[i] = A(j + i, j) */
        const int km = kl < N - 1 - j ? kl : N - 1 - j;
        int jp = 0;
        double amax = fabs(cj[0]);
        for (int i = 1; i <= km; ++i)
            if (fabs(cj[i]) > amax) { amax = fabs(cj[i]); jp = i; }
        ipiv[j] = j + jp;
        if (cj[jp] == 0.0) {
            if (!info) info = j + 1;
            continue;
        }
        const int jmax = j + ku + jp < N - 1 ? j + ku + jp : N - 1;
        if (jmax > ju) ju = jmax;
        if (jp != 0) /* swap rows j and j + jp in columns j .. ju */
            for (int c = j; c <= ju; ++c) {
                double *col = ab + (size_t)c * ldab + kv - c;
                const double t = col[j];
                col[j] = col[j + jp];
                col[j + jp] = t;
            }
        if (km > 0) {
            const double rp = 1.0 / cj[0];
            for (int i = 1; i <= km; ++i) cj[i] *= rp;
            if (km == kl) /* all columns but the last kl: constant trip count kl */
                for (int c = j + 1; c <= ju; ++c) {
                    double *col = ab + (size_t)c * ldab + kv - c + j; /* col[i] = A(j + i, c) */
                    const double u = col[0];
                    if (u != 0.0)
                        for (int i = 1; i <= kl; ++i) col[i] -= cj[i] * u;
                }
            else
                for (int c = j + 1; c <= ju; ++c) {
                    double *col = ab + (size_t)c * ldab + kv - c + j;
                    const double u = col[0];
                    if (u != 0.0)
                        for (int i = 1; i <= km; ++i) col[i] -= cj[i] * u;
                }
        }
    }
    return info;
}

/* specializations for the lower bandwidths of degrees up to 63 (kl = m + 1 or m + 2): constant kl lets the compiler
   unroll and vectorize the inner loops of length kl */
#define KD_CASE(K) case K: return gbtf2_impl(N, K, ku, ab, ldab, ipiv);
static int gbtf2(int N, int kl, int ku, double *ab, int ldab, int *ipiv) {
    switch (kl) {
        KD_CASE(1) KD_CASE(2) KD_CASE(3) KD_CASE(4) KD_CASE(5) KD_CASE(6) KD_CASE(7) KD_CASE(8) KD_CASE(9)
        KD_CASE(10) KD_CASE(11) KD_CASE(12) KD_CASE(13) KD_CASE(14) KD_CASE(15) KD_CASE(16) KD_CASE(17)
        default: return gbtf2_impl(N, kl, ku, ab, ldab, ipiv);
    }
}
#undef KD_CASE

static void gbtrs(int N, int kl, int ku, const double *ab, int ldab, const int *ipiv, double *b) {
    const int kv = ku + kl;
    for (int j = 0; j < N - 1; ++j) { /* L */
        const int lm = kl < N - 1 - j ? kl : N - 1 - j;
        const int l = ipiv[j];
        if (l != j) { const double t = b[l]; b[l] = b[j]; b[j] = t; }
        const double bj = b[j];
        const double *cj = ab + (size_t)j * ldab + kv;
        for (int i = 1; i <= lm; ++i) b[j + i] -= cj[i] * bj;
    }
    for (int j = N - 1; j >= 0; --j) { /* U, bandwidth kl + ku */
        const double *cj = ab + (size_t)j * ldab + kv - j; /* cj[i] = U(i, j) */
        b[j] /= cj[j];
        const double bj = b[j];
        const int lo = j - kv > 0 ? j - kv : 0;
        for (int i = lo; i < j; ++i) b[i] -= cj[i] * bj;
    }
}

/* ---------------------------------------------------------------------------------------------------------
 * Structure.  Local column c of a piece: knot side (0 left, 1 right) and even order 2 jc[c].  A row of the system
 * is the sum of one or two terms  sign * sum_c T[k][c] h_piece^(2 jc[c] - k) D(piece + side[c], jc[c]). */
typedef struct { int nz, c[64]; double t[64]; } nzrow; /* nonzeros of one table row (L = d + 1 <= 64) */

typedef struct { int row, piece, k; double sign; const nzrow *T; } term_t;

typedef struct {
    int n, nol, nor, mo;
    const int *oddL, *oddR;
    const nzrow *RPk, *RLk;
} rows_t;

/* the terms of row-block `blk`: 0 = left boundary rows, 1 .. n-2 = continuity at knot blk, n-1 = right boundary;
   returns the number of terms written to out (at most 2 * max(mo, nol, nor)) */
static int block_terms(const rows_t *S, int blk, term_t *out) {
    int t = 0;
    if (blk == 0) {
        for (int q = 0; q < S->nol; ++q) out[t++] = (term_t){q, 0, S->oddL[q], 1.0, &S->RLk[S->oddL[q]]};
    } else if (blk == S->n - 1) {
        const int r0 = S->nol + (S->n - 2) * S->mo;
        for (int q = 0; q < S->nor; ++q) out[t++] = (term_t){r0 + q, S->n - 2, S->oddR[q], 1.0, &S->RPk[S->oddR[q]]};
    } else {
        const int r0 = S->nol + (blk - 1) * S->mo;
        for (int q = 0; q < S->mo; ++q) {
            const int k = 2 * q + 1;
            out[t++] = (term_t){r0 + q, blk - 1, k, 1.0, &S->RPk[k]};
            out[t++] = (term_t){r0 + q, blk, k, -1.0, &S->RLk[k]};
        }
    }
    return t;
}

/* ---------------------------------------------------------------------------------------------------------
 * kd_fit_multi: B splines with the same knots x and boundary orders.
 *   Y[b * n + i]          data of spline b
 *   LV[b * nl + q]        S_b^(lord[q])(x_0) = LV;  RV[b * nr + q] at x_{n-1}; nl + nr = d - 1
 *   A[(b * (n - 1) + i) * (d + 1) + k]   coefficient of (x - x_i)^k of spline b on piece i
 * Tables (row-major (d + 1) x (d + 1)): R, RP (h^k s^(k) at the right end), RL (at the left end).
 * refine: number of iterative refinement steps (2 in the paper); equilibrate: 1 to scale rows and columns by powers
 * of two (as in the paper). */
int kd_fit_multi(int n, int d, const double *x, int B, const double *Y, int nl, const int *lord, const double *LV,
                 int nr, const int *rord, const double *RV, const double *R, const double *RP, const double *RL,
                 int refine, int equilibrate, double *A, kd_info *info) {
    double t0 = now();
    kd_info dummy;
    if (!info) info = &dummy;
    memset(info, 0, sizeof(*info));
    const int m = d / 2, mR = d % 2 ? m : m - 1, L = d + 1, m1 = m + 1, nh = 2 * d + 1, mo = d / 2;
    if (n < 2 || d < 1 || d > 63 || B < 1 || mR + 1 + m1 != L || nl < 0 || nr < 0 || nl > 63 || nr > 63) {
        info->info = -1;
        return -1;
    }
    for (int i = 0; i < n; ++i)
        if (!isfinite(x[i]) || (i > 0 && !(x[i] > x[i - 1]))) { info->info = -1; return -1; }
    for (size_t i = 0; i < (size_t)n * B; ++i)
        if (!isfinite(Y[i])) { info->info = -1; return -1; }

    int side[64], jc[64], oddL[64], oddR[64], qL[64], qR[64];
    term_t terms[128];
    nzrow *RPk = malloc(sizeof(nzrow) * L), *RLk = malloc(sizeof(nzrow) * L);
    int *var = malloc(sizeof(int) * n * m1), *src = malloc(sizeof(int) * n * m1);
    double *H = malloc(sizeof(double) * (size_t)(n - 1) * nh);
    double *ab = NULL, *au = NULL, *rhs = NULL, *r = NULL, *cs = NULL, *z = NULL, *res = NULL, *K = NULL, *D = NULL;
    int *ipiv = NULL;
    if (!RPk || !RLk || !var || !src || !H) { info->info = -3; goto done; }
    for (int c = 0; c < L; ++c) { side[c] = c <= m ? 0 : 1; jc[c] = c <= m ? c : c - m1; }
    for (int k = 0; k < L; ++k) {
        RPk[k].nz = RLk[k].nz = 0;
        for (int c = 0; c < L; ++c) {
            if (RP[k * L + c] != 0.0) { RPk[k].c[RPk[k].nz] = c; RPk[k].t[RPk[k].nz++] = RP[k * L + c]; }
            if (RL[k * L + c] != 0.0) { RLk[k].c[RLk[k].nz] = c; RLk[k].t[RLk[k].nz++] = RL[k * L + c]; }
        }
    }
    /* known values: src indexes K_b = [y_0 .. y_{n-1}, LV_b, RV_b, 0]; unknowns numbered knot-major */
    const int zero = n + nl + nr;
    for (int p = 0; p < n * m1; ++p) src[p] = -1;
    for (int p = 0; p < n; ++p) src[p * m1] = p;
    if (d % 2 == 0) src[(n - 1) * m1 + m] = zero;        /* D_{n-1,m} enters no piece */
    int nol = 0, nor = 0;
    for (int q = 0; q < nl; ++q) {
        if (lord[q] < 1 || lord[q] >= d) { info->info = -1; goto done; }
        if (lord[q] % 2 == 0) src[lord[q] / 2] = n + q;
        else { oddL[nol] = lord[q]; qL[nol++] = q; }
    }
    for (int q = 0; q < nr; ++q) {
        if (rord[q] < 1 || rord[q] >= d) { info->info = -1; goto done; }
        if (rord[q] % 2 == 0) src[(n - 1) * m1 + rord[q] / 2] = n + nl + q;
        else { oddR[nor] = rord[q]; qR[nor++] = q; }
    }
    int N = 0;
    for (int p = 0; p < n * m1; ++p) var[p] = src[p] < 0 ? N++ : -1;
    if (nol + (n - 2) * mo + nor != N) { info->info = -2; goto done; }
    info->N = N;
    const rows_t S = {n, nol, nor, mo, oddL, oddR, RPk, RLk};

    /* powers h^e, e = -d .. d, in double-double and rounded once: the correctly rounded h^e except in extremely
       rare ties.  1/h in double-double: ih + il with il = (1 - ih h) / h, where 1 - ih h is computed exactly. */
    for (int i = 0; i < n - 1; ++i) {
        double *Hi = H + (size_t)i * nh + d;
        const double h = x[i + 1] - x[i], ih = 1.0 / h;
        double p, e;
        two_prod(ih, h, &p, &e);
        const double il = ((1.0 - p) - e) / h;
        double ph = 1.0, pl = 0.0, qh = 1.0, ql = 0.0;
        Hi[0] = 1.0;
        for (int k = 1; k <= d; ++k) {
            dd_mul(&ph, &pl, h, 0.0);
            dd_mul(&qh, &ql, ih, il);
            Hi[k] = ph;
            Hi[-k] = qh;
        }
    }
    /* bandwidths: boundary blocks and the continuity blocks of knots 1, 2, n-3, n-2 (the others repeat knot 2) */
    int kl = 0, ku = 0;
    const int probe[6] = {0, 1, 2, n - 3, n - 2, n - 1};
    for (int s = 0; s < 6; ++s) {
        if (probe[s] < 0 || probe[s] > n - 1) continue;
        const int nt = block_terms(&S, probe[s], terms);
        for (int t = 0; t < nt; ++t)
            for (int q = 0; q < terms[t].T->nz; ++q) {
                const int c = terms[t].T->c[q], v = var[(terms[t].piece + side[c]) * m1 + jc[c]];
                if (v >= 0) {
                    if (terms[t].row - v > kl) kl = terms[t].row - v;
                    if (v - terms[t].row > ku) ku = v - terms[t].row;
                }
            }
    }
    const int kv = kl + ku, ldab = 2 * kl + ku + 1, ldu = kv + 1;
    info->kl = kl; info->ku = ku;
    au = calloc((size_t)ldu * N, sizeof(double));
    ab = malloc(sizeof(double) * (size_t)ldab * N);
    rhs = calloc((size_t)N * B, sizeof(double));
    K = malloc(sizeof(double) * (size_t)(zero + 1) * B);
    if (!au || !ab || !rhs || !K) { info->info = -3; goto done; }
    for (int b = 0; b < B; ++b) {                         /* known values of spline b */
        double *Kb = K + (size_t)b * (zero + 1);
        for (int i = 0; i < n; ++i) Kb[i] = Y[(size_t)b * n + i];
        for (int q = 0; q < nl; ++q) Kb[n + q] = LV[(size_t)b * nl + q];
        for (int q = 0; q < nr; ++q) Kb[n + nl + q] = RV[(size_t)b * nr + q];
        Kb[zero] = 0.0;
    }

    /* assembly of the unscaled band au (dgbmv layout, A(i, j) = au[ku + i - j + j * ldu]) and of the B
       right-hand sides; known values enter as -coef * value, in the row order of kdsplines.core.fit_kd */
    for (int blk = 0; blk < n; ++blk) {
        const int nt = block_terms(&S, blk, terms);
        for (int t = 0; t < nt; ++t) {
            const term_t *tm = &terms[t];
            const double *Hp = H + (size_t)tm->piece * nh + d;
            for (int q = 0; q < tm->T->nz; ++q) {
                const int c = tm->T->c[q], p = (tm->piece + side[c]) * m1 + jc[c], v = var[p];
                const double coef = tm->sign * tm->T->t[q] * Hp[2 * jc[c] - tm->k];
                if (v >= 0) au[ku + tm->row - v + (size_t)v * ldu] += coef;
                else
                    for (int b = 0; b < B; ++b)
                        rhs[(size_t)b * N + tm->row] += -coef * K[(size_t)b * (zero + 1) + src[p]];
            }
        }
    }
    for (int b = 0; b < B; ++b) {
        for (int q = 0; q < nol; ++q) rhs[(size_t)b * N + q] += LV[(size_t)b * nl + qL[q]];
        for (int q = 0; q < nor; ++q) rhs[(size_t)b * N + nol + (n - 2) * mo + q] += RV[(size_t)b * nr + qR[q]];
    }
    double t1 = now();

    /* equilibration: rows, then columns of the row-scaled matrix (powers of two); ab = diag(r) A diag(c) */
    r = calloc(N, sizeof(double)); cs = malloc(sizeof(double) * N); ipiv = malloc(sizeof(int) * N);
    z = malloc(sizeof(double) * (size_t)N * B); res = malloc(sizeof(double) * N);
    D = malloc(sizeof(double) * (size_t)n * m1);
    if (!r || !cs || !ipiv || !z || !res || !D) { info->info = -3; goto done; }
    for (int j = 0; j < N; ++j) {
        const double *col = au + (size_t)j * ldu + ku - j;
        const int lo = j - ku > 0 ? j - ku : 0, hi = j + kl < N - 1 ? j + kl : N - 1;
        for (int i = lo; i <= hi; ++i) if (fabs(col[i]) > r[i]) r[i] = fabs(col[i]);
    }
    for (int i = 0; i < N; ++i) r[i] = equilibrate ? pow2scale(r[i]) : 1.0;
    for (int j = 0; j < N; ++j) {
        const double *cu = au + (size_t)j * ldu;
        double mx = 0;
        for (int t = 0; t <= kv; ++t) {
            const int i = j + t - ku;
            if (i >= 0 && i < N && fabs(cu[t] * r[i]) > mx) mx = fabs(cu[t] * r[i]);
        }
        cs[j] = equilibrate ? pow2scale(mx) : 1.0;
    }
    for (int j = 0; j < N; ++j) {
        const double *cu = au + (size_t)j * ldu;
        double *col = ab + (size_t)j * ldab;
        for (int t = 0; t < kl; ++t) col[t] = 0.0;               /* room for the fill of pivoting */
        for (int t = 0; t <= kv; ++t) {
            const int i = j + t - ku;
            col[kl + t] = (i >= 0 && i < N) ? cu[t] * r[i] * cs[j] : 0.0;
        }
    }
    const int inf = gbtf2(N, kl, ku, ab, ldab, ipiv);
    double t2 = now();
    if (inf) { info->info = inf; goto done; }

#define KD_SOLVE(v)                                                                        \
    do {                                                                                   \
        for (int i = 0; i < N; ++i) (v)[i] *= r[i];                                        \
        gbtrs(N, kl, ku, ab, ldab, ipiv, (v));                                             \
        for (int i = 0; i < N; ++i) (v)[i] *= cs[i];                                       \
    } while (0)
    double tsolve = 0, tref = 0, tcoef = 0;
    for (int b = 0; b < B; ++b) {
        double ta = now();
        double *zb = z + (size_t)b * N;
        const double *rb = rhs + (size_t)b * N, *Kb = K + (size_t)b * (zero + 1);
        memcpy(zb, rb, sizeof(double) * N);
        KD_SOLVE(zb);
        double tb = now();
        for (int it = 0; it < refine; ++it) { /* residual with the unscaled matrix */
            memcpy(res, rb, sizeof(double) * N);
            for (int j = 0; j < N; ++j) {
                const double *col = au + (size_t)j * ldu + ku - j, zj = zb[j];
                const int lo = j - ku > 0 ? j - ku : 0, hi = j + kl < N - 1 ? j + kl : N - 1;
                for (int i = lo; i <= hi; ++i) res[i] -= col[i] * zj;
            }
            KD_SOLVE(res);
            for (int i = 0; i < N; ++i) zb[i] += res[i];
        }
        double tc = now();
        /* coefficients: a[i, k] = sum_c R[k, c] h_i^(2 jc[c] - k) D(i + side[c], jc[c]) */
        for (int p = 0; p < n * m1; ++p) D[p] = var[p] >= 0 ? zb[var[p]] : Kb[src[p]];
        double Dl[64];
        for (int i = 0; i < n - 1; ++i) {
            const double *Hi = H + (size_t)i * nh + d;
            for (int c = 0; c < L; ++c) Dl[c] = D[(i + side[c]) * m1 + jc[c]];
            double *ai = A + ((size_t)b * (n - 1) + i) * (d + 1);
            for (int k = 0; k <= d; ++k) { /* four partial sums, as in BLAS ddot (more accurate than one) */
                const double *Rk = R + (size_t)k * L;
                double acc[4] = {0, 0, 0, 0};
                for (int c = 0; c < L; ++c) acc[c & 3] += Rk[c] * (Dl[c] * Hi[2 * jc[c] - k]);
                ai[k] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
            }
        }
        double td = now();
        tsolve += tb - ta; tref += tc - tb; tcoef += td - tc;
    }
    info->t[0] = t1 - t0; info->t[1] = t2 - t1; info->t[2] = tsolve; info->t[3] = tref; info->t[4] = tcoef;
done:
    free(RPk); free(RLk); free(var); free(src); free(H); free(ab); free(au); free(rhs); free(r); free(cs);
    free(z); free(res); free(K); free(D); free(ipiv);
    return info->info;
}

/* one spline */
int kd_fit(int n, int d, const double *x, const double *y, int nl, const int *lord, const double *lval, int nr,
           const int *rord, const double *rval, const double *R, const double *RP, const double *RL, int refine,
           int equilibrate, double *a, kd_info *info) {
    return kd_fit_multi(n, d, x, 1, y, nl, lord, lval, nr, rord, rval, R, RP, RL, refine, equilibrate, a, info);
}

/* Evaluation of the k-th derivative of the local power form a[i, l] (shape (n-1) x (d+1), from kd_fit) at m points
 * xq by Horner's scheme, O(d) per point. Interval i is the last knot with x[i] <= xq, clamped to 0..n-2 (as
 * kdsplines.core.pp_eval). For sorted xq the interval is found by a walk from the previous one, otherwise by
 * bisection. Returns 0, or -1 for invalid input. */
int kd_eval(int n, int d, const double *x, const double *a, int m, const double *xq, int k, double *out) {
    if (n < 2 || d < 0 || k < 0 || m < 0) return -1;
    if (k > d) { for (int p = 0; p < m; ++p) out[p] = 0.0; return 0; }
    double f[65];                                    /* f[l] = l! / (l - k)! */
    if (d > 64) return -1;
    for (int l = k; l <= d; ++l) { double v = 1.0; for (int j = 0; j < k; ++j) v *= (double)(l - j); f[l] = v; }
    const int L = d + 1;
    int i = 0;
    for (int p = 0; p < m; ++p) {
        const double u = xq[p];
        if (!(u >= x[i] && (i == n - 2 || u < x[i + 1]))) {
            if (i < n - 2 && u >= x[i + 1] && (i + 2 > n - 2 || u < x[i + 2])) {
                ++i;                                 /* next interval: the usual case for sorted points */
            } else {                                 /* bisection: last index with x[idx] <= u */
                int lo = 0, hi = n - 1;
                if (u < x[0]) { i = 0; goto have; }
                while (hi - lo > 1) { int mid = (lo + hi) / 2; if (x[mid] <= u) lo = mid; else hi = mid; }
                i = lo > n - 2 ? n - 2 : lo;
            }
        }
    have:;
        const double *ai = a + (size_t)i * L;
        const double t = u - x[i];
        double v;
        if (k == 0) {
            v = ai[d];
            for (int l = d - 1; l >= 0; --l) v = v * t + ai[l];
        } else {
            v = ai[d] * f[d];
            for (int l = d - 1; l >= k; --l) v = v * t + ai[l] * f[l];
        }
        out[p] = v;
    }
    return 0;
}
