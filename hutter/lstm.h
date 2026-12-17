/* lstm.h: a byte-level LSTM predictor for ac3, the hungry part.
 *
 * One LSTM layer reads the bytes so far and gives a distribution over the next byte; ac3 turns it
 * into a probability for each bit (the bytes still consistent with the bits seen so far) and
 * feeds that to its mixers as one more input. Trained online, as it goes: truncated
 * backpropagation through the last LSTM_T bytes, then one Adam step. The decoder runs the same
 * arithmetic in the same order, so it makes the same predictions. Dot products use AVX2/FMA
 * intrinsics in a fixed order (deterministic on one machine; another CPU needs the same binary).
 * The design follows Byron Knoll's lstm-compress / cmix LSTM, written here from scratch.
 */
#include <immintrin.h>

#ifndef LSTM_H
#define LSTM_H 128 /* cells, a multiple of 8 */
#endif
#ifndef LSTM_T
#define LSTM_T 10 /* bytes per backpropagation window */
#endif
#ifndef LSTM_LR
#define LSTM_LR 0.002f
#endif
#ifndef LSTM_NX
#define LSTM_NX 256 /* input rows: the byte, plus any fused inputs */
#endif
#ifndef LSTM_K
#define LSTM_K 1 /* inputs active per step */
#endif
#define LH LSTM_H
#define LG (4 * LH)

static inline float dot8(const float *a, const float *b, int n) {
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    s0 = _mm256_fmadd_ps(_mm256_load_ps(a + i), _mm256_load_ps(b + i), s0);
    s1 = _mm256_fmadd_ps(_mm256_load_ps(a + i + 8), _mm256_load_ps(b + i + 8), s1);
  }
  for (; i < n; i += 8) s0 = _mm256_fmadd_ps(_mm256_load_ps(a + i), _mm256_load_ps(b + i), s0);
  s0 = _mm256_add_ps(s0, s1);
  __m128 lo = _mm256_castps256_ps128(s0), hi = _mm256_extractf128_ps(s0, 1);
  lo = _mm_add_ps(lo, hi);
  lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
  lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
  return _mm_cvtss_f32(lo);
}
static inline void axpy8(float *y, float a, const float *x, int n) {
  __m256 va = _mm256_set1_ps(a);
  for (int i = 0; i < n; i += 8)
    _mm256_store_ps(y + i, _mm256_fmadd_ps(va, _mm256_load_ps(x + i), _mm256_load_ps(y + i)));
}
static inline float sigm(float x) { return 1.f / (1.f + expf(-x)); }

typedef struct {
  float *Wx, *Wh, *b, *Wy, *by;      /* params: Wx[256][LG], Wh[LG][LH], b[LG], Wy[256][LH], by[256] */
  float *gWx, *gWh, *gb, *gWy, *gby; /* gradients */
  float *m, *v;                      /* Adam moments, one block over all params */
  size_t np;
  /* the window */
  int t, xin[LSTM_T][LSTM_K], tgt[LSTM_T]; int top; float topp;
  float *hp, *cp, *gi, *gf, *gg, *go, *cc, *tc, *hh, *pr; /* [LSTM_T][..] */
  float *h, *c;                                           /* current state */
  float cum[257];                                         /* cumulative next-byte probabilities */
  U64 steps;
} Lstm;

static float *lalloc(size_t n) {
  float *p = aligned_alloc(32, ((n * sizeof(float)) + 31) & ~(size_t)31);
  if (!p) die("out of memory (lstm)");
  memset(p, 0, n * sizeof(float));
  return p;
}

static void lstm_init(Lstm *L) {
  memset(L, 0, sizeof(*L));
  size_t nWx = (size_t)LSTM_NX * LG, nWh = (size_t)LG * LH, nb = LG, nWy = 256 * LH, nby = 256;
  L->np = nWx + nWh + nb + nWy + nby;
  float *all = lalloc(L->np), *g = lalloc(L->np);
  L->Wx = all; L->Wh = L->Wx + nWx; L->b = L->Wh + nWh; L->Wy = L->b + nb; L->by = L->Wy + nWy;
  L->gWx = g; L->gWh = L->gWx + nWx; L->gb = L->gWh + nWh; L->gWy = L->gb + nb; L->gby = L->gWy + nWy;
  L->m = lalloc(L->np); L->v = lalloc(L->np);
  /* deterministic init: a fixed LCG, uniform in +-1/sqrt(fan-in) */
  U32 s = 12345;
  float r1 = 1.f / sqrtf((float)LH);
  for (size_t i = 0; i < nWx + nWh; i++) {
    s = s * 1664525u + 1013904223u;
    all[i] = ((float)(s >> 8) / 16777216.f * 2.f - 1.f) * r1;
  }
  for (int j = 0; j < LH; j++) L->b[LH + j] = 1.f; /* forget gate starts open */
  for (size_t i = 0; i < nWy; i++) {
    s = s * 1664525u + 1013904223u;
    L->Wy[i] = ((float)(s >> 8) / 16777216.f * 2.f - 1.f) * r1;
  }
  L->hp = lalloc(LSTM_T * LH); L->cp = lalloc(LSTM_T * LH);
  L->gi = lalloc(LSTM_T * LH); L->gf = lalloc(LSTM_T * LH); L->gg = lalloc(LSTM_T * LH);
  L->go = lalloc(LSTM_T * LH); L->cc = lalloc(LSTM_T * LH); L->tc = lalloc(LSTM_T * LH);
  L->hh = lalloc(LSTM_T * LH); L->pr = lalloc(LSTM_T * 256);
  L->h = lalloc(LH); L->c = lalloc(LH);
  for (int i = 0; i <= 256; i++) L->cum[i] = i / 256.f;
}

/* one step: read byte x, predict the next byte into cum[] */
static void lstm_forward(Lstm *L, const int *ids) {
  int t = L->t;
  float *hp = L->hp + t * LH, *cp = L->cp + t * LH;
  memcpy(hp, L->h, LH * sizeof(float));
  memcpy(cp, L->c, LH * sizeof(float));
  static float wxs[LG] __attribute__((aligned(32)));
  memcpy(wxs, L->Wx + (size_t)ids[0] * LG, sizeof(wxs));
  L->xin[t][0] = ids[0];
  for (int k = 1; k < LSTM_K; k++) {
    L->xin[t][k] = ids[k];
    const float *r = L->Wx + (size_t)ids[k] * LG;
    for (int j = 0; j < LG; j++) wxs[j] += r[j];
  }
  float *wx = wxs;
  float *gi = L->gi + t * LH, *gf = L->gf + t * LH, *gg = L->gg + t * LH, *go = L->go + t * LH;
  float *cc = L->cc + t * LH, *tc = L->tc + t * LH, *hh = L->hh + t * LH;
  for (int j = 0; j < LH; j++) {
    float zi = wx[j] + L->b[j] + dot8(L->Wh + (size_t)j * LH, hp, LH);
    float zf = wx[LH + j] + L->b[LH + j] + dot8(L->Wh + (size_t)(LH + j) * LH, hp, LH);
    float zg = wx[2 * LH + j] + L->b[2 * LH + j] + dot8(L->Wh + (size_t)(2 * LH + j) * LH, hp, LH);
    float zo = wx[3 * LH + j] + L->b[3 * LH + j] + dot8(L->Wh + (size_t)(3 * LH + j) * LH, hp, LH);
    gi[j] = sigm(zi); gf[j] = sigm(zf); gg[j] = tanhf(zg); go[j] = sigm(zo);
    cc[j] = gf[j] * cp[j] + gi[j] * gg[j];
    if (cc[j] > 20.f) cc[j] = 20.f;
    if (cc[j] < -20.f) cc[j] = -20.f;
    tc[j] = tanhf(cc[j]);
    hh[j] = go[j] * tc[j];
  }
  memcpy(L->h, hh, LH * sizeof(float));
  memcpy(L->c, cc, LH * sizeof(float));
  float *pr = L->pr + t * 256, mx = -1e30f;
  for (int k = 0; k < 256; k++) {
    pr[k] = L->by[k] + dot8(L->Wy + (size_t)k * LH, hh, LH);
    if (pr[k] > mx) mx = pr[k];
  }
  float sum = 0;
  for (int k = 0; k < 256; k++) { pr[k] = expf(pr[k] - mx); sum += pr[k]; }
  float inv = 1.f / sum, acc = 0;
  L->cum[0] = 0;
  L->top = 0; L->topp = 0;
  for (int k = 0; k < 256; k++) {
    pr[k] *= inv; acc += pr[k]; L->cum[k + 1] = acc;
    if (pr[k] > L->topp) { L->topp = pr[k]; L->top = k; }
  }
}

/* the probability that the next bit is 1, given the bits of this byte so far (c0, 1-prefixed) */
static inline float lstm_pbit(Lstm *L, U32 c0, int bitpos) {
  int lo = (int)(c0 - (1u << bitpos)) << (8 - bitpos), w = 256 >> bitpos;
  float a = L->cum[lo], m = L->cum[lo + w / 2], e = L->cum[lo + w];
  float tot = e - a;
  if (tot < 1e-12f) return 0.5f;
  float p = (e - m) / tot;
  if (p < 1e-4f) p = 1e-4f;
  if (p > 1 - 1e-4f) p = 1 - 1e-4f;
  return p;
}

static void lstm_backward_update(Lstm *L) {
  int T = L->t;
  memset(L->gWx, 0, L->np * sizeof(float));
  static float dh[LH] __attribute__((aligned(32))), dc[LH] __attribute__((aligned(32)));
  static float dz[LG] __attribute__((aligned(32))), dhn[LH] __attribute__((aligned(32)));
  static float dl[256] __attribute__((aligned(32)));
  memset(dhn, 0, sizeof(dhn));
  memset(dc, 0, sizeof(dc));
  for (int t = T - 1; t >= 0; t--) {
    float *pr = L->pr + t * 256, *hh = L->hh + t * LH;
    for (int k = 0; k < 256; k++) dl[k] = pr[k];
    dl[L->tgt[t]] -= 1.f;
    memcpy(dh, dhn, sizeof(dh));
    for (int k = 0; k < 256; k++) {
      L->gby[k] += dl[k];
      axpy8(L->gWy + (size_t)k * LH, dl[k], hh, LH);
      axpy8(dh, dl[k], L->Wy + (size_t)k * LH, LH);
    }
    float *gi = L->gi + t * LH, *gf = L->gf + t * LH, *gg = L->gg + t * LH, *go = L->go + t * LH;
    float *tc = L->tc + t * LH, *cp = L->cp + t * LH, *hp = L->hp + t * LH;
    for (int j = 0; j < LH; j++) {
      float d_o = dh[j] * tc[j] * go[j] * (1 - go[j]);
      float dcj = dh[j] * go[j] * (1 - tc[j] * tc[j]) + dc[j];
      float d_i = dcj * gg[j] * gi[j] * (1 - gi[j]);
      float d_g = dcj * gi[j] * (1 - gg[j] * gg[j]);
      float d_f = dcj * cp[j] * gf[j] * (1 - gf[j]);
      dz[j] = d_i; dz[LH + j] = d_f; dz[2 * LH + j] = d_g; dz[3 * LH + j] = d_o;
      dc[j] = dcj * gf[j];
    }
    float *gwxs[LSTM_K];
    for (int k = 0; k < LSTM_K; k++) gwxs[k] = L->gWx + (size_t)L->xin[t][k] * LG;
    memset(dhn, 0, sizeof(dhn));
    for (int j = 0; j < LG; j++) {
      float d = dz[j];
      if (d > 1.f) d = 1.f;
      if (d < -1.f) d = -1.f;
      for (int k = 0; k < LSTM_K; k++) gwxs[k][j] += d;
      L->gb[j] += d;
      axpy8(L->gWh + (size_t)j * LH, d, hp, LH);
      axpy8(dhn, d, L->Wh + (size_t)j * LH, LH);
    }
  }
  /* Adam */
  L->steps++;
  const float b1 = 0.9f, b2 = 0.999f;
  float c1 = 1.f - powf(b1, (float)L->steps), c2 = 1.f - powf(b2, (float)L->steps);
  float lr = LSTM_LR * sqrtf(c2) / c1;
  float *p = L->Wx, *g = L->gWx, *m = L->m, *v = L->v;
  __m256 vb1 = _mm256_set1_ps(b1), vb1c = _mm256_set1_ps(1 - b1), vb2 = _mm256_set1_ps(b2),
         vb2c = _mm256_set1_ps(1 - b2), vlr = _mm256_set1_ps(lr), veps = _mm256_set1_ps(1e-6f);
  size_t n8 = L->np & ~(size_t)7;
  for (size_t i = 0; i < n8; i += 8) {
    __m256 gv = _mm256_load_ps(g + i);
    __m256 mv = _mm256_add_ps(_mm256_mul_ps(vb1, _mm256_load_ps(m + i)), _mm256_mul_ps(vb1c, gv));
    __m256 vv = _mm256_add_ps(_mm256_mul_ps(vb2, _mm256_load_ps(v + i)),
                              _mm256_mul_ps(vb2c, _mm256_mul_ps(gv, gv)));
    _mm256_store_ps(m + i, mv);
    _mm256_store_ps(v + i, vv);
    __m256 upd = _mm256_div_ps(_mm256_mul_ps(vlr, mv), _mm256_add_ps(_mm256_sqrt_ps(vv), veps));
    _mm256_store_ps(p + i, _mm256_sub_ps(_mm256_load_ps(p + i), upd));
  }
  for (size_t i = n8; i < L->np; i++) {
    m[i] = b1 * m[i] + (1 - b1) * g[i];
    v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
    p[i] -= lr * m[i] / (sqrtf(v[i]) + 1e-6f);
  }
}

/* after byte y is known: it is the target of the last step; read it as the next input */
static void lstm_byte(Lstm *L, int y, const int *ids) {
  L->tgt[L->t] = y;
  L->t++;
  if (L->t == LSTM_T) {
    lstm_backward_update(L);
    L->t = 0;
  }
  lstm_forward(L, ids);
}
