/* autocomplete-cm: a small context-mixing compressor for testing the keep-or-drop law under
 * Hutter Prize limits (one core, under 10 GB RAM). Written from scratch for this repo; the
 * coder and mixer follow the standard PAQ family design (Mahoney), not its code.
 *
 *   ac c [-m MEMBITS] [-s 0|1] [-k 0|1] [-u UPKEEP] in out    compress
 *   ac d in out                                               decompress
 *
 * Laws (both on by default, so "with law" vs "without law" is one flag):
 *   -s  keep-or-drop for memories. When two contexts want the same table slot, the one that has
 *       paid more (been seen more) keeps it, and every defence costs it one unit of upkeep. Off:
 *       the newcomer evicts a slot chosen by its hash, whatever that slot has earned.
 *   -k  keep-or-drop for whole models. Each model's marginal saving (code length with it minus
 *       code length without it, leave-one-out through the mixer) is measured on a sample of
 *       bits. A model whose saving over the last window is below UPKEEP bits per byte is
 *       dropped: no lookups, no updates, input 0. Dropped models get a probe window now and then.
 *       Every decision uses only past data, so the decoder makes the same decisions.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t U8;
typedef uint16_t U16;
typedef uint32_t U32;
typedef uint64_t U64;

/* ---- settings (written into the archive header) ---- */
static int MEMBITS = 22;     /* log2 buckets per hashed model; 32 bytes each */
static int LAW_SLOTS = 1;
static int LAW_MODELS = 1;
static float UPKEEP = 0.002f; /* bits per byte a model must save to be kept */

#define NH 6          /* hashed models: orders 1,2,3,4,6 and a word model */
#define NI (NH + 3)   /* + order 0, match, bias */
#define WINDOW (1u << 20)
#define SAMPLE 8      /* measure model pay on every 8th byte */
#ifndef LR0
#define LR0 0.01f
#endif
#ifndef LRMIN
#define LRMIN 0.002f
#endif

static void die(const char *m) { fprintf(stderr, "ac: %s\n", m); exit(1); }

static U32 fmix(U32 h) {
  h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; h ^= h >> 16;
  return h;
}

/* ---- logistic helpers, natural log-odds ---- */
static float stretch_t[4096];
static inline float squash(float x) {
  if (x > 15.f) x = 15.f;
  if (x < -15.f) x = -15.f;
  return 1.f / (1.f + expf(-x));
}
static inline float st12(int p12) { return stretch_t[p12]; }

/* ---- a probability node: high 12 bits probability of a 1, low 4 bits a count ---- */
static int rate_t[16];
static inline void node_update(U16 *v, int y, int limit) {
  int p = *v >> 4, n = *v & 15;
  int target = y ? 4095 : 0;
  p += ((target - p) * rate_t[n]) >> 16;
  if (p < 1) p = 1;
  if (p > 4095) p = 4095;
  if (n < limit) n++;
  *v = (U16)((p << 4) | n);
}
#define NODE_INIT ((U16)(2048 << 4))

/* ---- hashed tables: a bucket holds one nibble's binary tree (15 nodes) ---- */
typedef struct { U8 chk, pri; U16 p[15]; } Bucket;
static Bucket *T[NH];
static U32 TMASK;

static Bucket *find(int m, U32 h) {
  U32 idx = (h >> 8) & TMASK;
  U8 chk = (U8)(h & 255);
  Bucket *b0 = &T[m][idx], *b1 = &T[m][idx ^ 1];
  if (b0->chk == chk) return b0;
  if (b1->chk == chk) return b1;
  Bucket *r;
  if (LAW_SLOTS) {
    /* keep the memory that has paid more; the survivor pays one unit of upkeep */
    if (b0->pri <= b1->pri) { r = b0; if (b1->pri) b1->pri--; }
    else { r = b1; if (b0->pri) b0->pri--; }
  } else {
    r = (h >> 31) ? b1 : b0;
  }
  r->chk = chk;
  r->pri = 0;
  for (int i = 0; i < 15; i++) r->p[i] = NODE_INIT;
  return r;
}

/* ---- adaptive probability map (secondary estimation) ---- */
typedef struct { U16 *t; int n; int idx; } APM;
static void apm_init(APM *a, int n) {
  a->n = n;
  a->t = malloc(sizeof(U16) * n * 33);
  if (!a->t) die("out of memory");
  for (int i = 0; i < n; i++)
    for (int j = 0; j < 33; j++) {
      float x = (j - 16) / 2.f;
      a->t[i * 33 + j] = (U16)(squash(x) * 65535.f);
    }
}
static float apm_p(APM *a, float pr, int cx) {
  float s = logf(pr / (1.f - pr));
  if (s > 7.999f) s = 7.999f;
  if (s < -7.999f) s = -7.999f;
  float pos = (s + 8.f) * 2.f;
  int lo = (int)pos;
  float w = pos - lo;
  a->idx = cx * 33 + lo + (w > 0.5f);
  return ((1.f - w) * a->t[cx * 33 + lo] + w * a->t[cx * 33 + lo + 1]) / 65536.f;
}
static void apm_update(APM *a, int y) {
  int g = (y << 16) + (y << 5) - y - y;
  a->t[a->idx] += (g - a->t[a->idx]) >> 6;
}

/* ---- the predictor ---- */
typedef struct {
  /* history */
  U8 *buf; U64 pos; U64 bufmask;
  U32 c0, c4, c8; int bitpos;
  U32 word, pword;
  /* context hashes per byte, buckets per nibble */
  U32 h[NH];
  Bucket *B[NH];
  int tnode;
  U16 o0[256];
  /* match model */
  U32 *mt; U32 mtmask; U64 mptr; int mlen; int mbyte_ok;
  U16 msm[64 * 2];
  int midx;
  /* mixer */
  float x[NI];
  float *wA, *wB; int ctxA, ctxB;
  float dA, dB, pA, pB, pm;
  APM a1, a2; float pfinal;
  /* keep-or-drop of models */
  int active[NI];
  double pay[NI];
  U64 nsampled;
  U32 windows;
  U64 dropped_bytes[NI];
  float lr;
} Pred;

static void pred_init(Pred *P, U64 total) {
  memset(P, 0, sizeof(*P));
  for (int i = 1; i < 4096; i++) stretch_t[i] = logf(i / (4096.f - i));
  stretch_t[0] = stretch_t[1];
  for (int n = 0; n < 16; n++) rate_t[n] = (int)(65536.0 / (n + 1.5));
  TMASK = (1u << MEMBITS) - 1;
  for (int m = 0; m < NH; m++) {
    T[m] = malloc(sizeof(Bucket) << MEMBITS);
    if (!T[m]) die("out of memory (tables)");
    for (U32 i = 0; i <= TMASK; i++) {
      T[m][i].chk = 0; T[m][i].pri = 0;
      for (int j = 0; j < 15; j++) T[m][i].p[j] = NODE_INIT;
    }
  }
  U64 bs = 1;
  while (bs < total && bs < (1ull << 30)) bs <<= 1;
  if (bs < 16) bs = 16;
  P->buf = calloc(bs, 1);
  P->bufmask = bs - 1;
  P->mtmask = (1u << (MEMBITS)) - 1;
  P->mt = calloc((size_t)P->mtmask + 1, sizeof(U32));
  if (!P->buf || !P->mt) die("out of memory (history)");
  for (int i = 0; i < 256; i++) P->o0[i] = NODE_INIT;
  for (int i = 0; i < 128; i++) P->msm[i] = NODE_INIT;
  P->wA = malloc(sizeof(float) * NI * 256);
  P->wB = malloc(sizeof(float) * NI * 1024);
  for (int i = 0; i < NI * 256; i++) P->wA[i] = 0.3f;
  for (int i = 0; i < NI * 1024; i++) P->wB[i] = 0.3f;
  apm_init(&P->a1, 256);
  apm_init(&P->a2, 65536);
  for (int i = 0; i < NI; i++) P->active[i] = 1;
  P->c0 = 1;
  P->lr = LR0;
  P->tnode = 1;
}

static void new_nibble(Pred *P) {
  U32 nib = P->bitpos == 0 ? 0 : (P->c0 | 0x100);
  for (int m = 0; m < NH; m++) {
    if (!P->active[m]) { P->B[m] = NULL; continue; }
    P->B[m] = find(m, fmix(P->h[m] + nib * 0x2f0b4ff3u));
    if (P->bitpos == 0 && P->B[m]->pri < 255) P->B[m]->pri++;
  }
  P->tnode = 1;
}

static void new_byte(Pred *P, int c) {
  P->buf[P->pos & P->bufmask] = (U8)c;
  P->pos++;
  P->c8 = (P->c8 << 8) | (P->c4 >> 24);
  P->c4 = (P->c4 << 8) | (U32)c;
  int lc = (c >= 'A' && c <= 'Z') ? c + 32 : c;
  if ((lc >= 'a' && lc <= 'z') || c >= 128) P->word = (P->word + (U32)lc + 1) * 0x3d4d51cbu;
  else if (P->word) { P->pword = P->word; P->word = 0; }
  U32 c4 = P->c4;
  P->h[0] = (c4 & 0xff) * 0x01000193u + 0x100;
  P->h[1] = fmix((c4 & 0xffff) + 0x2000000u);
  P->h[2] = fmix((c4 & 0xffffff) + 0x3000000u) * 3;
  P->h[3] = fmix(c4 ^ 0x4abcdef1u) * 5;
  P->h[4] = fmix(c4 + fmix((P->c8 & 0xffff) + 0x6000000u)) * 7;
  P->h[5] = fmix(P->word + fmix(P->pword + 0x7000000u) + (P->word ? 0 : (c4 & 0xff) << 3)) * 11;

  /* match model */
  if (P->mlen > 0 && P->buf[P->mptr & P->bufmask] == (U8)c) {
    P->mlen++;
    P->mptr++;
    if (P->mlen > 65535) P->mlen = 65535;
  } else {
    P->mlen = 0;
  }
  if (P->pos >= 6) {
    U32 hh = fmix(c4 * 0x9E3779B1u + (P->c8 & 0xffff)) & P->mtmask;
    if (P->mlen == 0) {
      U64 cand = P->mt[hh];
      if (cand > 0 && cand < P->pos) {
        int len = 0;
        while (len < 32 && cand > (U64)len &&
               P->buf[(cand - 1 - len) & P->bufmask] == P->buf[(P->pos - 1 - len) & P->bufmask])
          len++;
        if (len >= 6) { P->mlen = len; P->mptr = cand; }
      }
    }
    P->mt[hh] = (U32)P->pos;
  }
  P->mbyte_ok = P->mlen > 0;
  P->bitpos = 0;
  P->c0 = 1;
  new_nibble(P);
}

static int mlen_bucket(int l) { return l == 0 ? 0 : l < 16 ? 1 : l < 32 ? 2 : 3; }

static float predict(Pred *P) {
  float *x = P->x;
  int node = P->tnode - 1;
  for (int m = 0; m < NH; m++) x[m] = P->B[m] ? st12(P->B[m]->p[node] >> 4) : 0.f;
  U32 c1 = P->c4 & 0xff;
  x[NH] = P->active[NH] ? st12(P->o0[P->c0] >> 4) : 0.f;
  /* match: expected bit, if the predicted byte still agrees with the bits so far */
  int ml = 0;
  P->midx = -1;
  if (P->active[NH + 1] && P->mbyte_ok) {
    int pb = P->buf[P->mptr & P->bufmask] | 0x100;
    if ((pb >> (8 - P->bitpos)) == (int)P->c0) {
      int ebit = (pb >> (7 - P->bitpos)) & 1;
      ml = P->mlen;
      int lb = ml > 63 ? 63 : ml;
      P->midx = lb * 2 + ebit;
      x[NH + 1] = st12(P->msm[P->midx] >> 4);
    } else {
      P->mbyte_ok = 0;
      x[NH + 1] = 0.f;
    }
  } else {
    x[NH + 1] = 0.f;
  }
  x[NH + 2] = 0.25f;

  P->ctxA = P->c0;
  P->ctxB = (mlen_bucket(ml) << 8) | c1;
  float *wa = P->wA + P->ctxA * NI, *wb = P->wB + P->ctxB * NI;
  float dA = 0, dB = 0;
  for (int i = 0; i < NI; i++) { dA += wa[i] * x[i]; dB += wb[i] * x[i]; }
  P->dA = dA; P->dB = dB;
  P->pA = squash(dA);
  P->pB = squash(dB);
  P->pm = squash((dA + dB) * 0.5f);
  float pm = P->pm;
  if (pm < 1e-6f) pm = 1e-6f;
  if (pm > 1 - 1e-6f) pm = 1 - 1e-6f;
  float p1 = apm_p(&P->a1, pm, P->c0);
  float p2 = apm_p(&P->a2, pm, (P->c0 | (c1 << 8)) & 0xffff);
  float p = (2 * pm + p1 + p2) * 0.25f;
  P->pfinal = p;
  return p;
}

static inline double codelen(float p, int y) { return -log2(y ? p : 1.0f - p); }

static void update(Pred *P, int y) {
  /* keep-or-drop: leave-one-out pay of each model, on a sample of bytes */
  if (LAW_MODELS && (P->pos % SAMPLE) == 0) {
    float *wa = P->wA + P->ctxA * NI;
    double base = codelen(P->pA, y);
    for (int i = 0; i < NI - 1; i++) {
      if (!P->active[i]) continue;
      float pw = squash(P->dA - wa[i] * P->x[i]);
      P->pay[i] += codelen(pw, y) - base;
    }
  }
  /* mixers */
  float eA = (float)y - P->pA, eB = (float)y - P->pB;
  float *wa = P->wA + P->ctxA * NI, *wb = P->wB + P->ctxB * NI;
  float la = P->lr * eA, lb = P->lr * eB;
  for (int i = 0; i < NI; i++) { wa[i] += la * P->x[i]; wb[i] += lb * P->x[i]; }
  apm_update(&P->a1, y);
  apm_update(&P->a2, y);
  /* models */
  int node = P->tnode - 1;
  for (int m = 0; m < NH; m++)
    if (P->B[m]) node_update(&P->B[m]->p[node], y, m < 2 ? 14 : 15);
  if (P->active[NH]) node_update(&P->o0[P->c0], y, 15);
  if (P->midx >= 0) node_update(&P->msm[P->midx], y, 15);

  P->c0 = (P->c0 << 1) | (U32)y;
  P->tnode = P->tnode * 2 + y;
  P->bitpos++;
  if (P->bitpos == 4) new_nibble(P);
}

/* called once per byte, after the byte is complete and before new_byte */
static void window_check(Pred *P) {
  if (P->pos % SAMPLE == 0) P->nsampled++;
  for (int i = 0; i < NI - 1; i++)
    if (!P->active[i]) P->dropped_bytes[i]++;
  if (!LAW_MODELS || (P->pos + 1) % WINDOW != 0) return;
  P->windows++;
  for (int i = 0; i < NI - 1; i++) {
    if (P->active[i]) {
      double per_byte = P->nsampled ? P->pay[i] / (double)P->nsampled : 0;
      if (per_byte < UPKEEP) P->active[i] = 0;
    } else if (P->windows % 8 == 0) {
      P->active[i] = 1; /* probe: try it again for one window */
    }
    P->pay[i] = 0;
  }
  P->nsampled = 0;
  /* slow the mixer down as it settles */
  if (P->lr > LRMIN) P->lr *= 0.9f;
}

/* ---- arithmetic coder (carry-less, 32-bit) ---- */
typedef struct { U32 x1, x2, x; FILE *f; } Coder;
static inline U32 p16(float p) {
  int q = (int)(p * 65536.f);
  if (q < 1) q = 1;
  if (q > 65535) q = 65535;
  return (U32)q;
}
static inline void enc_bit(Coder *c, int y, float p) {
  U32 xmid = c->x1 + (U32)(((U64)(c->x2 - c->x1) * p16(p)) >> 16);
  if (y) c->x2 = xmid; else c->x1 = xmid + 1;
  while (((c->x1 ^ c->x2) & 0xff000000u) == 0) {
    putc(c->x2 >> 24, c->f);
    c->x1 <<= 8;
    c->x2 = (c->x2 << 8) | 255;
  }
}
static inline int dec_bit(Coder *c, float p) {
  U32 xmid = c->x1 + (U32)(((U64)(c->x2 - c->x1) * p16(p)) >> 16);
  int y = c->x <= xmid;
  if (y) c->x2 = xmid; else c->x1 = xmid + 1;
  while (((c->x1 ^ c->x2) & 0xff000000u) == 0) {
    c->x1 <<= 8;
    c->x2 = (c->x2 << 8) | 255;
    int ch = getc(c->f);
    c->x = (c->x << 8) | (U32)(ch == EOF ? 0 : ch);
  }
  return y;
}

static void report(Pred *P) {
  const char *names[NI - 1] = {"o1", "o2", "o3", "o4", "o6", "word", "o0", "match"};
  fprintf(stderr, "ac: model\tbytes dropped\n");
  for (int i = 0; i < NI - 1; i++)
    fprintf(stderr, "ac: %s\t%llu\n", names[i], (unsigned long long)P->dropped_bytes[i]);
}

int main(int argc, char **argv) {
  if (argc < 4) die("usage: ac c|d [-m bits] [-s 0|1] [-k 0|1] [-u upkeep] in out");
  int compress = argv[1][0] == 'c';
  int a = 2;
  while (a < argc - 2) {
    if (!strcmp(argv[a], "-m")) MEMBITS = atoi(argv[a + 1]);
    else if (!strcmp(argv[a], "-s")) LAW_SLOTS = atoi(argv[a + 1]);
    else if (!strcmp(argv[a], "-k")) LAW_MODELS = atoi(argv[a + 1]);
    else if (!strcmp(argv[a], "-u")) UPKEEP = (float)atof(argv[a + 1]);
    else die("unknown option");
    a += 2;
  }
  FILE *in = fopen(argv[argc - 2], "rb"), *out = fopen(argv[argc - 1], "wb");
  if (!in || !out) die("cannot open files");
  static Pred P;
  if (compress) {
    fseek(in, 0, SEEK_END);
    U64 n = (U64)ftell(in);
    fseek(in, 0, SEEK_SET);
    U8 hdr[16];
    for (int i = 0; i < 8; i++) hdr[i] = (U8)(n >> (8 * i));
    hdr[8] = (U8)MEMBITS; hdr[9] = (U8)LAW_SLOTS; hdr[10] = (U8)LAW_MODELS;
    memcpy(hdr + 11, &UPKEEP, 4);
    fwrite(hdr, 1, 15, out);
    if (MEMBITS < 10 || MEMBITS > 28) die("bad -m");
    pred_init(&P, n);
    new_byte(&P, 0); P.pos = 0; /* prime buckets; position 0 */
    Coder c = {0, 0xffffffffu, 0, out};
    for (U64 i = 0; i < n; i++) {
      int ch = getc(in);
      for (int b = 7; b >= 0; b--) {
        int y = (ch >> b) & 1;
        enc_bit(&c, y, predict(&P));
        update(&P, y);
      }
      window_check(&P);
      new_byte(&P, ch);
      if ((i + 1) % 10000000 == 0)
        fprintf(stderr, "ac: progress %llu %ld\n", (unsigned long long)(i + 1), ftell(out));
    }
    for (int i = 0; i < 4; i++) { putc(c.x1 >> 24, out); c.x1 <<= 8; }
    report(&P);
  } else {
    U8 hdr[16];
    if (fread(hdr, 1, 15, in) != 15) die("bad archive");
    U64 n = 0;
    for (int i = 0; i < 8; i++) n |= (U64)hdr[i] << (8 * i);
    MEMBITS = hdr[8]; LAW_SLOTS = hdr[9]; LAW_MODELS = hdr[10];
    memcpy(&UPKEEP, hdr + 11, 4);
    pred_init(&P, n);
    new_byte(&P, 0); P.pos = 0;
    Coder c = {0, 0xffffffffu, 0, in};
    for (int i = 0; i < 4; i++) { int ch = getc(in); c.x = (c.x << 8) | (U32)(ch == EOF ? 0 : ch); }
    for (U64 i = 0; i < n; i++) {
      int ch = 0;
      for (int b = 0; b < 8; b++) {
        int y = dec_bit(&c, predict(&P));
        update(&P, y);
        ch = (ch << 1) | y;
      }
      putc(ch, out);
      window_check(&P);
      new_byte(&P, ch);
    }
  }
  fclose(out);
  return 0;
}
