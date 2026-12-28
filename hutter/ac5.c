#define LSTM
#define FUSE1
#define FUSE2
#define XS 15
#define LSTM_H 256
/* ac2, the deep end as a compressor: many memory pools, each kept by what it pays.
 *
 * Built on ac.c (same coder, nodes and APMs). What changes, each one a piece of the deep end:
 *
 *  Many pools.   NM context models, each its own hashed pool: orders 1-8, 12, 16, 24, three
 *                word contexts, two sparse contexts, a column context and a wiki-markup context.
 *  Kept by pay.  A slot set holds WAYS buckets. A newcomer evicts the dullest of the set: the
 *                bucket that has paid least. -s 1: pay = visits (ac.c's rule). -s 2: pay = bits
 *                it saved against a coin flip on the bits it predicted (what it actually earned),
 *                so a context seen often but predicting nothing loses its slot.
 *                Every defence costs the survivors upkeep.
 *  Self-model.   The compressor predicts its own surprise: a fast and a slow running average of
 *                its own code length. Their level (how surprised) and their difference (learning
 *                progress, the deep end's fun) pick mixer weights and a final correction table.
 *  Deep mixing.  Several mixers, each selected by a different context, mixed by a final mixer.
 *
 *   ac2 c [-m MEMBITS] [-s 0|1|2] in out
 *   ac2 d in out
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

static int MEMBITS = 22; /* log2 buckets per pool; 32 bytes each */
static int LAW_SLOTS = 2;

#ifndef NOSTREAM
#define STREAM
#endif
#ifndef NOMORE
#define MORE
#endif
#ifndef XS
#define XS 0 /* cross-stream pools: 1 title, 2 section heading, 4 template/link name, 8 stream type */
#endif
#define XS_N ((XS & 1) + ((XS >> 1) & 1) + ((XS >> 2) & 1) + ((XS >> 3) & 1))
#ifdef MORE
#ifdef CATS
#define NM0 27            /* + two class pools: categories that nucleate online */
#else
#define NM0 25            /* hashed pools, with indirect, skip and sparse contexts */
#endif
#else
#define NM0 19            /* hashed pools */
#endif
#define NM (NM0 + XS_N)
#ifdef TREE
#define NT 6
#define TK 48
#define TSTEPS 96
static const int TG[5] = {4, 6, 8, 12, 16};
#else
#define NT 0
#endif
#ifdef LSTM
#define NIN (2 * NM + 6 + NT) /* two inputs per pool + order 0 + two match + bias + lstm (2) */
#define TBASE (2 * NM + 6)
#else
#define NIN (2 * NM + 4 + NT) /* two inputs per pool + order 0 + two match + bias */
#define TBASE (2 * NM + 4)
#endif
#ifndef LK
#define LK 8   /* learned stream types: at most this many */
#endif
#ifndef LRATE
#define LRATE 32.f
#endif
#ifndef LTAU
#define LTAU 0.f /* >0: a new type nucleates when the nearest one is further than this */
#endif
#define NMIX 6           /* first-layer mixers */
#ifndef WAYS
#define WAYS 4
#endif
#ifndef LR0
#define LR0 0.008f
#endif
#ifndef LRMIN
#define LRMIN 0.0015f
#endif
#ifndef LR2
#define LR2 0.002f
#endif

#ifdef CATS
#ifndef KC
#define KC 64
#endif
#define FD 128
#define NSLOT 65536
#ifndef NMIN
#define NMIN 8
#endif
#define VBITS 21
#ifndef CEB
#define CEB 21
#endif
#define CLUSTER_EVERY (1u << CEB)
#endif
static void die(const char *m) { fprintf(stderr, "ac2: %s\n", m); exit(1); }

static U32 fmix(U32 h) {
  h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; h ^= h >> 16;
  return h;
}

static float stretch_t[4096];
static float bits_t[4096]; /* -log2(p/4096) */
static inline float squash(float x) {
  if (x > 15.f) x = 15.f;
  if (x < -15.f) x = -15.f;
  return 1.f / (1.f + expf(-x));
}
static inline float st12(int p12) { return stretch_t[p12]; }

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

#ifdef LSTM
#ifdef FUSE1
#define LSTM_NX 553
#define LSTM_K 4
#endif
#include "lstm.h"
#endif
typedef struct { U8 chk, pri; U16 p[15]; } Bucket;
static Bucket *T[NM];
static U32 TMASK;

static Bucket *find(int m, U32 h) {
  U32 idx = (h >> 8) & TMASK & ~(U32)(WAYS - 1);
  U8 chk = (U8)(h & 255);
  if (chk == 0) chk = 1;
  Bucket *s = &T[m][idx];
  for (int i = 0; i < WAYS; i++)
    if (s[i].chk == chk) return &s[i];
  Bucket *r;
  if (LAW_SLOTS) {
    /* the newcomer takes the slot of the dullest; the others pay one unit of upkeep */
    r = &s[0];
    for (int i = 1; i < WAYS; i++)
      if (s[i].pri < r->pri) r = &s[i];
    for (int i = 0; i < WAYS; i++)
      if (&s[i] != r && s[i].pri) s[i].pri--;
  } else {
    r = &s[(h >> 30) & (WAYS - 1)];
  }
#ifndef GRACE
#define GRACE 6
#endif
  r->chk = chk;
  r->pri = GRACE;
  for (int i = 0; i < 15; i++) r->p[i] = NODE_INIT;
  return r;
}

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
static void apm_update(APM *a, int y, int rate) {
  int g = (y << 16) + (y << 5) - y - y;
  a->t[a->idx] += (g - a->t[a->idx]) >> rate;
}

typedef struct {
  U8 *buf; U64 pos; U64 bufmask;
  U32 c0, c4, c8; int bitpos;
  U32 word, pword, ppword;
  U32 col, linestart, prevline, above; /* column model */
  U32 markup;                /* last markup opener and the text since */
  int stype, intag, lnk, tpl, ent, linehead; /* stream type */
#ifdef LSTYPE
  float agree[NM]; float cen[LK][NM]; int ncen; U32 cenn[LK];
#endif
  U32 titleh, headh, lineh, nameh; int intitle, inname; /* cross-stream features */
  U16 *ind1, *ind2;          /* indirect: the bytes that followed this context last time */
  float cf[NM], cs[NM];      /* per pool: fast and slow running loss */
  int active[NM]; double pay[NM]; U64 nsamp; U32 windows; U64 dropped[NM];
  U32 h[NM];
  Bucket *B[NM];
  float save[NM]; /* bits this nibble's bucket saved so far */
  int tnode;
  U16 o0[256];
  /* match models: a short one (min 6) and a long one (min 24) */
  U32 *mt, *mt2; U32 mtmask;
  U64 mptr[2]; int mlen[2]; int mok[2];
  U16 msm[2][64 * 2];
  int midx[2];
  /* mixers */
  float x[NIN];
  float *w1[NMIX]; int nsel[NMIX]; int sel[NMIX];
  float d1[NMIX], p1[NMIX], x2[NMIX + 1];
  float *w2; int sel2; float d2, p2;
  APM a1, a2, a3, a4; float pfinal;
  /* self-model: its own surprise */
  float s_fast, s_slow, bytebits;
  int sbucket;
  float lr;
  U16 *am; int amidx[NM];
#ifdef TREE
  U32 *thead, *tprev; U32 tmask;
  int tn; U8 tnext[TK]; U8 tlen[TK]; U32 tage[TK];
  U16 tsmG[5 * 7 * 17]; U16 tsmR[16 * 6 * 2];
  int tidx[NT];
#endif
#ifdef CATS
  U32 *vkey, *vcnt; int32_t *vslot; U8 *vcls;
  U16 *feat; int nslot;
  float cent[KC * FD];
  double clspay[KC + 1]; U8 clsoff[KC + 1]; U32 periods;
  int cpw, cppw; U32 lastword; int lastslot;
#endif
#ifdef LSTM
  Lstm L; int lstarted; int lsel;
#endif
} Pred;

static void pred_init(Pred *P, U64 total) {
  memset(P, 0, sizeof(*P));
  for (int i = 1; i < 4096; i++) {
    stretch_t[i] = logf(i / (4096.f - i));
    bits_t[i] = -log2f(i / 4096.f);
  }
  stretch_t[0] = stretch_t[1];
  bits_t[0] = bits_t[1];
#ifndef RATEMODE
#define RATEMODE 0
#endif
  {
    static const float slow_n[16] = {0, 1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 32, 42, 60};
    for (int n = 0; n < 16; n++)
      rate_t[n] = (int)(65536.0 / ((RATEMODE ? slow_n[n] : n) + 1.5));
  }
  TMASK = (1u << MEMBITS) - 1;
  for (int m = 0; m < NM; m++) {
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
  P->mtmask = (1u << MEMBITS) - 1;
  P->mt = calloc((size_t)P->mtmask + 1, sizeof(U32));
  P->mt2 = calloc((size_t)P->mtmask + 1, sizeof(U32));
  if (!P->buf || !P->mt || !P->mt2) die("out of memory (history)");
  for (int i = 0; i < 256; i++) P->o0[i] = NODE_INIT;
  for (int k = 0; k < 2; k++)
    for (int i = 0; i < 128; i++) P->msm[k][i] = NODE_INIT;
  int ns[NMIX] = {256 * 16, 256 * 4, 2048, 256 * 32, 8 * 64, 4096};
  for (int k = 0; k < NMIX; k++) {
    P->nsel[k] = ns[k];
    P->w1[k] = malloc(sizeof(float) * NIN * ns[k]);
    for (int i = 0; i < NIN * ns[k]; i++) P->w1[k][i] = 0.15f;
  }
  P->w2 = malloc(sizeof(float) * (NMIX + 1) * 8 * 256 * 32);
  for (int i = 0; i < (NMIX + 1) * 8 * 256 * 32; i++) P->w2[i] = 1.0f / NMIX;
  apm_init(&P->a1, 256 * 16);
  apm_init(&P->a2, 65536);
  apm_init(&P->a3, 65536);
  apm_init(&P->a4, 8 * 256 * 32);
  P->ind1 = calloc(256, 2); P->ind2 = calloc(65536, 2);
  for (int m = 0; m < NM; m++) { P->cf[m] = P->cs[m] = 1.f; P->active[m] = 1; }
  P->c0 = 1;
  P->lr = LR0;
  P->tnode = 1;
  P->s_fast = P->s_slow = 4.f;
#ifdef TREE
  P->tmask = (1u << MEMBITS) - 1;
  P->thead = calloc((size_t)P->tmask + 1, sizeof(U32));
  P->tprev = calloc(total + 2, sizeof(U32));
  if (!P->thead || !P->tprev) die("out of memory (tree)");
  for (int i = 0; i < 5 * 7 * 17; i++) P->tsmG[i] = NODE_INIT;
  for (int i = 0; i < 16 * 6 * 2; i++) P->tsmR[i] = NODE_INIT;
#endif
#ifdef CATS
  {
    size_t V = (size_t)1 << VBITS;
    P->vkey = calloc(V, 4); P->vcnt = calloc(V, 4); P->vslot = malloc(V * 4); P->vcls = calloc(V, 1);
    P->feat = calloc((size_t)NSLOT * FD, 2);
    if (!P->vkey || !P->vcnt || !P->vslot || !P->vcls || !P->feat) die("out of memory (cats)");
    for (size_t i = 0; i < V; i++) P->vslot[i] = -1;
    P->lastslot = -1;
  }
#endif
#ifdef LSTM
  lstm_init(&P->L);
#endif
  P->am = malloc(sizeof(U16) * NM * 16 * 64);
  for (int m = 0; m < NM; m++)
    for (int n = 0; n < 16; n++)
      for (int q = 0; q < 64; q++) P->am[(m * 16 + n) * 64 + q] = (U16)(q * 64 + 32) << 4;
}

static void new_nibble(Pred *P) {
  U32 nib = P->bitpos == 0 ? 0 : (P->c0 | 0x100);
  for (int m = 0; m < NM; m++) {
    /* pay what the old bucket earned this nibble */
    if (P->B[m] && LAW_SLOTS >= 2) {
      int earn = (int)(P->save[m] * 2.f);
      if (earn > 0) { int v = P->B[m]->pri + earn; P->B[m]->pri = (U8)(v > 255 ? 255 : v); }
    }
    P->save[m] = 0;
    P->B[m] = find(m, fmix(P->h[m] + nib * 0x2f0b4ff3u));
    if (LAW_SLOTS == 1 && P->bitpos == 0 && P->B[m]->pri < 255) P->B[m]->pri++;
  }
  P->tnode = 1;
}

static U32 hash_last(Pred *P, int k, U32 salt) {
  U32 h = salt * 0x9E3779B1u;
  for (int i = 1; i <= k; i++) h = (h ^ P->buf[(P->pos - i) & P->bufmask]) * 0x01000193u;
  return fmix(h);
}

static void match_step(Pred *P, int k, U32 *mt, int minlen, U32 hh, int c) {
  if (P->mlen[k] > 0 && P->buf[P->mptr[k] & P->bufmask] == (U8)c) {
    P->mlen[k]++;
    P->mptr[k]++;
    if (P->mlen[k] > 65535) P->mlen[k] = 65535;
  } else {
    P->mlen[k] = 0;
  }
  if (P->pos >= (U64)minlen) {
    hh &= P->mtmask;
    if (P->mlen[k] == 0) {
      U64 cand = mt[hh];
      if (cand > 0 && cand < P->pos) {
        int len = 0;
        while (len < 64 && cand > (U64)len &&
               P->buf[(cand - 1 - len) & P->bufmask] == P->buf[(P->pos - 1 - len) & P->bufmask])
          len++;
        if (len >= minlen) { P->mlen[k] = len; P->mptr[k] = cand; }
      }
    }
    mt[hh] = (U32)P->pos;
  }
  P->mok[k] = P->mlen[k] > 0;
}

#ifdef CATS
static U32 vfind(Pred *P, U32 w) {
  U32 m = (1u << VBITS) - 1, i = fmix(w) & m;
  if (!w) w = 1;
  while (P->vkey[i] && P->vkey[i] != w) i = (i + 1) & m;
  if (!P->vkey[i]) { if (P->vcnt[(i + 1) & m] == 0xffffffffu) {} P->vkey[i] = w; }
  return i;
}

static void recluster(Pred *P) {
  int n = P->nslot;
  P->periods++;
  /* the gate on each class, from last period's pay */
  for (int k = 1; k <= KC; k++) {
    P->clsoff[k] = (P->periods % 4 == 0) ? 0 : (P->clspay[k] < 0);
    P->clspay[k] = 0;
  }
  if (n < KC) return;
  static float vec[FD];
  static float sum[KC * FD]; static int cntk[KC];
  static U8 asg[NSLOT];
  if (P->periods == 1 || P->cent[0] == 0.f && P->cent[1] == 0.f) {
    for (int k = 0; k < KC; k++) {
      double z = 0;
      for (int d = 0; d < FD; d++) { vec[d] = sqrtf(P->feat[(size_t)k * FD + d]); z += vec[d] * vec[d]; }
      z = z > 0 ? 1.0 / sqrt(z) : 0;
      for (int d = 0; d < FD; d++) P->cent[k * FD + d] = (float)(vec[d] * z);
    }
  }
  for (int it = 0; it < 4; it++) {
    memset(sum, 0, sizeof(sum)); memset(cntk, 0, sizeof(cntk));
    for (int s = 0; s < n; s++) {
      double z = 0;
      for (int d = 0; d < FD; d++) { vec[d] = sqrtf(P->feat[(size_t)s * FD + d]); z += vec[d] * vec[d]; }
      if (z <= 0) { asg[s] = 0; continue; }
      int best = 0; float bv = -1e30f;
      for (int k = 0; k < KC; k++) {
        float dot = 0; const float *c = P->cent + k * FD;
        for (int d = 0; d < FD; d++) dot += c[d] * vec[d];
        if (dot > bv) { bv = dot; best = k; }
      }
      asg[s] = (U8)best; cntk[best]++;
      float zi = (float)(1.0 / sqrt(z));
      for (int d = 0; d < FD; d++) sum[best * FD + d] += vec[d] * zi;
    }
    for (int k = 0; k < KC; k++) {
      if (!cntk[k]) continue;
      double z = 0;
      for (int d = 0; d < FD; d++) z += sum[k * FD + d] * sum[k * FD + d];
      z = z > 0 ? 1.0 / sqrt(z) : 0;
      for (int d = 0; d < FD; d++) P->cent[k * FD + d] = (float)(sum[k * FD + d] * z);
    }
  }
  /* write classes back to the vocabulary */
  U32 V = 1u << VBITS;
  for (U32 i = 0; i < V; i++)
    if (P->vslot[i] >= 0) P->vcls[i] = (U8)(1 + asg[P->vslot[i]]);
}

static void word_end(Pred *P, U32 w) {
  U32 i = vfind(P, w);
  if (P->vcnt[i] < 0xffffffffu) P->vcnt[i]++;
  /* nucleation: a word gets a slot once it has been used NMIN times */
  if (P->vslot[i] < 0 && P->vcnt[i] >= NMIN && P->nslot < NSLOT) P->vslot[i] = P->nslot++;
  int s = P->vslot[i];
  /* features: the bucket of the previous word for this word, and of this word for the previous */
  if (s >= 0 && P->lastword) {
    U16 *f = P->feat + (size_t)s * FD + (fmix(P->lastword) & 63);
    if (*f < 65535) (*f)++;
  }
  if (P->lastslot >= 0) {
    U16 *f = P->feat + (size_t)P->lastslot * FD + 64 + (fmix(w) & 63);
    if (*f < 65535) (*f)++;
  }
  P->lastword = w; P->lastslot = s;
  int c = P->vcls[i];
  if (P->clsoff[c]) c = 0;
  P->cppw = P->cpw; P->cpw = c;
}

#endif
static void new_byte(Pred *P, int c) {
  P->buf[P->pos & P->bufmask] = (U8)c;
  P->pos++;

  {
    U32 o1 = P->c4 & 0xff, o2 = P->c4 & 0xffff;
    P->ind1[o1] = (U16)((P->ind1[o1] << 8) | (U32)c);
    P->ind2[o2] = (U16)((P->ind2[o2] << 8) | (U32)c);
  }
  /* stream type: which kind of text this is (tag, template, link, entity, table, heading, list) */
  {
    U32 pc = P->c4 & 0xff;
    if (c == '<') P->intag = 1; else if (c == '>') P->intag = 0;
    if (c == '{' && pc == '{') P->tpl++; else if (c == '}' && pc == '}' && P->tpl) P->tpl--;
    if (c == '[' && pc == '[') P->lnk++; else if (c == ']' && pc == ']' && P->lnk) P->lnk--;
    if (c == '&') P->ent = 1; else if (c == ';' || c == ' ' || c == '\n') P->ent = 0;
    if (pc == '\n') P->linehead = c;
    if (c == '\n') { P->lnk = 0; P->intag = 0; if (P->tpl > 3) P->tpl = 0; }
    /* cross-stream features: the article title, the section heading, the template/link name */
    if (c == '>' && P->pos >= 7 && P->buf[(P->pos - 7) & P->bufmask] == '<' &&
        P->buf[(P->pos - 6) & P->bufmask] == 't' && P->buf[(P->pos - 2) & P->bufmask] == 'e' &&
        P->buf[(P->pos - 5) & P->bufmask] == 'i') { P->intitle = 1; P->titleh = 0; P->headh = 0; }
    else if (P->intitle) { if (c == '<') P->intitle = 0; else P->titleh = (P->titleh + c + 1) * 0x2f0b4ff3u; }
    if (c == '\n') { if (P->linehead == '=') P->headh = P->lineh; P->lineh = 0; }
    else P->lineh = (P->lineh + c + 1) * 0x6f4f2a35u;
    if ((c == '{' && pc == '{') || (c == '[' && pc == '[')) { P->inname = 1; P->nameh = c; }
    else if (P->inname) {
      if (c == '|' || c == '}' || c == ']' || c == '\n') P->inname = 0;
      else P->nameh = (P->nameh + c + 1) * 0x3d4d51cbu;
    }
    if (!P->tpl && !P->lnk) P->nameh = 0;
    int lh = P->linehead;
    P->stype = P->intag ? 1 : P->tpl ? 2 : P->lnk ? 3 : P->ent ? 4
             : (lh == '|' || lh == '!') ? 5 : lh == '=' ? 6 : (lh == '*' || lh == '#' || lh == ':') ? 7 : 0;
#ifdef NOSTYPE
    P->stype = 0;
#endif
#ifdef LSTYPE
    {
      /* the type is whichever group of pools is being right just now; groups form by themselves */
      int best = -1; float bd = 1e30f;
      for (int k = 0; k < P->ncen; k++) {
        float d = 0;
        for (int m = 0; m < NM; m++) { float t = P->agree[m] - P->cen[k][m]; d += t * t; }
        if (d < bd) { bd = d; best = k; }
      }
      int seed = LTAU > 0.f ? (best < 0 || (bd > LTAU && P->ncen < LK)) : (P->ncen < LK && (P->pos & 1023) == 0);
      if (seed) {
        best = P->ncen++;
        for (int m = 0; m < NM; m++) P->cen[best][m] = P->agree[m];
        P->cenn[best] = 1;
      } else if (best >= 0) {
        if (P->cenn[best] < 4096) P->cenn[best]++;
        float r = 1.f / (float)P->cenn[best];
        for (int m = 0; m < NM; m++) P->cen[best][m] += (P->agree[m] - P->cen[best][m]) * r;
      }
      P->stype = best < 0 ? 0 : best;
    }
#endif
  }
  P->c8 = (P->c8 << 8) | (P->c4 >> 24);
  P->c4 = (P->c4 << 8) | (U32)c;
  int lc = (c >= 'A' && c <= 'Z') ? c + 32 : c;
#ifdef CODEWORD
  int isw = (lc >= 'a' && lc <= 'z') || c >= 128 || (c < 32 && c != 9 && c != 10);
#else
  int isw = (lc >= 'a' && lc <= 'z') || c >= 128;
#endif
  if (isw) P->word = (P->word + (U32)lc + 1) * 0x3d4d51cbu;
  else if (P->word) {
#ifdef CATS
    word_end(P, P->word);
#endif
    P->ppword = P->pword; P->pword = P->word; P->word = 0;
  }
#ifdef CATS
  if (P->pos % CLUSTER_EVERY == 0) recluster(P);
#endif
  if (c == '\n') { P->col = 0; }
  else if (P->col < 255) P->col++;
  if (c == '\n') { P->prevline = P->linestart; P->linestart = (U32)P->pos; }
  {
    /* the byte one line up, at the same column */
    U64 j = (U64)P->prevline + P->col;
    P->above = (P->prevline && j + 1 < P->linestart) ? P->buf[j & P->bufmask] : 0;
  }
  if (c == '[' || c == '{' || c == '<' || c == '|' || c == '=' || c == '\'')
    P->markup = (U32)c << 24;
  else if (c == ']' || c == '}' || c == '>' || c == '\n')
    P->markup = 0;
  else if (P->markup) P->markup = (P->markup & 0xff000000u) | ((P->markup + (U32)c * 0x2f) & 0xffffff);

  U32 c4 = P->c4, c8 = P->c8;
  U32 w = P->word, c1 = c4 & 0xff;
  P->h[0] = c1 * 0x01000193u + 0x100;
  P->h[1] = fmix((c4 & 0xffff) + 0x2000000u);
  P->h[2] = fmix((c4 & 0xffffff) + 0x3000000u) * 3;
  P->h[3] = fmix(c4 ^ 0x4abcdef1u) * 5;
  P->h[4] = fmix(c4 + fmix((c8 & 0xff) + 0x5000000u)) * 7;
  P->h[5] = fmix(c4 + fmix((c8 & 0xffff) + 0x6000000u)) * 9;
  P->h[6] = fmix(c4 + fmix((c8 & 0xffffff) + 0x7000000u)) * 13;
  P->h[7] = fmix(c4 + fmix(c8 + 0x8000000u)) * 15;
  P->h[8] = hash_last(P, 12, 9);
  P->h[9] = hash_last(P, 16, 10);
  P->h[10] = hash_last(P, 24, 11);
  P->h[11] = fmix(w + (w ? 0 : c1 << 3) + 0x1200000u) * 17;
  P->h[12] = fmix(w + fmix(P->pword + 0x1300000u) + (w ? 0 : c1 << 3)) * 19;
  P->h[13] = fmix(w + fmix(P->pword + fmix(P->ppword + 0x1400000u)) + (w ? 0 : c1 << 3)) * 21;
  P->h[14] = fmix((c4 & 0xffff0000u) + 0x1500000u) * 23;        /* bytes 3,4 back, skipping 1,2 */
  P->h[15] = fmix((c4 & 0xff00ff00u) + 0x1600000u) * 25;        /* bytes 2 and 4 back */
  P->h[16] = fmix((P->above << 8) + c1 + (P->col << 16) + 0x1700000u) * 27;
  P->h[17] = fmix(P->markup + c1 * 0x101 + 0x1800000u) * 29;
  P->h[18] = fmix(P->above + (c4 & 0xffff) * 0x100 + 0x1900000u) * 31;
#ifdef MORE
  P->h[19] = fmix((P->ind1[c1] << 8 | c1) + 0x1a00000u) * 33;                    /* indirect o1 */
  P->h[20] = fmix(((U32)P->ind2[c4 & 0xffff] << 16 | (c4 & 0xffff)) ^ 0x1b00000u) * 35; /* o2 */
  P->h[21] = fmix(w + fmix(P->ppword + 0x1c00000u) + (w ? 0 : c1 << 3)) * 37;    /* skip a word */
  P->h[22] = fmix((c4 & 0x00ff00ffu) + 0x1d00000u) * 39;                          /* bytes 1,3 */
  P->h[23] = fmix((c4 & 0x00ffff00u) + 0x1e00000u) * 41;                          /* bytes 2,3 */
  P->h[24] = fmix((c4 & 0xffff) + fmix(P->pword + 0x1f00000u)) * 43;              /* o2 + word */
#ifdef CATS
  P->h[25] = fmix(w + fmix(P->cpw + 0x8000000u) + (w ? 0 : c1 << 8)) * 53;
  P->h[26] = fmix(w + fmix(P->cpw * 97 + P->cppw + 0x9000000u) + (w ? 0 : c1 << 16)) * 55;
#endif
#endif

  {
    int k = NM0;
    (void)k;
#if XS & 1
    P->h[k++] = fmix(P->titleh + fmix(w + (w ? 0 : c1 << 3) + 0x2100000u)) * 45;
#endif
#if XS & 2
    P->h[k++] = fmix(P->headh + fmix(w + (w ? 0 : c1 << 3) + 0x2200000u)) * 47;
#endif
#if XS & 4
    P->h[k++] = fmix(P->nameh + fmix(w + (w ? 0 : c1 << 3) + 0x2300000u)) * 49;
#endif
#if XS & 8
    P->h[k++] = fmix((U32)P->stype * 0x10000u + (c4 & 0xffff) + 0x2400000u) * 51;
#endif
  }
#ifdef TREE
  P->tn = 0;
  if (P->pos >= 4) {
    U32 hq = fmix(c4 * 0x2545F491u) & P->tmask;
    U64 q = P->thead[hq];
    int steps = 0;
    while (q > 0 && P->tn < TK && steps++ < TSTEPS) {
      int len = 0;
      while (len < 32 && q > (U64)len &&
             P->buf[(q - 1 - len) & P->bufmask] == P->buf[(P->pos - 1 - len) & P->bufmask])
        len++;
      if (len >= 4) {
        P->tnext[P->tn] = P->buf[q & P->bufmask];
        P->tlen[P->tn] = (U8)len;
        P->tage[P->tn] = (U32)(P->pos - q);
        P->tn++;
      }
      q = P->tprev[q];
    }
    P->tprev[P->pos] = P->thead[hq];
    P->thead[hq] = (U32)P->pos;
  }
#endif
  match_step(P, 0, P->mt, 6, fmix(c4 * 0x9E3779B1u + (c8 & 0xffff)), c);
  match_step(P, 1, P->mt2, 24, hash_last(P, 24, 77), c);

  /* the self-model: how surprised it has been, and whether that is falling */
  float b = P->bytebits;
  P->s_fast += (b - P->s_fast) * (1.f / 16.f);
  P->s_slow += (b - P->s_slow) * (1.f / 256.f);
  P->bytebits = 0;
  int lvl = (int)(P->s_fast * 2.f);
  if (lvl > 15) lvl = 15;
  if (lvl < 0) lvl = 0;
#ifdef NOSELF
  lvl = 0; P->s_slow = P->s_fast;
#endif
  P->sbucket = lvl * 2 + (P->s_fast < P->s_slow);

#ifdef LSTM
  {
    int ids[LSTM_K];
    ids[0] = c;
#ifdef FUSE1
    /* fused input: the LSTM also reads what the other senses expect */
    int mb = P->mok[1] ? P->buf[P->mptr[1] & P->bufmask] : P->mok[0] ? P->buf[P->mptr[0] & P->bufmask] : 256;
    ids[1] = 256 + mb;            /* 257 rows: the match model's next byte, or none */
    ids[2] = 513 + P->stype;      /* 8 rows */
    ids[3] = 521 + P->sbucket;    /* 32 rows: its own surprise */
#endif
    if (P->lstarted) lstm_byte(&P->L, c, ids);
    else { lstm_forward(&P->L, ids); P->lstarted = 1; }
  }
#endif
  P->bitpos = 0;
  P->c0 = 1;
  new_nibble(P);
}

static int mlen_bucket(int l) { return l == 0 ? 0 : l < 16 ? 1 : l < 32 ? 2 : 3; }

static float match_input(Pred *P, int k, int *mlo) {
  P->midx[k] = -1;
  if (!P->mok[k]) return 0.f;
  int pb = P->buf[P->mptr[k] & P->bufmask] | 0x100;
  if ((pb >> (8 - P->bitpos)) != (int)P->c0) { P->mok[k] = 0; return 0.f; }
  int ebit = (pb >> (7 - P->bitpos)) & 1;
  int lb = P->mlen[k] > 63 ? 63 : P->mlen[k];
  *mlo = P->mlen[k];
  P->midx[k] = lb * 2 + ebit;
  return st12(P->msm[k][P->midx[k]] >> 4);
}

static float predict(Pred *P) {
  float *x = P->x;
  int node = P->tnode - 1;
  for (int m = 0; m < NM; m++) {
    U16 v = P->B[m]->p[node];
    int n = v & 15;
    float s = st12(v >> 4);
    x[2 * m] = s;
    if (!P->active[m]) { x[2 * m] = x[2 * m + 1] = 0.f; continue; }
#ifndef USEAM
#ifndef NOLIN2
    x[2 * m + 1] = n == 0 ? 0.f : ((v >> 4) - 2048) * (1.f / 1024.f);
#else
    x[2 * m + 1] = n == 0 ? 0.f : s * (n > 3 ? 1.f : n * 0.25f) * 0.5f;
#endif
#else
    P->amidx[m] = (m * 16 + n) * 64 + ((v >> 4) >> 6);
    x[2 * m + 1] = st12(P->am[P->amidx[m]] >> 4);
#endif
  }
  U32 c1 = P->c4 & 0xff, c2 = (P->c4 >> 8) & 0xff;
  x[2 * NM] = st12(P->o0[P->c0] >> 4);
  int ml = 0, ml2 = 0;
  x[2 * NM + 1] = match_input(P, 0, &ml);
  x[2 * NM + 2] = match_input(P, 1, &ml2);
  x[2 * NM + 3] = 0.25f;
#ifdef TREE
  for (int k = 0; k < NT; k++) { x[TBASE + k] = 0.f; P->tidx[k] = -1; }
  if (P->tn > 0) {
    int n[5] = {0}, n1[5] = {0}, rec = -1;
    for (int j = 0; j < P->tn; j++) {
      int pb = P->tnext[j] | 0x100;
      if ((pb >> (8 - P->bitpos)) != (int)P->c0) continue;
      int eb = (pb >> (7 - P->bitpos)) & 1;
      if (rec < 0) rec = j;
      for (int g = 0; g < 5 && P->tlen[j] >= TG[g]; g++) { n[g]++; n1[g] += eb; }
    }
    for (int g = 0; g < 5; g++) {
      if (!n[g]) continue;
      int c = n[g];
      int nb = c <= 1 ? 0 : c <= 2 ? 1 : c <= 4 ? 2 : c <= 8 ? 3 : c <= 16 ? 4 : c <= 32 ? 5 : 6;
      int fb = (n1[g] * 16 + c / 2) / c;
      int id = (g * 7 + nb) * 17 + fb;
      P->tidx[g] = id;
      x[TBASE + g] = st12(P->tsmG[id] >> 4);
    }
    if (rec >= 0) {
      U32 age = P->tage[rec]; int ab = 0;
      while (ab < 15 && (1u << (ab + 1)) <= age) ab++;
      int L = P->tlen[rec];
      int lb = L < 6 ? 0 : L < 8 ? 1 : L < 12 ? 2 : L < 16 ? 3 : L < 24 ? 4 : 5;
      int eb = ((P->tnext[rec] | 0x100) >> (7 - P->bitpos)) & 1;
      int id = (ab * 6 + lb) * 2 + eb;
      P->tidx[5] = id;
      x[TBASE + 5] = st12(P->tsmR[id] >> 4);
    }
  }
#endif
#ifdef LSTM
  {
    float lp = lstm_pbit(&P->L, P->c0, P->bitpos);
    float ls = logf(lp / (1.f - lp));
    x[2 * NM + 4] = ls;
    x[2 * NM + 5] = (lp - 0.5f) * 2.f;
  }
#endif

#if defined(LSTM) && defined(FUSE2)
  {
    int conf = (int)(P->L.topp * 7.99f);
    int mb = P->mok[1] ? P->buf[P->mptr[1] & P->bufmask] : P->mok[0] ? P->buf[P->mptr[0] & P->bufmask] : -1;
    P->lsel = (conf * 2 + (mb == P->L.top)) ;
    P->sel[0] = P->lsel * 256 + P->c0;
  }
#else
  P->sel[0] = P->c0;
#endif
  P->sel[1] = (mlen_bucket(ml > ml2 ? ml : ml2) << 8) | c1;
  P->sel[2] = (P->bitpos << 8) | c2;
  P->sel[3] = (P->sbucket << 8) | P->c0;
  P->sel[4] = (P->bitpos * 64) + (P->col > 63 ? 63 : P->col);
#ifdef STREAM
  P->sel[5] = (P->stype << 9) | ((P->word != 0) << 8) | P->c0;
#else
  P->sel[5] = (((P->markup >> 24) & 7) << 9) | ((P->word != 0) << 8) | P->c0;
#endif
  for (int k = 0; k < NMIX; k++) {
    float *w = P->w1[k] + P->sel[k] * NIN, d = 0;
    for (int i = 0; i < NIN; i++) d += w[i] * x[i];
    if (d > 15.f) d = 15.f;
    if (d < -15.f) d = -15.f;
    P->d1[k] = d;
    P->p1[k] = squash(d);
    P->x2[k] = d;
  }
  P->x2[NMIX] = 0.25f;
#ifdef STREAM
  P->sel2 = (P->stype * 32 + P->sbucket) * 256 + P->c0;
#else
  P->sel2 = P->sbucket * 256 + P->c0;
#endif
  float *w2 = P->w2 + P->sel2 * (NMIX + 1), d2 = 0;
  for (int k = 0; k <= NMIX; k++) d2 += w2[k] * P->x2[k];
  P->d2 = d2;
  P->p2 = squash(d2);
  float pm = P->p2;
  if (pm < 1e-6f) pm = 1e-6f;
  if (pm > 1 - 1e-6f) pm = 1 - 1e-6f;
#if defined(LSTM) && defined(FUSE2)
  float q1 = apm_p(&P->a1, pm, P->lsel * 256 + P->c0);
#else
  float q1 = apm_p(&P->a1, pm, P->c0);
#endif
  float q2 = apm_p(&P->a2, pm, (P->c0 | (c1 << 8)) & 0xffff);
  float q3 = apm_p(&P->a3, pm, (fmix(P->c0 | (P->c4 & 0xffff) << 8) & 0xffff));
#ifdef STREAM
  float q4 = apm_p(&P->a4, pm, (P->stype * 32 + P->sbucket) * 256 + P->c0);
#else
  float q4 = apm_p(&P->a4, pm, P->sbucket * 256 + P->c0);
#endif
  float p = (4 * pm + q1 + q2 + q3 + q4) * 0.125f;
  if (p < 1.f / 65536) p = 1.f / 65536;
  if (p > 1 - 1.f / 65536) p = 1 - 1.f / 65536;
  P->pfinal = p;
  return p;
}

static void update(Pred *P, int y) {
  float pf = P->pfinal;
  P->bytebits += -log2f(y ? pf : 1.f - pf);
#ifdef MODELLAW
  /* keep-or-drop for whole pools: leave-one-out pay through the first mixer, every 8th byte */
  if ((P->pos & 7) == 0) {
    float *w = P->w1[0] + P->sel[0] * NIN;
    double basec = -log2(y ? P->p1[0] : 1.0 - P->p1[0]);
    for (int m = 0; m < NM; m++) {
      if (!P->active[m]) continue;
      float pw = squash(P->d1[0] - w[2 * m] * P->x[2 * m] - w[2 * m + 1] * P->x[2 * m + 1]);
      P->pay[m] += -log2(y ? pw : 1.0 - pw) - basec;
#ifdef CATS
      if (m == 25 || m == 26) P->clspay[P->cpw] += -log2(y ? pw : 1.0 - pw) - basec;
#endif
    }
  }
#endif
#ifdef LSTYPE
  {
    float sg = y ? (1.f / LRATE) : -(1.f / LRATE);
    for (int m = 0; m < NM; m++) P->agree[m] += P->x[2 * m] * sg - P->agree[m] * (1.f / LRATE);
  }
#endif
  /* mixers */
  float e2 = (float)y - P->p2;
  float *w2 = P->w2 + P->sel2 * (NMIX + 1);
  for (int k = 0; k <= NMIX; k++) w2[k] += LR2 * e2 * P->x2[k];
  for (int k = 0; k < NMIX; k++) {
    float e = ((float)y - P->p1[k]) * P->lr;
    float *w = P->w1[k] + P->sel[k] * NIN;
    for (int i = 0; i < NIN; i++) w[i] += e * P->x[i];
  }
  apm_update(&P->a1, y, 6);
  apm_update(&P->a2, y, 6);
  apm_update(&P->a3, y, 6);
  apm_update(&P->a4, y, 6);
  int node = P->tnode - 1;
  /* what each memory earned on this bit. -s 2: bits saved against a coin flip.
   * -s 3: bits saved against the memory one level shallower (its marginal pay): a long context
   * that only repeats what a shorter one already knows earns nothing. */
  static const signed char base[25] = {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, -1, 11, 12, 0, 0, 0, 0, 1,
                                       0, 1, 12, 0, 0, 1};
  float cost[NM];
  for (int m = 0; m < NM; m++) {
    int p12 = P->B[m]->p[node] >> 4;
    cost[m] = bits_t[y ? p12 : 4096 - p12];
  }
  for (int m = 0; m < NM; m++) {
    U16 *v = &P->B[m]->p[node];
    float ref = (LAW_SLOTS == 3 && m < 25 && base[m] >= 0) ? cost[base[m]] : 1.f;
    P->save[m] += ref - cost[m];
#ifdef LRLP
    /* adaptation by learning progress: a pool whose loss is still falling adapts faster */
    P->cf[m] += (cost[m] - P->cf[m]) * (1.f / 64.f);
    P->cs[m] += (cost[m] - P->cs[m]) * (1.f / 1024.f);
    node_update(v, y, P->cf[m] < P->cs[m] * 0.97f ? LRLP : (m < 2 ? 14 : 15));
#else
    node_update(v, y, m < 2 ? 14 : 15);
#endif
#ifdef USEAM
    {
      U16 *a = &P->am[P->amidx[m]];
      int p = *a >> 4;
      p += ((y ? 4095 : 0) - p) >> 6;
      if (p < 1) p = 1;
      if (p > 4095) p = 4095;
      *a = (U16)(p << 4);
    }
#endif
  }
  node_update(&P->o0[P->c0], y, 15);
  for (int k = 0; k < 2; k++)
    if (P->midx[k] >= 0) node_update(&P->msm[k][P->midx[k]], y, 15);
#ifdef TREE
  for (int g = 0; g < 5; g++) if (P->tidx[g] >= 0) node_update(&P->tsmG[P->tidx[g]], y, 15);
  if (P->tidx[5] >= 0) node_update(&P->tsmR[P->tidx[5]], y, 15);
#endif

  P->c0 = (P->c0 << 1) | (U32)y;
  P->tnode = P->tnode * 2 + y;
  P->bitpos++;
  if (P->bitpos == 4) new_nibble(P);
}

static void byte_done(Pred *P) {
#ifdef MODELLAW
  if ((P->pos & 7) == 0) P->nsamp++;
  for (int m = 0; m < NM; m++) if (!P->active[m]) P->dropped[m]++;
  if ((P->pos + 1) % (1u << 20) == 0) {
    P->windows++;
    for (int m = 0; m < NM; m++) {
      if (P->active[m]) { if (P->nsamp && P->pay[m] / (double)P->nsamp < 0.002) P->active[m] = 0; }
      else if (P->windows % 8 == 0) P->active[m] = 1;
      P->pay[m] = 0;
    }
    P->nsamp = 0;
  }
#endif
  if ((P->pos + 1) % (1u << 20) == 0 && P->lr > LRMIN) P->lr *= 0.95f;
}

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

int main(int argc, char **argv) {
  if (argc < 4) die("usage: ac2 c|d [-m bits] [-s 0|1|2] in out");
  int compress = argv[1][0] == 'c';
  int a = 2;
  while (a < argc - 2) {
    if (!strcmp(argv[a], "-m")) MEMBITS = atoi(argv[a + 1]);
    else if (!strcmp(argv[a], "-s")) LAW_SLOTS = atoi(argv[a + 1]);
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
    U8 hdr[10];
    for (int i = 0; i < 8; i++) hdr[i] = (U8)(n >> (8 * i));
    hdr[8] = (U8)MEMBITS; hdr[9] = (U8)LAW_SLOTS;
    fwrite(hdr, 1, 10, out);
    if (MEMBITS < 10 || MEMBITS > 26) die("bad -m");
    pred_init(&P, n);
    new_byte(&P, 0); P.pos = 0;
    Coder c = {0, 0xffffffffu, 0, out};
    for (U64 i = 0; i < n; i++) {
      int ch = getc(in);
      for (int b = 7; b >= 0; b--) {
        int y = (ch >> b) & 1;
        enc_bit(&c, y, predict(&P));
        update(&P, y);
      }
      byte_done(&P);
      new_byte(&P, ch);
      if ((i + 1) % 10000000 == 0)
        fprintf(stderr, "ac2: progress %llu %ld\n", (unsigned long long)(i + 1), ftell(out));
    }
    for (int i = 0; i < 4; i++) { putc(c.x1 >> 24, out); c.x1 <<= 8; }
  } else {
    U8 hdr[10];
    if (fread(hdr, 1, 10, in) != 10) die("bad archive");
    U64 n = 0;
    for (int i = 0; i < 8; i++) n |= (U64)hdr[i] << (8 * i);
    MEMBITS = hdr[8]; LAW_SLOTS = hdr[9];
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
      byte_done(&P);
      new_byte(&P, ch);
    }
  }
#ifdef MODELLAW
  for (int m = 0; m < NM; m++) fprintf(stderr, "ac2: pool %d dropped %llu bytes\n", m, (unsigned long long)P.dropped[m]);
#endif
  fclose(out);
  return 0;
}
