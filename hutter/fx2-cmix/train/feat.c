/* tree messages per token, for the transformer pilot. Row g is what the compressor's other models
   know after token g, i.e. alongside the priors row that predicts token g+1:
   exp    the match model's expected next token (order-7 hash over the whole stream, across articles), 205 = none
   lenb   match length bucket 0..7
   line   first token of the current line (205 at a line start), a stand-in for stream type (heading, list, table, text)
   title  hash of the article's first line, 64 buckets
   packed: exp | lenb<<8 | line<<11 | title<<19 into uint32.  usage: feat t.uint8 b.int32 out.uint32 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
int main(int c, char **v) {
  FILE *f = fopen(v[1], "rb"); fseek(f, 0, 2); long n = ftell(f); rewind(f);
  uint8_t *t = malloc(n); fread(t, 1, n, f); fclose(f);
  f = fopen(v[2], "rb"); fseek(f, 0, 2); long nb = ftell(f) / 4; rewind(f);
  int32_t *b = malloc(nb * 4); fread(b, 4, nb, f); fclose(f);
  const int HB = 24; uint32_t *tab = calloc(1u << HB, 4);
  uint32_t *o = malloc(n * 4);
  const int NL = 5; /* token of byte 10 */
  long ptr = 0, len = 0; int line = 205, title = 0; long art = 0; int intitle = 1; uint32_t th = 0;
  for (long g = 0; g < n; g++) {
    while (art + 1 < nb && g >= b[art + 1]) art++;
    if (g == b[art]) { intitle = 1; th = 0; line = 205; }
    int x = t[g];
    if (intitle) { if (x == NL) { intitle = 0; title = (th * 2654435761u) >> 26; } else th = th * 31 + x + 1; }
    if (x == NL) line = 205; else if (line == 205) line = x;
    /* match model */
    if (ptr && t[ptr] == x) { ptr++; len++; } else { ptr = 0; len = 0; }
    if (g >= 6) {
      uint32_t h = 0; for (int k = 0; k < 7; k++) h = (h + t[g - k] + 1) * 0x2f0b3c6d; h >>= 32 - HB;
      if (!ptr && tab[h]) { ptr = tab[h]; len = 1; }
      tab[h] = g + 1;
    }
    if (ptr >= n) { ptr = 0; len = 0; }
    int e = ptr ? t[ptr] : 205;
    int lb = len == 0 ? 0 : len < 8 ? 1 : len < 12 ? 2 : len < 16 ? 3 : len < 24 ? 4 : len < 32 ? 5 : len < 64 ? 6 : 7;
    o[g] = e | lb << 8 | line << 11 | (intitle ? 63 : title) << 19;
  }
  f = fopen(v[3], "wb"); fwrite(o, 4, n, f); fclose(f);
  long hit = 0, tot = 0; for (long g = 0; g + 1 < n; g++) if ((o[g] & 255) != 205) { tot++; hit += (o[g] & 255) == t[g + 1]; }
  fprintf(stderr, "tokens %ld articles %ld match-predicted %ld (%.1f%%) correct %.1f%%\n", n, nb - 1, tot, 100.0 * tot / n, 100.0 * hit / (tot ? tot : 1));
}
