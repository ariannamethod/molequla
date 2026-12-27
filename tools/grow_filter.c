/* grow_filter.c — admit generated dialogue pairs into an element corpus.
 *
 * usage: grow_filter <corpus.txt> <generated.tsv> <out.txt>
 *
 * corpus.txt     the element corpus: "H: ..." and "A: ..." lines.
 * generated.tsv  one candidate per line: question TAB answer.
 * out.txt        admitted pairs, written as "H: q\nA: a\n\n".
 *
 * A candidate is refused, with the first reason that applies, when:
 *   form     the question does not end in '?', a field is empty, the
 *            question is over 30 words or the answer over 70;
 *   exact    its normalized question (letters and digits, lowercased)
 *            equals one already in the corpus or already admitted;
 *   near     its question shares a word-set Jaccard of 0.8 or more with
 *            a question already in the corpus or already admitted;
 *   copy     any 32-byte span of its question or answer occurs verbatim
 *            in the corpus.
 * Counts per reason go to stderr. Order of the input decides which of two
 * near-duplicates survives: the first one. */
#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef SPAN
#define SPAN 32
#endif
#define MAXW 64
#ifndef NEAR
#define NEAR 0.8
#endif

typedef struct { uint64_t w[MAXW]; int n; } wset;

static void *xrealloc(void *p, size_t n) {
    void *q = realloc(p, n);
    if (!q) { fprintf(stderr, "out of memory\n"); exit(1); }
    return q;
}

static uint64_t fnv(const char *s, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) { h ^= (unsigned char)s[i]; h *= 1099511628211ULL; }
    return h ? h : 1;
}

/* open-addressing set of 64-bit hashes; 0 marks an empty slot */
typedef struct { uint64_t *t; size_t cap, n; } hset;
static void hs_init(hset *s, size_t cap) { s->cap = cap; s->n = 0; s->t = calloc(cap, 8); if (!s->t) exit(1); }
static int hs_has(const hset *s, uint64_t h) {
    for (size_t i = h % s->cap;; i = (i + 1) % s->cap) {
        if (!s->t[i]) return 0;
        if (s->t[i] == h) return 1;
    }
}
static void hs_add(hset *s, uint64_t h) {
    if (2 * (s->n + 1) > s->cap) {
        hset b; hs_init(&b, s->cap * 2);
        for (size_t i = 0; i < s->cap; i++) if (s->t[i]) hs_add(&b, s->t[i]);
        free(s->t); *s = b;
    }
    for (size_t i = h % s->cap;; i = (i + 1) % s->cap) {
        if (s->t[i] == h) return;
        if (!s->t[i]) { s->t[i] = h; s->n++; return; }
    }
}

static int words(const char *s) {
    int n = 0, in = 0;
    for (; *s; s++) { if (isspace((unsigned char)*s)) in = 0; else if (!in) { in = 1; n++; } }
    return n;
}

static uint64_t norm_key(const char *s) {
    char b[1024]; size_t k = 0;
    for (; *s && k < sizeof b; s++) if (isalnum((unsigned char)*s)) b[k++] = (char)tolower((unsigned char)*s);
    return fnv(b, k);
}

static int cmp64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y;
}

static void make_wset(const char *s, wset *w) {
    char b[64]; size_t k = 0; w->n = 0;
    for (;; s++) {
        if (*s && isalnum((unsigned char)*s)) { if (k < sizeof b) b[k++] = (char)tolower((unsigned char)*s); continue; }
        if (k && w->n < MAXW) w->w[w->n++] = fnv(b, k);
        k = 0;
        if (!*s) break;
    }
    qsort(w->w, (size_t)w->n, 8, cmp64);
    int m = 0;
    for (int i = 0; i < w->n; i++) if (!m || w->w[m - 1] != w->w[i]) w->w[m++] = w->w[i];
    w->n = m;
}

static double jaccard(const wset *a, const wset *b) {
    int i = 0, j = 0, inter = 0;
    while (i < a->n && j < b->n) {
        if (a->w[i] == b->w[j]) { inter++; i++; j++; }
        else if (a->w[i] < b->w[j]) i++; else j++;
    }
    int uni = a->n + b->n - inter;
    return uni ? (double)inter / uni : 1.0;
}

static int has_copy(const hset *spans, const char *s) {
    size_t n = strlen(s);
    for (size_t i = 0; i + SPAN <= n; i++) if (hs_has(spans, fnv(s + i, SPAN))) return 1;
    return 0;
}

static void chomp(char *s) { size_t n = strlen(s); while (n && (s[n-1] == '\n' || s[n-1] == '\r')) s[--n] = 0; }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: grow_filter <corpus.txt> <generated.tsv> <out.txt>\n"); return 2; }
    FILE *fc = fopen(argv[1], "r"), *fg = fopen(argv[2], "r"), *fo = fopen(argv[3], "w");
    if (!fc || !fg || !fo) { fprintf(stderr, "cannot open input or output\n"); return 2; }

    hset spans, keys; hs_init(&spans, 1 << 20); hs_init(&keys, 1 << 14);
    wset *qs = NULL; size_t nq = 0, capq = 0;
    char *line = NULL; size_t cap = 0;
    size_t corpus_q = 0;
    while (getline(&line, &cap, fc) > 0) {
        chomp(line);
        size_t n = strlen(line);
        if (n < 3 || (strncmp(line, "H:", 2) && strncmp(line, "A:", 2))) continue;
        const char *t = line + 2; while (*t == ' ') t++;
        size_t m = strlen(t);
        for (size_t i = 0; i + SPAN <= m; i++) hs_add(&spans, fnv(t + i, SPAN));
        if (line[0] == 'H') {
            hs_add(&keys, norm_key(t));
            if (nq == capq) { capq = capq ? 2 * capq : 1024; qs = xrealloc(qs, capq * sizeof *qs); }
            make_wset(t, &qs[nq++]); corpus_q++;
        }
    }
    size_t seen = 0, kept = 0, r_form = 0, r_exact = 0, r_near = 0, r_copy = 0;
    while (getline(&line, &cap, fg) > 0) {
        chomp(line);
        char *tab = strchr(line, '\t');
        seen++;
        if (!tab) { r_form++; continue; }
        *tab = 0;
        const char *q = line, *a = tab + 1;
        size_t ql = strlen(q);
        if (!ql || !*a || q[ql - 1] != '?' || words(q) > 30 || words(a) > 70 || strchr(a, '\t')) { r_form++; continue; }
        uint64_t k = norm_key(q);
        if (hs_has(&keys, k)) { r_exact++; continue; }
        wset w; make_wset(q, &w);
        int near = 0;
        for (size_t i = 0; i < nq && !near; i++) if (jaccard(&w, &qs[i]) >= NEAR) near = 1;
        if (near) { r_near++; continue; }
        if (has_copy(&spans, q) || has_copy(&spans, a)) { r_copy++; continue; }
        hs_add(&keys, k);
        if (nq == capq) { capq = capq ? 2 * capq : 1024; qs = xrealloc(qs, capq * sizeof *qs); }
        qs[nq++] = w;
        fprintf(fo, "H: %s\nA: %s\n\n", q, a);
        kept++;
    }
    fprintf(stderr, "corpus_questions=%zu seen=%zu kept=%zu form=%zu exact=%zu near=%zu copy=%zu\n",
            corpus_q, seen, kept, r_form, r_exact, r_near, r_copy);
    free(line); free(qs); free(spans.t); free(keys.t);
    fclose(fc); fclose(fg);
    return fclose(fo) ? 1 : 0;
}
