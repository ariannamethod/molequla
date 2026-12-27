#!/usr/bin/env bash
# Gate for grow_filter: the fixture must hit every refusal exactly as
# expected, and each gate, when disabled at build time, must go red.
set -euo pipefail
cd "$(dirname "$0")"
T=$(mktemp -d)
trap 'rm -r -- "$T"' EXIT
F="-O2 -std=c11 -Wall -Wextra -Wpedantic -Werror"
run() { cc $F "$@" -o "$T/gf" grow_filter.c && "$T/gf" fixtures/grow_corpus.txt fixtures/grow_candidates.tsv "$T/out.txt" 2>&1 >/dev/null | tail -1; }
want="corpus_questions=2 seen=7 kept=1 form=1 exact=3 near=1 copy=1"
got=$(run)
[ "$got" = "$want" ] || { echo "FAIL green: $got"; exit 1; }
echo "ok   green  $got"
for red in "-DNEAR=0.99" "-DSPAN=200"; do
  got=$(run "$red")
  [ "$got" != "$want" ] || { echo "FAIL red $red: the gate did not notice"; exit 1; }
  echo "ok   red    $red -> $got"
done
