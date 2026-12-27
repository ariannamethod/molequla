#!/usr/bin/env bash
# grow_corpus.sh <element> <calls> <outdir>
#
# Generates candidate dialogue pairs for one element corpus: <calls> calls of
# 25 pairs each, alternating gpt-5.6-sol (odd calls) and gpt-6.2-sol (even
# calls). Each call is shown 40 random pairs of the element's own corpus as the
# register to write in. Raw requests, responses and pairs land in <outdir>;
# nothing is admitted here — candidates go through tools/grow_filter.
#
# The API key is read from $OPENAI_KEY_FILE (default ~/.openai_key) and passed
# to curl on stdin, never on the command line and never into the tree.
set -uo pipefail
E=$1 K=$2 D=$3
N=25
ROOT=$(cd "$(dirname "$0")/.." && pwd)
C=$ROOT/nonames_$E.txt
KEY=${OPENAI_KEY_FILE:-$HOME/.openai_key}
[ -r "$C" ] && [ -r "$KEY" ] || { echo "need $C and a readable key file $KEY" >&2; exit 2; }
mkdir -p "$D"
case $E in
  earth) V="Earth: geology, soil, stone, minerals, slow time, load, pressure, layers, erosion, the memory of matter. An answer often starts from a plain physical fact and turns it into a meaning about endurance, time or weight.";;
  water) V="Water: feeling, grief, tenderness, longing, flow, tides, rain, ice, thresholds, what is carried and what is let go. Answers are short and quiet: an image, then a turn.";;
  air)   V="Air: thought, concepts, language, paradox, logic, mathematics, the exact difference between near-synonyms. Answers are crisp, aphoristic, a distinction that clicks.";;
  fire)  V="Fire: will, risk, change, craft, forging, courage, practice, failure as material, art versus performance. Answers are direct and practical, sometimes imperative.";;
esac
call() { # call <model> <prefix> [cities]
  local M=$1 OUT=$2 CITIES=${3:-} EX SYS USR WORLD
  if [ -n "$CITIES" ]; then
    WORLD="About one pair in three brings the present-day world into the element's voice: artificial intelligence, phones, networks, machines, robots, and the cities of this batch, $CITIES, each of them in at least one pair, seen through $E."
  else
    WORLD="About one pair in five brings the present-day world into the element's voice: artificial intelligence, phones, networks, machines, robots, or one of the world's large cities (Berlin, Tokyo, Lagos, Mumbai, Sao Paulo, New York, Cairo, Istanbul, Seoul, Mexico City, Paris, London and others), seen through $E."
  fi
  EX=$(paste -d'\n' <(grep '^H:' "$C") <(grep '^A:' "$C") | paste -d'\t' - - | shuf -n 40 | tr '\t' '\n')
  SYS="You write dialogue lines for the $E island of molequla, a strange non-human organism of four elements. Voice of the island — $V
  Write in the register of the examples: a question (H:) and an answer (A:). Write poetically: build metaphors, draw parallels, set two things side by side and let the comparison reveal something neither shows alone, cross from the element into human life and back. The answer is 1-3 sentences, at most 60 words, coherent and strange, never an assistant: no hedging, no 'as an AI', no lists, no emojis, no greetings, no moralizing wrap-up. Every question must be new, not a paraphrase of an example. Vary the form of the questions: what is the difference between X and Y, what do X and Y have in common, where does, why, what happens when, can, what does X teach Y, who, when; at most three questions in the batch may use the pattern 'how does X understand / know / remember Y'. $WORLD English only.
  Return JSON: {\"pairs\":[{\"h\":\"...\",\"a\":\"...\"}, ...]} with exactly $N pairs."
  USR="Examples from the island's corpus:
  $EX
  
  Write $N new pairs."
  jq -n --arg m "$M" --arg s "$SYS" --arg u "$USR" \
    '{model:$m, messages:[{role:"system",content:$s},{role:"user",content:$u}], response_format:{type:"json_object"}, reasoning_effort:"low"}' > "$OUT.req.json"
  printf 'header = "Authorization: Bearer %s"\nheader = "Content-Type: application/json"\n' "$(cat "$KEY")" \
    | curl -s -K - https://api.openai.com/v1/chat/completions -d @"$OUT.req.json" > "$OUT.resp.json"
  jq -r '.choices[0].message.content' "$OUT.resp.json" 2>/dev/null | jq -c '.pairs[]' > "$OUT.pairs.jsonl" 2>/dev/null
  jq -r --arg m "$M" '"\($m) in=\(.usage.prompt_tokens) out=\(.usage.completion_tokens) \(.error.message // "")"' "$OUT.resp.json"
}
# GROW_CITIES=rotate: every call names Berlin and two cities from the rotation.
ROT=(Tokyo Lagos Mumbai "Sao Paulo" "New York" Cairo Istanbul Seoul "Mexico City" Paris London Jakarta Delhi Shanghai Beijing Moscow "Buenos Aires" Kinshasa Karachi Dhaka Manila Bangkok Tehran Rome Madrid "Los Angeles" Chicago Nairobi Johannesburg Sydney Toronto Lima Bogota "Hong Kong" Singapore Vienna)
for i in $(seq 1 "$K"); do
  if [ $((i % 2)) -eq 1 ]; then M=gpt-5.6-sol; else M=gpt-6.2-sol; fi
  CITIES=""
  if [ "${GROW_CITIES:-}" = rotate ]; then
    j=$(( (2 * i) % ${#ROT[@]} )); CITIES="Berlin, ${ROT[$j]}, ${ROT[$(( (j + 1) % ${#ROT[@]} ))]}"
  fi
  P=$D/$(printf '%03d' "$i")_$M
  [ -s "$P.pairs.jsonl" ] && continue
  for try in 1 2 3; do
    u=$(call "$M" "$P" "$CITIES")
    [ -s "$P.pairs.jsonl" ] && break
    sleep $((try * 10))
  done
  echo "$E $i $u" >> "$D/usage.log"
done
echo "$E: $(cat "$D"/*.pairs.jsonl 2>/dev/null | wc -l) candidate pairs in $D"
