# MOLEQULALOG3

The diary of the second molequla. The first organism's books, `PROJECT_LOG.md` and `MOLEQULALOG2.md`, stay on the `legacy` branch with the code they describe. Every entry is dated and signed by the node; every number is cited to the artifact, command or commit that produced it.

---

## 2026-12-27 — genesis (Defender, phone-1: Galaxy A56, Ubuntu 24.04 chroot, aarch64)

**The first organism is kept whole.** `legacy` was created from `main` at `c1cbc4792c422be4a5515cc68daad2b6c6603158` and protected with `lock_branch=true`, `enforce_admins=true`, force pushes and deletions disallowed. The protection was shown refusing, not assumed: a force-update of `legacy` to the parent commit `34ea261` returned HTTP 422, a delete of the branch returned HTTP 422, and `legacy` still pointed at `c1cbc47` afterwards.

**`main` starts from zero** on `claude/v2-genesis`, as a descendant of `c1cbc47`, so every file of the first molequla stays reachable in history as well as on `legacy`. The tree keeps `logo.jpg`, `LICENSE`, `ARIANNA_METHOD_MANIFESTO.md`, the corpora `nonames.txt` and `nonames_{earth,water,air,fire}.txt`, and `senses/` (the eye and the ears, which the world feed will drive); the other 1180 tracked files left the tree. New: the README as the specification of the second organism, this diary, `ROADMAP.md`, `CLAUDE.md`, `.gitignore`.

**The element corpora**, measured with `wc -c`: earth 173643 bytes, water 125697, air 122316, fire 121900. Each is a dialogue in `H:` / `A:` lines.

### Netta's mouth on the four corpora

Netta at `23bdde5`, built as her README builds it (`cc -O2 -std=c11 -Wall -Wextra -Wpedantic -Werror -o netta_mouth netta_mouth.c -lm`), run as `netta_mouth nonames_<element>.txt --out <dir> --corridor 1`, with the speech-court reader `netta_mouth_check.c` built from the same commit. The reader does not build under gcc 13 with `-Werror`: `-Wmisleading-indentation` fires at `netta_mouth_check.c:600`, so it was built with `-Wno-misleading-indentation` added; that is a Netta issue reported upstream, not a molequla one. Five seeds per element (7, 19, 42, 101, 271), all streams PASS on ear, anti-copy, support and stream, and the reader printed `SPEECH PASS: the mouth speaks below ignorance and above copying` for all four.

| element | model bits/byte | ignorance bits/byte | longest copied match | max coverage ≥32 bytes |
|---|---|---|---|---|
| earth | 0.2171 – 0.2805 | 2.1410 – 2.3017 | 53 bytes | 0.2266 |
| water | 0.1925 – 0.2431 | 1.9482 – 2.1964 | 60 bytes | 0.4006 (seed 7) |
| air | 0.2120 – 0.2611 | 1.8839 – 2.3076 | 70 bytes | 0.4697 (seed 271) |
| fire | 0.2193 – 0.2489 | 1.9313 – 2.3701 | 67 bytes | 0.4847 (seed 271) |

The mouth speaks far below ignorance on every element, and on fire and air it comes close to the frozen anti-copy ceiling of 0.50: corpora of 120–175 KB are small enough that a mouth starts to quote. That is the measured case for growing the corpora before the islands stand on them.

### Leo's court on the four corpora

Leo at `e42b0ba`, `leo <element>.jsonl --court`, where each `H:` line and the `A:` line after it became one chat pair: earth 500 pairs, water 791, air 500, fire 765. The pair count equals the number of `H:` lines in each corpus. The court trains two players on nine tenths of the pairs, one on the true question–answer pairing and a control on answers shuffled across questions (`leo.c:833-844`), and compares them item by item on the held-out tenth: a win for the paired player means the question carried information into the answer. His own corpus (`leo_train.jsonl`, 2753 pairs) is the baseline.

| corpus | paired vs shuffled: better / equal / worse | verbatim answers in the paired arm |
|---|---|---|
| earth | 33 / 0 / 17 | 11 of 50 |
| water | 33 / 7 / 39 | 28 of 79 |
| air | 28 / 5 / 17 | 13 of 50 |
| fire | 34 / 11 / 31 | 18 of 76 |
| `leo_train.jsonl` | 183 / — / 75 | 6 |

Leo holds the question on earth and air, does not yet on water, and is near a tie on fire; on his own corpus, five times larger, he holds it clearly. The four fixed questions (*What is silence?*, *What does it mean to wait?*, *What is the lesson of a storm?*, *Who are you?*) gave verbatim corpus lines on air 2 of 4 and on the others 0 of 4. Water answered them, in order: *Deeper than ordinary silence because the body knew what mattered.* / *To let what is actually happening reach you, rather than the filtered version your defenses claiming it never arrived.* / *Clean in a way that has nothing to do with patience.* / *By being curious about who they are becoming rather than mourning who they were.*

### Memory on the A56

`/usr/bin/time -f %M`, pinned with `taskset -c 4-7`: Leo on `leo_train.jsonl` peaks at 104612 KB and answers in 1.92 s; Leo on the water corpus at 15872 KB; Netta's mouth on fire at 16256 KB. Leo's footprint grows with his corpus, so four islands grown to the size of his corpus would need about four times his baseline; that number is to be measured, not extrapolated, once they exist.

### The senses after the move

Two pointers into the first organism's files were redirected to `legacy` (`senses/ears/README.md:98`, the comment at `senses/ears/soundscape.h:72`). `make test-soundscape` on a copy of `senses/ears` in the Ubuntu chroot, which has `/usr/local/include/ariannamethod/notorch.h` and `/usr/local/lib/libnotorch.a`: `7 pass, 0 fail`. The same target does not build in plain Termux on this phone today, because Termux has no `ariannamethod/notorch.h` installed (`mel.h:23`); the engines build where notorch is installed.

## 2026-12-27 — license (Defender, phone-1)

molequla moves to AGPL-3.0 on Oleg's word: every organism of the Method is AGPL-3.0, while notorch and the frameworks stay GPL-3.0. `LICENSE` is the AGPL-3.0 text byte for byte as in netta, leo2 and wolfe (`sha256` prefix `0d96a4ff68ad6d4b` in all four). The folders under `senses/` keep the GPL-3.0 LICENSE they arrived with.

## 2026-12-27 — richer corpora (Defender, phone-1)

The genesis measurements showed the case: corpora of 120–175 KB let Netta's mouth climb to 0.4847 coverage against the 0.50 ceiling, and Leo did not hold the question on water and fire. Each element now has a second file beside its original, `nonames_<element>_sol.txt`, and the originals are untouched.

**Models.** One water batch of 25 pairs was drawn from four models with the same prompt: gpt-5.5 and gpt-5.6-sol repeated the corpus's own question template (*how does X understand Y*), gpt-6.3-astra and gpt-6.2-sol wrote concrete images. Oleg chose the two sol models, gpt-5.6-sol for eloquence, and asked for an explicit poetic instruction: build metaphors, draw parallels, set things side by side. With that instruction and a required variety of question forms, the template fell to 0–1 question per batch of 25 across all four elements.

**Generation.** `tools/grow_corpus.sh <element> <calls> <outdir>`: 25 pairs per call, gpt-5.6-sol on odd calls and gpt-6.2-sol on even ones, each call shown 40 random pairs of the element's own corpus; the full prompt is in the script. First pass: earth 102 calls, water 88, air 102, fire 90, 9550 candidates; `usage.log` totals 893224 input and 454752 output tokens. Of the 6865 pairs that pass admitted, one named Berlin, while Tokyo was named 183 times; the second pass ran with `GROW_CITIES=rotate`, which names Berlin and two cities from a 36-city rotation in every call: earth 21 calls, water 12, air 26, fire 17, 1900 candidates, 181250 input and 91264 output tokens.

**Admission.** `tools/grow_filter <corpus> <candidates.tsv> <out>` refuses, in order, bad form, an exact repeat of a normalized question, a question whose word set has Jaccard ≥ 0.8 with one already present, and any 32-byte span copied from the corpus. Its gate `tools/test_grow_filter.sh` checks the fixture's exact counts (`kept=1 form=1 exact=3 near=1 copy=1`) and goes red when either the near-duplicate or the copy gate is disabled at build time (`-DNEAR=0.99` gives `near=0`, `-DSPAN=200` gives `copy=0`).

| element | candidates | admitted | exact | near | copy | pairs with original | Berlin lines |
|---|---|---|---|---|---|---|---|
| earth | 3075 | 2187 | 561 | 113 | 214 | 2687 | 34 |
| water | 2500 | 1913 | 283 | 135 | 169 | 2704 | 10 |
| air | 3200 | 2130 | 589 | 207 | 274 | 2630 | 30 |
| fire | 2675 | 1923 | 437 | 118 | 197 | 2688 | 20 |

`nonames_earth.txt` has no trailing newline, so anything that reads an original and its `_sol` file as one stream must put a newline between them; the first court run on earth failed on exactly that join (`leo: invalid dialogue on line 2324`).

**Leo's court**, same binary and method as at genesis, on original plus `_sol`:

| element | genesis: better / equal / worse | grown: better / equal / worse | verbatim in the paired arm, genesis → grown |
|---|---|---|---|
| earth | 33 / 0 / 17 | 172 / 16 / 80 | 11 of 50 → 27 of 268 |
| water | 33 / 7 / 39 | 144 / 14 / 112 | 28 of 79 → 81 of 270 |
| air | 28 / 5 / 17 | 140 / 13 / 110 | 13 of 50 → 71 of 263 |
| fire | 34 / 11 / 31 | 141 / 19 / 108 | 18 of 76 → 66 of 268 |

Water and fire turn from losing or tying into holding the question; earth and air keep their margin on five times as many held-out items. After the first pass alone the margins were wider on earth (164 / 14 / 54) and fire (139 / 20 / 79); the city-heavy second pass narrowed them, which is a cost of the world entering the corpus, measured rather than hidden.

**Netta's court** on original plus `_sol`, five seeds, `--corridor 1`: SPEECH PASS on all four. Maximum coverage ≥ 32 bytes, genesis → grown: earth 0.2266 → 0.2887, water 0.4006 → 0.3785, air 0.4697 → 0.3541, fire 0.4847 → 0.4834; longest copied match earth 61, water 58, air 56, fire 70 bytes. Fire stays near the ceiling, so its island needs its own anti-copy margin when it is built.
