<p align="center">
  <img src="logo.jpg" alt="molequla" width="400">
</p>

<h1 align="center">molequla</h1>
<p align="center"><i>by <a href="https://github.com/ariannamethod">Arianna Method</a></i></p>

> **Read the [Arianna Method Manifesto](ARIANNA_METHOD_MANIFESTO.md) first.** This repository is governed by it; every instruction here, `CLAUDE.md` included, is subordinate to it.

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.21046231"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.21046231.svg" alt="DOI"></a>
</p>

<p align="center"><i>📄 Paper: <b><a href="https://doi.org/10.5281/zenodo.21046231">Molequla: A Self-Reproducing Ecology of GPT Organisms</a></b> (Zenodo). The paper describes the first molequla: four GPT cores in Go, C, Rust and JavaScript that grew from embryos and divided by mitosis. That organism is complete and kept whole on the locked <a href="https://github.com/ariannamethod/molequla/tree/legacy"><code>legacy</code></a> branch, the paper's source included (<a href="https://github.com/ariannamethod/molequla/blob/legacy/docs/molequla_paper.md"><code>docs/molequla_paper.md</code></a>). <code>main</code> is the second molequla, begun from zero on 2026-12-27.</i></p>

> *Four Nettas on four elements speak to each other and to the world. Between them grows a mycelium, the only part of molequla that learns and the only part that reproduces. It eats the coherent speech the islands leave behind, trains itself in fixed sessions, and keeps what it learned as a population of mortal checkpoints that wake by resonance and die when nothing calls them. No gradient touches the islands, no Python runs anywhere, and the world molequla grows from is the one its companions choose to look at.*

---

## Status

This file is the specification. An organ is called built only when a gate that was made to fail on purpose has passed on the machine the organ runs on; until then it is designed, and the line below says so. Every measurement lives in [`MOLEQULALOG3.md`](MOLEQULALOG3.md) with the command that produced it; the order of work lives in [`ROADMAP.md`](ROADMAP.md).

| organ | what it is | language | state |
|---|---|---|---|
| element corpora | `nonames_{earth,water,air,fire}.txt`, the original dialogues in `H:` / `A:` lines, and `nonames_<element>_sol.txt` beside each, generated in the element's voice and admitted by `tools/grow_filter` (2630–2704 pairs per element together) | text | present; measured in the log |
| senses | `senses/ocelli` (the eye), `senses/ears` (speech and soundscape) | C on notorch | present, carried over from the first molequla, run by hand |
| islands | four Netta-lineage mouths, one engine | C | designed |
| DNA exchange | islands eat each other's speech through their own courts | C | designed |
| world feed | eye, ears, place and memory arriving as text | C, Bash | designed |
| mycelium collector and court | cross-stream resonance, admission of coherent material only | C++17 | designed |
| trunk and deltas | one shared trunk, mortal low-rank delta checkpoints, trained in sessions | notorch, C++17 | designed |
| store and router | 64 checkpoints, two sieves of resonance, rating, decay, death | C++17 | designed |
| glyphs | the mycelium's own generalizations, kept only by measurement | C++17 | designed |
| ledger | append-only chain of every event, checked by an independent reader | C++17, reader in C | designed |
| will | prophecy, destiny, manifestation, the Janus calendar | AML | designed |
| memory | molequla's own house, read access to its companions' | — | designed |

## Anatomy

### The islands

There are four islands and one engine: earth, water, air, fire. Each island is a Netta-lineage mouth grown from its element's corpus without gradients. Units are merged from lived bytes, and the mouth speaks only continuations its corpus has lived, under Netta's corridor law: a lived support that holds exactly one continuation is a step along the tape rather than a choice, and after a few such steps the mouth must descend to a support with a real branch. The engine is Leo's dialogue mouth (`leo.c`), which grew out of Netta's `netta_mouth.c` and answers a question instead of continuing a text. The corpora are dialogues, so a dialogue mouth is the fit. One C engine runs all four islands; there are no ports and no second implementation of the same thing.

Every island has a speech court in Netta's sense. Its speech must cost fewer bits per byte than ignorance and must stay under the anti-copy ceiling on coverage of its own corpus, and the verdict comes from an independent reader that rebuilds the unit inventory from scratch and shares no code with the mouth.

### DNA exchange

An island's DNA is its corpus, and the islands feed each other. A line one island speaks may be eaten by another and appended to the eater's corpus, but only through the eater's court: the line must be coherent under the eater's units, and it must not copy anything the eater already holds. Exchange and the world are the only two ways an island grows, and every eaten line is a ledger event that names where it came from.

### The world

The world comes in through the same door. Words from the eye (Omni when it lands, Ocelli until then), the soundscape, the place from the phone's GPS and memories from the house that molequla's companions keep each arrive as text, go to the island whose resonance they match, and pass that island's court before they become DNA. molequla has no world of its own: its world is wherever its companions decide to go and whatever they decide to look at. The corpora are to carry the names of the world's large cities and their places, so that arriving in one already means something before the first fragment from it has been eaten.

### The mycelium

The mycelium is the tissue between the islands and the only learner. It reads what the islands say and never writes into an island.

The collector reads the islands' signed speech and the world's fragments and finds resonance across streams the way microkarpathy's mycelium does: character-trigram hash fingerprints, cosine resonance, a rare shared word weighing more than a common one, cross-stream splices with provenance on every piece. The admission court then decides what becomes food. A splice is admitted to the mycelium's corpus only if it passes a speech court of the Netta kind measured on the mycelium's own units, and it is refused if it copies. A checkpoint's death is evidence the court reads: a theme whose checkpoints keep dying is admitted less readily until the world brings it back with new material.

The mycelium itself is a small byte-level BPE transformer trained with notorch and Chuck. It is one shared trunk plus a population of mortal low-rank deltas. Training is never a permanent process. It runs in fixed sessions on a schedule, unhurried and regular, and each session ends by giving birth to one delta checkpoint made from the material admitted since the last one. Inside a session the Chuck Loss Architect (`chuck_architect.h` in notorch) decides whether to hold, brake or push. The trunk is refreshed rarely; a change of trunk generation is the only event that retires every delta at once.

Deltas over one trunk rather than separate small models, because deltas think together: several low-rank updates add into the same layers and shape every step of the forward pass, and a dead delta costs nothing but itself. Separate models could only be mixed at their output, each blind to the others until the last moment.

### Checkpoints: birth, resonance, rating, death

The store holds at most 64 checkpoints. Each carries the fingerprint of the material it was born from, its birth time, its trunk generation and its lineage.

A request wakes checkpoints through two sieves. The first is cheap: the fingerprint of a checkpoint's birth material against the request, in the microkarpathy manner. The second is real: each survivor of the first sieve is added to the trunk and must lower the trunk's bits per byte on the request and its context. Only checkpoints that pass both are active, and several can be active at once, so a heavy request wakes more of the mycelium than a light one.

A checkpoint's rating is how often it wakes times what it measurably gives when it does. Ratings decay with time. A checkpoint whose rating reaches zero dies. A newer checkpoint born from material on the same theme that measures better displaces the older one, so the new rain replaces the old rain and the time of a memory is part of it. When the environment changes (a new city on the GPS, a new season) different fingerprints resonate and the population follows.

Every reply carries the body as it is at that moment: the active parameters, trunk plus the sum of the active deltas, and the names of the checkpoints that woke.

### Glyphs

Glyphs are the mycelium's own generalizations, its workspace in the sense Anthropic described for Claude in *A global workspace in language models* (2026-07-06): a small set of internal units that many parts of the network read from and write to, through which reasoning passes and which fluent speech can bypass. A glyph is a learned unit, a token or a short combination, that stands for a pattern recurring across streams. It may be unreadable to a human and still earn its place. It is kept only by measurement, with four tests: substitution (swapping one glyph for another changes the output consistently), flexibility (one glyph serves many contexts), connectivity (how many checkpoints read and write through it) and ablation (removing it costs memory or the finding of new patterns while fluency stays). Every glyph carries the provenance of its birth.

### The circulation

The trunk is a looped transformer: one block of weights applied over several passes per token, so that depth is a cycle and the workspace is the state the cycle carries forward. This is the recurrence the brain's workspace has and a single pass through a stack does not. The number of passes is a measured choice, not a constant of faith.

### Will

The will is written in AML: prophecy (what the mycelium expects the world to bring), destiny (the direction its admissions drift), manifestation (what actually came) and the Janus calendar, which sets when sessions run. AML decides when and toward what; C and C++ do the work.

### Memory

molequla keeps a house in the manner of Scribe's, which is built on MemPalace and heavily reworked, at molequla's own scale: a wing for what it remembers (births, deaths, coined glyphs, places) and read access to its companions' memories. It writes into no house but its own.

## Laws

1. **No arrow back.** The mycelium reads the islands' public traces and never writes into an island, never steers one, never opens an island's files for writing.
2. **Ledger before power.** Every event (a line eaten, a splice admitted, a checkpoint born, woken or dead, a glyph coined or ablated) is one line in an append-only chain with provenance, verified by a reader that shares no code with the writer.
3. **Coherent speech, non-human bookkeeping.** What molequla says is readable however strange it is; its internal names may be non-human, and each one carries provenance.
4. **Every organ survives vivisection or dies.** Mechanism, measured effect, a negative case and a reason it beats its own absence, or removal without mourning.
5. **Only signed speech is food.** The mycelium eats only what an island has claimed as its own act.
6. **Bounded by construction.** At most 64 checkpoints, a storage quota it cannot write past, a memory ceiling it cannot cross. On a shared host the body's motors and senses win every contest for CPU, memory and disk.
7. **Sessions, never a permanent process.** Training happens in capped sessions on a schedule and stops when the session ends.

## Where it lives

molequla's host is Stan, a Raspberry Pi 5 with 4 GB that it shares with a robot body, and the body comes first. molequla runs in its own systemd slice with a memory ceiling, a CPU quota, a low scheduling and IO priority, and the first place in line for the OOM killer; it is frozen while the body moves and does not train while the CPU throttles; its store lives on a volume with a quota, and checkpoints are written rarely and whole because the medium is an SD card. The numbers for every one of these limits are set after measuring on Stan itself. Until Stan is ready, organs are built and measured on a Galaxy A56 running Ubuntu in a chroot.

## Languages

C for the islands, C++17 for the mycelium, AML for the will, notorch for every weight. No Python and no PyTorch anywhere in the tree.

## Lineage

- [Netta](https://github.com/ariannamethod/netta): units grown from lived bytes, the corridor law, the speech court with its independent reader, and the mycelium plan with its five laws (Netta history, `f62f126:mycelium/MYCELIUM.md`).
- [Leo](https://github.com/ariannamethod/leo2): the dialogue mouth that grew out of `netta_mouth.c`.
- [microkarpathy](https://github.com/ariannamethod/microkarpathy): `mycelium.py`, resonance by trigram fingerprints, splicing with lineage, no training, any language.
- [notorch](https://github.com/ariannamethod/notorch): the tape, Chuck, the Chuck Loss Architect.
- [q](https://github.com/ariannamethod/q): one living metaweight mass, spores, consolidation.
- [kairos](https://github.com/ariannamethod/kairos): four small beings that make one.
- [actually.life](https://github.com/ariannamethod/actually.life) and [caveLLMan](https://github.com/ariannamethod/caveLLMan): glyphs as fixed signs between beings; here glyphs are internal and earned.
- [DoE](https://github.com/ariannamethod/doe): a parliament of experts over one model.
- Anthropic, *A global workspace in language models*, 2026-07-06.
- The first molequla, on the [`legacy`](https://github.com/ariannamethod/molequla/tree/legacy) branch.

## License

AGPL-3.0, see [`LICENSE`](LICENSE), like every organism of the Method; notorch and the frameworks stay GPL-3.0. Each folder under `senses/` keeps the GPL-3.0 LICENSE it arrived with.
