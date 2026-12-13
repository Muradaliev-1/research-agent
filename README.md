# 🔬 Research Agent — a research assistant that checks itself

> An LLM agent system that searches real scientific papers, reads them, and writes a cited report — then **fact-checks its own report against the passages it actually read**, **shows where the papers contradict each other**, and **maps who cites whom**. On top of it: an experimental **Bridge Finder** that looks for solutions to a problem in *distant* scientific fields.
>
> Built with **LangChain + LangGraph**, runs **100% free and local** (Ollama `qwen3:8b` on a 6 GB laptop GPU, free public APIs, no keys).

**Design idea:** a small local model is good at language and bad at bookkeeping. So the LLM only answers *narrow* questions, and **code does everything that can be checked** — numbering, ranking, counting, and verifying that every quote the LLM gives really appears in the source.

## Results at a glance
Every component has a test or a measured before/after — including the parts that do not work yet.

| Component | What it does | Measured result |
|---|---|---|
| 🧪 **Verifier** (v0.2) | Splits the report into claims; an LLM judge compares each with the passages read; code checks the judge's quotes verbatim | Test on real reports with known errors: **0/2 false alarms**, 2/4 known errors caught (a judge that flags everything would be useless) |
| ⚔️ **Contradiction detector** (v0.3) | Extracts findings with quotes, pairs them by code, LLM judges agree / contradict + likely reason | **3/3** on replication-crisis pairs (power posing, ego depletion) — partly fitted, see caveat |
| 🔎 **Counter-evidence search** (v0.3.1) | Code searches for replications / meta-analyses of the claim | Mozart-effect question: disagreements found **0 → 1** (a meta-analysis the agent had missed) |
| 🕸️ **Citation map** (v0.4) | Code-only (no LLM): citations between papers + *shared foundations* | Found the 1993 paper that started the Mozart effect, though no paper in the report cites another |
| 🌉 **Bridge Finder** (v1.0, in progress) | Problem → structural skeleton → distant fields → papers → "has anyone built this bridge?" | Clean history test: for *information search* (pre-1993 data only) it found **optimal foraging theory** — the real 1990s bridge — a paper cited 4,054 times by then, **0 times from computer science** |
| 🤔 **Skeptic** (Bridge Finder) | Rejects look-alike analogies; every mapping needs a verbatim quote | Calibrated on 9 labelled pairs: **2/4** true bridges found, **1/5** false alarms (was 0/4) |

## Architecture
```mermaid
flowchart LR
    Q([question]) --> P[planner<br/><i>LLM: search phrases</i>]
    P --> CE[counter-evidence<br/><i>code: replications,<br/>meta-analyses</i>]
    CE --> R[researcher<br/><i>LLM agent with tools</i>]
    R -->|code: fewer than 2<br/>papers read?| R
    R --> V[verifier<br/><i>LLM judge + code<br/>quote check</i>]
    V --> C[contradictions<br/><i>LLM judge + code pairing</i>]
    C --> M[citation map<br/><i>code only</i>]
    M --> F([cited report<br/>+ HTML map])
    R -. tools .- T[(OpenAlex · arXiv ·<br/>Europe PMC · NCBI · web)]
```

The Bridge Finder (`bridge.py`) is a separate pipeline: **Abstractor** (LLM) → **Explorer** (code) → **Novelty checker** (code) → **Skeptic** (LLM + code quote check) → **Dreamer** (LLM, idea grounded in a quoted mechanism).

![Citation map of a real run: papers in the report (blue), counter-evidence (orange), shared foundations (grey), laid out by publication year](docs/citation-map.png)
*Citation map from a real run ("Does sleep deprivation impair working memory?"): x axis = year, circle size = citations. Interactive HTML, no libraries, works offline.*

## Quick start
```bash
pip install -r requirements.txt && ollama pull qwen3:8b
python agent.py "Does listening to Mozart improve spatial reasoning?"
python bridge.py --before 1993 "A person searching for information reads documents from one source, gets diminishing returns, and must decide when to leave it for another."
```
Full setup below ([Setup](#setup)). **Tech:** Python · LangChain (`create_agent`, tool calling, structured output) · LangGraph (`StateGraph`, conditional loops) · Ollama · OpenAlex / arXiv / Europe PMC APIs · pypdf.

---

## Example run
A real run of the research agent (shortened):
```
$ python agent.py "How has neuroscience inspired artificial intelligence research?"

🧭 Interpretation: Asks about the influence of neuroscience findings and principles on the development and design of AI systems.
🔤 Search terms: neuroscience AI research, neural networks AI inspiration, brain-inspired AI algorithms

  🔧 openalex_search(query='neuroscience AI research', count=8, by_citations=True)
  🔧 read_paper(source='10', question='main results and limitations')
     ↳ 173 chars received          ← could not be read (publisher blocks the PDF)
  🔧 read_paper(source='16', question='main results and limitations')
     ↳ 3313 chars received

🔁 Only 1 paper(s) could be read (need 2) → searching again (round 2)
  ...
🧪 Verifying: checking every claim against the passages the agent read...
  ⚠️ 1/5 Neuroscience has significantly influenced artificial intelligence (AI)…
  ✅ 2/5 Neural network architectures are heavily inspired by the brain's str…
  ...
## 🧪 Verification summary
**Claims verified against the source passages: 4 of 5**
```
Full report: [`examples/neuroscience-inspired-ai.md`](examples/neuroscience-inspired-ai.md)

## How it works
An LLM trying to "remember" papers on its own makes things up. Here the LLM gets **real tools** and decides by itself which one to use when:

| Tool | What it does | Backed by |
|---|---|---|
| `openalex_search` | Searches 250M+ works **with citation counts**; ranks by relevance × log(citations) | OpenAlex API |
| `arxiv_search` | Searches recent preprints | arXiv API |
| `read_paper` | Reads the full text, returns **the parts most relevant to the question, with page/section** | open PDF → Europe PMC → NCBI BioC |
| `web_search` | General web search | ddgs (Bing/DuckDuckGo/Brave) |

The whole flow is a LangGraph `StateGraph`:

```
planner → researcher ⟲ (code: at least 2 papers read?) → verifier → contradictions → citation_map → final_report
```

- **planner** — interprets the question in one sentence and produces 2-3 English search phrases (printed, so a misreading is visible up front), plus one *counter-evidence* phrase. **Code** then runs that search itself — no year limit, closed-access papers included — and keeps up to 3 replications / meta-analyses / critiques that have an abstract.
- **researcher** — a tool-calling agent (`create_agent`) that searches, reads and drafts the report.
- **loop** — *code* counts how many papers were actually read; if fewer than 2, the researcher gets one more round with a list of what could / could not be read.
- **verifier** — checks every claim (see below).
- **contradictions** — looks for places where the papers disagree (see v0.3 below).
- **citation_map** — code fetches the papers' reference lists from OpenAlex and builds the citation map (see v0.4 below).
- **final_report** — adds the ⚠️/❓ marks, a verification summary, the disagreements, and the source list.

### Design rule: let code do what a small model is bad at
The default model is an 8B model running on a laptop GPU. It is decent at language, bad at bookkeeping. So everything deterministic is done by code, not by the LLM:

| Task | Done by |
|---|---|
| Source numbering and the "Sources" section | code (numbers can never be mixed up) |
| Blocking repeated identical searches | code (the tool answers "you already did this, read a paper now") |
| Counting papers actually read, deciding to search again | code (the model ignored "read at least 2 papers") |
| Ranking search results | code (relevance × log(citations)) |
| Removing repeated lines (an 8B model sometimes loops) | code |
| Splitting the report into claims, finding the cited passages, counting | code |
| "Does this passage support this claim?" | **LLM** — one narrow question at a time |

## 🧪 v0.2: the report fact-checks itself
LLMs hallucinate even when they cite: the citation is right, but the sentence says something the source does not.
So after the report is written, **a separate verifier** compares every claim with the passages **the agent actually read**:

| Step | Done by | Why |
|---|---|---|
| Keep the passages that were read (evidence store) | code | The model should be judged only on what it saw |
| Split the report into claims, find the cited source's passages | code | Deterministic |
| "Do these passages support this claim?" → supported / partial / unsupported | LLM (judge) | A single narrow question: manageable for a small model |
| Does the judge's quote appear **verbatim** in the passage? | code | The judge can hallucinate too; even a one-word change (rice → barley) is caught |
| Marks, counts, summary table | code | |

Hallucinations are **not deleted, they are marked** — the reader sees what is doubtful and what the source actually says:

```
- ... targeted mutations in plants such as barley ... [6]. ⚠️ *[not supported: ... — source says: "transgenic rice with mutations ..."]*

## 🧪 Verification summary
**Claims verified against the source passages: 0 of 3**
```

**Test** (`test_verifier.py`): two real reports produced by v0.1 that contain known errors
(one wrote "barley" for a rice paper; one inverted a paper's conclusion). They are in `fixtures/` — they are in Turkish, because v0.1 wrote Turkish reports at the time, which also tests that the verifier can compare a claim with a source in another language.

| | Result |
|---|---|
| Known errors caught | **3 / 4** |
| False alarms on correct claims | **0 / 2** |

Lessons learned (honest notes):
- With the judge's **thinking mode** off, it could not tell right from wrong (it called almost everything "partial"); with it on, it could → on by default (~70 s per claim).
- The error that slipped through: a claim listing barley among the edited plants was marked supported — the judge matched it to the source's list of plants (which has rice, not barley).
- Tried and reverted: having the judge translate the claim's key terms into English and checking them in code. The model did not translate them → every claim got a false alarm. A verifier with no false alarms is worth more than one that flags everything.
- The judge is **not fully deterministic**: in one run it gave three different verdicts to three identical claims, despite temperature 0.

## v0.2.1: a stronger researcher
Same questions, before → after:

| | v0.2 | v0.2.1 |
|---|---|---|
| "How has neuroscience inspired AI research?" — papers read | 1 (off-topic) | 2-5 (on-topic: e.g. *Brain-inspired AI Agent*) |
| — claims verified | 0 of 3 | 2 of 5 (1 flagged as unsupported) |
| "Most influential CRISPR studies in agriculture" — claims | contained the "barley" error | 2 ✅, 2 ❓, 0 ⚠️ |

What changed: the planner node, the read-count loop, open-access-only search (readable results went from 3/6 to 6/6 in a test query), relevance × log(citations) ranking (citation-only ranking surfaced popular off-topic papers; relevance-only lost the field's landmark papers), and duplicate-line removal.

## ⚔️ v0.3: where do the papers disagree?
Science moves through disagreement: an original study finds an effect, a large replication does not. v0.3 adds a step that surfaces this, using the same pattern as the verifier — the LLM answers narrow questions, **code** does the rest and checks the LLM's work.

1. **Extract findings** (LLM, 1 call per paper): 1-3 main findings + a verbatim quote. *Code* drops any finding whose quote is not in the source, and any sentence that only *reports another study's* result ("In their study…", "et al.", "previous studies…") — the model kept passing those off as the paper's own finding.
2. **Pair them** (code): findings from different papers on the same subject (shared title words + shared content words). Comparing every pair with the LLM would be far too slow.
3. **Compare** (LLM judge, 1 narrow question per pair): `agree` / `contradict` / `unrelated` + the most likely reason. The judge sees the paper titles, because a finding like "the average effect size was zero" doesn't name its subject.
4. **Report section** (code): both quotes side by side + possible reason; if there is no disagreement it says so.

```
## ⚔️ Where the sources disagree
- **[3] vs [4]** — [3] reports a significant ego-depletion effect, while [4] finds d = 0.04 with a 95% CI including zero.
  - [3]: "people who forced themselves to eat radishes instead of tempting chocolates subsequently quit faster…"
  - [4]: "The size of the ego-depletion effect was small with 95% confidence intervals (CIs) that encompassed zero…"
  - *Possible reason:* small original sample vs. large preregistered replication
```

**Test** (`test_contradictions.py`): well-known disagreements from psychology's replication crisis, added by DOI (not by search):

| Pair | Expected | Run 1 | Final |
|---|---|---|---|
| Carney 2010 (power posing changes hormones) ↔ Simmons & Simonsohn 2017 (p-curve: no evidential value) | contradict | ✘ agree | ✔ contradict |
| Baumeister 1998 (ego depletion) ↔ Hagger 2016 (multilab replication, d ≈ 0) | contradict | ✘ not even paired | ✔ contradict |
| Hagger 2016 ↔ Carter 2015 (both: little or no effect) — *false-alarm check* | agree | ✔ agree | ✔ agree |
| Candidate pairs across different topics (should be 0) | 0 | 0 → 9 after a looser matcher | 0 |

What went wrong along the way, and the fix:
- Simmons' abstract *describes* Carney's result ("In their study, participants… had higher testosterone"); the model extracted it as Simmons' own finding and then judged the two papers to **agree**. → code filter for reported results.
- Generic words ("low", "risk", "size", "meta") paired unrelated papers. → the two titles must share a meaningful word.
- The judge called "effect size zero" vs. "power posing raised testosterone" *unrelated* (different questions). → titles as context, plus a rule: a replication/meta-analysis that finds no evidence for an effect contradicts a study reporting it.
- That rule then made the judge call two *null* results a contradiction ("small effect, CI includes zero" vs. "very little evidence"). → a second rule: two findings that both report no/weak evidence **agree**.
- The model occasionally returns broken JSON → one retry.

**Honest caveat:** those two judge rules were written while looking at this test, so 3/3 is partly fitted to it (the rules name no topic, but the wording is close). On a topic outside the test set ("Does listening to Mozart improve spatial reasoning?") the detector worked correctly but found **no** contradiction — because the researcher only read two recent papers that agree; the 1999 meta-analysis that challenged the Mozart effect was never retrieved. **The detector can only find disagreements between papers that were actually read.**

### v0.3.1: searching for counter-evidence
So the planner now also writes a counter-evidence search phrase (e.g. `Mozart effect meta analysis`), and **code** runs it — the model had limited its own search to "2010 or later" and never saw the 1999 failures to replicate. The papers found are handed to the researcher ("the claim may be contested") and always go to the contradiction detector; closed-access papers are fine, their abstract is enough.

Same question, before → after:

| "Does listening to Mozart improve spatial reasoning?" | v0.3 | v0.3.1 |
|---|---|---|
| Papers used | 2 recent papers, both supportive | + a 2023 multiverse meta-analysis ("…perpetuate the Mozart effect myth") |
| Short answer | "can temporarily enhance spatial reasoning, but debated" | "the evidence is **contested** … little support for a specific Mozart effect" |
| Disagreements found | none | **1**: "BGM significantly improves spatial reasoning" ↔ "only little reason to suspect a specific Mozart effect" |

The verifier flagged 2 of the 4 claims in that report. Re-running the judge showed why: its quote was not made up — it stitched three real sentences of the abstract together, skipping one in between, and the code searched for the quote as one block. Fix: the quote is now checked **sentence by sentence**, each sentence still verbatim — a fabricated or altered sentence is still caught. Verifier test after the fix: 2/4 errors caught, 0/2 false alarms (the missed claim is the judge itself: its reason says "the claim says wheat, the source says rice" but its verdict is still `supported`).

## 🕸️ v0.4: citation map
After the report, **code** (no LLM) pulls every paper's reference list from OpenAlex (`referenced_works`) and draws who cites whom. The report gets a short text summary, and a self-contained interactive HTML file is saved next to it (no libraries, works offline).

It shows three things:
- **Citations between the papers** in the report (arrows).
- **Shared foundations**: older works cited by 2+ of the papers — the common ground a field builds on, found without asking the model anything.
- The contradiction detector's results: red edge = the findings contradict, green dashed = they agree.

x axis = publication year (so citations flow back in time), circle size = citation count, orange = counter-evidence papers. Hover for the title, click to open the paper.

Example (`"Does sleep deprivation impair working memory?"`, 13 nodes, 27 citation links):
```
## 🕸️ Citation map
Citations between the papers:
- [3] cites [1]
- [9] cites [1]

Shared foundations (older works cited by 2+ of the papers):
- Effects of Sleep Deprivation on Performance: A Meta-Analysis (1996) — cited by [1], [2], [3]
- Altered brain response to verbal learning following sleep deprivation (2000) — cited by [1], [2], [3], [10]
- ...
```
On the Mozart question, the three papers in the report never cite each other, but the map found what they share: *Music and spatial task performance* (1993), the paper that started the Mozart effect.

## 🌉 v1.0 (in progress): Bridge Finder — Abstractor → Explorer → Novelty checker → Skeptic → Dreamer
The long-term goal: take a problem, strip it down to its **structural skeleton**, find a **distant field** that already studies the same skeleton, and check whether anyone has built that bridge before. Big discoveries often come from such combinations (Uzzi et al. 2013, *Science*).

```bash
python bridge.py "problem description"
python bridge.py --before 1983 "problem description"   # history test: only works published before 1983
python bridge.py --explore-only "problem description"  # skip Skeptic + Dreamer (fast, ~3 min)
```
- **Abstractor** (LLM) — skeleton (objects, relations, goal, constraints) + 4-6 far-away fields, each with a search phrase **in that field's own vocabulary**. Code drops phrases that just reuse the problem's words, and asks again in a narrow question if the model copies the whole problem.
- **Explorer** (code) — finds the problem's own field (most common OpenAlex field among its own search results), searches each phrase, drops off-topic hits (at least 2 of the phrase's words must be in the title/abstract) and papers from the problem's own field; shortens long phrases if they return nothing.
- **Novelty checker** (code) — for each paper: *how many works from the problem's field cite it?* One OpenAlex count (`cites:` + field filter). 0 → 🌉 new bridge, <5% → 🌱 rare, more → 🛣️ known. If the field is unknown, it says ❔ instead of guessing.

**History test** — *simulated annealing* (1983) came from seeing chip layout as a physics problem. Given only the problem (no hint) and only pre-1983 papers:
```
🏠 Problem's own field (code): Engineering
🔭 physics: 'metastable states in spin glass energy landscapes'
   🌉 new bridge [Physics and Astronomy] Metastable states in spin glasses (1980) — 0 of 397 citations from Engineering
🔭 biology: 'protein folding pathways with local minima'
   🌉 new bridge [Biochemistry...] A simplified representation of protein conformations ... (1976) — 0 of 1211 citations from Engineering
```
In 3 of 3 runs the model proposed **spin glasses** — the analogy Kirkpatrick et al. actually used — and the code confirms nobody in engineering cited that work before 1983.
Honest status: half a pass. It finds the right *field*, not yet the *method*, and "nobody cited it" is not the same as "it is a deep match" — so step 2 adds two more agents.

### Step 2: Skeptic + Dreamer
- **Skeptic** — (1) the LLM maps every skeleton element to something in the paper and must copy the words that show it; code checks each quote is verbatim and that no quote is reused. (2) A narrow yes/no question: *does the paper itself state the problem's **core difficulty**?* (written by the Abstractor in field-neutral words), again with a verbatim quote checked by code. ~~Deep = at least half matched AND the core difficulty found~~ → after calibration (step 4): **deep = at least half of the skeleton matched**.
- **Dreamer** — only for deep bridges: one concrete idea + a test, built on a mechanism quoted verbatim from the paper's abstract (code flags it ⚠️ if the quote is not there).

What happened:
| Run | Skeptic | Dreamer |
|---|---|---|
| Mapping only | ❌ too lenient: a *Gothic screenwriting* paper got 5/7, a *food product* paper 6/7 → "deep". The quotes were real; the mapping was nonsense ("completeness" ↔ "cost"). Generic elements like "units" match anything. | From Levinthal's *Are there pathways for protein folding?* (1968): *"non-local moves … with a probability that decreases exponentially with time"* — the core of simulated annealing. **But** its test said "a modified simulated annealing algorithm": the model knows the 1983 answer from training, so the history test is **contaminated** for this famous case. |
| + core-difficulty check | First try: asked in the problem's own words → said "no" even to Levinthal. Asked in field-neutral words → Levinthal ✔ yes (verbatim quote), Gothic ✘, food ✘. In the full run: **no false "deep"** — but also no true one, because that run's search phrases found weaker papers (LLM output varies between runs). | (not reached) |

The bottleneck is now the **Explorer**: the same problem gives different search phrases on each run, and pre-1983 OpenAlex search is noisy. And a history test needs cases the model has *not* memorised.

### Step 3: a steadier Explorer + a clean history test
**Measured first:** the same problem, Explorer only (`--explore-only`), 3 runs → **0 shared papers** between any two runs. The proposed *fields* were almost the same each time; the *search phrases* were long, different sentences, and OpenAlex returned different papers for each.

**Fix:** for every field the Abstractor also gives an **anchor** — the standard 1-3 word name of the system in that field ("spin glass", "protein folding"). Code searches the anchor and the phrase separately, merges, keeps a hit only if the anchor's words are in its title/abstract, and ranks papers found by both searches first.
**Result:** shared papers between runs 0/29 → 1-3/28. Not stable yet — but **the same anchor now always returns the same papers**; the remaining variation is the model choosing a different anchor ("Ising model" instead of "spin glass").

**A clean history test — information foraging.** In the 1990s, Pirolli & Card explained how people search for information with **optimal foraging theory** from ecology. Contamination probe first: asked directly which theory to borrow, the model says *"optimal stopping"* — it has not memorised this bridge (for the computer-virus → epidemic bridge it answers "SIR model" at once, so that one is out).
```
python bridge.py --before 1993 "A person searching for information reads documents from one source, gets diminishing returns, and must decide when to leave that source and move to another. ..."

🏠 Problem's own field (code): Computer Science
🔭 evolutionary_biology: anchor 'Optimal Foraging' + 'switching between prey types with diminishing returns'
   🌉 new bridge 🤏 partial · depth 4/7  Optimal Foraging: A Selective Review of Theory and Tests (1977) — 0 of 4054 citations from Computer Science
   🌉 new bridge 🤏 partial · depth 4/7  Optimal Foraging: Field Tests of Diet Choice and Habitat Switching (1981)
        source ↔ habitats — "switch habitats when the profitability of one drops below that of another"
```
✅ The Explorer found the right field and the right papers, and the Novelty checker correctly says nobody in computer science had cited them before 1993.
❌ The Skeptic was now **too strict**: the foraging papers matched 4-5/7 elements with good quotes, but failed the core-difficulty question, so none counted as "deep" and the Dreamer never ran. In the annealing test the Skeptic was too lenient; here too strict. Tuning it run by run would be fitting it to the test (the trap from v0.3) — the honest next step is a small **labelled set of deep/shallow pairs** to calibrate it.

### Step 4: calibrating the Skeptic on a labelled set (`test_skeptic.py`)
Instead of tuning on single runs, 9 hand-labelled (problem, paper) pairs — 4 real bridges (e.g. Levinthal's protein-folding paradox ↔ placement; Pyke's optimal foraging ↔ information search) and 5 look-alikes — are judged once, and candidate decision rules are compared offline on the saved results:

| Rule for "deep" | True bridges found | False "deep" |
|---|---|---|
| depth ≥ 0.5 AND core difficulty (old) | 0/4 | 0/5 |
| **depth ≥ 0.5 (now used)** | **2/4** | **1/5** |
| core difficulty only | 0/4 | 0/5 |

The core-difficulty question answered **"no" for all 9 papers** — it did not separate anything, it only blocked. So it was dropped from the decision. Depth alone is a weak signal (true bridges scored 0.43-0.71, look-alikes 0-0.57), and 9 pairs is a small set — this is an honest baseline, not a solved problem.

Also: these test runs used up OpenAlex's **free daily quota** (no key, shared per IP) → HTTP 429. The code now retries and stops with a clear message.

What went wrong on the way (and was fixed in code):
1. The model copied the whole problem as its "own field" search phrase → field unknown → **everything was labelled "new bridge" without data**. Now: a narrow follow-up question, and unknown field → ❔.
2. Pre-1983 search returned junk ("El patio andaluz") — old papers rarely have abstracts in OpenAlex → on-topic word filter.
3. Long phrases returned nothing → code shortens them (without stopwords).

## Setup
```bash
python -m venv venv
venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env           # Mac/Linux: cp .env.example .env
```
Run the LLM locally (no account or key needed):
1. Install [Ollama](https://ollama.com/download) (Windows: `winget install Ollama.Ollama`)
2. Pull the model: `ollama pull qwen3:8b` (~5 GB; a GPU with 6 GB+ VRAM is recommended)

OpenAlex works without a key (~100 searches/day). You can optionally add `OPENALEX_API_KEY` to `.env`.

## Usage
```bash
python agent.py "What are the most influential studies on CRISPR in agriculture?"
python agent.py --fast "..."      # skip verification + contradictions (the citation map is still built)
python test_verifier.py           # verifier test
python test_contradictions.py     # contradiction detector test
```
Reports are saved as Markdown to `REPORT_DIR` (default: `reports/`).

## Switching models
One line in `.env`:
```
MODEL=ollama:qwen3:8b                   # local, free (default)
MODEL=groq:openai/gpt-oss-120b          # cloud, free tier, stronger (needs GROQ_API_KEY)
MODEL=anthropic:claude-sonnet-5-5       # paid, strongest (pip install langchain-anthropic)
```

## Known limitations
- A local 8B model is much weaker than large models: reports can be shallow and it occasionally mistranslates or fabricates (→ that is what the verifier is for). On a laptop GPU a run takes ~3-4 min of research + ~70 s per claim of verification.
- Verification only uses the passages that were read: a correct statement from an unread part of a paper can show up as "not supported".
- Only open-access papers can be read; some publishers block PDF downloads (then the PMC full-text APIs are tried). Full-text APIs have no page numbers, so those citations use section names: `[3, Results]`. A field's key paper is sometimes unreadable (e.g. a 403 from the publisher, no repository copy).
- Contradictions are only found between papers in the source set; the counter-evidence search helps, but only finds papers whose abstract is in OpenAlex. The contradiction step adds ~1 min per compared pair.
- The citation map only knows what OpenAlex knows: web pages and papers missing from OpenAlex appear without citation data (faded), and reference lists can be incomplete.
- `read_paper` picks relevant chunks with simple keyword matching (embeddings would do better).

## Roadmap
- [x] **v0.1** — Search + full-text reading + cited report
- [x] **v0.2** — 🧪 Verified claims: a separate verifier checks every claim against the passages read and marks hallucinations
- [x] **v0.2.1** — Stronger researcher: planner, read-count loop, better ranking
- [x] **v0.3** — ⚔️ Contradiction detector: finds where papers disagree, with both quotes and a likely reason
- [x] **v0.3.1** — Counter-evidence search (replications / meta-analyses) run by code
- [x] **v0.4** — 🕸️ Citation map: who cites whom + shared foundations, as an offline interactive HTML graph
- [ ] **v1.0** — 🌉 Scientific Bridge Finder: proposes cross-disciplinary connections
  - [x] step 1: Abstractor → Explorer → Novelty checker (`bridge.py`, history test half-passed)
  - [x] step 2: Skeptic (quoted mapping + core-difficulty check) + Dreamer (idea grounded in a quoted mechanism)
  - [x] step 3: steadier Explorer (anchor + phrase, merged) + a clean history test (information foraging: right field found)
  - [x] step 4: calibrate the Skeptic on a labelled set of deep/shallow pairs (core check dropped: 0/4 → 2/4 found)
