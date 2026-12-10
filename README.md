# 🔬 Research Agent

> An LLM research agent that searches real papers (OpenAlex + arXiv), reads them, writes a cited report — and then **fact-checks its own report against the passages it actually read**, flagging hallucinations. Built with LangChain + LangGraph, runs **100% free and local** with Ollama (no API keys needed).

You ask a question. The agent finds **real papers**, reads their full text, and writes a report where every claim is tied to a source (and a page or section). Then a separate verifier checks each claim against the text the agent actually saw.

A real run (shortened):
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
planner → researcher ⟲ (code: at least 2 papers read?) → verifier → final_report
```

- **planner** — interprets the question in one sentence and produces 2-3 English search phrases (printed, so a misreading is visible up front).
- **researcher** — a tool-calling agent (`create_agent`) that searches, reads and drafts the report.
- **loop** — *code* counts how many papers were actually read; if fewer than 2, the researcher gets one more round with a list of what could / could not be read.
- **verifier** — checks every claim (see below).
- **final_report** — adds the ⚠️/❓ marks, a verification summary, and the source list.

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
python agent.py --fast "..."      # skip verification (v0.1 behaviour)
python test_verifier.py           # verifier test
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
- `read_paper` picks relevant chunks with simple keyword matching (embeddings would do better).

## Roadmap
- [x] **v0.1** — Search + full-text reading + cited report
- [x] **v0.2** — 🧪 Verified claims: a separate verifier checks every claim against the passages read and marks hallucinations
- [x] **v0.2.1** — Stronger researcher: planner, read-count loop, better ranking
- [ ] **v0.3** — ⚔️ Contradiction detector: finds where papers disagree with each other
- [ ] **v0.4** — 🕸️ Citation map (interactive graph)
- [ ] **v1.0** — 🌉 Scientific Bridge Finder: proposes cross-disciplinary connections
