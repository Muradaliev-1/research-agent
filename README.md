# Research Agent

A learning project: an LLM agent that searches scientific papers, reads them, and writes a short report with citations. After writing, it checks its own claims against the text it actually read and points out where the papers disagree.

Runs fully local and free: [Ollama](https://ollama.com) (`qwen3:8b`), LangChain + LangGraph, and free public APIs (OpenAlex, arXiv, Europe PMC). No API keys needed.

## What it does
1. **Search and read** — finds papers via OpenAlex/arXiv, reads the open-access full text, and keeps the relevant passages (with page or section).
2. **Write a cited report** — every claim points to a source.
3. **Verify** — a second LLM call compares each claim with the passages that were read; unsupported claims are marked, not hidden.
4. **Find disagreements** — compares findings across papers and reports where they contradict (e.g. an original study vs. a failed replication). It also searches for replications and meta-analyses on purpose.
5. **Citation map** — an interactive HTML graph of who cites whom, built from OpenAlex data (no LLM).

![Citation map from a real run](docs/citation-map.png)

## How it is built
```mermaid
flowchart TD
    Q([question]) --> P[planner]
    P --> R[researcher<br/><i>agent with search/read tools</i>]
    R -->|fewer than 2 papers read| R
    R --> V[verifier]
    V --> C[contradictions]
    C --> M[citation map]
    M --> F([report + HTML map])
```

The main design choice: an 8B local model is fine with language but unreliable at bookkeeping. So the LLM only answers small, specific questions, and plain code does the rest — numbering sources, ranking results, counting what was read, and checking that every quote the model gives really appears in the source text.

## Results so far
Small hand-made tests, so treat these as rough indicators:

| Part | Test | Result |
|---|---|---|
| Verifier | 2 real reports with 4 known errors + 2 correct claims | 2/4 errors caught, 0/2 false alarms |
| Contradiction finder | 3 well-known pairs from psychology's replication crisis | 3/3 (rules were tuned on this set) |
| Counter-evidence search | "Does Mozart's music improve spatial reasoning?" | found the meta-analysis it had missed before |

## Experimental: Bridge Finder (`bridge.py`)
An early attempt at a harder idea: describe a problem in general terms, then look for fields far away that have studied the same structure, and check (via citation counts) whether anyone has connected them before. In one test it suggested optimal foraging theory from ecology for an information-search problem, using only pre-1993 papers — a link researchers actually made in the 1990s. It is unreliable for now: its judge of "real match vs. surface similarity" finds 2 of 4 known good matches on a 9-pair test set.

## Setup
```bash
python -m venv venv
venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env           # Mac/Linux: cp .env.example .env
ollama pull qwen3:8b             # ~5 GB, a GPU with 6 GB+ VRAM recommended
```

```bash
python agent.py "Does sleep deprivation impair working memory?"
python agent.py --fast "..."     # skip verification and contradictions
python bridge.py "problem description"
python test_verifier.py          # tests: also test_contradictions.py, test_skeptic.py
```
Reports are saved as Markdown (plus the HTML map) to `REPORT_DIR` (default `reports/`). Another model can be set with one line in `.env`, e.g. `MODEL=groq:openai/gpt-oss-120b`.

## Limitations
- A local 8B model is slow (~15-20 min per question with verification) and makes mistakes; the verifier reduces but does not remove them.
- Only open-access papers can be read, and only the passages that were read are used for verification.
- Contradictions can only be found between papers the agent actually retrieved.
- Passage selection uses simple keyword matching.

## More detail
[`docs/DEVLOG.md`](docs/DEVLOG.md) — how each part was built and tested, including what did not work.

## License
MIT
