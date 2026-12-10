"""
Araştırma Agent'ı — makaleleri bulur, okur, kaynaklı rapor yazar ve raporu doğrular.

Usage:
    python agent.py "What are the most influential studies on CRISPR in agriculture?"
    python agent.py                    # soruyu sonra sorar
    python agent.py --fast "question"  # doğrulayıcıyı atla (v0.1 davranışı)
"""
from __future__ import annotations

import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

import citation_map
from contradictions import MAX_SOURCES, detect, render
from tools import (RESEARCH_FOCUS, SEARCH_ABSTRACT, SOURCES, TOOLS, bibliography, openalex_search,
                   read_sources, reset_store, unreadable_sources)
from verifier import CITATION, annotate, verify

load_dotenv()

# "provider:model" — .env'den değiştirilebilir.
# Yerel, hesapsız: "ollama:qwen3:8b"  |  Bulut, ücretsiz: "groq:openai/gpt-oss-120b"
# Ücretli: "anthropic:claude-sonnet-5-5"
MODEL = os.getenv("MODEL", "ollama:qwen3:8b")
# Göreli yol agent.py'nin klasörüne göre çözülür (nereden çalıştırırsan çalıştır aynı yer).
REPORT_DIR = Path(__file__).resolve().parent / os.getenv("REPORT_DIR", "reports")

SYSTEM_PROMPT = """You are a meticulous scientific research assistant. You answer the user's question based on REAL papers.

Workflow (in this order, each step ONCE):
1. Search with openalex_search using the SEARCH TERMS given in the message (by_citations=True for influential papers). If needed, also check arxiv_search for recent preprints.
2. From the results, pick 2-3 papers that are TRULY relevant to the question and have "Full text: available".
3. Read each with read_paper (give its number as source, e.g. source="3"; as question write WHAT you are looking for, not the paper title).
   If a paper cannot be read, read another relevant paper from the list. Do NOT write the report before reading at least 2 papers.
4. Write the report based ONLY on the papers you could read.

Rules:
- NEVER make things up. Use only information from the tools. If you could not find something, say "not found".
- Take source numbers from the [n] numbers in the tool outputs; do not number sources yourself.
- End every claim with its source: [3]. If you read it in the paper, add the location: [3, p.4] or [3, Results].
- Leave irrelevant papers out of the report. Do not repeat the same search.

Report format (Markdown, in English):
## Short answer
(2-3 sentences)
## Key findings
(bullet points, each with sources)
## Open questions / limitations

Do NOT write a "Sources" section — the program adds it automatically.
"""


def _model(temperature: float, thinking: bool, repeat_penalty: float | None = None):
    if MODEL.startswith("ollama:"):
        # Yerel model: Ollama'nın varsayılan bağlam penceresi küçük; 2-3 makale okununca
        # taşar ve model baştaki talimatları sessizce unutur → pencereyi büyütüyoruz.
        # Düşünme modu (qwen3) dizüstü GPU'da çok yavaş → varsayılan kapalı.
        extra = {"repeat_penalty": repeat_penalty} if repeat_penalty else {}
        return init_chat_model(
            MODEL,
            temperature=temperature,
            num_ctx=int(os.getenv("OLLAMA_CONTEXT", "16384")),
            reasoning=thinking,
            # Zaman aşımı: bilgisayar uykuya geçerse Ollama bağlantısı kopuyor ve
            # zaman aşımı yoksa program sonsuza kadar bekliyor (bir test 5 saat dondu).
            client_kwargs={"timeout": int(os.getenv("OLLAMA_TIMEOUT", "600"))},
            # Cevap uzunluğu sınırı: düşünme modu bazen bitmeyen bir döngüye giriyor; token
            # akmaya devam ettiği için zaman aşımı tetiklenmiyor (bir test 50 dk takıldı).
            num_predict=int(os.getenv("OLLAMA_MAX_TOKENS", "4096")),
            **extra,
        )
    return init_chat_model(MODEL, temperature=temperature, max_retries=6)


def build_agent():
    # repeat_penalty: 8B model uzun raporda aynı maddeyi/soruyu tekrar tekrar yazabiliyor
    # (bir denemede aynı açık soru 5 kez) → aynı kelime dizilerini tekrar üretmeyi zorlaştır.
    model = _model(0.2, os.getenv("OLLAMA_THINKING", "0") == "1", repeat_penalty=1.15)
    return create_agent(model=model, tools=TOOLS, system_prompt=SYSTEM_PROMPT)


def judge_model():
    """Doğrulayıcının modeli: sıcaklık 0 (tutarlı kararlar).
    Düşünme modu VARSAYILAN AÇIK: testte kapalıyken doğru/yanlış iddiayı ayırt edemedi
    (rice→"arpa" hatasını kaçırdı), açıkken ayırt etti. Bedeli: iddia başına ~70 sn."""
    return _model(0.0, os.getenv("VERIFIER_THINKING", "1") == "1")


def _text(message) -> str:
    c = message.content
    if isinstance(c, str):
        return c
    return "".join(b.get("text", "") for b in c if isinstance(b, dict))


def research(message: str, quiet: bool = False) -> str:
    """Araştırma agent'ını çalıştırır, adımları canlı gösterir, TASLAK raporu döndürür
    (kaynakça ve doğrulama işaretleri olmadan). Kaynak deposunu SIFIRLAMAZ: ikinci turda
    önceki turun aramaları/okumaları korunur (tekrar koruması + okunan pasajlar)."""
    agent = build_agent()
    report = ""
    for chunk in agent.stream({"messages": [{"role": "user", "content": message}]},
                              stream_mode="updates"):
        for update in chunk.values():
            if not isinstance(update, dict):
                continue
            for m in update.get("messages", []):
                if m.type == "ai":
                    for c in getattr(m, "tool_calls", None) or []:
                        if not quiet:
                            args = ", ".join(f"{k}={v!r}" for k, v in c["args"].items())
                            print(f"  🔧 {c['name']}({args})")
                    if not getattr(m, "tool_calls", None) and _text(m).strip():
                        report = _text(m)
                elif m.type == "tool" and not quiet:
                    print(f"     ↳ {len(str(m.content))} chars received")
    # Model yine de kaynak listesi yazdıysa at; listeyi kod üretir (numara karışmasın diye).
    return remove_duplicates(re.split(r"\n#+\s*(Sources|References)", report)[0].rstrip())


def remove_duplicates(report: str) -> str:
    """Birebir tekrarlanan satırları (madde, soru) siler — başlıklar ve boş satırlar hariç. KOD yapar.
    Hem raporu temizler hem de aynı iddianın iki kez doğrulanmasını önler."""
    seen, lines = set(), []
    for line in report.splitlines():
        key = re.sub(r"\s+", " ", line).strip().lower()
        if key and not key.startswith("#"):
            if key in seen:
                continue
            seen.add(key)
        lines.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines))


# ---------------------------------------------------------------- v0.2.1: planlayıcı
class Plan(BaseModel):
    interpretation: str = Field(description="One-sentence interpretation of what the question is asking.")
    search_terms: list[str] = Field(
        description="2-3 ENGLISH academic search phrases (2-5 words each).")
    counter_search: str = Field(
        default="",
        description="ONE English search phrase (2-5 words) to find replications, meta-analyses or critiques of the "
                    "main claim/effect in the question. Empty string if the question is not about a claim or effect.")


PLANNER_PROMPT = """You are a scientific research planner. Read the user's question:
1. Interpret in one sentence WHAT the question is asking (interpretation). If it is ambiguous, pick the most likely meaning.
2. Write 2-3 ENGLISH academic search phrases to find papers that answer it (search_terms).
   Each 2-5 words, using terms likely to appear in paper titles.
3. If the question is about a claim or effect (X causes / improves / affects Y), write ONE search phrase that would
   find studies TESTING that claim: replications, meta-analyses, critiques (counter_search). Otherwise "".
Example: "How do microplastics affect human health?" →
  interpretation: "Asks about the health effects of microplastic exposure in humans."
  search_terms: ["microplastics human health", "microplastic exposure toxicity"]
  counter_search: "microplastics health systematic review"
Example: "Which programming languages are most used in bioinformatics?" → counter_search: """""


def plan(question: str) -> Plan:
    """Soruyu yorumlar + İngilizce arama terimleri üretir. Hızlı olsun diye düşünme modu kapalı."""
    return _model(0.0, False).with_structured_output(Plan).invoke([
        {"role": "system", "content": PLANNER_PROMPT},
        {"role": "user", "content": question},
    ])


# ---------------------------------------------------------------- Karşı kanıt araması (KOD)
# Çelişki dedektifi sadece elindeki makaleler arasında çelişki bulabilir. Mozart etkisi denemesinde
# araştırmacı kendiliğinden "2010 sonrası" aradı ve etkiyi sorgulayan 1999 çalışmalarını hiç görmedi.
# Bu yüzden tekrarlama / meta-analiz aramasını model değil KOD yapar: yıl sınırı yok, kapalı erişim de
# dahil (okunamasa bile özeti dedektife kanıt olur).
COUNTER_MAX = 3
_COUNTER_WORDS = re.compile(r"meta.?analy|replicat|systematic review|re.?analy|fail|artifact|myth|critic|"
                            r"null|no evidence|revisit|reconsider|question|requiem|bias", re.I)


def counter_evidence(query: str) -> list[int]:
    """Tekrarlama/meta-analiz/eleştiri makalelerini arar; ÖZETİ OLANLARDAN en fazla COUNTER_MAX tanesinin
    numarasını döndürür. Başlığı/özeti "meta-analysis, replication, fail..." geçenler öne alınır."""
    if not query.strip():
        return []
    before = {s["no"] for s in SOURCES.values()}
    try:
        openalex_search.invoke({"query": query, "count": 8, "by_citations": True, "open_access_only": False})
    except Exception:
        return []
    found = []
    for s in sorted(SOURCES.values(), key=lambda s: s["no"]):
        if s["no"] in before:
            continue
        abstract = next((t for loc, t in s.get("evidence", []) if loc == SEARCH_ABSTRACT), "")
        if abstract:  # özetsiz makaleden bulgu çıkarılamaz
            found.append((not _COUNTER_WORDS.search(s["title"] + " " + abstract), s["no"]))
    return [no for _, no in sorted(found)[:COUNTER_MAX]]


# ---------------------------------------------------------------- LangGraph akışı
#   planner → researcher ⟲ (kod: en az 2 makale okundu mu?) → verifier → contradictions → final_report
MIN_READ = 2
MAX_ROUNDS = 2


class State(TypedDict, total=False):
    question: str
    verify: bool             # False → doğrulayıcı atlanır (hızlı mod)
    plan: dict               # planlayıcının yorumu + arama terimleri
    counter: list[int]       # karşı kanıt makalelerinin numaraları (kodun araması)
    round: int               # araştırmacı kaçıncı kez çalıştı
    draft: str               # araştırmacının yazdığı rapor
    results: list[dict]      # doğrulayıcının iddia başına kararları
    conflicts: dict          # çelişki dedektifinin sonucu (v0.3)
    stem: str                # dosya adı kökü (rapor .md ve harita .html aynı adı taşır)
    citations: dict          # atıf haritasının verisi (v0.4)
    report: str             # son rapor (işaretler + doğrulama özeti + kaynakça)


def _planner(state: State) -> State:
    reset_store()
    try:
        p = plan(state["question"]).model_dump()
    except Exception as e:  # planlayıcı çökerse soruyla devam et
        print(f"  (planner failed: {type(e).__name__}) — using the question directly")
        p = {"interpretation": "", "search_terms": [], "counter_search": ""}
    p["search_terms"] = [t for t in p["search_terms"] if t.strip()][:3]
    RESEARCH_FOCUS["text"] = " ".join(p["search_terms"])
    print(f"🧭 Interpretation: {p['interpretation'] or '-'}")
    print(f"🔤 Search terms: {', '.join(p['search_terms']) or '-'}")
    counter = counter_evidence(p.get("counter_search", ""))
    if counter:
        print(f"🥊 Counter-evidence search '{p['counter_search']}': "
              + "; ".join(f"[{n}] {_title(n)[:60]}" for n in counter))
    print()
    return {"plan": p, "round": 0, "counter": counter}


def _title(no: int) -> str:
    return next((s["title"] for s in SOURCES.values() if s["no"] == no), "")


def _researcher(state: State) -> State:
    p, rnd = state.get("plan") or {}, state.get("round", 0) + 1
    message = f"QUESTION: {state['question']}\n"
    if p.get("interpretation"):
        message += f"WHAT IT ASKS: {p['interpretation']}\n"
    if p.get("search_terms"):
        message += f"SEARCH TERMS: {'; '.join(p['search_terms'])}\n"
    if state.get("counter"):
        # Kodun bulduğu karşı kanıt: araştırmacı tartışmayı rapora yansıtsın
        message += ("COUNTER-EVIDENCE already found for you (replications / meta-analyses / critiques — the claim "
                    "may be contested). Their abstracts are known; cite them by number where relevant and say in the "
                    "report whether the evidence is contested. Read one if its full text is available:\n"
                    + "".join(f"- [{n}] {_title(n)[:100]}\n" for n in state["counter"]))
    if rnd > 1:
        # Geri bildirim KODDAN gelir: hangi makaleler okundu/okunamadı, kesin bilgi.
        read, unreadable = read_sources(), unreadable_sources()
        print(f"\n🔁 Only {len(read)} paper(s) could be read (need {MIN_READ}) → searching again (round {rnd})\n")
        message += (f"\nIN THE PREVIOUS ATTEMPT only {len(read)} paper(s) could be read; at least {MIN_READ} are needed.\n"
                    + "".join(f"- Read: [{s['no']}] {s['title'][:90]}\n" for s in read)
                    + "".join(f"- COULD NOT BE READ (do not retry): [{s['no']}] {s['title'][:90]}\n" for s in unreadable)
                    + "Search again with DIFFERENT terms (more general or synonyms) and read new, readable papers. "
                      "You may cite the papers already read by their numbers.")
    return {"draft": research(message), "round": rnd}


def _after_research(state: State) -> str:
    """Koşullu kenar (KOD karar verir): yeterli makale okunmadıysa bir tur daha ara;
    taslak yoksa veya hızlı moddaysa doğrulamayı atla."""
    if len(read_sources()) < MIN_READ and state.get("round", 1) < MAX_ROUNDS:
        return "researcher"
    if not state.get("draft"):
        return "final_report"
    return "verifier" if state.get("verify", True) else "citation_map"


def _verifier(state: State) -> State:
    print("\n🧪 Verifying: checking every claim against the passages the agent read...\n")
    return {"results": verify(state["draft"], SOURCES, judge_model())}


def _contradictions(state: State) -> State:
    print("\n⚔️ Looking for contradictions between the papers...\n")
    # Hangi makaleler? Okunanlar + raporda atıf yapılanlar (atıf yapılanın en azından özeti depoda var).
    cited = {int(n) for nums, _ in CITATION.findall(state["draft"]) for n in re.findall(r"\d+", nums)}
    read = read_sources()
    # Karşı kanıt makaleleri HER ZAMAN dahil (rapora girmeseler de): dedektif tam bu tartışmayı arıyor.
    # MAX_SOURCES sınırında kesilmesinler diye yerleri ayrılır.
    counter = [s for s in SOURCES.values() if s["no"] in state.get("counter", [])]
    rest = read + [s for s in SOURCES.values() if s["no"] in cited and s not in read]
    rest = [s for s in rest if s not in counter]
    sources = rest[:max(2, MAX_SOURCES - len(counter))] + counter
    # Bulgu çıkarma: düşünme kapalı (hızlı). Karşılaştırma: doğrulayıcının yargıcı (düşünme açık).
    return {"conflicts": detect(sources, _model(0.0, False), judge_model())}


def _citation_map(state: State) -> State:
    print("\n🕸️ Building the citation map (OpenAlex reference lists)...")
    # Haritadaki makaleler: raporda atıf yapılanlar + okunanlar + karşı kanıt. LLM yok, sadece KOD.
    cited = {int(n) for nums, _ in CITATION.findall(state["draft"]) for n in re.findall(r"\d+", nums)}
    comparisons = (state.get("conflicts") or {}).get("comparisons", [])
    cited |= {f[k]["source"] for f in comparisons for k in ("a", "b")}
    counter = set(state.get("counter", []))
    read = {s["no"] for s in read_sources()}
    sources = [{**s, "role": "counter" if s["no"] in counter else "source"}
               for s in sorted(SOURCES.values(), key=lambda s: s["no"]) if s["no"] in cited | counter | read]
    data = citation_map.build(sources, comparisons)
    links = sum(e["kind"] == "cites" for e in data["edges"])
    print(f"   {len(data['nodes'])} nodes, {links} citation links" + (f" ({data['error']})" if data.get("error") else ""))
    return {"citations": data}


def _final_report(state: State) -> State:
    draft = state.get("draft", "")
    if not draft:
        return {"report": ""}
    body = annotate(draft, state["results"]) if "results" in state else draft
    if state.get("conflicts"):
        body += render(state["conflicts"])
    if state.get("citations", {}).get("nodes"):
        body += citation_map.summary(state["citations"], f"{state.get('stem', 'report')}.html")
    # Kaynakça: rapor + çelişki bölümünde geçen bütün numaralar
    return {"report": f"{body}\n\n## Sources\n{bibliography(body)}"}


def build_graph():
    g = StateGraph(State)
    g.add_node("planner", _planner)
    g.add_node("researcher", _researcher)
    g.add_node("verifier", _verifier)
    g.add_node("contradictions", _contradictions)
    g.add_node("citation_map", _citation_map)
    g.add_node("final_report", _final_report)
    g.add_edge(START, "planner")
    g.add_edge("planner", "researcher")
    g.add_conditional_edges("researcher", _after_research,
                            ["researcher", "verifier", "citation_map", "final_report"])
    g.add_edge("verifier", "contradictions")
    g.add_edge("contradictions", "citation_map")
    g.add_edge("citation_map", "final_report")
    g.add_edge("final_report", END)
    return g.compile()


def stem(question: str, now: datetime) -> str:
    """Dosya adı kökü: tarih-saat + sorudan kısa ad. Rapor (.md) ve harita (.html) aynı kökü kullanır."""
    slug = re.sub(r"[^\w\s-]", "", question.lower())[:50].strip().replace(" ", "-") or "report"
    return f"{now:%Y-%m-%d-%H%M}-{slug}"


def save(question: str, report: str, name: str, now: datetime, citations: dict | None = None) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / f"{name}.md"
    path.write_text(
        f"---\nquestion: \"{question}\"\nmodel: {MODEL}\ndate: {now:%Y-%m-%d %H:%M}\n---\n\n"
        f"# {question}\n\n{report}\n",
        encoding="utf-8",
    )
    if citations and citations.get("nodes"):
        (REPORT_DIR / f"{name}.html").write_text(citation_map.to_html(citations, question), encoding="utf-8")
    return path


def main():
    # Windows konsolunda Türkçe karakter/emoji hatası olmasın
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = sys.argv[1:]
    fast = "--fast" in args          # doğrulamayı atla
    question = " ".join(a for a in args if a != "--fast").strip() or input("Research question: ").strip()
    if not question:
        return
    print(f"\n🔎 Researching ({MODEL})...\n")
    now = datetime.now()
    name = stem(question, now)
    state = build_graph().invoke({"question": question, "verify": not fast, "stem": name})
    report = state.get("report", "")
    print("\n" + "=" * 70 + "\n" + (report or "(No report produced)") + "\n" + "=" * 70)
    if report:
        print(f"\n💾 Saved: {save(question, report, name, now, state.get('citations'))}")
        if state.get("citations", {}).get("nodes"):
            print(f"🕸️ Citation map: {REPORT_DIR / (name + '.html')}")


if __name__ == "__main__":
    main()
