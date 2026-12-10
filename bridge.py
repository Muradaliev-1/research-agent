"""v1.0 (step 1) — Scientific Bridge Finder: Abstractor → Explorer → Novelty checker.

Fikir: bir problemin yapısal iskeletini çıkar, aynı iskeleti UZAK bir alanda çözmüş gerçek makaleleri bul,
ve bu iki alan arasında daha önce köprü kurulmuş mu diye bak.
- Soyutlayıcı (LLM): iskelet + uzak alanlar + her alanın KENDİ dilinde arama terimi (yaratıcı kısım).
- Kâşif (KOD): OpenAlex araması; problemin kendi alanını kod bulur ve o alanı eler; uzaklığı etiketler.
- Yenilik kontrolcüsü (KOD): bulunan makaleye problemin alanından kaç çalışma atıf yapmış? 0 → yeni köprü adayı.

Usage:
  python bridge.py "problem description"
  python bridge.py --before 1983 "problem description"     # history test: only works published before 1983
"""
from __future__ import annotations

import math
import os
import re
import sys
from collections import Counter
from datetime import datetime

import requests
from pydantic import BaseModel, Field

from agent import REPORT_DIR, _model
from tools import HEADERS, TIMEOUT, _decode_abstract

API = "https://api.openalex.org/works"
PER_QUERY = 3          # her analoji için en fazla kaç makale
MAX_ANALOGIES = 6


# ---------------------------------------------------------------- 1) Abstractor (LLM)
class Analogy(BaseModel):
    field: str = Field(description="A scientific field FAR from the problem's own field where the same skeleton appears.")
    mapping: str = Field(description="One sentence: which object/relation of the problem corresponds to what in that field.")
    query: str = Field(description="2-6 word search phrase in THAT field's own vocabulary. Must not reuse the problem's domain words.")


class Skeleton(BaseModel):
    source_query: str = Field(description="2-5 word search phrase describing the problem in its OWN field's vocabulary.")
    objects: list[str] = Field(description="The abstract things involved, without domain words (e.g. 'many interacting units').")
    relations: list[str] = Field(description="How the objects interact, without domain words.")
    goal: str = Field(description="What we want to achieve, without domain words.")
    constraints: list[str] = Field(description="What makes it hard, without domain words.")
    analogies: list[Analogy] = Field(description="4-6 distant fields where this same skeleton is studied.")


class SourceQuery(BaseModel):
    query: str = Field(description="2-5 words.")


ABSTRACTOR_PROMPT = """You are a scientist who finds STRUCTURAL analogies between distant fields.
Given a PROBLEM:
1. Strip away the domain words and describe its skeleton: objects, relations, goal, constraints.
   Use abstract words only ("units", "links", "signal", "cost", "state"), never the problem's field terms.
2. List 4-6 FAR-AWAY scientific fields (physics, biology, ecology, economics, chemistry, linguistics...)
   where the SAME skeleton is studied. Prefer fields far from the problem's own field. Do not list the problem's own field.
3. For each field, write a short search phrase in THAT FIELD'S OWN vocabulary — the words a researcher of that field
   would put in a paper title. Do not copy words from the problem.

Example (do not reuse): PROBLEM "How can we tell in advance that a power grid is close to a blackout?"
 skeleton: objects "a network of coupled units"; relations "load shifts to neighbours when a unit fails";
           goal "detect that the system is near a tipping point before it tips"; constraints "the collapse is sudden, few warning signs"
 analogies: ecology — "lake ecosystem shifts suddenly from clear to turbid" — "critical slowing down regime shift";
            medicine — "epileptic seizure as a sudden brain state change" — "seizure prediction early warning";
            finance — "market crash after cascading defaults" — "systemic risk contagion banks"
"""


def abstract(problem: str) -> Skeleton:
    # Yaratıcı iş → sıcaklık biraz yüksek; düşünme açık (iskelet çıkarmak dikkat istiyor)
    sk = _model(0.5, True).with_structured_output(Skeleton).invoke([
        {"role": "system", "content": ABSTRACTOR_PROMPT},
        {"role": "user", "content": f"PROBLEM: {problem}"},
    ])
    # İlk testte model source_query'ye problemin tamamını kopyaladı → kod fark eder, dar bir soruyla yeniden ister
    if len(sk.source_query.split()) > 6:
        sk.source_query = _model(0.0, False).with_structured_output(SourceQuery).invoke([
            {"role": "system", "content": "Write a 2-5 word search phrase naming this problem the way "
                                          "researchers of its own field would title a paper. Example (do not reuse): "
                                          "'Why do bridges vibrate in wind?' -> 'bridge aeroelastic flutter'."},
            {"role": "user", "content": problem},
        ]).query
    sk.source_query = " ".join(sk.source_query.split()[:6])   # son güvence
    return sk


_STOP = set("the a an of in on for and or to with by from how what why can is are be we our into via using under".split())


def _content_words(text: str) -> set[str]:
    return {w[:6] for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in _STOP}


def translated(query: str, problem: str) -> bool:
    """KOD denetimi: arama terimi gerçekten o alanın diline çevrilmiş mi?
    Kelimelerinin yarısından fazlası problemin kendisinden geliyorsa çevrilmemiştir → aynı alanı bulur."""
    words = _content_words(query)
    return bool(words) and len(words & _content_words(problem)) <= len(words) / 2


# ---------------------------------------------------------------- 2) Explorer (KOD)
def _get(params: dict) -> dict:
    if os.getenv("OPENALEX_API_KEY"):
        params = {**params, "api_key": os.getenv("OPENALEX_API_KEY")}
    r = requests.get(API, params=params, headers=HEADERS, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def _date_filter(before: int | None) -> list[str]:
    return [f"to_publication_date:{before - 1}-12-31"] if before else []


def search(query: str, before: int | None = None, per_page: int = 15) -> list[dict]:
    params = {"search": query, "per_page": per_page,
              "select": "id,doi,display_name,publication_year,cited_by_count,relevance_score,"
                        "primary_topic,abstract_inverted_index"}
    if before:
        params["filter"] = ",".join(_date_filter(before))
    works = []
    for w in _get(params).get("results", []):
        topic = w.get("primary_topic") or {}
        works.append({"id": w["id"].rsplit("/", 1)[-1], "title": w.get("display_name") or "",
                      "year": w.get("publication_year"), "citations": w.get("cited_by_count") or 0,
                      "relevance": w.get("relevance_score") or 0, "link": w.get("doi") or w["id"],
                      "field": (topic.get("field") or {}).get("display_name") or "?",
                      "field_id": ((topic.get("field") or {}).get("id") or "").rsplit("/", 1)[-1],
                      "domain": (topic.get("domain") or {}).get("display_name") or "?",
                      "abstract": _decode_abstract(w.get("abstract_inverted_index"))})
    return works


def source_field(query: str, before: int | None) -> dict:
    """Problemin kendi alanı: kendi dilindeki aramanın ilk sonuçlarında en sık geçen alan (KOD sayar)."""
    works = [w for w in search(query, before, per_page=20) if w["field_id"]]
    if not works:
        return {"field": "?", "field_id": "", "domain": "?"}
    field_id, _ = Counter(w["field_id"] for w in works).most_common(1)[0]
    w = next(w for w in works if w["field_id"] == field_id)
    return {"field": w["field"], "field_id": field_id, "domain": w["domain"]}


def on_topic(work: dict, query: str) -> bool:
    """KOD denetimi: terimin anlamlı kelimelerinden en az ikisi (tek kelimeyse o) başlıkta/özette geçmeli.
    İlk testte OpenAlex araması 1983 öncesinde alakasız sonuçlar döndürdü ("El patio andaluz")."""
    words = _content_words(query)
    return len(words & _content_words(work["title"] + " " + work["abstract"])) >= min(2, len(words))


def explore(analogy: Analogy, source: dict, before: int | None) -> list[dict]:
    """Analojinin terimiyle ara; alakasızları ve problemin kendi alanındakileri ele; alaka × log(atıf) ile sırala."""
    # Uzun terim OpenAlex'te az sonuç veriyor ("spin glass frustration and energy landscape optimization" → 0).
    # KOD kısaltarak yeniden dener: tam terim → ilk 3 kelime → ilk 2 kelime (alanın çekirdek kavramı başta olur).
    # Kısaltırken bağlaçlar atılır ("metastable states in" değil "metastable states spin")
    words = [w for w in analogy.query.split() if w.lower() not in _STOP]
    works, seen = [], set()
    for q in dict.fromkeys([analogy.query, " ".join(words[:3]), " ".join(words[:2])]):
        for w in search(q, before, per_page=50):
            if (w["id"] not in seen and w["field_id"] and w["field_id"] != source["field_id"]
                    and on_topic(w, q)):
                seen.add(w["id"])
                works.append(w)
        if len(works) >= PER_QUERY:
            break
    works.sort(key=lambda w: -w["relevance"] * math.log(2 + w["citations"]))
    for w in works:
        w["distance"] = "far (other domain)" if w["domain"] != source["domain"] else "near (same domain)"
    return works[:PER_QUERY]


# ---------------------------------------------------------------- 3) Novelty checker (KOD)
def citations_from(work_id: str, field_id: str, before: int | None) -> int:
    """Bu makaleye problemin alanından kaç çalışma atıf yapmış? (OpenAlex'in sayacı, tek istek)"""
    filters = [f"cites:{work_id}", f"primary_topic.field.id:{field_id}"] + _date_filter(before)
    return _get({"filter": ",".join(filters), "per_page": 1, "select": "id"}).get("meta", {}).get("count", 0)


def novelty(work: dict, source: dict, before: int | None) -> None:
    if not source["field_id"]:
        # Veri yoksa iddia da yok: ilk testte alan bulunamayınca her şey "new bridge" çıkmıştı
        work["from_source"], work["novelty"] = "?", "❔ unknown"
        return
    n = citations_from(work["id"], source["field_id"], before)
    total = work["citations"] or 0
    work["from_source"] = n
    # Eşikler basit tutuldu: hiç atıf yoksa köprü kurulmamış; %5'ten azsa nadir; fazlası bilinen köprü
    work["novelty"] = ("🌉 new bridge" if n == 0 else
                       "🌱 rare bridge" if total and n / total < 0.05 else "🛣️ known bridge")


# ---------------------------------------------------------------- Run + report
def run(problem: str, before: int | None = None) -> str:
    print("🧩 Abstracting the problem (LLM)...")
    sk = abstract(problem)
    print(f"   objects: {sk.objects}\n   relations: {sk.relations}\n   goal: {sk.goal}\n   constraints: {sk.constraints}")
    source = source_field(sk.source_query, before)
    print(f"🏠 Problem's own field (code, from '{sk.source_query}'): {source['field']} — {source['domain']}")

    analogies = []
    for a in sk.analogies[:MAX_ANALOGIES]:
        if translated(a.query, problem):
            analogies.append(a)
        else:
            print(f"   ✂️ dropped '{a.query}' ({a.field}): it reuses the problem's own words")

    lines = [f"**Problem's field:** {source['field']} ({source['domain']})"
             + (f" · **History test:** only works published before {before}" if before else ""),
             "", "## Skeleton",
             f"- **Objects:** {'; '.join(sk.objects)}", f"- **Relations:** {'; '.join(sk.relations)}",
             f"- **Goal:** {sk.goal}", f"- **Constraints:** {'; '.join(sk.constraints)}", "", "## Candidate bridges"]
    for a in analogies:
        print(f"🔭 {a.field}: '{a.query}'")
        works = explore(a, source, before)
        for w in works:
            novelty(w, source, before)
            print(f"   {w['novelty']} [{w['field']}] {w['title'][:70]} ({w['year']}) — "
                  f"{w['from_source']} of {w['citations']} citations from {source['field']}")
        lines += ["", f"### {a.field} — `{a.query}`", f"*Mapping:* {a.mapping}"]
        lines += [f"- {w['novelty']} **{w['title']}** ({w['year']}) — {w['field']}, {w['distance']}; "
                  f"cited {w['citations']}×, of which {w['from_source']}× from {source['field']} — {w['link']}"
                  for w in works] or ["- (no papers found outside the problem's field)"]
    lines += ["", "*Novelty = how many works from the problem's own field cite the paper (OpenAlex). "
                  "These are candidates to test, not discoveries.*"]
    return "\n".join(lines)


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = sys.argv[1:]
    before = None
    if "--before" in args:
        i = args.index("--before")
        before = int(args[i + 1])
        args = args[:i] + args[i + 2:]
    problem = " ".join(args).strip() or input("Problem: ").strip()
    if not problem:
        return
    report = run(problem, before)
    now = datetime.now()
    slug = re.sub(r"[^\w\s-]", "", problem.lower())[:50].strip().replace(" ", "-") or "bridge"
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / f"{now:%Y-%m-%d-%H%M}-bridge-{slug}.md"
    path.write_text(f"---\nproblem: \"{problem}\"\ndate: {now:%Y-%m-%d %H:%M}\n---\n\n# 🌉 {problem}\n\n{report}\n",
                    encoding="utf-8")
    print(f"\n💾 Saved: {path}")


if __name__ == "__main__":
    main()
