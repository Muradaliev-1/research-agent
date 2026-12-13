"""v1.0 — Scientific Bridge Finder: Abstractor → Explorer → Novelty checker → Skeptic → Dreamer.

Fikir: bir problemin yapısal iskeletini çıkar, aynı iskeleti UZAK bir alanda çözmüş gerçek makaleleri bul,
ve bu iki alan arasında daha önce köprü kurulmuş mu diye bak.
- Soyutlayıcı (LLM): iskelet + uzak alanlar + her alanın KENDİ dilinde arama terimi (yaratıcı kısım).
- Kâşif (KOD): OpenAlex araması; problemin kendi alanını kod bulur ve o alanı eler; uzaklığı etiketler.
- Yenilik kontrolcüsü (KOD): bulunan makaleye problemin alanından kaç çalışma atıf yapmış? 0 → yeni köprü adayı.
- Şüpheci (LLM eşler, KOD puanlar): iskeletin her öğesi makalede neye karşılık geliyor? Alıntı birebir olmalı;
  derinlik = alıntıyla kanıtlanan öğe oranı.
- Hayalperest (LLM): derin köprüler için somut araştırma fikri; dayandığı mekanizma alıntısını KOD denetler.

Usage:
  python bridge.py "problem description"
  python bridge.py --before 1983 "problem description"     # history test: only works published before 1983
  python bridge.py --explore-only "problem description"    # skip Skeptic + Dreamer (fast, ~3 min)
"""
from __future__ import annotations

import math
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime

import requests
from pydantic import BaseModel, Field

from agent import REPORT_DIR, _model
from tools import HEADERS, TIMEOUT, _decode_abstract
from verifier import quote_in_passages

API = "https://api.openalex.org/works"
PER_QUERY = 3          # her analoji için en fazla kaç makale
MAX_ANALOGIES = 6
MAX_IDEAS = 3          # Hayalperest en fazla kaç köprü için fikir yazsın (her biri ~1-2 dk)


# ---------------------------------------------------------------- 1) Abstractor (LLM)
class Analogy(BaseModel):
    field: str = Field(description="A scientific field FAR from the problem's own field where the same skeleton appears.")
    mapping: str = Field(description="One sentence: which object/relation of the problem corresponds to what in that field.")
    anchor: str = Field(description="1-3 words: the standard NAME of the system or phenomenon in that field, like a textbook "
                                    "chapter title (e.g. 'regime shift', 'food web'). No words from the problem.")
    query: str = Field(description="2-5 word search phrase in THAT field's own vocabulary. Must not reuse the problem's domain words.")


class Skeleton(BaseModel):
    source_query: str = Field(description="2-5 word search phrase describing the problem in its OWN field's vocabulary.")
    objects: list[str] = Field(description="The abstract things involved, without domain words (e.g. 'many interacting units').")
    relations: list[str] = Field(description="How the objects interact, without domain words.")
    goal: str = Field(description="What we want to achieve, without domain words.")
    constraints: list[str] = Field(description="What makes it hard, without domain words.")
    core_difficulty: str = Field(description="ONE sentence: the essential difficulty in field-neutral words that a physicist, "
                                             "biologist or economist would all recognise (no words about the problem's objects or methods).")
    analogies: list[Analogy] = Field(description="4-6 distant fields where this same skeleton is studied.")


class SourceQuery(BaseModel):
    query: str = Field(description="2-5 words.")


ABSTRACTOR_PROMPT = """You are a scientist who finds STRUCTURAL analogies between distant fields.
Given a PROBLEM:
1. Strip away the domain words and describe its skeleton: objects, relations, goal, constraints.
   Use abstract words only ("units", "links", "signal", "cost", "state"), never the problem's field terms.
2. List 4-6 FAR-AWAY scientific fields (physics, biology, ecology, economics, chemistry, linguistics...)
   where the SAME skeleton is studied. Prefer fields far from the problem's own field. Do not list the problem's own field.
3. For each field, give an ANCHOR: the standard 1-3 word name of the system or phenomenon in that field (a textbook
   chapter title), and a short search phrase (2-5 words) in THAT FIELD'S OWN vocabulary — the words a researcher of
   that field would put in a paper title. Do not copy words from the problem.

Example (do not reuse): PROBLEM "How can we tell in advance that a power grid is close to a blackout?"
 skeleton: objects "a network of coupled units"; relations "load shifts to neighbours when a unit fails";
           goal "detect that the system is near a tipping point before it tips"; constraints "the collapse is sudden, few warning signs"
 core difficulty: "a slowly changing system can cross a threshold and jump abruptly to a different state"
 analogies (field — mapping — anchor — query):
            ecology — "lake ecosystem shifts suddenly from clear to turbid" — "regime shift" — "critical slowing down lakes";
            medicine — "epileptic seizure as a sudden brain state change" — "epileptic seizure" — "seizure prediction EEG";
            finance — "market crash after cascading defaults" — "systemic risk" — "contagion interbank defaults"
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
    # 429: OpenAlex'in anahtarsız günlük ücretsiz kotası (aynı IP paylaşır). Kısa bekleyip yeniden dene;
    # kota bitmişse net bir mesajla dur (2026-12-12'de yoğun testler kotayı doldurdu, program çöküyordu).
    for wait in (2, 5, 10, 0):
        r = requests.get(API, params=params, headers=HEADERS, timeout=TIMEOUT)
        if r.status_code != 429:
            break
        if wait:
            time.sleep(wait)
    if r.status_code == 429:
        raise RuntimeError("OpenAlex daily free quota is used up (HTTP 429). Try again tomorrow, "
                           "or add a free OPENALEX_API_KEY to .env.")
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


def on_topic(work: dict, query: str, anchor: str = "") -> bool:
    """KOD denetimi: (1) çapanın anlamlı kelimelerinin HEPSİ başlıkta/özette geçmeli ("spin glass" → ikisi de);
    (2) terimin anlamlı kelimelerinden en az ikisi (tek kelimeyse o) geçmeli.
    Neden: 1983 öncesi arama alakasız sonuçlar döndürdü ("El patio andaluz", güneş enerjisi heliostatı)."""
    text = _content_words(work["title"] + " " + work["abstract"])
    if anchor and not _content_words(anchor) <= text:
        return False
    words = _content_words(query)
    return len(words & text) >= min(2, len(words))


def explore(analogy: Analogy, source: dict, before: int | None) -> list[dict]:
    """Çapa ve terimle ayrı ayrı ara, birleştir; alakasızları ve problemin kendi alanındakileri ele.
    Sıralama (KOD): önce kaç aramada çıktığı (iki aramada da çıkan daha güvenilir), sonra alaka × log(atıf).
    Neden çapa: ölçümde aynı problem 3 çalıştırmada 0 ortak makale verdi — model her seferinde farklı uzun cümle
    kuruyor, ama alanın çekirdek kavramı ("spin glass", "protein folding") pek değişmiyor."""
    queries = [analogy.anchor, analogy.query]
    # Uzun terim az sonuç veriyor → kısaltılmış hali de denenir (bağlaçsız ilk 3 kelime)
    words = [w for w in analogy.query.split() if w.lower() not in _STOP]
    if len(words) > 3:
        queries.append(" ".join(words[:3]))
    found = {}
    for q in dict.fromkeys(x.strip() for x in queries if x.strip()):
        results = search(q, before, per_page=50)
        top = max((w["relevance"] for w in results), default=1) or 1
        for w in results:
            if not (w["field_id"] and w["field_id"] != source["field_id"] and on_topic(w, q, analogy.anchor)):
                continue
            entry = found.setdefault(w["id"], {**w, "hits": 0, "score": 0.0})
            entry["hits"] += 1
            # Farklı aramaların alaka puanları kıyaslanamaz → her aramanın en iyisine göre oranlanır
            entry["score"] = max(entry["score"], w["relevance"] / top * math.log(2 + w["citations"]))
    works = sorted(found.values(), key=lambda w: (-w["hits"], -w["score"]))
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


# ---------------------------------------------------------------- 4) Skeptic (LLM eşler, KOD puanlar)
class Match(BaseModel):
    element_no: int = Field(description="Number of the skeleton element.")
    counterpart: str = Field(description="What plays this role in the paper (empty if nothing).")
    quote: str = Field(description="Words copied VERBATIM from the paper's title/abstract that show the counterpart (empty if none).")


class Judgement(BaseModel):
    matches: list[Match]


class Core(BaseModel):
    answer: str = Field(description="'yes' or 'no'")
    quote: str = Field(description="The sentence of the paper that states the difficulty, copied VERBATIM (empty if no).")


CORE_PROMPT = """You are a strict reviewer. Answer only from the PAPER text.
Does the paper itself study a system that has this DIFFICULTY? Answer 'yes' only if a sentence of the paper states
that difficulty (in the paper's own terms), and copy that sentence verbatim. Similar words are not enough:
the same kind of difficulty must be present. Answer no if the paper has no such sentence."""


def core_check(sk: Skeleton, work: dict) -> str:
    """Çekirdek zorluk makalede var mı? Dar evet/hayır sorusu + alıntıyı KOD denetler. Döner: kanıt cümlesi ya da "".
    Neden: genel öğeler ("units", "links") her metinde karşılık buluyor — Gotik senaryo makalesi 5/7 "derin" çıktı.
    Zorluk alan-bağımsız dille sorulmalı: problemin kelimeleriyle sorulunca model Levinthal'e bile "hayır" dedi."""
    text = f"{work['title']}. {work['abstract']}"
    try:
        r = _model(0.0, True).with_structured_output(Core).invoke([
            {"role": "system", "content": CORE_PROMPT},
            {"role": "user", "content": f"DIFFICULTY: {sk.core_difficulty}\n\nPAPER:\n{text[:3000]}"}])
    except Exception:
        return ""
    return r.quote.strip() if r.answer.strip().lower().startswith("yes") and quoted(r.quote, text) else ""


SKEPTIC_PROMPT = """You are a skeptical reviewer checking whether an analogy is DEEP or only SURFACE-level.
You get the numbered elements of a problem's SKELETON and a PAPER (title + abstract) from another field.
For EACH element, say what plays the same role in the paper and copy the words from the paper that show it, VERBATIM.
If nothing in the paper plays that role, leave counterpart and quote empty. Do not stretch: an empty answer is better than a forced one.

Example (do not reuse): skeleton "1. object: a network of coupled units 2. goal: detect a tipping point before it happens"
 paper "Rising variance as an early warning of lake eutrophication ... phosphorus loading ... regime shift"
 → 1: counterpart "lake ecosystem", quote "lake eutrophication"; 2: counterpart "early warning of regime shift", quote "early warning"
"""


def elements(sk: Skeleton) -> list[str]:
    return ([f"object: {o}" for o in sk.objects] + [f"relation: {r}" for r in sk.relations]
            + [f"goal: {sk.goal}"] + [f"constraint: {c}" for c in sk.constraints])


def _norm(t: str) -> str:
    # Parantez/tırnak yok sayılır: "(temperature-dependent) critical value" alıntısı parantezsiz yazılınca reddediliyordu
    t = re.sub(r"[()\[\]\"'“”‘’]", " ", t)
    return re.sub(r"\s+", " ", re.sub(r"(\w)-\s*(\w)", r"\1\2", t)).strip().lower()


def quoted(quote: str, text: str) -> bool:
    """KOD denetimi: alıntı makalede birebir geçiyor mu? Çok kısa alıntı (<8 harf) sayılmaz."""
    q = _norm(quote).strip(" .\"'")
    return len(q) >= 8 and (q in _norm(text) or quote_in_passages(quote, [text]))


def skeptic(sk: Skeleton, work: dict) -> None:
    """Derinlik = iskelet öğelerinden kaçı makalede ALINTIYLA kanıtlanmış karşılık buldu (KOD sayar).
    Aynı alıntı iki öğeyi kanıtlayamaz (model tek cümleyi her yere yapıştırmasın)."""
    els = elements(sk)
    if not work["abstract"]:
        work["depth"], work["verdict"], work["matches"], work["core"] = None, "❔ title only (cannot judge)", [], ""
        return
    text = f"{work['title']}. {work['abstract']}"
    numbered = "\n".join(f"{i}. {e}" for i, e in enumerate(els, 1))
    try:
        # Düşünme AÇIK: kapalıyken 8B model hiçbir öğeyi eşleştiremedi (7/7 boş); açıkken "metastable states" vb. buldu
        j = _model(0.0, True).with_structured_output(Judgement).invoke([
            {"role": "system", "content": SKEPTIC_PROMPT},
            {"role": "user", "content": f"SKELETON:\n{numbered}\n\nPAPER:\n{text[:3000]}"}])
        found = j.matches
    except Exception as e:
        work["depth"], work["verdict"], work["matches"], work["core"] = None, f"❔ judge failed ({type(e).__name__})", [], ""
        return
    used, matches = set(), []
    for m in found:
        q = _norm(m.quote)
        if 1 <= m.element_no <= len(els) and m.counterpart.strip() and q not in used and quoted(m.quote, text) \
                and m.element_no not in {x["no"] for x in matches}:
            used.add(q)
            matches.append({"no": m.element_no, "element": els[m.element_no - 1],
                            "counterpart": m.counterpart.strip(), "quote": m.quote.strip()})
    work["matches"] = sorted(matches, key=lambda x: x["no"])
    work["depth"] = len(matches) / len(els)
    # Karar sadece derinlik: öğelerin en az yarısı alıntıyla eşleşmeli.
    # Çekirdek zorluk şartı kaldırıldı: test_skeptic.py'de 9 çiftin 9'una "hayır" dedi (doğru köprüler dahil),
    # yani ayırt etmiyor, sadece engelliyordu. core_check() kalibrasyon testi için duruyor.
    work["core"] = ""
    work["verdict"] = ("💪 deep" if work["depth"] >= 0.5 else
                       "🤏 partial" if work["depth"] >= 0.3 else "🪶 shallow")


# ---------------------------------------------------------------- 5) Dreamer (LLM fikir, KOD dayanağı denetler)
class Idea(BaseModel):
    mechanism_quote: str = Field(description="The sentence or phrase of the paper's abstract describing the method/mechanism to borrow, copied VERBATIM.")
    idea: str = Field(description="2-3 sentences: how that mechanism would be transferred to solve the problem.")
    test: str = Field(description="One sentence: a concrete experiment that would show whether the idea works.")


DREAMER_PROMPT = """You are an inventive scientist. A PROBLEM from one field has the same structure as a PAPER from a distant field.
Propose ONE concrete research idea: which method or mechanism from the paper could be borrowed to solve the problem, and how.
1. Copy the words of the abstract that describe that mechanism VERBATIM (mechanism_quote).
2. Explain the transfer in 2-3 sentences: what in the problem plays the role of each part of the mechanism.
3. Give one concrete experiment to test it.
Be specific; do not just say "use ideas from X". This is a hypothesis to test, not a proven result."""


def dream(problem: str, work: dict) -> dict:
    mapping = "\n".join(f"- {m['element']} ↔ {m['counterpart']}" for m in work["matches"])
    try:
        i = _model(0.7, True).with_structured_output(Idea).invoke([
            {"role": "system", "content": DREAMER_PROMPT},
            {"role": "user", "content": f"PROBLEM: {problem}\n\nPAPER: {work['title']} ({work['year']})\n"
                                        f"{work['abstract'][:3000]}\n\nSTRUCTURAL MATCH FOUND:\n{mapping}"}])
    except Exception as e:
        return {"work": work, "error": type(e).__name__}
    return {"work": work, "idea": i.idea.strip(), "test": i.test.strip(), "quote": i.mechanism_quote.strip(),
            # Fikir makaledeki gerçek bir mekanizmaya dayanıyor mu? KOD denetler
            "grounded": quoted(i.mechanism_quote, f"{work['title']}. {work['abstract']}")}


# ---------------------------------------------------------------- Run + report
def run(problem: str, before: int | None = None, explore_only: bool = False) -> str:
    print("🧩 Abstracting the problem (LLM)...")
    sk = abstract(problem)
    print(f"   objects: {sk.objects}\n   relations: {sk.relations}\n   goal: {sk.goal}\n   constraints: {sk.constraints}"
          f"\n   core difficulty: {sk.core_difficulty}")
    source = source_field(sk.source_query, before)
    print(f"🏠 Problem's own field (code, from '{sk.source_query}'): {source['field']} — {source['domain']}")

    analogies = []
    for a in sk.analogies[:MAX_ANALOGIES]:
        if translated(a.query, problem) and translated(a.anchor, problem):
            analogies.append(a)
        else:
            print(f"   ✂️ dropped '{a.query}' ({a.field}): it reuses the problem's own words")

    lines = [f"**Problem's field:** {source['field']} ({source['domain']})"
             + (f" · **History test:** only works published before {before}" if before else ""),
             "", "## Skeleton",
             f"- **Objects:** {'; '.join(sk.objects)}", f"- **Relations:** {'; '.join(sk.relations)}",
             f"- **Goal:** {sk.goal}", f"- **Constraints:** {'; '.join(sk.constraints)}",
             f"- **Core difficulty:** {sk.core_difficulty}", "", "## Candidate bridges"]
    candidates = []
    for a in analogies:
        print(f"🔭 {a.field}: anchor '{a.anchor}' + '{a.query}'")
        works = explore(a, source, before)
        for w in works:
            novelty(w, source, before)
            if explore_only:   # hızlı mod: Şüpheci + Hayalperest atlanır (Kâşif'i ölçmek için)
                w.update(depth=None, verdict="—", matches=[], core="")
            else:
                skeptic(sk, w)
            depth = f" · depth {len(w['matches'])}/{len(elements(sk))}" if w["depth"] is not None else ""
            print(f"   {w['novelty']} {w['verdict']}{depth} [{w['field']}] {w['title'][:60]} ({w['year']}) — "
                  f"{w['from_source']} of {w['citations']} citations from {source['field']}")
            candidates.append(w)
        lines += ["", f"### {a.field} — `{a.anchor}` + `{a.query}`", f"*Mapping:* {a.mapping}"]
        for w in works:
            depth = f" ({len(w['matches'])}/{len(elements(sk))} skeleton elements matched)" if w["depth"] is not None else ""
            lines.append(f"- {w['novelty']} · {w['verdict']}{depth} — **{w['title']}** ({w['year']}) — {w['field']}, "
                         f"{w['distance']}; cited {w['citations']}×, of which {w['from_source']}× from {source['field']} — {w['link']}")
            if w.get("core"):
                lines.append(f"  - **core difficulty** ↔ \"{w['core']}\"")
            lines += [f"  - {m['element']} ↔ *{m['counterpart']}* — \"{m['quote']}\"" for m in w["matches"]]
        if not works:
            lines.append("- (no papers found outside the problem's field)")

    # Hayalperest: sadece derin bulunanlar; önce yeni köprüler, sonra derinlik (sıralamayı KOD yapar)
    deep = [w for w in candidates if w["verdict"].startswith("💪")]
    if explore_only:
        return "\n".join(lines + ["", "*Explore-only run: Skeptic and Dreamer were skipped.*"])
    deep.sort(key=lambda w: (w["novelty"] != "🌉 new bridge", -w["depth"]))
    lines += ["", "## 💡 Research ideas"]
    if not deep:
        lines.append("*No candidate passed the Skeptic (deep = at least half of the skeleton matched with verbatim quotes), "
                     "so no ideas were generated.*")
    for w in deep[:MAX_IDEAS]:
        print(f"💡 Dreaming: {w['title'][:70]}...")
        d = dream(problem, w)
        lines += ["", f"### From: {w['title']} ({w['year']}, {w['field']}) — {w['novelty']}"]
        if "error" in d:
            lines.append(f"*Idea generation failed ({d['error']}).*")
            continue
        mark = "" if d["grounded"] else " ⚠️ *(this quote is not in the abstract — the idea may not rest on the paper)*"
        lines += [f"- **Borrowed mechanism:** \"{d['quote']}\"{mark}", f"- **Idea:** {d['idea']}", f"- **Test:** {d['test']}"]
        print(f"   {'✔ grounded' if d['grounded'] else '⚠️ not grounded'}: {d['idea'][:120]}")

    lines += ["", "*Novelty = how many works from the problem's own field cite the paper (OpenAlex). "
                  "Depth = share of skeleton elements the Skeptic matched with a verbatim quote from the paper (checked by code); "
                  "Deep = at least half matched (calibrated on a labelled set: finds 2/4 true bridges, 1/5 false alarm). "
                  "These are hypotheses to test, not discoveries.*"]
    return "\n".join(lines)


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = sys.argv[1:]
    before = None
    explore_only = "--explore-only" in args
    args = [a for a in args if a != "--explore-only"]
    if "--before" in args:
        i = args.index("--before")
        before = int(args[i + 1])
        args = args[:i] + args[i + 2:]
    problem = " ".join(args).strip() or input("Problem: ").strip()
    if not problem:
        return
    try:
        report = run(problem, before, explore_only)
    except RuntimeError as e:   # OpenAlex kotası vb.: iz dökümü yerine kısa mesaj
        print(f"\n❌ {e}")
        return
    now = datetime.now()
    slug = re.sub(r"[^\w\s-]", "", problem.lower())[:50].strip().replace(" ", "-") or "bridge"
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / f"{now:%Y-%m-%d-%H%M}-bridge-{slug}.md"
    path.write_text(f"---\nproblem: \"{problem}\"\ndate: {now:%Y-%m-%d %H:%M}\n---\n\n# 🌉 {problem}\n\n{report}\n",
                    encoding="utf-8")
    print(f"\n💾 Saved: {path}")


if __name__ == "__main__":
    main()
