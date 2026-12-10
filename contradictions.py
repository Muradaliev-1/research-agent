"""
Çelişki dedektifi (v0.3) — okunan makalelerin birbiriyle ÇELİŞTİĞİ noktaları bulur.

v0.2'deki kalıp: LLM sadece dar sorular cevaplar, gerisini kod yapar ve denetler.
1) Bulgu çıkarma (LLM, makale başına 1 çağrı): her makaleden 1-3 ana bulgu + BİREBİR alıntı.
   Alıntıyı KOD denetler (verifier.quote_in_passages) → uydurma bulgu atılır.
2) Aday eşleştirme (KOD): farklı makalelerden aynı konudaki bulgu çiftleri (kelime örtüşmesi).
   Her çifti LLM'e sormak çok yavaş olurdu (düşünme modunda çift başına ~1 dk).
3) Karşılaştırma (LLM, çift başına 1 dar soru): agree / contradict / unrelated + olası neden.
4) Rapor bölümü (KOD): iki alıntı yan yana + olası neden. Çelişki yoksa bunu dürüstçe yazar.

Kanıt: okunan tam metin pasajları + arama özetleri (özetler ana bulguyu söyler; kapalı
erişimli makalelerde elimizdeki tek metin de bu).
"""
from __future__ import annotations

import itertools
import re
from typing import Literal

from pydantic import BaseModel, Field

from verifier import quote_in_passages

MAX_SOURCES = 5   # en fazla kaç makaleden bulgu çıkarılır (makale başına 1 LLM çağrısı)
MAX_PAIRS = 6     # en fazla kaç bulgu çifti karşılaştırılır (çift başına 1 LLM çağrısı)
MIN_SHARED = 2    # bir çiftin aday sayılması için ortak anlamlı kelime sayısı


# ---------------------------------------------------------------- 1) Bulgu çıkarma (LLM + kod denetimi)
class Finding(BaseModel):
    finding: str = Field(description="One-sentence statement of the finding, in English, as specific as the text allows.")
    quote: str = Field(description="The sentence from the passages that states this finding, copied VERBATIM.")


class Findings(BaseModel):
    findings: list[Finding] = Field(description="1-3 main empirical findings or conclusions of the paper.")


EXTRACT_PROMPT = """You read passages from ONE scientific paper. List its 1-3 MAIN empirical findings or conclusions.
- Only THIS paper's own findings (its results, effects, conclusions) — not background, not methods, and NOT the
  results of earlier studies that the paper describes or criticizes.
- Be specific: include the direction of the effect (increases / decreases / no effect) and the population if stated.
- For each finding, copy the sentence that states it VERBATIM from the passages (quote). Do not change it.
Example (a different topic): passages say "Daily vitamin D supplementation did not reduce fracture risk in
adults over 50 (HR 0.98)." → finding: "Daily vitamin D supplements did not reduce fractures in adults over 50.\""""


# Başka bir çalışmanın sonucunu ANLATAN cümleler (model talimata rağmen bunları bulgu sanıyor:
# Simmons 2017 özetindeki "In their study, participants ... had higher testosterone" Carney'nin sonucu).
_REPORTED = re.compile(
    r"\b(in their (study|experiment|paper)|they (found|reported|showed)|et al\b|"
    r"(previous|prior|earlier|original|past) (stud|research|work|experiment|finding)|"
    r"(has|have) been (shown|reported|found))", re.I)


def extract_findings(source: dict, model, max_chars: int = 4500) -> list[dict]:
    """Bir makaleden ana bulguları çıkarır; alıntısı pasajda birebir geçmeyen bulguyu ATAR (KOD)."""
    passages = [text for _, text in source.get("evidence", [])]
    if not passages:
        return []
    joined, used = "", []
    for p in passages:                       # bağlamı küçük tut: ilk pasajlar (özet + giriş) yeter
        if len(joined) + len(p) > max_chars:
            break
        joined += p + "\n\n"
        used.append(p)
    try:
        result = model.with_structured_output(Findings).invoke([
            {"role": "system", "content": EXTRACT_PROMPT},
            {"role": "user", "content": f"PAPER: {source['title']}\n\nPASSAGES:\n{joined}"},
        ])
    except Exception:
        return []
    return [{"source": source["no"], "title": source["title"], "finding": f.finding.strip(), "quote": f.quote.strip()}
            for f in result.findings[:3]
            if f.finding.strip() and quote_in_passages(f.quote, used)
            and not _REPORTED.search(f.quote) and not _REPORTED.search(f.finding)]


# ---------------------------------------------------------------- 2) Aday çiftler (KOD)
_STOP = {"the", "and", "for", "are", "was", "were", "with", "not", "than", "that", "this", "from", "have",
         "has", "been", "its", "our", "who", "how", "but", "all", "can", "may", "more", "most", "less",
         "into", "over", "under", "such", "also", "both", "each", "any", "one", "two", "new", "use", "due",
         "these", "those", "their", "there", "which", "while", "about", "after", "before", "between",
         "study", "studies", "results", "result", "found", "findings", "paper", "effect", "effects",
         "significant", "significantly", "participants", "evidence", "showed", "shows", "suggest",
         "suggests", "research", "using", "based", "however", "other", "across", "within", "people"}


def _words(text: str) -> set[str]:
    # basit kök: ilk 6 harf ("depletion"/"depleted" → "deplet"); 3 harfliler de sayılır ("ego")
    return {w[:6] for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in _STOP}


def _topic_words(f: dict) -> set[str]:
    # Başlık da dahil: bulgu cümlesi konunun adını geçmeyebilir
    # (Baumeister 1998: "turp yiyenler bulmacadan çabuk vazgeçti" — "ego depletion" sadece başlıkta).
    return _words(f["finding"] + " " + f["quote"] + " " + f.get("title", ""))


def _same_subject(a: dict, b: dict, shared: set[str]) -> bool:
    # Genel kelimeler ("low", "risk", "size", "zero", "meta") farklı konuları eşleştiriyordu.
    # Kural: iki makalenin BAŞLIKLARI en az bir anlamlı kelimeyi paylaşmalı ("power posing",
    # "depletion"); paylaşmıyorsa çok güçlü kelime örtüşmesi gerekir.
    return bool(_words(a.get("title", "")) & _words(b.get("title", ""))) or len(shared) >= 4


def candidate_pairs(findings: list[dict], max_pairs: int = MAX_PAIRS) -> list[tuple[dict, dict]]:
    """Farklı makalelerden, aynı konudan bahseden bulgu çiftleri. En çok ortak kelimesi olanlar önce."""
    scored = []
    for a, b in itertools.combinations(findings, 2):
        if a["source"] == b["source"]:
            continue
        shared = _topic_words(a) & _topic_words(b)
        if len(shared) >= MIN_SHARED and _same_subject(a, b, shared):
            scored.append((len(shared), a, b))
    scored.sort(key=lambda x: -x[0])
    # aynı makale çifti için en fazla 2 karşılaştırma → farklı makale çiftlerine de sıra gelsin
    per_pair, pairs = {}, []
    for _, a, b in scored:
        key = tuple(sorted((a["source"], b["source"])))
        if per_pair.get(key, 0) >= 2:
            continue
        per_pair[key] = per_pair.get(key, 0) + 1
        pairs.append((a, b))
        if len(pairs) >= max_pairs:
            break
    return pairs


# ---------------------------------------------------------------- 3) Karşılaştırma (LLM, çift başına 1 soru)
class Relation(BaseModel):
    relation: Literal["agree", "contradict", "unrelated"] = Field(
        description="How finding A relates to finding B.")
    reason: str = Field(description="One sentence explaining the relation.")
    possible_cause: str = Field(
        description="If they contradict: the most likely reason for the disagreement (sample size, population, "
                    "method, measurement, time period, replication...). Otherwise empty.")


COMPARE_PROMPT = """You compare two findings from two DIFFERENT scientific papers.
- "contradict": both are about the SAME question/effect and they cannot both be fully true as stated
  (e.g. one finds an effect, the other finds no effect or the opposite effect).
- "agree": both are about the same question/effect and point in the same direction.
- "unrelated": they are about different questions, so they can neither agree nor contradict.
- Use the paper TITLES for context: a finding may not name its subject (e.g. "the average effect was zero"),
  but the title tells you which effect it is about.
- A replication, meta-analysis or evidence review concluding that an effect is absent, near zero, or not
  supported by the evidence CONTRADICTS a study reporting that the effect exists.
- A "small" effect whose confidence interval includes zero, or an effect that was "not reliably replicated",
  means NO reliable effect. Two findings that BOTH report no / weak / unreliable evidence for the same
  effect AGREE — even if one says "small" and the other says "no evidence".
Be strict: different populations or outcomes alone do not make a contradiction — the claims must clash.
If they contradict, give the most likely cause using only what the findings/quotes say
(e.g. small original sample vs. large replication, different populations, different measures).
Answer in English."""


def compare(a: dict, b: dict, model, tries: int = 2) -> dict:
    """İki bulguyu yargıca sorar. Model ara sıra bozuk/yarım JSON döndürüyor (OutputParserException)
    → bir kez daha dener; yine olmazsa "unrelated" sayar (çelişki uydurmaktansa susmak)."""
    error = None
    for _ in range(tries):
        result = _compare_once(a, b, model)
        if not isinstance(result, Exception):
            return result
        error = result
    return {"a": a, "b": b, "relation": "unrelated", "reason": f"Comparison failed ({type(error).__name__}).",
            "possible_cause": ""}


def _compare_once(a: dict, b: dict, model):
    try:
        r = model.with_structured_output(Relation).invoke([
            {"role": "system", "content": COMPARE_PROMPT},
            {"role": "user", "content":
                # Başlık bağlam verir: "etki sıfır" bulgusu hangi etkiden bahsettiğini söylemeyebilir
                f"FINDING A (paper [{a['source']}], title: \"{a.get('title', '')}\"): {a['finding']}\n"
                f"Quote A: \"{a['quote']}\"\n\n"
                f"FINDING B (paper [{b['source']}], title: \"{b.get('title', '')}\"): {b['finding']}\n"
                f"Quote B: \"{b['quote']}\""},
        ])
        return {"a": a, "b": b, "relation": r.relation, "reason": r.reason.strip(),
                "possible_cause": r.possible_cause.strip()}
    except Exception as e:
        return e


def detect(sources: list[dict], extract_model, judge_model, quiet: bool = False) -> dict:
    """Tüm akış: bulgu çıkar → aday çiftleri seç → karşılaştır. Sonuçları rapor için döndürür."""
    sources = sources[:MAX_SOURCES]
    findings = []
    for s in sources:
        f = extract_findings(s, extract_model)
        findings += f
        if not quiet:
            print(f"  📄 [{s['no']}] {len(f)} finding(s) extracted")
    pairs = candidate_pairs(findings)
    if not quiet:
        print(f"  🔗 {len(pairs)} candidate pair(s) on the same topic")
    comparisons = []
    for i, (a, b) in enumerate(pairs, 1):
        c = compare(a, b, judge_model)
        comparisons.append(c)
        if not quiet:
            icon = {"contradict": "⚔️", "agree": "🤝", "unrelated": "·"}[c["relation"]]
            print(f"  {icon} {i}/{len(pairs)} [{a['source']}] vs [{b['source']}]: {c['relation']}")
    return {"sources": len(sources), "findings": findings, "comparisons": comparisons}


# ---------------------------------------------------------------- 4) Rapor bölümü (KOD)
def render(result: dict) -> str:
    comps = result["comparisons"]
    contradictions = [c for c in comps if c["relation"] == "contradict"]
    agreements = [c for c in comps if c["relation"] == "agree"]
    lines = ["\n\n## ⚔️ Where the sources disagree"]
    if not comps:
        lines.append(f"_No two papers made findings about the same question, so nothing could be compared "
                     f"({len(result['findings'])} finding(s) from {result['sources']} paper(s))._")
        return "\n".join(lines)
    if not contradictions:
        lines.append("No contradictions found.")
    for c in contradictions:
        a, b = c["a"], c["b"]
        lines += [f"- **[{a['source']}] vs [{b['source']}]** — {c['reason']}",
                  f"  - [{a['source']}]: \"{a['quote'][:250]}\"",
                  f"  - [{b['source']}]: \"{b['quote'][:250]}\""]
        if c["possible_cause"]:
            lines.append(f"  - *Possible reason:* {c['possible_cause']}")
    if agreements:
        # makale çifti başına tek satır (aynı çift iki kez "agree" alınca rapor tekrar ediyordu)
        lines.append("\n**Where they agree:**")
        seen = set()
        for c in agreements:
            key = tuple(sorted((c["a"]["source"], c["b"]["source"])))
            if key not in seen:
                seen.add(key)
                lines.append(f"- [{key[0]}] & [{key[1]}] — {c['reason']}")
    lines.append(f"\n_Compared {len(comps)} pair(s) of findings from {result['sources']} paper(s): "
                 f"{len(contradictions)} contradiction(s), {len(agreements)} agreement(s). "
                 "Findings were extracted from the passages the agent read (incl. abstracts); "
                 "every quote above was checked to appear verbatim in the source._")
    return "\n".join(lines)
