"""
Doğrulayıcı (v0.2) — raporun her iddiasını, modelin GERÇEKTEN okuduğu pasajlarla karşılaştırır.

İş bölümü (küçük model için tasarım):
- KOD: raporu iddialara böler, her iddianın atıf yaptığı kaynağın pasajlarını bulur,
       sayar, işaretler, özet tablosunu yazar.
- LLM: tek ve dar bir soruya cevap verir: "Bu pasajlar bu iddiayı destekliyor mu?"

Uydurmalar silinmez, işaretlenir: okuyucu neyin şüpheli olduğunu görsün.
"""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

# [3]  [3, p.4]  [3, Results]  [2, 5]
CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)(?:\s*,\s*([^\]\d][^\]]*))?\]")

MARK = {"supported": "✅", "partial": "❓", "unsupported": "⚠️", "uncited": "⚠️", "no_evidence": "⚠️"}
LABEL = {
    "supported": "supported",
    "partial": "partially supported",
    "unsupported": "not supported",
    "uncited": "no source cited",
    "no_evidence": "cited source was not read",
}

JUDGE_PROMPT = """You are a meticulous scientific fact-checker. You will get a CLAIM and PASSAGES taken from a paper.
Your task: decide whether the claim is supported by these passages.

- "supported": everything the claim says is clearly in the passages (wording may differ; same meaning is enough).
- "partial": part of the claim is in the passages, but part is missing, exaggerated or over-generalized.
- "unsupported": the claim is not in the passages, or the passages say something DIFFERENT/OPPOSITE.

Method:
1. First copy the sentence from the passages that is most relevant to the claim VERBATIM (quote).
   Do not translate, summarize or change it. If there is no relevant sentence, leave quote empty.
2. Then compare each element of the claim (who/what, which organism/object, which result, which number)
   with the quote one by one. The claim may be in a different language than the passages: translate carefully.
3. If any element differs (another organism/object, opposite result, a number not in the passage) → "unsupported".
   If there is only exaggeration/generalization → "partial". If all match → "supported".
Look ONLY at the passages; do not use your own knowledge. Reason: ONE short sentence in English."""


class Verdict(BaseModel):
    # Alan sırası önemli: model önce kanıtı seçsin, sonra karar versin.
    # (Denendi ve geri alındı: "terms" alanı — iddianın somut terimlerini İngilizceye çevirip kodla
    #  pasajda aramak. qwen3:8b terimleri çevirmedi/genel kavramları da yazdı → her iddia yanlış alarm.)
    quote: str = Field(description="The sentence from the passages most relevant to the claim, copied VERBATIM (empty if none).")
    verdict: Literal["supported", "partial", "unsupported"] = Field(
        description="Is the claim supported by the passages?")
    reason: str = Field(description="One-sentence reason; if there is a problem, say what the passage actually says.")


# ---------------------------------------------------------------- 1) İddiaları çıkar (KOD)
def extract_claims(report: str) -> list[dict]:
    """Raporu doğrulanacak birimlere böler.
    Birim = 'Key findings' altındaki her madde + başka yerlerde atıf içeren her paragraf/madde.
    'Open questions' ve 'Sources' doğrulanmaz (görüş / liste).
    (Eski Türkçe raporlarla da çalışsın diye Türkçe bölüm adları da tanınıyor.)"""
    claims, section = [], ""
    for line in report.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            section = stripped.lstrip("#").strip().lower()
            continue
        if not stripped or any(w in section for w in ("source", "open question", "kaynak", "açık soru")):
            continue
        is_bullet = bool(re.match(r"^([-*•]|\d+\.)\s+", stripped))
        citations = CITATION.findall(stripped)
        in_findings = any(w in section for w in ("finding", "bulgu"))
        if not citations and not (is_bullet and in_findings):
            continue  # atıfsız giriş cümleleri vb. — iddia sayılmaz
        numbers, locations = [], []
        for nums, loc in citations:
            for n in re.findall(r"\d+", nums):
                numbers.append(int(n))
                locations.append((int(n), loc.strip()))
        claims.append({"line": line, "text": CITATION.sub("", stripped).strip(" -*•"),
                       "sources": sorted(set(numbers)), "locations": locations})
    return claims


def _normalize_location(loc: str) -> str:
    # "s.4" (eski Türkçe raporlar) ve "p.4" aynı sayfa
    return re.sub(r"^s\.", "p.", loc.lower().replace(" ", ""))


def _find_evidence(claim: dict, sources: dict) -> list[tuple[int, str, str]]:
    """İddianın atıf yaptığı kaynakların pasajları. Konum verildiyse (p.4 / Results) o pasajlar önce."""
    by_no = {s["no"]: s for s in sources.values()}
    evidence = []
    for n in claim["sources"]:
        passages = by_no.get(n, {}).get("evidence", [])
        wanted = {_normalize_location(loc) for m, loc in claim["locations"] if m == n and loc}
        passages = sorted(passages, key=lambda p: _normalize_location(p[0]) not in wanted)
        evidence += [(n, loc, text) for loc, text in passages]
    return evidence


def quote_in_passages(quote: str, passages: list[str], threshold: float = 0.8) -> bool:
    """Yargıcın alıntısı pasajlarda gerçekten geçiyor mu? (KOD denetimi — yargıç da uydurabilir.)
    Büyük/küçük harf ve boşluk farkı yok sayılır; alıntının en az %80'i kesintisiz eşleşmeli
    (PDF metnindeki tire/satır sonu farklarına tolerans)."""
    from difflib import SequenceMatcher

    def normalize(t: str) -> str:
        t = re.sub(r"(\w)-\s*(\w)", r"\1\2", t)   # PDF tirelemesi: "adap- tations" → "adaptations"
        return re.sub(r"\s+", " ", t).strip().lower()

    def part_found(q: str) -> bool:
        words = set(re.findall(r"\w{4,}", q))
        for p in map(normalize, passages):
            if q in p:
                return True
            # Tek kelime değişse bile (rice → barley) yakalansın: anlamlı kelimelerin HEPSİ pasajda olmalı
            if not words <= set(re.findall(r"\w{4,}", p)):
                continue
            m = SequenceMatcher(None, q, p, autojunk=False).find_longest_match(0, len(q), 0, len(p))
            if m.size >= threshold * len(q):
                return True
        return False

    # Alıntı parçalara bölünür, her parça AYRI AYRI pasajda geçmeli:
    # - "…" ile kısaltılmış alıntı
    # - birden çok cümle: yargıç gerçek cümleleri aradaki bir cümleyi atlayarak birleştirebiliyor
    #   (Mozart testi: 3 gerçek cümle, arada 1 atlanmış → eskiden "uydurma" sayılıyordu).
    #   Bölme küçük harfe çevirmeden ÖNCE: ". " + büyük harf/parantez = yeni cümle ("0.09-0.43" bölünmez).
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z(\"'])|\.{3}|…|\[\.\.\.\]", quote)
    parts = [p.strip() for p in map(normalize, sentences) if len(p.strip()) >= 15]
    return bool(parts) and all(part_found(p) for p in parts)


# ---------------------------------------------------------------- 2) Yargıla (LLM, iddia başına bir dar soru)
def verify(report: str, sources: dict, model, quiet: bool = False) -> list[dict]:
    """Her iddiaya bir karar verir. model: LangChain sohbet modeli (with_structured_output destekli)."""
    judge = model.with_structured_output(Verdict)
    results = []
    claims = extract_claims(report)
    for i, claim in enumerate(claims, 1):
        if not claim["sources"]:
            result = {"verdict": "uncited", "reason": "No source is cited for this claim."}
        else:
            evidence = _find_evidence(claim, sources)
            if not evidence:
                result = {"verdict": "no_evidence",
                          "reason": f"No passages were read for the cited source(s) {claim['sources']}."}
            else:
                passage_text = "\n\n".join(f"[{n}, {loc}] {text[:1200]}" for n, loc, text in evidence[:6])
                try:
                    v = judge.invoke([
                        {"role": "system", "content": JUDGE_PROMPT},
                        {"role": "user", "content": f"CLAIM:\n{claim['text']}\n\nPASSAGES:\n{passage_text}"},
                    ])
                    result = {"verdict": v.verdict, "reason": v.reason.strip(), "quote": v.quote.strip()}
                    # Kanıtsız "supported/partial" kabul edilmez: alıntı pasajda yoksa yargıç uydurmuştur.
                    if v.verdict != "unsupported" and not quote_in_passages(
                            v.quote, [t for _, _, t in evidence[:6]]):
                        fabricated = v.quote.strip()[:150]
                        result = {"verdict": "unsupported", "quote": "",
                                  "reason": "No sentence in the passages supports this claim"
                                            + (f" (the judge's quote \"{fabricated}\" does not appear verbatim in the source)."
                                               if fabricated else ".")}
                except Exception as e:  # yargıç çökerse iddiayı "doğrulandı" saymayalım
                    result = {"verdict": "partial", "reason": f"Verification failed ({type(e).__name__})."}
        results.append({**claim, **result})
        if not quiet:
            print(f"  {MARK[result['verdict']]} {i}/{len(claims)} {claim['text'][:70]}…")
    return results


# ---------------------------------------------------------------- 3) İşaretle + özet (KOD)
def annotate(report: str, results: list[dict]) -> str:
    """Desteklenmeyen/kısmen desteklenen iddiaları raporda işaretler, sona doğrulama özeti ekler."""
    for r in results:
        if r["verdict"] != "supported":
            reason = r["reason"] if len(r["reason"]) <= 300 else r["reason"][:300].rsplit(" ", 1)[0] + "…"
            note = f" {MARK[r['verdict']]} *[{LABEL[r['verdict']]}: {reason}"
            if r.get("quote"):
                note += f" — source says: \"{r['quote'][:200]}\""
            note += "]*"
            report = report.replace(r["line"], r["line"].rstrip() + note, 1)

    counts = {k: sum(1 for r in results if r["verdict"] == k) for k in LABEL}
    summary = ["\n\n## 🧪 Verification summary",
               f"**Claims verified against the source passages: {counts['supported']} of {len(results)}**",
               "",
               "| Status | Count |", "|---|---|"]
    summary += [f"| {MARK[k]} {LABEL[k]} | {v} |" for k, v in counts.items() if v]
    summary += ["", "_Verification is based on the passages the agent actually read (abstract + pages/sections read). "
                    "A correct statement from an unread part of a paper may also show up as \"not supported\"._"]
    return report + "\n".join(summary)
