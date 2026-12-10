"""
Doğrulayıcı testi — v0.1'in ürettiği, içinde BİLİNEN hatalar olan iki gerçek rapor üzerinde (fixtures/).
(Raporlar Türkçe: v0.1 o zaman Türkçe rapor yazıyordu. Bu da doğrulayıcının farklı dildeki
 iddiayı İngilizce kaynakla karşılaştırabildiğini test ediyor.)

1) CRISPR raporu: [4] ve [6] pirinç (rice) üzerine, rapor "arpa" (barley) diyor → yakalanmalı.
2) Neuroscience raporu: makale "AI çerçevesi EĞİTİM araştırmasını daha güvenilir gösteriyor" diyor,
   rapor "nörobilime dayalı AI araştırması daha güvenilir" diyor → yakalanmalı.
Ayrıca kaynakta gerçekten olan 2 iddiaya yanlış alarm verilmemeli.

Kanıt deposu, raporlardaki kaynaklar DOI + SABİT numarayla eklenip okunarak kurulur
(aramaya bağlı değil: arama sıralaması değişse de test aynı makalelerle çalışır).
Run:  python test_verifier.py   (~13 dk, yerel modelde)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

from agent import judge_model
from tools import (HEADERS, SEARCH_ABSTRACT, SOURCES, _add_evidence, _decode_abstract, read_paper,
                   reset_store)
from verifier import MARK, verify

load_dotenv()
FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _report_body(name: str) -> str:
    text = (FIXTURES / name).read_text(encoding="utf-8")
    text = text.split("\n---\n", 1)[-1]                           # frontmatter
    return re.split(r"\n#+\s*(Kaynaklar|Sources)", text)[0]       # kaynakça doğrulanmaz


def _add_source(no: int, doi: str, pdf: str | None = None) -> None:
    """Kaynağı OpenAlex'ten DOI ile alır, rapordaki numarasıyla depoya ekler (özet = kanıt)."""
    w = requests.get(f"https://api.openalex.org/works/doi:{doi}", headers=HEADERS, timeout=20).json()
    link = f"https://doi.org/{doi}"
    pmcid = ((w.get("ids") or {}).get("pmcid") or "").rstrip("/").rsplit("/", 1)[-1]
    SOURCES[link] = {"no": no, "title": w.get("display_name", ""), "year": w.get("publication_year"),
                     "link": link}
    pdf = pdf or (w.get("best_oa_location") or {}).get("pdf_url")
    if pdf:
        SOURCES[link]["pdf"] = pdf
    if pmcid:
        SOURCES[link]["pmcid"] = pmcid if pmcid.upper().startswith("PMC") else f"PMC{pmcid}"
    _add_evidence(no, SEARCH_ABSTRACT, _decode_abstract(w.get("abstract_inverted_index")))


def crispr_store():
    reset_store()
    for no, doi in [(3, "10.1126/science.aat5011"), (4, "10.1093/nar/gkt780"), (6, "10.1038/cr.2013.123")]:
        _add_source(no, doi)
        print(read_paper.invoke({"source": str(no), "question": "CRISPR genome editing plants results"})[:90])


def neuroscience_store():
    reset_store()
    _add_source(8, "10.1007/s40593-019-00188-w",
                pdf="https://link.springer.com/content/pdf/10.1007/s40593-019-00188-w.pdf")
    print(read_paper.invoke({"source": "8", "question": "neuroscience effect credibility participants results"})[:90])


def run(name: str, fixture: str, build_store) -> list[dict]:
    print(f"\n===== {name}")
    build_store()
    results = verify(_report_body(fixture), SOURCES, judge_model(), quiet=True)
    for r in results:
        print(f"{MARK[r['verdict']]} {r['verdict']:<12} {r['text'][:90]}")
        print(f"   ↳ {r['reason']}")
        if r.get("quote"):
            print(f"   📎 \"{r['quote'][:160]}\"")
    return results


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    c = run("CRISPR (expected: the 'arpa' claims are caught)", "crispr_report_v01.md", crispr_store)
    n = run("Neuroscience (expected: the distortion is caught)", "neuroscience_report_v01.md", neuroscience_store)

    # Elle etiketlenmiş beklentiler (iddia metninin başı → yakalanmalı mı?)
    expected = {
        # CRISPR: [4] ve [6] pirinç üzerine, rapor "arpa" diyor
        "CRISPR-Cas9 sisteminin bitkilerde hedefe": True,
        "CRISPR-Cas9 sisteminin bitkilerde uygulanması": True,
        # Neuroscience: makale "AI çerçevesi EĞİTİM araştırmasını..." diyor, rapor ters çeviriyor
        "Nörobilimsel çerçeve etkisi": True,
        "Deneysel bulgular": True,
        # Bunlar kaynakta gerçekten var → yanlış alarm OLMAMALI
        "Etkinin sürdürülebilirliği": False,
        "Diğer alanlarda benzer etkiler": False,
    }
    caught = false_alarms = 0
    print("\n===== RESULT")
    for r in c + n:
        text = r["text"].lstrip("*")
        for prefix, should_flag in expected.items():
            if text.startswith(prefix):
                flagged = r["verdict"] != "supported"
                ok = "✔" if flagged == should_flag else "✘"
                print(f"{ok} {prefix:<45} expected: {'flag' if should_flag else 'verify'}, got: {r['verdict']}")
                caught += should_flag and flagged
                false_alarms += (not should_flag) and flagged
    print(f"\nErrors caught: {caught}/{sum(expected.values())} | "
          f"False alarms: {false_alarms}/{sum(not v for v in expected.values())}")
