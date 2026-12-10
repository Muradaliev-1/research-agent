"""
Çelişki dedektifi testi — bilimde iyi bilinen, birbiriyle ÇELİŞEN makale çiftleri üzerinde.

Kaynaklar DOI + sabit numarayla eklenir (aramaya bağlı değil). Çoğu kapalı erişimli olduğu için
kanıt = OpenAlex özetleri (özetler ana bulguyu söyler).

Beklentiler:
  [1] Carney 2010 (güç pozu hormonları değiştirir)   ↔ [2] Simmons 2017 (kanıt yok)        → contradict
  [3] Baumeister 1998 (ego tükenmesi var)            ↔ [4] Hagger 2016 (etki ~0)          → contradict
  [4] Hagger 2016 (etki ~0)                          ↔ [5] Carter 2015 (etki zayıf/yok)   → agree (yanlış alarm kontrolü)
  [6] Yeager 2019 ↔ [7] Sisk 2018 (gelişim zihniyeti) → nüanslı, beklenti yok (sadece gözlem)
Ayrıca farklı konular (güç pozu ↔ ego tükenmesi ↔ zihniyet) KOD tarafından aday çift yapılmamalı.
Run:  python test_contradictions.py
"""
from __future__ import annotations

import sys

from dotenv import load_dotenv

from agent import _model, judge_model
from contradictions import candidate_pairs, compare, extract_findings
from test_verifier import _add_source
from tools import SOURCES, reset_store

load_dotenv()

PAPERS = {1: "10.1177/0956797610383437", 2: "10.1177/0956797616658563",
          3: "10.1037/0022-3514.74.5.1252", 4: "10.1177/1745691616652873", 5: "10.1037/xge0000083",
          6: "10.1038/s41586-019-1466-y", 7: "10.1177/0956797617739704"}
TOPIC = {1: "power", 2: "power", 3: "ego", 4: "ego", 5: "ego", 6: "mindset", 7: "mindset"}
EXPECTED = {(1, 2): "contradict", (3, 4): "contradict", (4, 5): "agree", (6, 7): None}

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    reset_store()
    for no, doi in PAPERS.items():
        _add_source(no, doi)

    # 1) Bulgu çıkarma (düşünme kapalı: hızlı)
    extractor = _model(0.0, False)
    findings = []
    for s in sorted(SOURCES.values(), key=lambda s: s["no"]):
        f = extract_findings(s, extractor)
        findings += f
        print(f"\n[{s['no']}] {s['title'][:70]} — {len(f)} finding(s)")
        for x in f:
            print(f"   • {x['finding']}")

    # 2) Aday eşleştirme (KOD) — tüm çiftlere bak, sınır koyma
    pairs = candidate_pairs(findings, max_pairs=100)
    cross_topic = [(a["source"], b["source"]) for a, b in pairs if TOPIC[a["source"]] != TOPIC[b["source"]]]
    print(f"\n===== Pairing (code): {len(pairs)} candidate pair(s), cross-topic: {cross_topic or 'none'}")

    # 3) Karşılaştırma (LLM yargıç) — beklentisi olan her makale çifti için en iyi aday çift
    print("\n===== Comparison (LLM)")
    ok = total = 0
    judge = judge_model()
    for (x, y), expected in EXPECTED.items():
        # Dedektifin kendisi gibi: bu makale çiftine ait BÜTÜN aday çiftleri karşılaştır;
        # biri bile "contradict" ise çelişki, yoksa biri "agree" ise uyum.
        cands = [(a, b) for a, b in pairs if {a["source"], b["source"]} == {x, y}][:2]
        if not cands:
            print(f"✘ [{x}] vs [{y}]: no candidate pair (code did not match these findings)")
            total += expected is not None
            continue
        comps = [compare(a, b, judge) for a, b in cands]
        rels = [c["relation"] for c in comps]
        got = "contradict" if "contradict" in rels else ("agree" if "agree" in rels else "unrelated")
        mark = "·" if expected is None else ("✔" if got == expected else "✘")
        print(f"{mark} [{x}] vs [{y}] expected: {expected or '(nuanced)'}, got: {got}  (pairs: {rels})")
        for c in comps:
            print(f"   ↳ {c['relation']}: {c['reason']}")
            if c["possible_cause"] and c["relation"] == "contradict":
                print(f"     possible cause: {c['possible_cause']}")
        if expected is not None:
            total += 1
            ok += got == expected
    print(f"\nCorrect: {ok}/{total} | Cross-topic candidate pairs: {len(cross_topic)}")
