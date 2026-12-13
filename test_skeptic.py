"""Skeptic calibration test: does the Bridge Finder's Skeptic tell deep analogies from shallow ones?

Sabit iskeletler (gerçek çalıştırmalarda Soyutlayıcı'nın ürettikleri) + DOI ile sabitlenmiş makaleler + elle etiket.
Sadece net durumlar etiketlendi; tartışmalı makaleler (ör. tüketici geçiş maliyetleri) dışarıda.
- Makale metinleri OpenAlex'ten bir kez çekilir ve .cache/ içine yazılır (git dışı: özetleri herkese açık repoya koymuyoruz).
- LLM her çift için bir kez çalışır; ham sonuçlar .cache/skeptic_results.json'a yazılır.
- Karar kuralları ("derin" ne demek?) bu kayıt üzerinde LLM'i yeniden çalıştırmadan karşılaştırılır.

Usage:
  python test_skeptic.py            # run the Skeptic on every pair (uses cached results if present)
  python test_skeptic.py --fresh    # ignore cached Skeptic results and run the LLM again
"""
import json
import sys
from pathlib import Path

from bridge import Skeleton, _get, _decode_abstract, core_check, skeptic

CACHE = Path(__file__).resolve().parent / ".cache"

PLACEMENT = Skeleton(
    source_query="chip placement wire length",
    objects=["units", "links"],
    relations=["units are connected by links", "cost is the sum of link lengths"],
    goal="minimize total cost (wire length)",
    constraints=["local swaps cannot escape suboptimal states", "global optimum is hard to reach via incremental steps"],
    core_difficulty="a high-dimensional optimization problem with many local minima, where local search heuristics "
                    "fail to find the global optimum",
    analogies=[])

FORAGING = Skeleton(
    source_query="information source switching",
    objects=["agent", "source"],
    relations=["diminishing returns from source", "decision to switch sources"],
    goal="predict when to switch sources",
    constraints=["diminishing returns", "non-reversible switch"],
    core_difficulty="a system with diminishing returns must balance persistence vs. exploration to optimize outcome",
    analogies=[])

# (problem, makale kimliği, beklenen) — kimlik: DOI ya da OpenAlex W-numarası
PAIRS = [
    ("placement", "10.1051/jcp/1968650044", "deep"),        # Levinthal 1968, protein katlanması
    ("placement", "10.1088/0305-4470/15/10/028", "deep"),   # Barahona 1982, spin camı taban durumu (NP-zor)
    ("placement", "W7167872599", "shallow"),                # Gotik senaryo yazımı
    ("placement", "10.2307/1241203", "shallow"),            # gıda ürünü çeşitlenmesi
    ("placement", "10.2307/1912814", "shallow"),            # iş çevrimi modelinde sermaye piyasası
    ("foraging", "10.1086/409852", "deep"),                 # Pyke vd. 1977, optimal foraging derlemesi
    ("foraging", "10.1093/icb/21.4.813", "deep"),           # optimal foraging saha testleri (habitat değiştirme)
    ("foraging", "10.1126/science.185.4145.27", "shallow"),  # Schoener 1974, kaynak paylaşımı
    ("foraging", "10.1103/physrevlett.30.778", "shallow"),  # iki eksenli parçacıklarda faz geçişi
]
SKELETONS = {"placement": PLACEMENT, "foraging": FORAGING}


def fetch_papers() -> dict:
    """Makale başlık + özetleri: önbellekte yoksa OpenAlex'ten (tek toplu istek başına tür)."""
    path = CACHE / "skeptic_papers.json"
    papers = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    missing = [pid for _, pid, _ in PAIRS if pid not in papers]
    if missing:
        dois = [p for p in missing if p.startswith("10.")]
        ids = [p for p in missing if p.startswith("W")]
        select = "id,doi,display_name,publication_year,abstract_inverted_index"
        # Her istekten sonra önbelleğe yazılır: kota ortada biterse bir dahaki sefere sadece eksikler istenir
        for kind, values in (("doi", dois), ("openalex", ids)):
            if not values:
                continue
            for w in _get({"filter": f"{kind}:" + "|".join(values), "select": select, "per_page": 50})["results"]:
                doi = (w.get("doi") or "").lower().removeprefix("https://doi.org/")
                key = doi if doi in missing else w["id"].rsplit("/", 1)[-1]
                papers[key] = {"title": w.get("display_name") or "", "year": w.get("publication_year"),
                               "abstract": _decode_abstract(w.get("abstract_inverted_index"))}
            CACHE.mkdir(exist_ok=True)
            path.write_text(json.dumps(papers, ensure_ascii=False, indent=1), encoding="utf-8")
    return papers


def run_skeptic(papers: dict, fresh: bool) -> dict:
    """Her çift için Şüpheci'nin ham sonucu: eşlenen öğe sayısı + çekirdek zorluk kanıtı."""
    path = CACHE / "skeptic_results.json"
    results = {} if fresh or not path.exists() else json.loads(path.read_text(encoding="utf-8"))
    for problem, pid, label in PAIRS:
        key = f"{problem}|{pid}"
        if key in results or pid not in papers:
            continue
        sk = SKELETONS[problem]
        work = {**papers[pid]}
        skeptic(sk, work)
        if work["depth"] is not None and not work["core"]:
            # Kural karşılaştırması için çekirdek zorluk her çiftte bilinsin (skeptic düşük derinlikte sormuyor)
            work["core"] = core_check(sk, work)
        results[key] = {"title": work["title"], "label": label, "depth": work["depth"],
                        "matched": len(work["matches"]), "core": bool(work["core"]), "core_quote": work["core"]}
        print(f"  {label:8} depth {work['depth'] if work['depth'] is None else round(work['depth'], 2)} "
              f"core {'yes' if work['core'] else 'no '} | {work['title'][:60]}", flush=True)
        CACHE.mkdir(exist_ok=True)
        path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    return results


# Aday karar kuralları: "derin" ne zaman denir? (LLM'i yeniden çalıştırmadan karşılaştırılır)
RULES = {
    "depth>=0.5 AND core (old)": lambda r: r["depth"] >= 0.5 and r["core"],
    "depth>=0.5 (current)": lambda r: r["depth"] >= 0.5,
    "core only": lambda r: r["core"],
    "depth>=0.5 OR core": lambda r: r["depth"] >= 0.5 or r["core"],
}


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        papers = fetch_papers()
    except RuntimeError as e:   # OpenAlex kotası: kısa mesaj
        print(f"❌ {e}")
        return
    no_text = [pid for _, pid, _ in PAIRS if not papers.get(pid, {}).get("abstract")]
    if no_text:
        print(f"⚠️ No abstract (skipped): {no_text}")
    print("Running the Skeptic on each pair...")
    results = run_skeptic(papers, "--fresh" in sys.argv)
    rows = [r for r in results.values() if r["depth"] is not None]
    print(f"\n===== RESULT ({len(rows)} pairs)")
    for name, rule in RULES.items():
        tp = sum(rule(r) and r["label"] == "deep" for r in rows)
        fp = sum(rule(r) and r["label"] == "shallow" for r in rows)
        deep = sum(r["label"] == "deep" for r in rows)
        shallow = len(rows) - deep
        print(f"{name:32} deep found {tp}/{deep} | false 'deep' {fp}/{shallow}")


if __name__ == "__main__":
    main()
