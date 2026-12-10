"""v0.4 — Citation map: who cites whom among the papers of a report.

Tamamen KOD (LLM yok): OpenAlex'ten her makalenin kaynakçası (`referenced_works`) çekilir.
- Makaleler arası atıflar: A'nın kaynakçasında B varsa A → B.
- Ortak temeller: raporun 2+ makalesinin birlikte atıf yaptığı (rapor dışı) eski çalışmalar.
- Çelişki dedektifinin sonuçları (çelişki / uyum) ayrı renkte kenar olarak eklenir.
Çıktı: rapora kısa metin özeti + internet/kütüphane gerektirmeyen tek dosyalık interaktif HTML.
"""
import html
import json
import os
import re
from collections import Counter

import requests

from tools import HEADERS, TIMEOUT

API = "https://api.openalex.org/works"
MAX_FOUNDATIONS = 8   # haritaya en fazla kaç ortak temel çalışma eklensin


# ---------------------------------------------------------------- 1) OpenAlex (KOD)
def _identifier(source: dict) -> tuple[str, str] | None:
    """Kaynak linkinden OpenAlex filtresi: ("doi", "10.x/..") veya ("openalex", "W123")."""
    link = (source.get("link") or "").strip()
    if m := re.search(r"doi\.org/(10\..+)$", link, re.I):
        return "doi", m.group(1).lower()
    if m := re.search(r"openalex\.org/(W\d+)", link, re.I):
        return "openalex", m.group(1).upper()
    if m := re.search(r"arxiv\.org/abs/([\w.\-/]+?)(v\d+)?$", link, re.I):
        # arXiv makaleleri OpenAlex'te DataCite DOI'siyle kayıtlı
        return "doi", f"10.48550/arxiv.{m.group(1).lower()}"
    return None   # web sayfası vb. → haritada atıf bilgisi olmadan durur


def _get(filter_name: str, values: list[str], select: str) -> list[dict]:
    """Toplu sorgu: filter=doi:a|b|c (50'lik gruplar halinde, istek sayısı az olsun)."""
    works = []
    for i in range(0, len(values), 50):
        params = {"filter": f"{filter_name}:" + "|".join(values[i:i + 50]),
                  "select": select, "per_page": 50}
        if os.getenv("OPENALEX_API_KEY"):
            params["api_key"] = os.getenv("OPENALEX_API_KEY")
        r = requests.get(API, params=params, headers=HEADERS, timeout=TIMEOUT)
        r.raise_for_status()
        works += r.json().get("results", [])
    return works


def _short_id(url: str) -> str:
    return (url or "").rstrip("/").rsplit("/", 1)[-1].upper()


def build(sources: list[dict], comparisons: list[dict] | None = None) -> dict:
    """Haritanın verisi: düğümler (makaleler + ortak temeller) ve kenarlar (atıf / çelişki / uyum)."""
    select = "id,doi,display_name,publication_year,cited_by_count,referenced_works"
    ids = {s["no"]: _identifier(s) for s in sources}
    works = []
    try:
        for kind in ("doi", "openalex"):
            values = sorted({v for k, v in filter(None, ids.values()) if k == kind})
            if values:
                works += _get(kind, values, select)
    except Exception as e:  # harita isteğe bağlı: hata raporu bozmasın
        return {"nodes": [], "edges": [], "error": f"OpenAlex request failed ({type(e).__name__})"}

    by_doi = {(w.get("doi") or "").lower().removeprefix("https://doi.org/"): w for w in works}
    by_id = {_short_id(w["id"]): w for w in works}
    nodes, work_of = [], {}   # work_of: kaynak no → OpenAlex kaydı
    for s in sources:
        kind, value = ids[s["no"]] or ("", "")
        w = by_doi.get(value) if kind == "doi" else by_id.get(value)
        if w:
            work_of[s["no"]] = w
        nodes.append({"id": f"S{s['no']}", "no": s["no"], "kind": s.get("role", "source"),
                      "title": s["title"], "year": s.get("year") or (w or {}).get("publication_year"),
                      "citations": (w or {}).get("cited_by_count", 0), "link": s.get("link", ""),
                      "found": bool(w)})

    # Makaleler arası atıflar
    no_of = {_short_id(w["id"]): no for no, w in work_of.items()}
    edges = []
    for no, w in work_of.items():
        for ref in w.get("referenced_works") or []:
            if (target := no_of.get(_short_id(ref))) and target != no:
                edges.append({"from": f"S{no}", "to": f"S{target}", "kind": "cites"})

    # Ortak temeller: 2+ makalenin kaynakçasında olan, kendisi raporda olmayan çalışmalar
    counts = Counter(_short_id(r) for w in work_of.values() for r in set(w.get("referenced_works") or [])
                     if _short_id(r) not in no_of)
    shared = [wid for wid, c in counts.most_common(MAX_FOUNDATIONS) if c >= 2]
    if shared:
        try:
            for w in _get("openalex", shared, "id,doi,display_name,publication_year,cited_by_count"):
                wid = _short_id(w["id"])
                nodes.append({"id": wid, "no": None, "kind": "foundation", "title": w.get("display_name") or wid,
                              "year": w.get("publication_year"), "citations": w.get("cited_by_count", 0),
                              "link": w.get("doi") or w["id"], "found": True})
                for no, src in work_of.items():
                    if wid in {_short_id(r) for r in src.get("referenced_works") or []}:
                        edges.append({"from": f"S{no}", "to": wid, "kind": "cites"})
        except Exception:
            pass  # ortak temeller olmadan da harita işe yarar

    # Çelişki dedektifinin sonuçları: makale çifti başına bir kenar (çelişki uyumu ezer)
    relation = {}
    for c in comparisons or []:
        if c.get("relation") in ("contradict", "agree"):
            pair = tuple(sorted((c["a"]["source"], c["b"]["source"])))
            if pair[0] != pair[1] and relation.get(pair) != "contradict":
                relation[pair] = c["relation"]
    edges += [{"from": f"S{a}", "to": f"S{b}", "kind": rel} for (a, b), rel in relation.items()]
    return {"nodes": nodes, "edges": edges}


# ---------------------------------------------------------------- 2) Rapora metin özeti (KOD)
def summary(data: dict, html_name: str = "") -> str:
    lines = ["\n\n## 🕸️ Citation map"]
    if data.get("error"):
        return "\n".join(lines + [f"*Could not build the map: {data['error']}.*"])
    nodes = {n["id"]: n for n in data["nodes"]}
    papers = [n for n in data["nodes"] if n["no"] is not None]
    cites = [e for e in data["edges"] if e["kind"] == "cites" and nodes[e["to"]]["no"] is not None]
    if html_name:
        lines.append(f"Interactive map: [{html_name}]({html_name.replace(' ', '%20')})\n")
    missing = [f"[{n['no']}]" for n in papers if not n["found"]]
    if cites:
        lines.append("Citations between the papers:")
        lines += [f"- [{nodes[e['from']]['no']}] cites [{nodes[e['to']]['no']}]" for e in cites]
    else:
        lines.append("None of the papers cite each other — they come from separate lines of work.")
    foundations = [n for n in data["nodes"] if n["kind"] == "foundation"]
    if foundations:
        lines.append("\nShared foundations (older works cited by 2+ of the papers):")
        for f in foundations:
            by = sorted(nodes[e["from"]]["no"] for e in data["edges"] if e["to"] == f["id"])
            lines.append(f"- {f['title']} ({f['year']}) — cited by {', '.join(f'[{n}]' for n in by)}")
    if missing:
        lines.append(f"\n*Not in OpenAlex (no citation data): {', '.join(missing)}.*")
    return "\n".join(lines)


# ---------------------------------------------------------------- 3) Tek dosyalık interaktif HTML (KOD)
def to_html(data: dict, question: str) -> str:
    # Veri JSON olarak sayfaya gömülür; "</" kaçışı: başlıktaki bir "</script>" sayfayı bozmasın
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return _TEMPLATE.replace("__TITLE__", html.escape(question)).replace("__DATA__", payload)


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Citation map — __TITLE__</title>
<style>
  :root { --bg:#fafaf8; --fg:#222; --muted:#777; --line:#bbb; --card:#fff; }
  @media (prefers-color-scheme: dark) { :root { --bg:#1b1b1d; --fg:#eee; --muted:#999; --line:#555; --card:#2a2a2e; } }
  body { margin:0; font:14px/1.4 system-ui, sans-serif; background:var(--bg); color:var(--fg);
         height:100vh; display:flex; flex-direction:column; overflow:hidden; }
  header { padding:12px 18px; } h1 { font-size:17px; margin:0 0 4px; } .sub { color:var(--muted); }
  .legend { display:flex; flex-wrap:wrap; gap:14px; margin-top:8px; color:var(--muted); font-size:13px; }
  .legend i { display:inline-block; width:12px; height:12px; border-radius:50%; margin-right:5px; vertical-align:-1px; }
  .legend b { display:inline-block; width:22px; height:0; border-top:2px solid; margin-right:5px; vertical-align:3px; }
  svg { width:100%; flex:1; min-height:300px; display:block; }
  .node text { font-size:12px; fill:var(--fg); pointer-events:none;
               paint-order:stroke; stroke:var(--bg); stroke-width:3px; }
  .node circle { stroke:var(--card); stroke-width:2; cursor:pointer; }
  .axis text { fill:var(--muted); font-size:11px; } .axis line { stroke:var(--line); stroke-dasharray:2 4; }
  #tip { position:fixed; max-width:340px; background:var(--card); border:1px solid var(--line); border-radius:8px;
         padding:8px 10px; font-size:13px; pointer-events:none; display:none; box-shadow:0 2px 10px #0003; }
</style></head><body>
<header><h1>Citation map</h1><div class="sub">__TITLE__ — x axis: publication year · circle size: citation count · drag to move · click to open</div>
<div class="legend">
  <span><i style="background:#2f6fde"></i>paper in the report</span>
  <span><i style="background:#e08a1e"></i>counter-evidence</span>
  <span><i style="background:#9a9aa0"></i>shared foundation (cited by 2+ papers)</span>
  <span><b style="border-color:var(--line)"></b>cites (arrow → cited work)</span>
  <span><b style="border-color:#d33c3c"></b>findings contradict</span>
  <span><b style="border-color:#2e9e5b; border-top-style:dashed"></b>findings agree</span>
</div></header>
<svg id="map"></svg><div id="tip"></div>
<script>
const DATA = __DATA__;
const COLOR = {source:"#2f6fde", counter:"#e08a1e", foundation:"#9a9aa0"};
const EDGE = {cites:"var(--line)", contradict:"#d33c3c", agree:"#2e9e5b"};
const svg = document.getElementById("map"), NS = "http://www.w3.org/2000/svg";
const W = svg.clientWidth, H = svg.clientHeight, PAD = 70;
const el = (tag, attrs, parent) => { const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]); (parent || svg).appendChild(e); return e; };

// Ortak temeller önce çizilsin: raporun makaleleri (ve etiketleri) üstte kalsın
const nodes = DATA.nodes.slice().sort((a, b) => (a.no == null ? 0 : 1) - (b.no == null ? 0 : 1)), byId = Object.fromEntries(nodes.map(n => [n.id, n]));
const edges = DATA.edges.filter(e => byId[e.from] && byId[e.to]);
// Yatay konum = yayın yılı (atıflar zamanda geriye doğru akar)
const years = nodes.map(n => n.year).filter(Boolean);
const y0 = Math.min(...years, 2000), y1 = Math.max(...years, y0 + 1);
const xOf = y => PAD + (W - 2 * PAD) * ((y || y1) - y0) / (y1 - y0);
nodes.forEach((n, i) => { n.r = 6 + 3 * Math.log10(1 + (n.citations || 0));
  n.tx = xOf(n.year); n.x = n.tx; n.y = PAD + (H - PAD - 30) * (i + 0.5) / nodes.length; });

// Basit kuvvet benzetimi: itme + yay + yıl eksenine çekim
function step(alpha) {
  for (const a of nodes) for (const b of nodes) if (a !== b) {
    const dx = a.x - b.x, dy = a.y - b.y, d2 = dx * dx + dy * dy + 0.01, f = 9000 / d2 * alpha;
    a.x += dx * f / Math.sqrt(d2); a.y += dy * f / Math.sqrt(d2); }
  for (const e of edges) { const a = byId[e.from], b = byId[e.to];
    const dy = b.y - a.y; a.y += dy * 0.006 * alpha; b.y -= dy * 0.006 * alpha; }
  for (const n of nodes) { n.x += (n.tx - n.x) * 0.3; n.y += (H / 2 - n.y) * 0.003 * alpha;
    n.y = Math.max(PAD, Math.min(H - 30, n.y)); n.x = Math.max(20, Math.min(W - 20, n.x)); }
}
for (let i = 0; i < 400; i++) step(1 - i / 400);

// Yıl ekseni
const axis = el("g", {class: "axis"});
const stepY = Math.max(1, Math.ceil((y1 - y0) / 10));
for (let y = y0; y <= y1; y += stepY) { const x = xOf(y);
  el("line", {x1: x, x2: x, y1: 50, y2: H - 10}, axis); el("text", {x: x, y: 40, "text-anchor": "middle"}, axis).textContent = y; }

const defs = el("defs", {});
const marker = el("marker", {id: "arrow", viewBox: "0 0 10 10", refX: 10, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto"}, defs);
el("path", {d: "M0,0 L10,5 L0,10 z", fill: "#999"}, marker);
const lines = edges.map(e => el("line", {stroke: EDGE[e.kind], "stroke-width": e.kind === "cites" ? 1.3 : 2.5,
  "stroke-dasharray": e.kind === "agree" ? "6 4" : "", "marker-end": e.kind === "cites" ? "url(#arrow)" : ""}));
const tip = document.getElementById("tip");
const groups = nodes.map(n => { const g = el("g", {class: "node"});
  el("circle", {r: n.r, fill: COLOR[n.kind] || COLOR.source, opacity: n.found ? 1 : 0.45}, g);
  const label = n.no != null ? `[${n.no}]` : (n.title.split(" ").slice(0, 3).join(" ") + "…");
  el("text", {x: n.r + 4, y: 4}, g).textContent = label;
  g.addEventListener("mousemove", ev => { tip.style.display = "block";
    tip.style.left = Math.min(ev.clientX + 14, innerWidth - 360) + "px"; tip.style.top = (ev.clientY + 14) + "px";
    tip.innerHTML = "";
    const t = document.createElement("b"); t.textContent = (n.no != null ? `[${n.no}] ` : "") + n.title; tip.appendChild(t);
    tip.appendChild(document.createElement("br"));
    tip.appendChild(document.createTextNode(`${n.year || "?"} · ${n.citations || 0} citations` +
      (n.found ? "" : " · not in OpenAlex (no citation data)"))); });
  g.addEventListener("mouseleave", () => tip.style.display = "none");
  let drag = null;
  g.addEventListener("pointerdown", ev => { drag = {x: ev.clientX, y: ev.clientY, moved: false}; g.setPointerCapture(ev.pointerId); });
  g.addEventListener("pointermove", ev => { if (!drag) return;
    n.x += ev.clientX - drag.x; n.y += ev.clientY - drag.y; drag.x = ev.clientX; drag.y = ev.clientY; drag.moved = true; draw(); });
  g.addEventListener("pointerup", () => { if (drag && !drag.moved && /^https?:/.test(n.link)) window.open(n.link, "_blank"); drag = null; });
  return g; });

function draw() {
  edges.forEach((e, i) => { const a = byId[e.from], b = byId[e.to];
    const dx = b.x - a.x, dy = b.y - a.y, d = Math.hypot(dx, dy) || 1;
    // Ok ucu dairenin kenarında dursun
    lines[i].setAttribute("x1", a.x + dx / d * a.r); lines[i].setAttribute("y1", a.y + dy / d * a.r);
    lines[i].setAttribute("x2", b.x - dx / d * (b.r + 2)); lines[i].setAttribute("y2", b.y - dy / d * (b.r + 2)); });
  groups.forEach((g, i) => g.setAttribute("transform", `translate(${nodes[i].x},${nodes[i].y})`));
}
draw();
if (!nodes.length) el("text", {x: W / 2, y: H / 2, "text-anchor": "middle", fill: "#999"}).textContent = "No papers to map.";
</script></body></html>
"""
