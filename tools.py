"""
Araştırma agent'ının araçları (tools).

Her araç GERÇEK bir API'ye gider. LLM bu fonksiyonları kendisi çağırır;
docstring'ler modelin "bu araç ne işe yarar" diye okuduğu açıklamalardır (bu yüzden İngilizce).

Araç çıktıları bilerek KISA tutuluyor (OUTPUT_LIMIT): küçük yerel modelin bağlam penceresi sınırlı.
"""
from __future__ import annotations

import io
import logging
import math
import os
import re
import time
import xml.etree.ElementTree as ET

import requests
from langchain.tools import tool

TIMEOUT = 20
OUTPUT_LIMIT = 2500  # karakter (~650 token)
HEADERS = {"User-Agent": "research-agent/0.2 (educational project)"}

# pypdf bazı fontlarda zararsız "fontTools gerekli" uyarıları basıyor → sustur
logging.getLogger("pypdf").setLevel(logging.ERROR)

_ATOM = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
_last_arxiv_request = 0.0

# Arama sonucundaki özetin "konum" etiketi. Tam metinden okunan pasajlardan ayırmak için ayrı ad
# (PMC tam metninde de "Abstract" adlı bir bölüm olabiliyor).
SEARCH_ABSTRACT = "search abstract"


def _shorten(text: str, limit: int = OUTPUT_LIMIT, single_line: bool = True) -> str:
    text = re.sub(r"\s+" if single_line else r"[ \t]+", " ", text).strip()
    return text if len(text) <= limit else text[:limit] + " …[truncated]"


# ---------------------------------------------------------------- Kaynak deposu
# Numaraları LLM değil KOD verir: her makale ilk görüldüğünde kalıcı bir numara alır.
# Raporun "Sources" bölümü de buradan üretilir → numara/kaynak karışması imkânsız.
# Doğrulayıcı (v0.2), okunan pasajları da bu depoda bulur.
SOURCES: dict[str, dict] = {}        # anahtar (doi/arxiv id/url) → {no, title, year, link, evidence, ...}
_previous_calls: set[tuple] = set()  # aynı aramanın tekrarını engellemek için
# Planlayıcının çıkardığı arama odağı. Model read_paper'a soru yerine makale
# başlığını verirse pasaj seçimi bununla yapılır (v0.2.1).
RESEARCH_FOCUS = {"text": ""}


def reset_store() -> None:
    """Her yeni araştırmanın başında çağrılır."""
    SOURCES.clear()
    _previous_calls.clear()
    RESEARCH_FOCUS["text"] = ""


def read_sources() -> list[dict]:
    """Tam metninden en az bir pasaj okunmuş kaynaklar (sadece arama özeti görülenler sayılmaz). KOD sayar."""
    return [s for s in SOURCES.values()
            if any(loc != SEARCH_ABSTRACT for loc, _ in s.get("evidence", []))]


def unreadable_sources() -> list[dict]:
    read = read_sources()
    return [s for s in SOURCES.values() if s.get("unreadable") and s not in read]


def _source_no(key: str, title: str, year, link: str) -> int:
    key = key.lower().strip()
    if key not in SOURCES:
        SOURCES[key] = {"no": len(SOURCES) + 1, "title": title, "year": year, "link": link}
    return SOURCES[key]["no"]


def _add_evidence(no: int, location: str, text: str) -> None:
    """Bir kaynağa kanıt pasajı ekler: (konum, metin). konum: arama özeti, 'p.4' veya bölüm adı."""
    text = (text or "").strip()
    if not text:
        return
    s = next((s for s in SOURCES.values() if s["no"] == no), None)
    if s is not None and (location, text) not in s.setdefault("evidence", []):
        s["evidence"].append((location, text))


def _is_repeat(*call) -> bool:
    key = tuple(str(c).lower().strip() for c in call)
    if key in _previous_calls:
        return True
    _previous_calls.add(key)
    return False


_REPEAT_WARNING = ("You ALREADY ran this search; the results are above. Do not search again. "
                   "Now read the 2-3 most relevant papers with read_paper, or write the report.")
_NEXT_STEP = ("\nNext step: read the relevant ones with read_paper(source=<number>, question=...). "
              "Cite them in the report as [number].")


def bibliography(report: str) -> str:
    """Raporda geçen [n] numaralarından "Sources" bölümünü KOD ile üretir."""
    cited = {int(n) for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)(?:\s*,\s*[^\]\d][^\]]*)?\]", report)
             for n in re.findall(r"\d+", group)}
    lines = [f"[{s['no']}] {s['title']} ({s['year']}) — {s['link']}"
             for s in sorted(SOURCES.values(), key=lambda s: s["no"]) if s["no"] in cited]
    return "\n".join(lines) or "(No source numbers found in the report.)"


# ---------------------------------------------------------------- arXiv
@tool
def arxiv_search(query: str, count: int = 5) -> str:
    """Searches arXiv for scientific papers (physics, computer science, math, biology...).
    query: ENGLISH keywords, e.g. 'quantum error correction surface code'.
    count: number of results (max 8). Returns arXiv ID, title, year, authors and abstract for each."""
    global _last_arxiv_request
    if _is_repeat("arxiv", query):
        return _REPEAT_WARNING
    try:
        # arXiv kuralı: istekler arası ~3 sn bekle
        # Dikkat: "all:a b c" arXiv'de "a VEYA b VEYA c" demek → alakasız sonuçlar.
        # Önce tüm kelimeleri VE ile bağla; sonuç çıkmazsa VEYA'ya geri düş.
        words = re.findall(r"[\w-]+", query)
        queries = [" AND ".join(f"all:{w}" for w in words),
                   " OR ".join(f"all:{w}" for w in words)]
        entries = []
        for arxiv_query in queries:
            wait = 3 - (time.time() - _last_arxiv_request)
            if wait > 0:
                time.sleep(wait)
            _last_arxiv_request = time.time()

            r = requests.get(
                "https://export.arxiv.org/api/query",
                params={
                    "search_query": arxiv_query,
                    "max_results": max(1, min(int(count), 8)),
                    "sortBy": "relevance",
                },
                headers=HEADERS,
                timeout=TIMEOUT,
            )
            r.raise_for_status()
            entries = ET.fromstring(r.text).findall("a:entry", _ATOM)
            if entries:
                break
        lines = []
        for e in entries:
            arxiv_id = e.findtext("a:id", "", _ATOM).rsplit("/abs/", 1)[-1]
            title = _shorten(e.findtext("a:title", "", _ATOM), 200)
            year = e.findtext("a:published", "", _ATOM)[:4]
            authors = [a.findtext("a:name", "", _ATOM) for a in e.findall("a:author", _ATOM)]
            author = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")
            abstract = _shorten(e.findtext("a:summary", "", _ATOM), 350)
            no = _source_no(f"arxiv:{arxiv_id.split('v')[0]}", title, year, f"https://arxiv.org/abs/{arxiv_id}")
            _add_evidence(no, SEARCH_ABSTRACT, _shorten(e.findtext("a:summary", "", _ATOM), 3000))
            lines.append(f"[{no}] {title} ({year}) — {author}\n  arXiv ID: {arxiv_id}\n  Abstract: {abstract}")
        if not lines:
            return "No results. Try more general English keywords."
        return _shorten("\n".join(lines), OUTPUT_LIMIT + 1000, single_line=False) + _NEXT_STEP
    except Exception as e:
        return f"arXiv search failed: {e}"


# ---------------------------------------------------------------- OpenAlex
def _decode_abstract(inverted_index: dict | None) -> str:
    """OpenAlex özetleri 'ters indeks' olarak verir; düz metne çeviriyoruz."""
    if not inverted_index:
        return ""
    positions = [(i, word) for word, idxs in inverted_index.items() for i in idxs]
    return " ".join(w for _, w in sorted(positions))


@tool
def openalex_search(query: str, count: int = 5, min_year: int = 0, by_citations: bool = False,
                    open_access_only: bool = True) -> str:
    """Searches OpenAlex (250M+ works, ALL fields of science) and returns CITATION COUNTS too.
    The best tool for finding the most influential/important papers of a field.
    query: English keywords. count: max 8.
    min_year: e.g. 2023 → only 2023 and later. by_citations: True → relevant AND highly cited papers first.
    open_access_only: True (default) → only open-access, i.e. READABLE papers."""
    if _is_repeat("openalex", query, min_year, by_citations, open_access_only):
        return _REPEAT_WARNING
    try:
        count = max(1, min(int(count), 8))
        params = {
            "search": query,
            # by_citations: alakaya göre ilk 50'yi al, sıralamayı KOD yapsın (aşağıda)
            "per_page": 50 if by_citations else count,
            "select": "id,display_name,publication_year,cited_by_count,doi,relevance_score,"
                      "best_oa_location,abstract_inverted_index,primary_location,ids",
        }
        filters = []
        if min_year:
            filters.append(f"publication_year:>{int(min_year) - 1}")
        if open_access_only:
            # Kapalı makaleler okunamaz → kanıtlı iddia kurulamaz. Test: "neuroscience inspired AI"
            # aramasında filtresiz 6 sonucun 3'ü, filtreli 6 sonucun 6'sı okunabilir metne sahipti.
            filters.append("open_access.is_oa:true")
        if filters:
            params["filter"] = ",".join(filters)
        api_key = os.getenv("OPENALEX_API_KEY")
        if api_key:
            params["api_key"] = api_key

        r = requests.get("https://api.openalex.org/works", params=params,
                         headers=HEADERS, timeout=TIMEOUT)
        if r.status_code in (401, 403):
            return "OpenAlex requires a key: add OPENALEX_API_KEY to the .env file (free)."
        r.raise_for_status()
        results = r.json().get("results", [])
        if by_citations:
            # Alaka × log(atıf). Neden ikisi birden:
            # - sadece atıf sırası: konusu farklı ama popüler makaleler öne çıkıyordu
            #   ("neuroscience AI" → "AI in Education", "Green AI")
            # - sadece alaka: alanın temel, çok atıflı makaleleri kayboluyordu (CRISPR tarım)
            # log: 7000 atıflı ama az alakalı bir makale listeyi ele geçiremesin.
            results.sort(key=lambda w: -(w.get("relevance_score") or 0)
                         * math.log(2 + (w.get("cited_by_count") or 0)))
            results = results[:count]
        lines = []
        for w in results:
            # pdf_url: doğrudan PDF linki (oa_url çoğu zaman bir web sayfasıdır)
            pdf = (w.get("best_oa_location") or {}).get("pdf_url") or ""
            venue = ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
            abstract = _shorten(_decode_abstract(w.get("abstract_inverted_index")), 300)
            title = _shorten(w.get("display_name") or "", 200)
            link = w.get("doi") or w.get("id") or ""
            no = _source_no(link, title, w.get("publication_year"), link)
            _add_evidence(no, SEARCH_ABSTRACT, _decode_abstract(w.get("abstract_inverted_index")))
            pmcid = ((w.get("ids") or {}).get("pmcid") or "").rstrip("/").rsplit("/", 1)[-1]
            if pmcid:
                pmcid = pmcid if pmcid.upper().startswith("PMC") else f"PMC{pmcid}"
                SOURCES[link.lower().strip()]["pmcid"] = pmcid
            if pdf:
                SOURCES[link.lower().strip()]["pdf"] = pdf
            lines.append(
                f"[{no}] {title} ({w.get('publication_year')}) — "
                f"{w.get('cited_by_count', 0)} citations{' — ' + venue if venue else ''}\n"
                f"  Full text: {'available' if (pdf or pmcid) else 'none (cannot be read)'}\n"
                f"  Abstract: {abstract or '(no abstract)'}"
            )
        if not lines:
            return "No results."
        return _shorten("\n".join(lines), OUTPUT_LIMIT + 1000, single_line=False) + _NEXT_STEP
    except Exception as e:
        return f"OpenAlex search failed: {e}"


# ---------------------------------------------------------------- Makale okuma
def _pdf_url(source: str) -> str:
    source = source.strip()
    if source.startswith("http"):
        if "arxiv.org/abs/" in source:
            return source.replace("/abs/", "/pdf/")
        return source
    # arXiv ID varsay (ör. 2401.12345 veya 2401.12345v2)
    return f"https://arxiv.org/pdf/{source}"


def _pdf_chunks(url: str) -> list[tuple[str, str]]:
    """PDF'i indirir → [("p.3", metin), ...]. Sayfa numarası atıf için korunur."""
    from pypdf import PdfReader

    r = requests.get(url, headers=HEADERS, timeout=40)
    r.raise_for_status()
    if b"%PDF" not in r.content[:1024]:
        raise ValueError("link is not a PDF (web page)")
    chunks = []
    for no, page in enumerate(PdfReader(io.BytesIO(r.content)).pages[:30], start=1):
        text = re.sub(r"\s+", " ", page.extract_text() or "")
        chunks += [(f"p.{no}", text[i:i + 1200]) for i in range(0, len(text), 1200)]
    return chunks


def _fetch(url: str, timeout: int = TIMEOUT) -> requests.Response:
    """GET; geçici hatalarda (429/5xx/zaman aşımı) 2 sn bekleyip bir kez daha dener."""
    for attempt in range(2):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                time.sleep(2)
                continue
            r.raise_for_status()
            return r
        except requests.Timeout:
            if attempt == 1:
                raise
    raise RuntimeError("unreachable")


def _pmc_chunks(pmcid: str) -> list[tuple[str, str]]:
    """Serbest erişimli tam metni resmi API'lerden alır → [(bölüm adı, metin), ...].
    İki servis de zaman zaman 500/503/429 veriyor → sırayla dene.
    (Yayıncı PDF'leri bot isteklerini çoğu zaman 403 ile engeller; bu API'ler tam bu iş için var.)"""
    errors = []
    # 1) Europe PMC — JATS XML
    try:
        r = _fetch(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML")
        root = ET.fromstring(r.content)
        chunks = []
        abstract = " ".join("".join(a.itertext()) for a in root.iter("abstract"))
        if abstract.strip():
            chunks.append(("Abstract", re.sub(r"\s+", " ", abstract)))
        for section in root.iter("sec"):
            title = (section.findtext("title") or "").strip() or "?"
            text = " ".join("".join(p.itertext()) for p in section.findall("p"))
            text = re.sub(r"\s+", " ", text).strip()
            chunks += [(title, text[i:i + 1200]) for i in range(0, len(text), 1200)]
        if len(chunks) > 1:
            return chunks
        errors.append("Europe PMC: empty text")
    except Exception as e:
        errors.append(f"Europe PMC: {e}")
    # 2) NCBI BioC — JSON
    try:
        r = _fetch(f"https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json/{pmcid}/unicode")
        data = r.json()
        document = (data[0] if isinstance(data, list) else data)["documents"][0]
        chunks = []
        for p in document["passages"]:
            kind = p.get("infons", {}).get("section_type", "")
            if kind in ("REF", "TABLE", "FIG", "TITLE", "COMP_INT", "AUTH_CONT", "ACK_FUND"):
                continue
            text = re.sub(r"\s+", " ", p.get("text", "")).strip()
            if len(text) > 80:
                chunks.append((kind.title() or "?", text[:1200]))
        if chunks:
            return chunks
        errors.append("BioC: empty text")
    except Exception as e:
        errors.append(f"BioC: {e}")
    raise ValueError("; ".join(errors))


@tool
def read_paper(source: str, question: str) -> str:
    """Reads the full text of a paper and returns the parts MOST RELEVANT to the question, with their location (page or section).
    source: the number from the search results (e.g. '3'), an arXiv ID (e.g. '2401.12345') or an open PDF link.
    question: what you are looking for in the paper, e.g. 'main results and limitations'.
    Returns only the relevant parts, not the whole paper."""
    if _is_repeat("read", source, question):
        return "You ALREADY read this paper with this question. Read another paper or write the report."
    try:
        # Hangi kaynak? Numara verildiyse ("3" / "[3]") depodan bul.
        s = None
        no_match = re.fullmatch(r"\[?(\d{1,3})\]?", source.strip())
        if no_match:
            s = next((x for x in SOURCES.values() if x["no"] == int(no_match.group(1))), None)
            if not s:
                return f"There is no source [{source}]. Search first."
        else:
            url = _pdf_url(source)
            arxiv_root = re.search(r"arxiv\.org/pdf/(\d{4}\.\d{4,5})", url)
            if arxiv_root:
                s = SOURCES.get(f"arxiv:{arxiv_root.group(1)}")
            s = s or next((x for x in SOURCES.values() if x.get("pdf") == url), None)
            if not s:
                _source_no(url, f"PDF: {url}", "?", url)
                s = SOURCES[url.lower().strip()]
                s["pdf"] = url

        # Denenecek yollar: PDF (sayfa no'lu) → serbest tam metin API'leri (bölüm adlı)
        attempts = []
        if s.get("pdf"):
            attempts.append(("pdf", s["pdf"]))
        elif "arxiv.org/abs/" in s["link"]:
            attempts.append(("pdf", _pdf_url(s["link"])))
        if s.get("pmcid"):
            attempts.append(("pmc", s["pmcid"]))
        if not attempts:
            s["unreadable"] = True
            return f"[{s['no']}] has no open full text and cannot be read. Pick another paper with 'Full text: available'."

        chunks, errors = [], []
        for kind, address in attempts:
            try:
                chunks = _pdf_chunks(address) if kind == "pdf" else _pmc_chunks(address)
                if chunks:
                    break
            except Exception as e:
                errors.append(f"{kind}: {e}")
        if not chunks:
            s["unreadable"] = True
            return (f"[{s['no']}] could not be read ({'; '.join(errors)[:300]}). "
                    "Pick another paper; do not use this one in the report.")

        # Küçük model soru yerine makalenin BAŞLIĞINI verebiliyor → o zaman pasaj seçimi
        # başlığa göre olur, işe yaramaz. Kod bunu fark edip planlayıcının arama odağını kullanır.
        from difflib import SequenceMatcher
        if RESEARCH_FOCUS["text"] and SequenceMatcher(
                None, question.lower(), s["title"].lower()).ratio() > 0.6:
            question = RESEARCH_FOCUS["text"]

        # Basit alaka puanı: sorudaki kelimelerin geçme sayısı
        words = set(re.findall(r"\w{4,}", question.lower()))
        def score(chunk):
            t = chunk[1].lower()
            return sum(t.count(w) for w in words)

        intro = chunks[0]
        best = sorted(chunks[1:], key=score, reverse=True)[:2]
        best.sort(key=chunks.index)

        n = s["no"]
        location = "p.X (page)" if intro[0].startswith("p.") else "section name, e.g. Results"
        output = [f"[Source {n}] {s['title'][:120]} — cite as: [{n}, {location}]",
                  f"({intro[0]}) {intro[1][:900]}"]
        output += [f"({loc}) {text}" for loc, text in best]
        # Kanıt deposu (v0.2): modelin GERÇEKTEN gördüğü pasajlar → doğrulayıcı bunlarla karşılaştırır
        _add_evidence(n, intro[0], intro[1][:900])
        for loc, text in best:
            _add_evidence(n, loc, text)
        return _shorten("\n\n".join(output), OUTPUT_LIMIT + 800, single_line=False)
    except Exception as e:
        return f"Could not read the paper: {e}"


# ---------------------------------------------------------------- Web
@tool
def web_search(query: str) -> str:
    """Searches the general web (news, blog posts, explanations).
    For scientific papers use openalex_search / arxiv_search first."""
    try:
        from ddgs import DDGS

        # Arka uçlar zaman zaman boş döner (2026-12: duckduckgo boş, bing çalışıyor) → sırayla dene.
        results = []
        for backend in ("bing", "duckduckgo", "brave"):
            try:
                results = DDGS().text(query, max_results=5, backend=backend)
            except Exception:
                continue
            if results:
                break
        lines = [f"- {r.get('title')}\n  {r.get('href')}\n  {_shorten(r.get('body', ''), 250)}"
                 for r in results]
        return "\n".join(lines) or "No results."
    except ImportError:
        return "web_search needs the 'ddgs' package: pip install ddgs"
    except Exception as e:
        return f"Web search failed: {e}"


TOOLS = [arxiv_search, openalex_search, read_paper, web_search]
