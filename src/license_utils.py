"""CrossRef / DOI license helpers shared by src/app.py and src/pages/.

Kept outside app.py so Streamlit multi-page sub-pages can import the same
`_crossref_license` and get the same classification + cache contract as the
main AI extraction gate.
"""
from __future__ import annotations

import io
import re

import requests
import streamlit as st

_UA = ("FigHarvest/0.1 (+https://github.com/starrydata/FigHarvest; "
        "mailto:atsumitanaka@nims.go.jp)")


def _extract_doi_from_text(s: str) -> str:
    """Pull the first DOI-looking token out of a filename / arbitrary string.

    Tolerates the common publisher conventions where '/' in the DOI becomes
    '_' or '-' in the saved filename (e.g. '10.1038_s41467-026-69799-x.pdf').
    Returns "" when no DOI shape is found; the caller can fall back to the
    user's manual entry.
    """
    if not s:
        return ""
    base = s.rsplit(".", 1)[0] if "." in s else s
    m = re.search(r"10\.\d{4,9}[/_][^\s/]+", base)
    if not m:
        return ""
    raw = m.group(0)
    if "/" not in raw:
        reg, _, rest = raw.partition("_")
        if rest:
            raw = f"{reg}/{rest}"
    return raw


@st.cache_data(ttl=86400, show_spinner=False)
def _crossref_license(doi: str) -> dict:
    """Resolve a DOI → license info via CrossRef's public /works endpoint.

    Returns a dict with:
      status: "cc_by"          — CC BY (any version) → safe + attribution only
              "cc0"            — CC0 / Public Domain, fully permissive
              "oa_other"       — CC BY-SA / BY-ND, OA but not fully permissive
              "oa_restricted"  — CC BY-NC*, non-commercial only
              "elsevier_tdm"   — Elsevier TDM license, publisher-specific terms
              "closed"         — publisher default/closed license URL
              "unknown"        — CrossRef returned no license entries
              "error"          — HTTP / network problem
      license_url:  the chosen license URL (or None)
      license_version:  e.g. "4.0" when the URL is .../licenses/by/4.0
      content_version: "vor" / "am" / "tdm" when CrossRef reports it
      publisher, title:  from CrossRef metadata
      raw_licenses: full list of license entries CrossRef returned
      reason:       short human-readable note (always set)

    Cached 24h per DOI so re-running the UI doesn't hammer CrossRef.
    """
    if not doi or not doi.strip():
        return {"status": "unknown", "reason": "DOI 未指定"}
    doi = doi.strip()
    try:
        r = requests.get(f"https://api.crossref.org/works/{doi}",
                          headers={"User-Agent": _UA}, timeout=10)
    except requests.RequestException as e:
        return {"status": "error",
                "reason": f"CrossRef 接続失敗: {type(e).__name__}"}
    if r.status_code == 404:
        return {"status": "unknown", "reason": "CrossRef に DOI 無し"}
    if r.status_code != 200:
        return {"status": "error",
                "reason": f"CrossRef HTTP {r.status_code}"}
    msg = (r.json() or {}).get("message", {})
    licenses = msg.get("license") or []
    publisher = msg.get("publisher") or ""
    title = (msg.get("title") or [""])[0]
    base = {
        "license_url": None, "license_version": None,
        "content_version": None,
        "publisher": publisher, "title": title,
        "raw_licenses": licenses,
    }
    if not licenses:
        return {**base, "status": "unknown",
                "reason": "CrossRef に license 情報が無い"}

    def _score(url: str) -> int:
        u = url.lower()
        if "publicdomain" in u or "/by/" in u or "/zero/" in u:
            return 0
        if "/by-sa" in u or "/by-nd" in u:
            return 1
        if "/by-nc" in u:
            return 2
        if "tdmrep-license" in u or "elsevier.com" in u:
            return 3
        return 4

    chosen = min(licenses, key=lambda lic: _score(lic.get("URL", "")))
    chosen_url = chosen.get("URL", "") or ""
    base["license_url"] = chosen_url
    base["content_version"] = chosen.get("content-version")
    # Pull version string like "4.0" from .../licenses/by/4.0/ or .../4.0
    ver_m = re.search(r"/(\d\.\d)(?:/|$)", chosen_url)
    if ver_m:
        base["license_version"] = ver_m.group(1)

    u = chosen_url.lower()
    if "creativecommons.org/publicdomain" in u or "/zero/" in u:
        return {**base, "status": "cc0", "reason": "Public Domain / CC0"}
    if "creativecommons.org/licenses/by/" in u:
        ver = base["license_version"] or "?"
        return {**base, "status": "cc_by", "reason": f"CC BY {ver}"}
    if "/by-sa" in u:
        return {**base, "status": "oa_other",
                "reason": "CC BY-SA (share-alike)"}
    if "/by-nd" in u:
        return {**base, "status": "oa_other",
                "reason": "CC BY-ND (no derivatives)"}
    if "creativecommons.org/licenses/by-nc" in u:
        return {**base, "status": "oa_restricted",
                "reason": "CC BY-NC (非商用のみ)"}
    if "tdmrep-license" in u or "elsevier.com" in u:
        return {**base, "status": "elsevier_tdm",
                "reason": "Elsevier TDM license (publisher 独自)"}
    if ("springer.com" in u or "wiley.com" in u
            or "aps.org" in u or "acs.org" in u or "aip.org" in u):
        return {**base, "status": "closed",
                "reason": f"商用出版社の terms URL: {chosen_url}"}
    return {**base, "status": "unknown",
            "reason": f"license URL が未分類: {chosen_url}"}


# Compatibility alias: the app.py version returned "oa_free" for both CC BY
# and CC0; expose a status set here that callers can map themselves.
OA_FREE_STATUSES = frozenset({"cc_by", "cc0"})


# ─── PDF 本文から DOI 抽出 ─────────────────────────────────────────
# ローカル処理のみ: PyMuPDF でテキスト化 → 正規表現 `10.xxxx/...` マッチ。
# 外部 API / LLM への送信は一切なし。ファイル名から取れなかったときの
# fallback として、PDF 1 ページ目に印字された DOI を拾う。

_DOI_PATTERN = re.compile(r"10\.\d{4,9}/[^\s\"<>]{3,}", re.I)


def _extract_doi_from_pdf_bytes(pdf_bytes: bytes, max_pages: int = 2) -> str:
    """Pull the first DOI-shaped token out of the first `max_pages` of a PDF.

    Returns "" if no DOI pattern matches or PDF can't be opened. Strips
    trailing punctuation that commonly ends up glued to DOIs when they
    appear mid-sentence (periods, commas, closing brackets).
    """
    if not pdf_bytes:
        return ""
    try:
        import fitz  # PyMuPDF
        with fitz.open(stream=io.BytesIO(pdf_bytes), filetype="pdf") as doc:
            n = min(max_pages, doc.page_count)
            text = "\n".join(doc.load_page(i).get_text("text") for i in range(n))
    except Exception:
        return ""
    m = _DOI_PATTERN.search(text)
    if not m:
        return ""
    return m.group(0).rstrip(".,;)]")


# ─── PDF 本文ライセンス抽出 ────────────────────────────────────────
# CrossRef メタデータは出版社入力ミスで実態と乖離することがある
# (CC BY と報告しつつ PDF には "All rights reserved" が刷られているケース等)。
# PDF 1-2 ページ目のフッタ / 冒頭に書かれた著作権表記を正規表現で拾い、
# CrossRef 判定と突合して矛盾した場合は `conflict` として扱う。

_PDF_LICENSE_PATTERNS = [
    # Creative Commons 系 (順序: 具体的→曖昧)
    ("cc0",       re.compile(r"\b(CC[- ]?0|public domain|creative\s+commons\s+zero)\b", re.I)),
    ("cc_by_nc",  re.compile(r"\bCC[- ]?BY[- ]?NC(?:[- ]?[SN]D)?\b|creative\s+commons[^.]{0,40}non[- ]?commercial", re.I)),
    ("cc_by_sa",  re.compile(r"\bCC[- ]?BY[- ]?SA\b|creative\s+commons[^.]{0,40}share[- ]?alike", re.I)),
    ("cc_by_nd",  re.compile(r"\bCC[- ]?BY[- ]?ND\b|creative\s+commons[^.]{0,40}no\s+deriv", re.I)),
    ("cc_by",     re.compile(r"\bCC[- ]?BY(?:\s*\d(?:\.\d)?)?\b|creative\s+commons\s+attribution(?!\s+non)", re.I)),
    # 明示的な著作権留保
    ("all_rights_reserved", re.compile(r"all\s+rights\s+reserved", re.I)),
]

_PDF_COPYRIGHT_YEAR_PATTERN = re.compile(r"©\s*\d{4}|\(c\)\s*\d{4}|copyright\s*©?\s*\d{4}", re.I)


def _pdf_license_from_bytes(pdf_bytes: bytes, max_pages: int = 2) -> dict:
    """Scan the first `max_pages` of a PDF for in-text license declarations.

    Returns:
      {"status": "cc_by" | "cc0" | "cc_by_nc" | "cc_by_sa" | "cc_by_nd" |
                  "all_rights_reserved" | "unknown" | "error",
       "matched": [list of (status, matched_text)],
       "has_copyright_notice": bool,  # true if © YYYY style string found
       "reason": short human note,
       "text_len": int}

    Status priority when multiple matches:
      cc0 > cc_by_nd > cc_by_sa > cc_by_nc > cc_by > all_rights_reserved
    (most-restrictive-wins is wrong here — we want to detect any Creative
    Commons grant first; "All rights reserved" boilerplate often coexists
    with a CC BY statement on the same page.)
    """
    if not pdf_bytes:
        return {"status": "unknown", "matched": [],
                "has_copyright_notice": False,
                "reason": "PDF 未読込", "text_len": 0}
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return {"status": "error", "matched": [],
                "has_copyright_notice": False,
                "reason": "PyMuPDF 未インストール", "text_len": 0}
    try:
        with fitz.open(stream=io.BytesIO(pdf_bytes), filetype="pdf") as doc:
            n = min(max_pages, doc.page_count)
            text = "\n".join(doc.load_page(i).get_text("text") for i in range(n))
    except Exception as e:
        return {"status": "error", "matched": [],
                "has_copyright_notice": False,
                "reason": f"PDF 解析失敗: {type(e).__name__}: {e}",
                "text_len": 0}

    matched = []
    for label, pat in _PDF_LICENSE_PATTERNS:
        m = pat.search(text)
        if m:
            snippet = text[max(0, m.start() - 20):m.end() + 40]
            matched.append((label, re.sub(r"\s+", " ", snippet).strip()))

    has_cr = bool(_PDF_COPYRIGHT_YEAR_PATTERN.search(text))

    priority = ["cc0", "cc_by_nd", "cc_by_sa", "cc_by_nc",
                 "cc_by", "all_rights_reserved"]
    status = "unknown"
    for p in priority:
        if any(lbl == p for lbl, _ in matched):
            status = p
            break

    reason_map = {
        "cc0": "PDF 本文に CC0 / public domain 表記",
        "cc_by": "PDF 本文に CC BY 表記",
        "cc_by_nc": "PDF 本文に CC BY-NC 表記 (非商用)",
        "cc_by_sa": "PDF 本文に CC BY-SA 表記",
        "cc_by_nd": "PDF 本文に CC BY-ND 表記",
        "all_rights_reserved": "PDF 本文に All rights reserved",
        "unknown": ("PDF 本文にライセンス表記を検出できず"
                     if has_cr else
                     "PDF 本文に著作権表記無し"),
    }
    return {
        "status": status,
        "matched": matched,
        "has_copyright_notice": has_cr,
        "reason": reason_map.get(status, status),
        "text_len": len(text),
    }


def _reconcile_license(crossref: dict, pdf_lic: dict) -> dict:
    """Combine CrossRef metadata and PDF-body scan into a single verdict.

    Returns a dict with the same shape as _crossref_license plus:
      "status":  final status (may be downgraded to "conflict" or
                 "pdf_only_closed" when PDF evidence overrides CrossRef)
      "crossref_status":  status reported by CrossRef
      "pdf_status":       status detected in PDF body (or "unknown"/"error")
      "reason":           combined human-readable note
      "pdf_matched":      the regex hits (for display)

    Policy:
      - PDF status in {cc_by, cc0} AND CrossRef status in OA_FREE_STATUSES
          → keep CrossRef status (both agree, safe)
      - CrossRef in OA_FREE_STATUSES but PDF says all_rights_reserved
        (no CC grant found)
          → "conflict" — most likely CrossRef metadata error, block
      - CrossRef in OA_FREE_STATUSES but PDF says cc_by_nc / sa / nd
          → "conflict" — PDF carries a more restrictive grant
      - CrossRef not in OA_FREE_STATUSES
          → keep CrossRef status (block stays regardless of PDF)
      - PDF unknown / error → keep CrossRef status (PDF info unavailable)
    """
    out = dict(crossref)
    out["crossref_status"] = crossref.get("status")
    out["pdf_status"] = pdf_lic.get("status")
    out["pdf_matched"] = pdf_lic.get("matched", [])

    cr_status = crossref.get("status")
    pdf_status = pdf_lic.get("status")
    cr_reason = crossref.get("reason", "") or ""

    # DOI not provided: fall back to PDF-only verdict. Safe because we
    # only grant OA_FREE_STATUSES when the PDF body explicitly prints
    # "CC BY" / "CC0" — ambiguous or "all rights reserved" PDFs stay
    # blocked. This lets curators run the gate on nothing but a PDF.
    if cr_status == "unknown" and "DOI 未指定" in cr_reason:
        if pdf_status in ("cc_by", "cc0"):
            out["status"] = pdf_status
            out["reason"] = (f"🔍 DOI 無し、PDF 本文のみで判定: "
                              f"{pdf_lic.get('reason', '')}")
            return out
        if pdf_status == "all_rights_reserved":
            out["status"] = "closed"
            out["reason"] = (f"🔍 DOI 無し、PDF 本文に All rights reserved "
                              "のみ検出 — OA でない")
            return out
        if pdf_status in ("cc_by_nc", "cc_by_sa", "cc_by_nd"):
            out["status"] = "oa_other"
            out["reason"] = (f"🔍 DOI 無し、PDF 本文: "
                              f"{pdf_lic.get('reason', '')}")
            return out
        # PDF unknown / error / none → stay blocked under "unknown"
        out["reason"] = (f"DOI 無し + PDF 本文にもライセンス表記無し "
                          f"({pdf_lic.get('reason', 'n/a')})")
        return out

    # If no PDF or PDF scan errored / found nothing: pass CrossRef through
    # with a note so the UI can nudge the user to upload the PDF.
    if pdf_status in (None, "unknown", "error"):
        out["reason"] = (crossref.get("reason", "")
                          + f" / PDF: {pdf_lic.get('reason', 'n/a')}")
        return out

    # CrossRef says OA-free. Verify PDF agrees.
    if cr_status in OA_FREE_STATUSES:
        if pdf_status in ("cc_by", "cc0"):
            out["reason"] = (f"{crossref.get('reason', '')} / "
                              f"PDF 本文一致: {pdf_lic.get('reason', '')}")
            return out
        # Any other PDF status when CrossRef claims CC BY/CC0 is a
        # red flag — publisher metadata disagrees with the printed page.
        out["status"] = "conflict"
        out["reason"] = (
            f"⚠ CrossRef={cr_status} だが PDF 本文は {pdf_status}。"
            f"({pdf_lic.get('reason', '')}) — メタデータ不一致のため抽出不可"
        )
        return out

    # CrossRef says non-OA. PDF can't rescue it (the block stands);
    # include PDF evidence in the reason for transparency.
    out["reason"] = (f"{crossref.get('reason', '')} / "
                      f"PDF: {pdf_lic.get('reason', '')}")
    return out


@st.cache_data(ttl=86400, show_spinner=False)
def _crossref_abstract(doi: str) -> dict:
    """Fetch CrossRef's `abstract` + `type` for a DOI.

    Many Elsevier / ACS papers don't publish an abstract to CrossRef, so
    this can legitimately return `{"abstract": "", ...}`. In that case
    the caller should fall back to CrossRef `type` + keyword heuristics
    rather than sending the PDF body to an LLM.

    Returns: {"abstract", "type", "title", "publisher", "reason"}.
    CrossRef's abstract is JATS XML — we strip tags for a plain-text
    paragraph the UI can display and the LLM can read.
    """
    if not doi or not doi.strip():
        return {"abstract": "", "type": "", "title": "",
                "publisher": "", "reason": "DOI 未指定"}
    doi = doi.strip()
    try:
        r = requests.get(f"https://api.crossref.org/works/{doi}",
                          headers={"User-Agent": _UA}, timeout=10)
    except requests.RequestException as e:
        return {"abstract": "", "type": "", "title": "",
                "publisher": "", "reason": f"CrossRef 接続失敗: {type(e).__name__}"}
    if r.status_code != 200:
        return {"abstract": "", "type": "", "title": "",
                "publisher": "", "reason": f"CrossRef HTTP {r.status_code}"}
    msg = (r.json() or {}).get("message", {})
    raw_abs = msg.get("abstract") or ""
    # JATS XML → plain text (strip tags, collapse whitespace)
    plain = re.sub(r"<[^>]+>", " ", raw_abs)
    plain = re.sub(r"\s+", " ", plain).strip()
    # Some abstracts start with a redundant "Abstract" literal
    plain = re.sub(r"^abstract[:\s]+", "", plain, flags=re.I)
    return {
        "abstract": plain,
        "type": msg.get("type") or "",
        "title": (msg.get("title") or [""])[0],
        "publisher": msg.get("publisher") or "",
        "reason": "OK" if plain else "CrossRef に abstract 無し",
    }


# ─── 実験論文判定 ──────────────────────────────────────────────
# OA ゲート通過後にのみ呼ばれる想定。優先度:
#   1. CrossRef abstract が取れる → Claude/Gemini に abstract だけ送信判定
#      (abstract は CrossRef が公開しているメタデータなので送信可)
#   2. abstract 無し / API キー無し → type + PDF キーワード heuristic
# 本文を LLM に送信するのは Step 3 の KMDS 抽出だけに限定する。

_EXPERIMENTAL_KEYWORDS = re.compile(
    r"\b(experiment(?:al|s)?|measured|measurement|characteriz(?:e|ed|ation)|"
    r"synthe(?:sis|sized)|fabricat(?:ed|ion)|prepared|sample(?:s)?|"
    r"specimen(?:s)?|X[- ]?ray|XRD|SEM|TEM|FTIR|NMR|Raman|"
    r"was\s+observed|were\s+observed)\b", re.I)

_REVIEW_KEYWORDS = re.compile(
    r"\b(review|overview|perspective|outlook|progress\s+in|advances\s+in|"
    r"recent\s+developments)\b", re.I)

_THEORY_KEYWORDS = re.compile(
    r"\b(density[- ]functional|DFT|ab[- ]?initio|first[- ]principles|"
    r"molecular\s+dynamics|simulat(?:e|ed|ion)|computed|calculat(?:ed|ion))"
    r"\b", re.I)


def _heuristic_experimental(abstract: str, cr_type: str,
                              pdf_bytes: bytes = b"") -> dict:
    """Keyword + CrossRef type based experimental-paper check.

    Used when abstract is unavailable or the user declines LLM calls.
    Not as accurate as asking Claude, but costs zero tokens and can
    still catch obvious reviews / theory papers.

    Returns {"is_experimental", "confidence", "reason", "signals"}.
    """
    signals = {"abstract_experimental": 0, "abstract_review": 0,
                "abstract_theory": 0, "pdf_experimental": 0,
                "crossref_type": cr_type}
    # Signal counts in abstract
    if abstract:
        signals["abstract_experimental"] = len(
            _EXPERIMENTAL_KEYWORDS.findall(abstract))
        signals["abstract_review"] = len(_REVIEW_KEYWORDS.findall(abstract))
        signals["abstract_theory"] = len(_THEORY_KEYWORDS.findall(abstract))
    # PDF body scan (first 3 pages — enough to catch Methods section)
    if pdf_bytes:
        try:
            import fitz  # PyMuPDF
            with fitz.open(stream=io.BytesIO(pdf_bytes), filetype="pdf") as doc:
                n = min(3, doc.page_count)
                body = "\n".join(doc.load_page(i).get_text("text")
                                  for i in range(n))
            signals["pdf_experimental"] = len(
                _EXPERIMENTAL_KEYWORDS.findall(body))
        except Exception:
            pass

    # Decision
    t = (cr_type or "").lower()
    if t in ("review-article", "book-chapter"):
        return {"is_experimental": False, "confidence": "medium",
                "reason": f"CrossRef type = {t}", "signals": signals}
    ex = signals["abstract_experimental"] + signals["pdf_experimental"]
    rv = signals["abstract_review"]
    th = signals["abstract_theory"]
    if ex >= 2 and ex > rv and ex > th:
        return {"is_experimental": True, "confidence": "medium",
                "reason": f"実験系キーワード {ex} 件 (review {rv}, theory {th})",
                "signals": signals}
    if rv >= 2 and rv > ex:
        return {"is_experimental": False, "confidence": "medium",
                "reason": f"レビュー系キーワード {rv} 件",
                "signals": signals}
    if th >= 2 and th > ex:
        return {"is_experimental": False, "confidence": "low",
                "reason": f"理論計算系キーワード {th} 件",
                "signals": signals}
    return {"is_experimental": True, "confidence": "low",
            "reason": "決定的な signal 無し — デフォルトで通過",
            "signals": signals}


@st.cache_data(ttl=86400, show_spinner=False)
def _claude_experimental_from_abstract(abstract: str, api_key: str,
                                         model: str) -> dict:
    """Ask Claude to classify a paper from its abstract only.

    Sends `abstract` (≤ a few hundred tokens) — NOT the full PDF.
    Used after the OA license gate passes, but also safe to call for
    non-OA papers because the abstract is CrossRef-public metadata.

    Returns {"is_experimental", "paper_type", "reason", "raw"} where
    paper_type ∈ {"experimental", "review", "theory_simulation",
                   "methods", "other"}.
    """
    if not abstract or not api_key or not model:
        return {"is_experimental": None, "paper_type": "",
                "reason": "abstract/api_key/model 未指定", "raw": ""}
    prompt = (
        "You are classifying scientific papers for a materials-science "
        "data curator. Given only the abstract below, decide whether the "
        "paper reports experimental measurements on physical samples "
        "(synthesis, characterization, property measurements) that could "
        "yield extractable data points from chart figures.\n\n"
        "Classify the paper into exactly one of:\n"
        "  experimental        — reports measurements on real samples\n"
        "  review              — summarizes other papers, no new measurements\n"
        "  theory_simulation   — purely computational (DFT/MD/ab-initio)\n"
        "  methods             — methodology / instrumentation paper\n"
        "  other               — anything else (editorial, perspective, etc.)\n\n"
        "Reply with a single JSON object: "
        '{"paper_type": "...", "is_experimental": true|false, "reason": "..."}\n\n'
        f"Abstract:\n{abstract}"
    )
    try:
        r = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": model,
                "max_tokens": 300,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=30,
        )
    except requests.RequestException as e:
        return {"is_experimental": None, "paper_type": "",
                "reason": f"Claude 接続失敗: {type(e).__name__}", "raw": ""}
    if r.status_code != 200:
        return {"is_experimental": None, "paper_type": "",
                "reason": f"Claude HTTP {r.status_code}: {r.text[:200]}",
                "raw": r.text[:400]}
    try:
        body = r.json()
        txt = "".join(p.get("text", "") for p in body.get("content", [])
                       if p.get("type") == "text")
    except Exception as e:
        return {"is_experimental": None, "paper_type": "",
                "reason": f"Claude レスポンス parse 失敗: {e}", "raw": r.text[:400]}
    # Extract the JSON object from the response (model occasionally wraps
    # it in prose or fences).
    m = re.search(r"\{[^{}]*\}", txt, re.S)
    if not m:
        return {"is_experimental": None, "paper_type": "",
                "reason": "Claude レスポンスに JSON 無し", "raw": txt[:400]}
    try:
        import json as _json
        obj = _json.loads(m.group(0))
    except Exception:
        return {"is_experimental": None, "paper_type": "",
                "reason": "Claude JSON parse 失敗", "raw": txt[:400]}
    return {
        "is_experimental": bool(obj.get("is_experimental")),
        "paper_type": str(obj.get("paper_type") or ""),
        "reason": str(obj.get("reason") or ""),
        "raw": txt[:400],
    }


def is_experimental_paper(doi: str, pdf_bytes: bytes = b"",
                           api_key: str = "", provider: str = "",
                           model: str = "") -> dict:
    """Decide whether `doi` points to an experimental paper.

    Prefers Claude-on-abstract (abstract is CrossRef-public, so sending
    it does not leak non-OA content). Falls back to keyword heuristics
    when abstract or API access is unavailable.

    Returns:
      {"is_experimental": bool,
       "paper_type": str,   # "experimental" / "review" / ...
       "method":   "claude_abstract" | "heuristic",
       "abstract": str,
       "cr_type":  str,
       "confidence": "high" | "medium" | "low",
       "reason":   short human-readable note}
    """
    meta = _crossref_abstract(doi) if doi else {
        "abstract": "", "type": "", "title": "", "publisher": "",
        "reason": "DOI 未指定"}
    abstract = meta.get("abstract", "")
    cr_type = meta.get("type", "")

    # Hard rule: CrossRef type is authoritative for review articles.
    if cr_type.lower() in ("review-article", "book-chapter"):
        return {"is_experimental": False, "paper_type": "review",
                "method": "crossref_type",
                "abstract": abstract, "cr_type": cr_type,
                "confidence": "high",
                "reason": f"CrossRef type = {cr_type}"}

    # Prefer Claude when we have abstract + Claude key.
    if abstract and provider == "Claude" and api_key and model:
        res = _claude_experimental_from_abstract(abstract, api_key, model)
        if res.get("is_experimental") is not None:
            return {"is_experimental": bool(res["is_experimental"]),
                    "paper_type": res.get("paper_type", ""),
                    "method": "claude_abstract",
                    "abstract": abstract, "cr_type": cr_type,
                    "confidence": "high",
                    "reason": res.get("reason", "")}

    # Heuristic fallback (abstract missing, or Gemini selected, or Claude call failed)
    heur = _heuristic_experimental(abstract, cr_type, pdf_bytes)
    return {"is_experimental": heur["is_experimental"],
            "paper_type": ("experimental" if heur["is_experimental"]
                            else "non_experimental"),
            "method": "heuristic",
            "abstract": abstract, "cr_type": cr_type,
            "confidence": heur["confidence"],
            "reason": heur["reason"]}


@st.cache_data(ttl=86400, show_spinner=False)
def _unpaywall_oa_pdf(doi: str) -> dict:
    """Return the best Unpaywall OA location for `doi`.

    Shape: {"url_for_pdf", "landing_url", "license", "version",
             "host_type", "is_oa", "reason"}.
    All keys always present; values may be None when Unpaywall has nothing.
    Cached 24h per DOI.
    """
    if not doi or not doi.strip():
        return {"url_for_pdf": None, "landing_url": None,
                "license": None, "version": None, "host_type": None,
                "is_oa": False, "reason": "DOI 未指定"}
    doi = doi.strip()
    try:
        r = requests.get(
            f"https://api.unpaywall.org/v2/{doi}",
            params={"email": "atsumitanaka@nims.go.jp"},
            headers={"User-Agent": _UA},
            timeout=10,
        )
    except requests.RequestException as e:
        return {"url_for_pdf": None, "landing_url": None,
                "license": None, "version": None, "host_type": None,
                "is_oa": False,
                "reason": f"Unpaywall 接続失敗: {type(e).__name__}"}
    if r.status_code == 404:
        return {"url_for_pdf": None, "landing_url": None,
                "license": None, "version": None, "host_type": None,
                "is_oa": False, "reason": "Unpaywall に DOI 無し"}
    if r.status_code != 200:
        return {"url_for_pdf": None, "landing_url": None,
                "license": None, "version": None, "host_type": None,
                "is_oa": False,
                "reason": f"Unpaywall HTTP {r.status_code}"}
    data = r.json() or {}
    if not data.get("is_oa"):
        return {"url_for_pdf": None, "landing_url": None,
                "license": None, "version": None, "host_type": None,
                "is_oa": False, "reason": "OA でない"}
    best = data.get("best_oa_location") or {}
    return {
        "url_for_pdf": best.get("url_for_pdf"),
        "landing_url": best.get("url"),
        "license": best.get("license"),
        "version": best.get("version"),  # 'publishedVersion', 'acceptedVersion', ...
        "host_type": best.get("host_type"),  # 'publisher', 'repository'
        "is_oa": True,
        "reason": "OK",
    }


@st.cache_data(ttl=86400, show_spinner=False)
def _arxiv_search_by_title(title: str, max_results: int = 3) -> dict:
    """Search arXiv for a paper by title (OR-of-words query on `ti:`).

    arXiv's export API returns Atom XML; we parse out the handful of fields
    curators actually care about (arxiv id, title, abstract snippet, PDF
    URL, authors, year, license category when present). Returns:

      {"status": "found" | "no_match" | "error",
       "entries": [{"arxiv_id", "title", "pdf_url", "abs_url",
                     "authors", "year", "match_score", "summary"}],
       "reason": short human-readable note}

    Cached 24h per (title, max_results) so re-renders don't re-hit arXiv,
    and the caller is expected to self-throttle to ~3 req/s per arXiv's
    terms of use.
    """
    if not title or not str(title).strip():
        return {"status": "error", "entries": [],
                "reason": "title 未指定"}
    import re as _re
    import xml.etree.ElementTree as _ET
    # arXiv's ti: field needs AND/OR between tokens; quote-strip punctuation
    # that confuses the search parser (brackets, slashes, colons).
    raw = str(title).strip()
    clean = _re.sub(r"[^\w\-\s]+", " ", raw, flags=_re.UNICODE)
    tokens = [t for t in clean.split() if len(t) > 2]
    if not tokens:
        return {"status": "error", "entries": [], "reason": "token なし"}
    # Take first ~12 tokens to keep the URL short; title searches with the
    # opening words usually suffice to find the preprint if one exists.
    query = " AND ".join(f"ti:{t}" for t in tokens[:12])
    try:
        r = requests.get(
            "http://export.arxiv.org/api/query",
            params={"search_query": query, "start": 0,
                    "max_results": max_results},
            headers={"User-Agent": _UA},
            timeout=15,
        )
    except requests.RequestException as e:
        return {"status": "error", "entries": [],
                "reason": f"arXiv 接続失敗: {type(e).__name__}"}
    if r.status_code != 200:
        return {"status": "error", "entries": [],
                "reason": f"arXiv HTTP {r.status_code}"}
    try:
        root = _ET.fromstring(r.content)
    except _ET.ParseError as e:
        return {"status": "error", "entries": [],
                "reason": f"arXiv XML パース失敗: {e}"}
    ns = {"a": "http://www.w3.org/2005/Atom",
          "arxiv": "http://arxiv.org/schemas/atom"}
    entries = []
    norm_target = _re.sub(r"\s+", " ", raw.lower()).strip()

    def _title_similarity(cand: str) -> float:
        """Jaccard on lowercase word sets — cheap but beats raw equality
        for titles with minor punctuation / casing drift."""
        a = set(_re.findall(r"\w+", (cand or "").lower()))
        b = set(_re.findall(r"\w+", norm_target))
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    for e in root.findall("a:entry", ns):
        aid_full = (e.findtext("a:id", default="", namespaces=ns) or "").strip()
        aid = aid_full.rsplit("/", 1)[-1] if "/" in aid_full else aid_full
        ctitle = _re.sub(r"\s+", " ",
                          (e.findtext("a:title", default="",
                                       namespaces=ns) or "")).strip()
        summary = _re.sub(r"\s+", " ",
                           (e.findtext("a:summary", default="",
                                        namespaces=ns) or "")).strip()
        published = (e.findtext("a:published", default="",
                                 namespaces=ns) or "")[:4]
        authors = [a.findtext("a:name", default="", namespaces=ns)
                   for a in e.findall("a:author", ns)]
        pdf_url = ""
        abs_url = aid_full or ""
        for link in e.findall("a:link", ns):
            if link.attrib.get("title") == "pdf":
                pdf_url = link.attrib.get("href", "")
            elif link.attrib.get("rel") == "alternate":
                abs_url = link.attrib.get("href", abs_url)
        entries.append({
            "arxiv_id": aid,
            "title": ctitle,
            "pdf_url": pdf_url,
            "abs_url": abs_url,
            "authors": [a for a in authors if a],
            "year": published,
            "match_score": round(_title_similarity(ctitle), 3),
            "summary": summary[:400],
        })
    entries.sort(key=lambda d: d.get("match_score", 0.0), reverse=True)
    if not entries:
        return {"status": "no_match", "entries": [],
                "reason": "arXiv ヒット 0 件"}
    return {"status": "found", "entries": entries,
            "reason": f"{len(entries)} 件ヒット"}


# Browser-like UA — several publishers (ScienceDirect, APS, Springer) return
# 403 to anything that looks like a script even when the paper is OA. Our
# polite academic UA is only used for metadata APIs (CrossRef, Unpaywall).
_BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)


def _download_pdf_bytes(url: str, timeout: int = 60,
                         referer: str = "") -> tuple:
    """Fetch a URL expecting a PDF. Returns (bytes, filename, error).

    Tries the browser UA first because several publisher sites 403 non-
    browser clients even for OA papers. Falls back to the polite UA if
    the browser UA is also rejected (very rare). Sets Referer when the
    caller passes the landing page URL — ScienceDirect in particular
    requires it to accept the /science/article/pii/.../pdf endpoint.

    Not cached — PDFs can be big and we don't want to pin them in
    Streamlit's in-memory cache forever. The caller stores them in
    session_state after a successful download.
    """
    headers = {
        "User-Agent": _BROWSER_UA,
        "Accept": "application/pdf,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9,ja;q=0.8",
    }
    if referer:
        headers["Referer"] = referer
    try:
        r = requests.get(url, headers=headers, timeout=timeout,
                          allow_redirects=True)
    except requests.RequestException as e:
        return b"", "", f"ダウンロード失敗: {type(e).__name__}: {e}"
    if r.status_code != 200:
        # Give a hint when the publisher is a known bot-blocker.
        host = url.split("/")[2] if "//" in url else url
        hint = ""
        if "sciencedirect" in host or "elsevier" in host:
            hint = (" — ScienceDirect は NIMS 認証 or VPN 経由でないと "
                    "/pdf エンドポイントを拒否します。手動 DL が確実。")
        elif "aps.org" in host or "wiley.com" in host or "springer" in host:
            hint = (f" — {host} は subscription/認証が必要な可能性あり。")
        return b"", "", f"HTTP {r.status_code}: {url}{hint}"
    body = r.content
    # Guess filename from URL or Content-Disposition
    cd = r.headers.get("Content-Disposition", "")
    fname = ""
    if "filename=" in cd:
        fname = cd.split("filename=", 1)[1].strip('"; ').strip()
    if not fname:
        from urllib.parse import urlparse
        fname = urlparse(url).path.rsplit("/", 1)[-1] or "paper.pdf"
    if not fname.lower().endswith(".pdf"):
        fname += ".pdf"
    # Sanity-check that it's actually a PDF (first 4 bytes = %PDF). Some
    # publishers answer 200 with a login-wall HTML.
    if not body[:4] == b"%PDF":
        ct = r.headers.get("Content-Type", "")
        preview = body[:120].decode("utf-8", errors="replace")
        return b"", "", (f"PDF ではないレスポンス (Content-Type: {ct}, "
                         f"先頭: {preview!r})")
    return body, fname, ""
