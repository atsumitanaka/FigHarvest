"""Scopus category filter — Streamlit app that classifies Scopus CSV exports."""
from __future__ import annotations

import io
import json
import os
import re

import pandas as pd
import streamlit as st


# Per-user persistence: save the uploaded CSV + license results to disk so
# a page reload (or a fresh browser session) doesn't require re-uploading.
# User name is the slug stored in session_state by the Harvest sidebar
# ("_ald_user"), shared across pages via Streamlit's session_state.
_PERSIST_DIR = os.path.expanduser("~/Documents/FigHarvest")

def _current_user() -> str:
    return st.session_state.get("_ald_user", "guest")

def _persist_csv_path() -> str:
    os.makedirs(_PERSIST_DIR, exist_ok=True)
    return os.path.join(_PERSIST_DIR, f"{_current_user()}_scopus.csv")

def _persist_meta_path() -> str:
    os.makedirs(_PERSIST_DIR, exist_ok=True)
    return os.path.join(_PERSIST_DIR,
                         f"{_current_user()}_scopus_meta.json")

def _save_persist(csv_bytes: bytes, csv_name: str,
                   license_results: dict) -> None:
    try:
        with open(_persist_csv_path(), "wb") as f:
            f.write(csv_bytes)
        with open(_persist_meta_path(), "w", encoding="utf-8") as f:
            json.dump({"name": csv_name,
                        "license_results": license_results},
                      f, ensure_ascii=False)
    except Exception as e:
        # Persistence failure shouldn't kill the UI.
        st.session_state["_scopus_persist_error"] = str(e)

def _load_persist() -> tuple[bytes, str, dict]:
    """Return (csv_bytes, csv_name, license_results) or (b'', '', {})."""
    try:
        if not (os.path.exists(_persist_csv_path())
                and os.path.exists(_persist_meta_path())):
            return b"", "", {}
        with open(_persist_csv_path(), "rb") as f:
            _b = f.read()
        with open(_persist_meta_path(), "r", encoding="utf-8") as f:
            _m = json.load(f)
        return _b, _m.get("name", ""), _m.get("license_results") or {}
    except Exception:
        return b"", "", {}

def _clear_persist() -> None:
    for p in (_persist_csv_path(), _persist_meta_path()):
        try:
            if os.path.exists(p):
                os.remove(p)
        except Exception:
            pass


# Match Harvest Step 1 の file_uploader ドロップゾーンと同じオレンジ太枠。
# ページごとに CSS が独立するため Scopus Filter 側でも同じブロックを注入。
st.markdown("""
<style>
  [data-testid="stFileUploaderDropzone"] {
    border: 2px dashed #ff6f00 !important;
    background: #fff8e1 !important;
    min-height: 140px !important;
  }
  [data-testid="stFileUploaderDropzone"]:hover {
    background: #ffecb3 !important;
    border-color: #e65100 !important;
  }
  [data-testid="stFileUploaderDropzoneInstructions"] span,
  [data-testid="stFileUploaderDropzoneInstructions"] small {
    color: #bf360c !important;
  }
  [data-testid="stFileUploaderDropzoneInstructions"] span {
    font-weight: 700 !important;
  }
</style>
""", unsafe_allow_html=True)

DEFAULT_COMP_PATTERNS = [
    r"\bDFT\b",
    r"density[- ]functional",
    r"first[- ]principles?",
    r"ab[- ]initio",
    r"\bVASP\b", r"Quantum ESPRESSO", r"WIEN2k", r"CASTEP",
    r"\bLAMMPS\b", r"GROMACS",
    r"molecular[- ]dynamics",
    r"Monte[- ]Carlo",
    r"phase[- ]field",
    r"\bCALPHAD\b",
    r"machine[- ]learning[- ]potential",
    r"neural[- ]network[- ]potential",
    r"tight[- ]binding",
    r"Hartree[- ]Fock",
    r"Boltzmann[- ]transport",
    r"cluster[- ]expansion",
    r"\bDMFT\b", r"\bDFPT\b",
    r"\bGGA\b", r"\bPBE\b", r"\bLDA\b", r"\bHSE\b", r"\bPBEsol\b",
    r"\bsimulat(ion|ed|ing)\b",
    r"\bcomputation(al|ally)\b",
    r"theoretical(ly)?[- ](predict|calculat|investigat|stud)",
    r"\bfinite[- ]element\b",
    r"\bNEB\b", r"nudged[- ]elastic[- ]band",
    r"\bQMC\b", r"quantum[- ]Monte[- ]Carlo",
]

DEFAULT_EXP_PATTERNS = [
    r"synthesi[sz]ed", r"synthesi[sz]ing", r"\bsynthesis\b",
    r"\bprepared\b", r"fabricat", r"\bgrown\b",
    r"\bmeasured\b", r"measurement",
    r"\bXRD\b", r"X[- ]ray[- ]diffraction",
    r"\bTEM\b", r"\bSEM\b", r"\bSTEM\b", r"\bHRTEM\b", r"\bAFM\b",
    r"\bRaman\b", r"\bFTIR\b", r"\bXPS\b", r"\bEDS\b", r"\bEDX\b", r"\bEELS\b",
    r"\bDSC\b", r"\bTGA\b", r"\bDTA\b",
    r"anneal",
    r"\bsinter",
    r"arc[- ]melt",
    r"melt[- ]spinning",
    r"spark[- ]plasma[- ]sintering", r"\bSPS\b",
    r"hot[- ]press",
    r"ball[- ]mill",
    r"Bridgman", r"Czochralski", r"zone[- ]melt",
    r"single[- ]crystal[- ]growth",
    r"chemical[- ]vapor[- ]deposition", r"\bCVD\b",
    r"physical[- ]vapor[- ]deposition", r"\bPVD\b",
    r"\bsputtering\b",
    r"\bexperimentally\b", r"\bexperiment(s|al)\b",
    r"characteri[sz]ed", r"characteri[sz]ation",
    r"Hall[- ](effect|measurement|coefficient)",
    r"Seebeck[- ]coefficient",
    r"\bresistivity[- ]measurement",
    r"as[- ]cast", r"as[- ]sintered", r"as[- ]deposited",
]


def _find_col(columns: list[str], candidates: list[str]) -> str | None:
    low = {c.strip().lower(): c for c in columns}
    for name in candidates:
        if name.lower() in low:
            return low[name.lower()]
    return None


def _count_hits(text: str, patterns: tuple[str, ...]) -> tuple[int, list[str]]:
    total = 0
    matched: list[str] = []
    for p in patterns:
        hits = re.findall(p, text, re.IGNORECASE)
        if hits:
            total += len(hits)
            matched.append(p)
    return total, matched


def _classify(exp_n: int, comp_n: int) -> str:
    if exp_n == 0 and comp_n == 0:
        return "unclear"
    if comp_n == 0:
        return "experimental"
    if exp_n == 0:
        return "computational"
    ratio = comp_n / (exp_n + comp_n)
    if ratio >= 0.7:
        return "computational"
    if ratio <= 0.3:
        return "experimental"
    return "mixed"


@st.cache_data(show_spinner="Classifying…")
def classify_csv(
    file_bytes: bytes,
    comp_patterns: tuple[str, ...],
    exp_patterns: tuple[str, ...],
) -> tuple[pd.DataFrame, str | None]:
    df = pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig", dtype=str, keep_default_na=False)
    cols = list(df.columns)
    abs_col = _find_col(cols, ["Abstract"])
    if abs_col is None:
        return df, "Abstract column not found. Re-export from Scopus with the Abstract column included."
    title_col = _find_col(cols, ["Title"])
    akw_col = _find_col(cols, ["Author Keywords"])
    ikw_col = _find_col(cols, ["Index Keywords"])

    cats: list[str] = []
    exp_hits: list[int] = []
    comp_hits: list[int] = []
    comp_matched: list[str] = []
    for _, row in df.iterrows():
        parts = [
            row.get(title_col, "") if title_col else "",
            row.get(abs_col, ""),
            row.get(akw_col, "") if akw_col else "",
            row.get(ikw_col, "") if ikw_col else "",
        ]
        text = " ".join(p for p in parts if isinstance(p, str) and p)
        exp_n, _m = _count_hits(text, exp_patterns)
        comp_n, cm = _count_hits(text, comp_patterns)
        cats.append(_classify(exp_n, comp_n))
        exp_hits.append(exp_n)
        comp_hits.append(comp_n)
        comp_matched.append("; ".join(cm))

    df["category"] = cats
    df["exp_hits"] = exp_hits
    df["comp_hits"] = comp_hits
    df["comp_matched"] = comp_matched
    return df, None


def _init_state() -> None:
    if "comp_patterns_text" not in st.session_state:
        st.session_state.comp_patterns_text = "\n".join(DEFAULT_COMP_PATTERNS)
    if "exp_patterns_text" not in st.session_state:
        st.session_state.exp_patterns_text = "\n".join(DEFAULT_EXP_PATTERNS)


def _patterns_from_text(text: str) -> tuple[str, ...]:
    return tuple(line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#"))


# Guarded because this file runs both standalone (streamlit run Scopus_Filter.py)
# and as a sub-page of FigHarvest.py, where set_page_config was already called.
try:
    st.set_page_config(
        page_title="Scopus category filter",
        page_icon=":material/filter_alt:",
        layout="wide",
    )
except st.errors.StreamlitAPIException:
    pass
_init_state()

st.title(":material/filter_alt: Scopus category filter")
st.caption("Classify Scopus CSV exports into experimental, computational, mixed, or unclear.")

with st.sidebar:
    st.header("Keywords")
    st.caption("One pattern per line (Python regex); `#` for comments.")
    with st.expander("Computational keywords", expanded=False):
        st.text_area(
            "Computational",
            key="comp_patterns_text",
            height=300,
            label_visibility="collapsed",
        )
    with st.expander("Experimental keywords", expanded=False):
        st.text_area(
            "Experimental",
            key="exp_patterns_text",
            height=300,
            label_visibility="collapsed",
        )
    if st.button(":material/restart_alt: Reset to defaults", use_container_width=True):
        st.session_state.comp_patterns_text = "\n".join(DEFAULT_COMP_PATTERNS)
        st.session_state.exp_patterns_text = "\n".join(DEFAULT_EXP_PATTERNS)
        st.rerun()

# Per-user persistence:
# 1) 初期ロード時、session_state が空なら ~/Documents/FigHarvest/{user}_scopus.csv
#    から CSV + license 結果を復元 (アプリ再起動後でも前回状態を維持)。
# 2) 新しい CSV アップロード / クリア時は disk にも反映。
_csv_bytes = st.session_state.get("_scopus_csv_bytes")
_csv_name = st.session_state.get("_scopus_csv_name", "")
if not _csv_bytes:
    _b, _n, _lr = _load_persist()
    if _b:
        st.session_state["_scopus_csv_bytes"] = _b
        st.session_state["_scopus_csv_name"] = _n
        if _lr:
            st.session_state["_scopus_license_results"] = _lr
        _csv_bytes = _b
        _csv_name = _n

with st.expander(
    (f":material/upload_file: Uploaded: `{_csv_name}` "
     "(expand to swap in a different CSV)" if _csv_bytes
     else ":material/upload_file: Upload Scopus CSV"),
    expanded=not _csv_bytes,
):
    uploaded = st.file_uploader(
        "Drop a Scopus CSV",
        type=["csv"],
        key="_scopus_csv_uploader",
        help="A Scopus export (Export > CSV) that includes the Abstract column. "
             "The uploaded CSV is saved per user and restored automatically "
             "the next time you open the app.",
    )
    if uploaded is not None:
        _new_bytes = uploaded.getvalue()
        if _new_bytes != _csv_bytes:
            # New CSV uploaded — reset downstream state (license results,
            # pagination, extraction PDFs cached per row) so stale data
            # from the previous CSV doesn't leak into the new list.
            st.session_state["_scopus_csv_bytes"] = _new_bytes
            st.session_state["_scopus_csv_name"] = uploaded.name
            for k in list(st.session_state.keys()):
                if k.startswith(("_sc_pdf_bytes_", "_sc_pdf_name_",
                                  "_sc_open_", "_sc_toggle_",
                                  "_sc_oadl_", "_sc_extract_")):
                    del st.session_state[k]
            st.session_state.pop("_scopus_license_results", None)
            st.session_state.pop("_scopus_license_excluded", None)
            st.session_state.pop("_scopus_arxiv_results", None)
            st.session_state.pop("_scopus_filter_sig", None)
            st.session_state.pop("_scopus_page", None)
            _save_persist(_new_bytes, uploaded.name, {})
            _csv_bytes = _new_bytes
            _csv_name = uploaded.name
            st.rerun()
    if _csv_bytes and st.button(
        ":material/delete: Clear CSV and start over",
        key="_scopus_csv_clear",
        type="secondary",
    ):
        st.session_state.pop("_scopus_csv_bytes", None)
        st.session_state.pop("_scopus_csv_name", None)
        st.session_state.pop("_scopus_license_results", None)
        st.session_state.pop("_scopus_license_excluded", None)
        st.session_state.pop("_scopus_arxiv_results", None)
        st.session_state.pop("_scopus_filter_sig", None)
        st.session_state.pop("_scopus_page", None)
        _clear_persist()
        st.rerun()

if not _csv_bytes:
    st.info(
        "Export from Scopus via **Export > CSV** with **Abstract & keywords** included, then upload the file here.",
        icon=":material/upload_file:",
    )
    st.stop()

comp_patterns = _patterns_from_text(st.session_state.comp_patterns_text)
exp_patterns = _patterns_from_text(st.session_state.exp_patterns_text)

df, error = classify_csv(_csv_bytes, comp_patterns, exp_patterns)
if error:
    st.error(error, icon=":material/error:")
    st.stop()

total = len(df)
counts = df["category"].value_counts().to_dict()
_n_experimental = int(counts.get("experimental", 0)) + int(counts.get("mixed", 0))

# カテゴリ絞り込みは固定 (experimental + mixed のみ)。
# curator が実験論文以外を抽出することは無く、ピルで切り替える意味が無いため
# 選択 UI は廃止。computational / unclear は silent に除外。
categories = ["experimental", "mixed"]
filtered = df[df["category"].isin(categories)]

# ── CrossRef license 自動取得 + CC BY/CC0 自動フィルタ ────────────
# ボタン無し: CSV アップ時に未取得分だけ自動で CrossRef を叩いて
# license status を解決し、CC BY/CC0 のみ残す。1 論文 ~0.3s + 24h
# キャッシュなので 2 回目以降は瞬時。
_n_before_lic = len(filtered)
if "DOI" in filtered.columns and filtered["DOI"].notna().sum() > 0:
    _lic_results = st.session_state.get("_scopus_license_results", {})
    _dois_all = [str(d).strip() for d in filtered["DOI"].tolist()
                 if d and str(d).lower() != "nan"]
    _missing = [d for d in _dois_all if d not in _lic_results]
    if _missing:
        import sys, os
        sys.path.insert(0, os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
        from license_utils import _crossref_license as _lic_fn
        prog = st.progress(
            0.0,
            text=f"Querying CrossRef (0/{len(_missing)})…")
        for i, d in enumerate(_missing, 1):
            _lic_results[d] = _lic_fn(d)
            prog.progress(i / len(_missing),
                          text=f"Querying CrossRef "
                               f"({i}/{len(_missing)})…")
        prog.empty()
        st.session_state["_scopus_license_results"] = _lic_results
        # 新しく取得した license 結果を disk にも反映 (次回アプリ起動時に
        # CrossRef 再問い合わせしなくて済む)。
        _save_persist(_csv_bytes, _csv_name, _lic_results)

    if _lic_results:
        def _lic_status(doi):
            info = _lic_results.get(str(doi).strip() if doi else "")
            return info["status"] if info else None

        def _lic_reason(doi):
            info = _lic_results.get(str(doi).strip() if doi else "")
            return info.get("reason", "") if info else ""

        def _lic_version(doi):
            info = _lic_results.get(str(doi).strip() if doi else "")
            return (info.get("license_version") or "") if info else ""

        filtered = filtered.copy()
        filtered["license_status"] = filtered["DOI"].apply(_lic_status)
        filtered["license"] = filtered["DOI"].apply(_lic_reason)
        filtered["license_ver"] = filtered["DOI"].apply(_lic_version)

        _mask = filtered["license_status"].isin(["cc_by", "cc0"])
        _excluded = filtered[~_mask].copy()
        filtered = filtered[_mask]
        st.session_state["_scopus_license_excluded"] = _excluded

# ── 論文一覧 (カード行) ────────────────────────────────────────
# CSV アップ直下に即表示。件数表示はヘッダに小さく埋め込むだけ。
st.markdown(
    f"<div style='margin-top:0.3rem'><b>Paper List</b> "
    f"<small style='color:#888'>{len(filtered)} papers "
    f"(experimental {_n_experimental} / total {total})</small></div>",
    unsafe_allow_html=True,
)

# License → pill (background, foreground). cc_by / cc0 are the only
# commercial-LLM-safe licenses; everything else must be visually
# distinct so the curator can't miss it on a scan.
_LIC_PILL = {
    "cc_by":        ("CC BY",         "#1b5e20", "#c8e6c9"),
    "cc0":          ("CC0",           "#0d47a1", "#bbdefb"),
    "oa_other":     ("CC BY-SA/ND",   "#e65100", "#ffe0b2"),
    "oa_restricted":("CC BY-NC*",     "#b71c1c", "#ffcdd2"),
    "elsevier_tdm": ("Elsevier TDM",  "#4a148c", "#e1bee7"),
    "closed":       ("closed",        "#424242", "#eeeeee"),
    "unknown":      ("unknown",       "#616161", "#f5f5f5"),
    "error":        ("err",           "#b71c1c", "#ffcdd2"),
}
_CAT_PILL = {
    "experimental":  ("experimental",  "#004d40", "#b2dfdb"),
    "mixed":         ("mixed",         "#311b92", "#d1c4e9"),
    "computational": ("computational", "#3e2723", "#d7ccc8"),
    "unclear":       ("unclear",       "#616161", "#eeeeee"),
}

def _pill(label: str, fg: str, bg: str) -> str:
    return (f"<span style='display:inline-block;padding:2px 10px;"
            f"border-radius:12px;background:{bg};color:{fg};"
            f"font-size:0.75rem;font-weight:600;margin-right:6px;"
            f"line-height:1.6'>{label}</span>")

# Pagination — 30 / page keeps scroll shallow, and st.rerun on page
# change is cheap since filtering is already cached.
PAGE_SIZE = 30
_ss = st.session_state
_filter_sig = (
    len(filtered),
    str(filtered["DOI"].iloc[0]) if len(filtered) and "DOI" in filtered.columns else "",
    str(filtered.get("license_status", pd.Series(dtype=str)).value_counts().to_dict()),
)
if _ss.get("_scopus_filter_sig") != _filter_sig:
    _ss["_scopus_filter_sig"] = _filter_sig
    _ss["_scopus_page"] = 0
_page = int(_ss.get("_scopus_page", 0))
_n_pages = max(1, (len(filtered) + PAGE_SIZE - 1) // PAGE_SIZE)
_page = min(_page, _n_pages - 1)

if len(filtered) > PAGE_SIZE:
    _pc1, _pc2, _pc3 = st.columns([1, 3, 1])
    with _pc1:
        if st.button(":material/chevron_left: Prev", key="_scopus_prev",
                     disabled=(_page == 0), use_container_width=True):
            _ss["_scopus_page"] = max(0, _page - 1)
            st.rerun()
    with _pc2:
        _start = _page * PAGE_SIZE + 1
        _end = min((_page + 1) * PAGE_SIZE, len(filtered))
        st.markdown(
            f"<div style='text-align:center;padding-top:6px'>"
            f"Page <b>{_page+1}</b> / {_n_pages} &nbsp; "
            f"<small>({_start}–{_end})</small></div>",
            unsafe_allow_html=True,
        )
    with _pc3:
        if st.button("Next :material/chevron_right:", key="_scopus_next",
                     disabled=(_page >= _n_pages - 1), use_container_width=True):
            _ss["_scopus_page"] = min(_n_pages - 1, _page + 1)
            st.rerun()

_page_rows = filtered.iloc[_page * PAGE_SIZE:(_page + 1) * PAGE_SIZE]

for _idx, row in _page_rows.iterrows():
    _doi_raw = str(row.get("DOI", "") or "").strip()
    if _doi_raw.lower() == "nan":
        _doi_raw = ""
    _doi_bare = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", _doi_raw, flags=re.I)
    _doi_url = f"https://doi.org/{_doi_bare}" if _doi_bare else ""

    _lic_status = str(row.get("license_status", "") or "")
    _lic_text = str(row.get("license", "") or "")
    _lic_ver = str(row.get("license_ver", "") or "")
    _cat = str(row.get("category", "") or "")
    _title = str(row.get("Title", "") or "") or "(untitled)"
    _authors = str(row.get("Authors", "") or "")
    _source = str(row.get("Source title", "") or "")
    _year = str(row.get("Year", "") or "")
    _abstract = str(row.get("Abstract", "") or "")

    # Commercial-LLM safe license gate. See project memory:
    # "OA だから OK" は NG、CC BY / CC0 のみ商用 AI 投入可。
    _is_extractable = _lic_status in ("cc_by", "cc0")

    with st.container(border=True):
        _info, _acts = st.columns([5, 2])
        with _info:
            # pills → 改行 → タイトル → 改行 → メタ の 3 段構成。
            # Pills と タイトルを同じ行に並べると長タイトルで折り返して
            # pill の視認性が下がるので分ける。
            _pills_html = ""
            if _lic_status and _lic_status in _LIC_PILL:
                _lbl, _fg, _bg = _LIC_PILL[_lic_status]
                if _lic_status == "cc_by" and _lic_ver:
                    _lbl = f"CC BY {_lic_ver}"
                _pills_html += _pill(_lbl, _fg, _bg)
            if _cat and _cat in _CAT_PILL:
                _lbl, _fg, _bg = _CAT_PILL[_cat]
                _pills_html += _pill(_lbl, _fg, _bg)
            _meta = []
            if _authors:
                _meta.append(_authors[:140])
            if _source:
                _meta.append(f"<i>{_source}</i>")
            if _year:
                _meta.append(_year)
            if _doi_bare:
                _meta.append(f"<code>{_doi_bare}</code>")
            _meta_html = (f"<br><small style='color:#666'>"
                          f"{' · '.join(_meta)}</small>") if _meta else ""
            _pills_block = (f"{_pills_html}<br>" if _pills_html else "")
            st.markdown(
                f"{_pills_block}"
                f"<span style='font-weight:600;line-height:1.3'>{_title}</span>"
                f"{_meta_html}",
                unsafe_allow_html=True,
            )

        with _acts:
            # 🌐 Original Paper / 🗂 抽出 / ▽ 詳細 の 3 ボタン横並び
            _b1, _b2, _b3 = st.columns(3)
            with _b1:
                if _doi_url:
                    st.link_button(":material/open_in_new: Original Paper", _doi_url,
                                   use_container_width=True,
                                   help="Open doi.org in a new tab")
                else:
                    st.button(":material/open_in_new: Original Paper",
                              key=f"_sc_nodoi_{_idx}",
                              disabled=True, use_container_width=True)
            with _b2:
                if st.button(":material/check_circle: Select",
                             key=f"_sc_extract_{_idx}",
                             disabled=(not _doi_bare or not _is_extractable),
                             use_container_width=True,
                             type=("primary" if _is_extractable
                                   else "secondary"),
                             help=("Open this paper in Harvest "
                                   "(Step 1 opens with the DOI preset). "
                                   "Download the PDF from Original Paper "
                                   "and drop it into Step 1."
                                   if _is_extractable else
                                   "Only CC BY / CC0 can be sent to a commercial LLM")):
                    _p = {
                        "doi": _doi_bare,
                        "title": _title[:200],
                        "authors": _authors[:300],
                        "year": row.get("Year"),
                        "source": _source[:100],
                        "category": _cat,
                        "license": _lic_text,
                        "license_status": _lic_status,
                    }
                    _ss["_harvest_queue"] = [_p]
                    _ss["_kmds_doi_override"] = _doi_bare
                    # Clear the uploader state so the user lands on a clean
                    # Step 1 with the preset DOI but no stale PDF from a
                    # previous paper still sitting in the uploader widget.
                    _ss.pop("_kmds_pdf_up_ai", None)
                    _ss.pop("paper_wpda_pdf_bytes", None)
                    _ss.pop("paper_wpda_pdf_name", None)

                    _hv_page = _ss.get("_nav_harvest")
                    if _hv_page is not None:
                        try:
                            st.switch_page(_hv_page)
                        except Exception:
                            st.toast("Open Harvest from the left sidebar",
                                     icon="🗂")
                    else:
                        st.toast("Open Harvest from the left sidebar",
                                 icon="🗂")
            with _b3:
                _open_key = f"_sc_open_{_idx}"
                _is_open = _ss.get(_open_key, False)
                if st.button(
                    (":material/expand_less: Close" if _is_open
                     else ":material/expand_more: Details"),
                    key=f"_sc_toggle_{_idx}",
                    use_container_width=True,
                ):
                    _ss[_open_key] = not _is_open
                    st.rerun()

        # インライン詳細
        if _ss.get(f"_sc_open_{_idx}"):
            st.markdown("---")
            if _abstract:
                st.markdown("**Abstract**")
                st.markdown(_abstract)
            _ak = str(row.get("Author Keywords", "") or "")
            _ik = str(row.get("Index Keywords", "") or "")
            if _ak:
                st.markdown(f"**Author Keywords** · <small>{_ak}</small>",
                            unsafe_allow_html=True)
            if _ik:
                st.markdown(f"**Index Keywords** · <small>{_ik}</small>",
                            unsafe_allow_html=True)
            _crinfo = _ss.get("_scopus_license_results", {}).get(_doi_bare)
            if _crinfo:
                with st.expander("CrossRef license (raw)", expanded=False):
                    st.json(_crinfo)
            _ch = str(row.get("comp_hits", "") or "")
            _eh = str(row.get("exp_hits", "") or "")
            _cm = str(row.get("comp_matched", "") or "")
            if _ch or _eh:
                st.caption(f"classifier hits — exp: {_eh}, comp: {_ch}"
                           + (f"  ·  matched: `{_cm}`" if _cm else ""))

# ── 生 table 表示 (旧 UI) ─────────────────────────────────────
# Kept as a fallback for sort / column-filter / copy-paste workflows
# that cards don't support. Collapsed by default.
with st.expander(":material/table_chart: Raw table (dataframe view)",
                 expanded=False):
    preferred_order = [
        "category", "license", "license_ver", "comp_hits", "exp_hits",
        "comp_matched", "Title", "Year", "Source title", "Authors",
        "DOI", "Abstract", "Author Keywords", "Index Keywords",
    ]
    ordered_cols = [c for c in preferred_order if c in filtered.columns]
    ordered_cols += [c for c in filtered.columns if c not in ordered_cols
                      and c != "license_status"]

    column_config: dict[str, object] = {
        "category": st.column_config.TextColumn("category", width="small"),
        "license": st.column_config.TextColumn("license", width="small"),
        "license_ver": st.column_config.TextColumn("ver", width="small"),
        "comp_hits": st.column_config.NumberColumn("comp", width="small"),
        "exp_hits": st.column_config.NumberColumn("exp", width="small"),
        "comp_matched": st.column_config.TextColumn("matched patterns",
                                                     width="medium"),
        "Title": st.column_config.TextColumn("Title", width="large"),
        "Abstract": st.column_config.TextColumn("Abstract", width="large"),
    }
    if "DOI" in filtered.columns:
        column_config["DOI"] = st.column_config.LinkColumn(
            "DOI",
            display_text=r"https?://(?:dx\.)?doi\.org/(.+)",
            help="Opens doi.org in a new tab",
        )
        display_df = filtered.copy()
        display_df["DOI"] = display_df["DOI"].apply(
            lambda v: f"https://doi.org/{v}"
                      if v and not v.startswith("http") else v
        )
    else:
        display_df = filtered

    st.dataframe(
        display_df[ordered_cols],
        use_container_width=True,
        height=600,
        hide_index=True,
        column_config=column_config,
    )

# ── arXiv fallback for license-excluded papers ───────────────────────
# Papers kicked out by the license pills (CC BY-NC*, closed, …) may
# still have an openly licensed preprint on arXiv. This block searches
# arXiv by title so the curator can grab the Green OA copy before giving
# up on the paper. Only visible when there's something to look up.
_excluded_df = st.session_state.get("_scopus_license_excluded")
if _excluded_df is not None and len(_excluded_df) > 0 \
        and "Title" in _excluded_df.columns:
    st.divider()
    st.subheader(
        f":material/search: Search arXiv by title for the {len(_excluded_df)} "
        "papers excluded by license"
    )
    st.caption(
        "Papers kicked out as Closed / CC BY-NC* etc. often have the same "
        "manuscript on arXiv as Green OA by the author. This searches arXiv "
        "by title and shows PDF/abs links for any preprint found "
        "(results cached for 24h; throttled to 1 request / 3s per arXiv terms)."
    )

    _ax_c1, _ax_c2, _ax_c3 = st.columns([1, 1, 3])
    with _ax_c1:
        _ax_max_n = st.number_input(
            "Max searches",
            min_value=1,
            max_value=int(min(100, len(_excluded_df))),
            value=int(min(20, len(_excluded_df))),
            step=1,
            key="_scopus_arxiv_max_n",
            help="Upper bound on arXiv requests (3s between calls, so N items ≈ 3N seconds)",
        )
    with _ax_c2:
        _ax_min_score = st.slider(
            "Min match score",
            min_value=0.0, max_value=1.0, value=0.5, step=0.05,
            key="_scopus_arxiv_min_score",
            help="Filter by Jaccard similarity of title word sets to avoid matching the wrong paper.",
        )
    with _ax_c3:
        _ax_fetch = st.button(
            ":material/download: Run arXiv title search",
            use_container_width=True,
            type="secondary",
        )

    if _ax_fetch:
        import sys, os, time
        sys.path.insert(0, os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
        from license_utils import _arxiv_search_by_title
        _targets = _excluded_df.head(int(_ax_max_n)).copy()
        _results = {}
        prog = st.progress(0.0,
                           text=f"Searching arXiv (0/{len(_targets)})…")
        for i, (_, row) in enumerate(_targets.iterrows(), 1):
            title = str(row.get("Title", "") or "").strip()
            if not title:
                continue
            _results[title] = _arxiv_search_by_title(title)
            prog.progress(i / len(_targets),
                          text=f"Searching arXiv ({i}/{len(_targets)})…")
            # arXiv terms: no more than ~1 req / 3s per client.
            if i < len(_targets):
                time.sleep(3.0)
        prog.empty()
        st.session_state["_scopus_arxiv_results"] = _results
        st.success(f"✅ Finished arXiv search for {len(_results)} titles")

    _ax_results = st.session_state.get("_scopus_arxiv_results", {})
    if _ax_results:
        import pandas as _pdax
        rows_ax = []
        for title, info in _ax_results.items():
            if (info or {}).get("status") != "found":
                rows_ax.append({
                    "Scopus Title": title[:120],
                    "arXiv status": (info or {}).get("status", "error"),
                    "arXiv title": "",
                    "match": 0.0,
                    "arxiv_id": "",
                    "year": "",
                    "abs": "",
                    "pdf": "",
                })
                continue
            best = None
            for e in info.get("entries", []):
                if (e.get("match_score") or 0.0) >= float(_ax_min_score):
                    best = e
                    break
            if best is None:
                rows_ax.append({
                    "Scopus Title": title[:120],
                    "arXiv status": "below_threshold",
                    "arXiv title": info["entries"][0].get("title", "")[:120]
                                  if info.get("entries") else "",
                    "match": (info["entries"][0].get("match_score", 0.0)
                              if info.get("entries") else 0.0),
                    "arxiv_id": (info["entries"][0].get("arxiv_id", "")
                                 if info.get("entries") else ""),
                    "year": (info["entries"][0].get("year", "")
                             if info.get("entries") else ""),
                    "abs": (info["entries"][0].get("abs_url", "")
                            if info.get("entries") else ""),
                    "pdf": (info["entries"][0].get("pdf_url", "")
                            if info.get("entries") else ""),
                })
                continue
            rows_ax.append({
                "Scopus Title": title[:120],
                "arXiv status": "match",
                "arXiv title": best.get("title", "")[:120],
                "match": best.get("match_score", 0.0),
                "arxiv_id": best.get("arxiv_id", ""),
                "year": best.get("year", ""),
                "abs": best.get("abs_url", ""),
                "pdf": best.get("pdf_url", ""),
            })
        df_ax = _pdax.DataFrame(rows_ax)
        n_match = int((df_ax["arXiv status"] == "match").sum())
        m1, m2, m3 = st.columns(3)
        m1.metric("Matched", n_match)
        m2.metric("Below threshold", int((df_ax["arXiv status"] == "below_threshold").sum()))
        m3.metric("No hits",
                   int(df_ax["arXiv status"].isin(
                       ["no_match", "error"]).sum()))
        st.dataframe(
            df_ax,
            use_container_width=True,
            height=min(500, 60 + 35 * len(df_ax)),
            hide_index=True,
            column_config={
                "Scopus Title": st.column_config.TextColumn(
                    "Scopus Title", width="large"),
                "arXiv title": st.column_config.TextColumn(
                    "arXiv title", width="large"),
                "match": st.column_config.NumberColumn(
                    "match", format="%.2f", width="small"),
                "abs": st.column_config.LinkColumn(
                    "abs", display_text="abs", width="small"),
                "pdf": st.column_config.LinkColumn(
                    "pdf", display_text="pdf", width="small"),
            },
        )
        st.download_button(
            ":material/download: arXiv hits CSV",
            data=df_ax.to_csv(index=False).encode("utf-8-sig"),
            file_name="scopus_arxiv_fallback.csv",
            mime="text/csv",
        )

# フィルタ後の CSV ダウンロードのみ。「全件 Harvest に送る」バッチ送信は
# 廃止: 行ごとの 🗂 抽出 ボタンで 1 件ずつ Harvest に飛ぶ方が直感的で、
# Harvest 側のキュー表示も不要になった。
csv_bytes = filtered.to_csv(index=False).encode("utf-8-sig")
st.download_button(
    ":material/download: Download filtered CSV",
    data=csv_bytes,
    file_name="scopus_classified.csv",
    mime="text/csv",
)
