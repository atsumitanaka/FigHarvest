"""My History — per-user audit log viewer and exporter.

Reads the same per-user DuckDB extraction_log that the main
FigHarvest page writes to, scoped to the authenticated user from the
Nginx X-Remote-User header (or session_state fallback for local dev).
"""
from __future__ import annotations

import io
import json
import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st

try:
    import ald_db
except ImportError:
    ald_db = None  # type: ignore[assignment]


_PERSIST_DIR = os.path.expanduser("~/Documents/FigHarvest")


def _remote_user_from_header() -> str | None:
    try:
        raw = st.context.headers.get("X-Remote-User") or ""
    except Exception:
        return None
    raw = raw.strip()
    if not raw:
        return None
    slug = re.sub(r"[^A-Za-z0-9_\-]+", "-", raw)[:40].strip("-")
    return slug or None


def _current_user() -> str:
    _hdr = _remote_user_from_header()
    if _hdr:
        return _hdr
    return st.session_state.get("_ald_user", "guest")


def _user_db_path() -> str:
    os.makedirs(_PERSIST_DIR, exist_ok=True)
    return os.path.join(_PERSIST_DIR, f"{_current_user()}.duckdb")


def _session_cache_path(pdf_hash: str) -> str:
    """Mirror of FigHarvest._session_cache_path(). Sub-page can't import
    from the main module without re-running it, so the path is
    redefined here with the same layout."""
    return os.path.join(
        _PERSIST_DIR, "session_cache", _current_user(), f"{pdf_hash}.json"
    )


def _safe(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float) and pd.isna(v):
        return "-"
    s = str(v).strip()
    return s if s else "-"


def _load_session_cache_for(pdf_hash: str) -> dict | None:
    p = _session_cache_path(pdf_hash)
    if not os.path.exists(p):
        return None
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _fetch_figures_for_doi(doi: str) -> list[dict]:
    """Return list of {fig, series_label, png_bytes} rows from the
    per-user DB for a given paper DOI. Empty list if the DB has no
    figure_image BLOB for this paper (older rows) or on error."""
    if not doi:
        return []
    try:
        conn = ald_db.connect(_user_db_path())
    except Exception:
        return []
    try:
        rows = conn.execute(
            "SELECT fig, series_label, figure_image "
            "FROM measurements "
            "WHERE paper_doi = ? AND figure_image IS NOT NULL "
            "ORDER BY fig, series_label",
            [doi],
        ).fetchall()
    except Exception:
        rows = []
    finally:
        conn.close()
    seen: set[tuple] = set()
    out: list[dict] = []
    for fig, label, blob in rows:
        if not blob:
            continue
        # Dedup by (fig, len) so the same fig image isn't shown N times
        # (same figure_image BLOB often repeats across series_labels).
        key = (fig, len(blob))
        if key in seen:
            continue
        seen.add(key)
        out.append({"fig": fig, "series_label": label, "png_bytes": bytes(blob)})
    return out


st.title(":material/history: My History")
st.caption(
    "Filter, inspect, and download your own work history (extraction_log). "
    "Records are kept in a separate DB file per authenticated login user."
)

_user = _current_user()
_db = _user_db_path()
_db_exists = os.path.exists(_db)

# Header: identity + DB info + logout
_h1, _h2, _h3, _h4 = st.columns([2, 2, 1, 1])
with _h1:
    st.markdown(f"**Login user**: `{_user}`")
with _h2:
    st.markdown(f"**DB**: `{_db}`")
with _h3:
    if _db_exists:
        try:
            _sz = os.path.getsize(_db) / (1024 * 1024)
            st.metric("DB size", f"{_sz:.1f} MB")
        except Exception:
            pass
with _h4:
    st.markdown(
        '<a href="/logout" target="_self" '
        'style="display:block;text-align:center;padding:0.4em 0.8em;'
        'margin-top:0.5em;border:1px solid #ccc;border-radius:0.4em;'
        'background:#fafafa;color:#333;text-decoration:none;'
        'font-size:0.88em;">🚪 Logout</a>',
        unsafe_allow_html=True,
    )

if ald_db is None:
    st.error("Couldn't import the `ald_db` module. Check the app setup.")
    st.stop()

if not _db_exists:
    st.info(
        "No DB file yet. Run any extraction on the FigHarvest page and "
        f"`{_db}` will be created — your history will accumulate here."
    )
    st.stop()

# Load extraction_log
try:
    conn = ald_db.connect(_db)
    try:
        log_df = conn.execute(
            "SELECT ts, user, action, doi, license_status, "
            "provider, model, pdf_name, pdf_hash, details, client_user "
            "FROM extraction_log ORDER BY ts DESC"
        ).fetchdf()
    finally:
        conn.close()
except Exception as e:
    st.error(f"Failed to load log: {type(e).__name__}: {e}")
    st.stop()

if log_df.empty:
    st.info("No records yet. Running extraction / OA check / DB ingest in FigHarvest will log entries here.")
    st.stop()

# Normalize ts for filtering
try:
    log_df["ts"] = pd.to_datetime(log_df["ts"], errors="coerce")
except Exception:
    pass

st.markdown("---")
st.subheader(":material/filter_alt: Filter")

_f1, _f2, _f3, _f4 = st.columns([1, 1, 1, 2])

with _f1:
    _period = st.selectbox(
        "Period",
        ["Last 7 days", "Last 30 days", "Last 90 days", "All time", "Custom"],
        index=1,
        key="_hist_period",
    )

with _f2:
    _action_values = sorted(
        [a for a in log_df["action"].dropna().unique().tolist() if a]
    )
    _action = st.selectbox(
        "action",
        ["All"] + _action_values,
        index=0,
        key="_hist_action",
    )

with _f3:
    _provider_values = sorted(
        [p for p in log_df["provider"].dropna().unique().tolist() if p]
    )
    _provider = st.selectbox(
        "provider",
        ["All"] + _provider_values,
        index=0,
        key="_hist_provider",
    )

with _f4:
    _doi_query = st.text_input(
        "DOI contains (case-insensitive)",
        value="",
        key="_hist_doi",
    )

_now = pd.Timestamp.now()

if _period == "Custom":
    _c1, _c2 = st.columns(2)
    with _c1:
        _d1 = st.date_input(
            "Start date",
            value=(_now - pd.Timedelta(days=7)).date(),
            key="_hist_custom_start",
        )
    with _c2:
        _d2 = st.date_input(
            "End date",
            value=_now.date(),
            key="_hist_custom_end",
        )
    _since = pd.Timestamp(_d1)
    _until = pd.Timestamp(_d2) + pd.Timedelta(days=1)
elif _period == "All time":
    _since = None
    _until = None
else:
    _days_map = {"Last 7 days": 7, "Last 30 days": 30, "Last 90 days": 90}
    _since = _now - pd.Timedelta(days=_days_map[_period])
    _until = None

filtered = log_df.copy()
if _since is not None:
    filtered = filtered[filtered["ts"] >= _since]
if _until is not None:
    filtered = filtered[filtered["ts"] < _until]
if _action != "All":
    filtered = filtered[filtered["action"] == _action]
if _provider != "All":
    filtered = filtered[filtered["provider"] == _provider]
if _doi_query:
    filtered = filtered[
        filtered["doi"].fillna("").str.contains(_doi_query, case=False, regex=False)
    ]

st.markdown("---")
st.subheader(f":material/list: Log list ({len(filtered)} / {len(log_df)} rows)")

_m1, _m2, _m3, _m4 = st.columns(4)
_m1.metric("Showing", len(filtered))
_m2.metric("Success (ai_extract_ok)",
            int((filtered["action"] == "ai_extract_ok").sum()))
_m3.metric("Fail (ai_extract_fail)",
            int((filtered["action"] == "ai_extract_fail").sum()))
_m4.metric("blocked (license_blocked)",
            int((filtered["action"] == "license_blocked").sum()))

if filtered.empty:
    st.info("No records match the filter. Loosen the conditions.")
else:
    _PAGE_SIZE = 50
    _total_pages = max(1, (len(filtered) + _PAGE_SIZE - 1) // _PAGE_SIZE)
    _page = st.number_input(
        f"Page (1 — {_total_pages})",
        min_value=1,
        max_value=_total_pages,
        value=1,
        step=1,
        key="_hist_page",
    )
    _start = (_page - 1) * _PAGE_SIZE
    _end = _start + _PAGE_SIZE
    _page_df = filtered.iloc[_start:_end].copy().reset_index(drop=True)

    _display = _page_df[[
        "ts", "action", "doi", "license_status",
        "provider", "model", "pdf_name",
    ]].copy()
    _display.insert(0, "No.", range(_start + 1, _start + 1 + len(_display)))

    _selection = st.dataframe(
        _display,
        use_container_width=True,
        hide_index=True,
        height=min(520, 60 + 35 * len(_display)),
        selection_mode="single-row",
        on_select="rerun",
        key="_hist_table",
    )

    _selected_idx = None
    try:
        _rows = _selection.selection.rows  # type: ignore[attr-defined]
        if _rows:
            _selected_idx = _rows[0]
    except Exception:
        _selected_idx = None

    if _selected_idx is not None and 0 <= _selected_idx < len(_page_df):
        _row = _page_df.iloc[_selected_idx]
        with st.container(border=True):
            st.markdown(
                f"**:material/description: Details for row #{_start + _selected_idx + 1}**"
            )
            _d1, _d2 = st.columns(2)
            with _d1:
                st.markdown(f"- **ts**: `{_safe(_row['ts'])}`")
                st.markdown(f"- **action**: `{_safe(_row['action'])}`")
                st.markdown(f"- **doi**: `{_safe(_row['doi'])}`")
                st.markdown(f"- **license_status**: `{_safe(_row['license_status'])}`")
                st.markdown(f"- **client_user**: `{_safe(_row.get('client_user'))}`")
            with _d2:
                st.markdown(f"- **provider**: `{_safe(_row['provider'])}`")
                st.markdown(f"- **model**: `{_safe(_row['model'])}`")
                st.markdown(f"- **pdf_name**: `{_safe(_row['pdf_name'])}`")
                st.markdown(f"- **pdf_hash**: `{_safe(_row['pdf_hash'])}`")

            # Multi-tab drill-down
            _tab_det, _tab_kmds, _tab_figs = st.tabs(
                [":material/info: details", ":material/code: KMDS JSON",
                 ":material/image: figures"]
            )

            with _tab_det:
                _raw = _row.get("details", "")
                try:
                    _parsed = (json.loads(_raw)
                                if _raw and _raw != "{}" else {})
                    if _parsed:
                        st.json(_parsed, expanded=True)
                    else:
                        st.caption("(empty details)")
                except Exception:
                    st.code(str(_raw) or "(none)", language="text")

            with _tab_kmds:
                _pdf_hash_val = _safe(_row.get("pdf_hash"))
                if _pdf_hash_val == "-":
                    st.caption(
                        "This record has no pdf_hash "
                        "(pre-PDF-upload action like license_blocked)."
                    )
                else:
                    _cache = _load_session_cache_for(_pdf_hash_val)
                    if _cache is None:
                        st.caption(
                            f"session_cache/{_user}/{_pdf_hash_val}.json "
                            "not found (re-uploaded as a different PDF, "
                            "or session_cache already deleted)."
                        )
                    else:
                        _kmds_text = _cache.get("paper_claudeproj_json_text") or ""
                        if not _kmds_text.strip():
                            st.caption("This session_cache has no KMDS JSON.")
                        else:
                            try:
                                _kmds_obj = json.loads(_kmds_text)
                                st.json(_kmds_obj, expanded=False)
                            except Exception:
                                st.code(_kmds_text, language="json")
                            st.download_button(
                                ":material/download: KMDS JSON",
                                data=_kmds_text.encode("utf-8"),
                                file_name=(
                                    f"kmds_{_user}_{_pdf_hash_val[:12]}.json"
                                ),
                                mime="application/json",
                                key=f"_dl_kmds_{_start + _selected_idx}",
                            )

            with _tab_figs:
                _doi_val = _safe(_row.get("doi"))
                if _doi_val == "-":
                    st.caption("This record has no DOI, so no figures are linked in the DB.")
                else:
                    _figs = _fetch_figures_for_doi(_doi_val)
                    if not _figs:
                        st.caption(
                            f"No figure_image BLOB stored in measurements "
                            f"for DOI `{_doi_val}`."
                        )
                    else:
                        st.caption(f"{len(_figs)} figure images")
                        for _i, _f in enumerate(_figs):
                            _c1, _c2 = st.columns([3, 1])
                            with _c1:
                                st.image(
                                    _f["png_bytes"],
                                    caption=f"Fig {_f['fig']} "
                                            f"({_safe(_f['series_label'])})",
                                    use_container_width=True,
                                )
                            with _c2:
                                st.download_button(
                                    f":material/download: PNG",
                                    data=_f["png_bytes"],
                                    file_name=(
                                        f"fig{_f['fig']}_"
                                        f"{_doi_val.replace('/', '_')}.png"
                                    ),
                                    mime="image/png",
                                    key=(
                                        f"_dl_fig_{_start + _selected_idx}_{_i}"
                                    ),
                                )

st.markdown("---")
st.subheader(":material/download: Download")

_dl1, _dl2, _dl3 = st.columns(3)

_stamp = _now.strftime("%Y%m%d_%H%M%S")

with _dl1:
    st.download_button(
        ":material/download: Filtered CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name=f"history_{_user}_filtered_{_stamp}.csv",
        mime="text/csv",
        use_container_width=True,
        disabled=filtered.empty,
    )

with _dl2:
    st.download_button(
        ":material/download: All-time CSV",
        data=log_df.to_csv(index=False).encode("utf-8"),
        file_name=f"history_{_user}_all_{_now.strftime('%Y%m%d')}.csv",
        mime="text/csv",
        use_container_width=True,
    )

with _dl3:
    try:
        _buf = io.BytesIO()
        log_df.to_parquet(_buf, index=False)
        _buf.seek(0)
        st.download_button(
            ":material/download: All-time Parquet",
            data=_buf.getvalue(),
            file_name=f"history_{_user}_all_{_now.strftime('%Y%m%d')}.parquet",
            mime="application/octet-stream",
            use_container_width=True,
        )
    except Exception as e:
        st.caption(f"Parquet export failed: {type(e).__name__}: {e}")
