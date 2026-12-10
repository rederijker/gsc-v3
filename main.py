"""
GSC InsightHub — SEO analytics tool with Google Search Console data.
OAuth: offline access, refresh token, PKCE verifier persisted via OAuth state param.

UI lives here; data access is in gsc_api.py and the analysis in gsc_analysis.py.
"""

import base64
import io
import json
import math
import re
import secrets
import zipfile
from datetime import date, timedelta
from typing import Any, Literal

import pandas as pd
import streamlit as st
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow
from googleapiclient.errors import HttpError

import gsc_analysis as ga
import gsc_api as api

st.set_page_config(
    page_title="GSC InsightHub · SEO analytics with Search Console data",
    page_icon=":material/query_stats:",
    layout="wide",
)

# ---------------------------------------------------------------------------
# OAuth
# ---------------------------------------------------------------------------
OAUTH_SCOPES = ["https://www.googleapis.com/auth/webmasters.readonly"]
REDIRECT_URI = "https://gsc-seo.streamlit.app/"


def get_oauth_client_config():
    return {
        "web": {
            "client_id": st.secrets["gcp_service_account"]["client_id"],
            "client_secret": st.secrets["gcp_service_account"]["client_secret"],
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "redirect_uris": [REDIRECT_URI],
        }
    }


def credentials_from_session():
    raw = st.session_state.get("credentials")
    if raw is None:
        return None
    if isinstance(raw, Credentials):
        return raw
    return Credentials(
        token=raw.get("token"),
        refresh_token=raw.get("refresh_token"),
        token_uri=raw.get("token_uri", "https://oauth2.googleapis.com/token"),
        client_id=raw.get("client_id"),
        client_secret=raw.get("client_secret"),
        scopes=raw.get("scopes", OAUTH_SCOPES),
    )


def save_credentials_to_session(creds: Credentials) -> None:
    st.session_state.credentials = {
        "token": creds.token,
        "refresh_token": creds.refresh_token,
        "token_uri": creds.token_uri,
        "client_id": creds.client_id,
        "client_secret": creds.client_secret,
        "scopes": list(creds.scopes) if creds.scopes else OAUTH_SCOPES,
    }


def refresh_credentials_if_needed(creds: Credentials) -> Credentials:
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
        save_credentials_to_session(creds)
    return creds


def _generate_pkce_verifier() -> str:
    """PKCE code_verifier: 43-128 caratteri URL-safe."""
    return secrets.token_urlsafe(96)[:128]


def _encode_oauth_state(code_verifier: str) -> str:
    """Embed PKCE verifier in OAuth state (survives Streamlit redirect)."""
    payload = json.dumps({
        "csrf": secrets.token_urlsafe(16),
        "verifier": code_verifier,
    })
    return base64.urlsafe_b64encode(payload.encode()).decode()


def _decode_oauth_state(state: str) -> str | None:
    try:
        payload = json.loads(base64.urlsafe_b64decode(state.encode()).decode())
        verifier = payload.get("verifier")
        return verifier if verifier else None
    except (json.JSONDecodeError, ValueError, UnicodeDecodeError):
        return None


def render_login(auth_url: str) -> None:
    _, center, _ = st.columns([1, 2, 1])
    with center:
        st.space("large")
        st.title("GSC InsightHub", icon=":material/query_stats:")
        st.subheader("Master Google Search Console data like a pro")
        st.markdown(
            "Explore **Google Search Console** data, generate detailed reports, customize "
            "searches and access unlimited information without programming skills."
        )
        st.link_button(
            "Login con Google", auth_url, type="primary", icon=":material/login:", width="stretch"
        )
        st.caption(
            "Read-only access to your Search Console properties. Made by "
            "[Cristiano Caggiula](https://www.linkedin.com/in/cristiano-caggiula/)."
        )


def authorize_app() -> Credentials:
    creds = credentials_from_session()
    if creds:
        try:
            return refresh_credentials_if_needed(creds)
        except Exception as exc:
            st.warning(f"Token scaduto o non valido: {exc}. Effettua di nuovo il login.")
            st.session_state.credentials = None

    flow = Flow.from_client_config(
        get_oauth_client_config(),
        scopes=OAUTH_SCOPES,
        redirect_uri=REDIRECT_URI,
        autogenerate_code_verifier=False,
    )

    auth_code = st.query_params.get("code")
    oauth_state_param = st.query_params.get("state")

    if auth_code:
        code_verifier = _decode_oauth_state(oauth_state_param) if oauth_state_param else None
        if not code_verifier:
            code_verifier = st.session_state.get("oauth_code_verifier")

        if not code_verifier:
            st.error(
                "Sessione OAuth scaduta dopo il redirect. "
                "Clicca di nuovo «Login con Google» (usa una sola tab del browser)."
            )
            st.query_params.clear()
            st.stop()

        flow.code_verifier = code_verifier

        try:
            flow.fetch_token(code=auth_code)
        except Exception as exc:
            st.error(f"Errore durante fetch_token: {exc}")
            st.query_params.clear()
            st.stop()

        creds = flow.credentials

        if not creds.refresh_token:
            st.error(
                "Google non ha inviato un refresh token. "
                "Vai su https://myaccount.google.com/permissions, revoca l'accesso a questa app, "
                "poi rifai login."
            )
            st.stop()

        save_credentials_to_session(creds)
        st.session_state.pop("oauth_code_verifier", None)
        st.query_params.clear()
        st.rerun()

    # Genera verifier PRIMA di authorization_url (la libreria lo crea solo lì dentro)
    code_verifier = _generate_pkce_verifier()
    flow.code_verifier = code_verifier
    oauth_state = _encode_oauth_state(code_verifier)
    st.session_state.oauth_code_verifier = code_verifier

    auth_url, _ = flow.authorization_url(
        access_type="offline",
        prompt="consent",
        include_granted_scopes="false",
        state=oauth_state,
    )
    render_login(auth_url)
    st.stop()


# ---------------------------------------------------------------------------
# Session state & helpers
# ---------------------------------------------------------------------------
_DEFAULTS = {
    "credentials": None,
    "sites": None,
    "df": None,          # performance rows
    "totals_df": None,   # daily property totals (match the GSC chart)
    "prev_totals_df": None,  # property totals of the period right before
    "meta": None,        # parameters of the loaded data
    "memo": {},          # analysis results for the loaded data
    "page_cache": {},    # downloaded pages for on-page analysis
    "groups": None,      # queries grouper result
    "inspection_results": None,
    "indexing_results": None,
}
for _key, _val in _DEFAULTS.items():
    if _key not in st.session_state:
        st.session_state[_key] = _val


def clear_data() -> None:
    st.session_state.df = None
    st.session_state.totals_df = None
    st.session_state.prev_totals_df = None
    st.session_state.meta = None
    st.session_state.memo = {}
    st.session_state.groups = None


def memo(name: str, fn, *args):
    """Compute fn(loaded_df, *args) once per data load (cleared on every fetch)."""
    key = (name, args)
    cache = st.session_state.memo
    if key not in cache:
        cache[key] = fn(st.session_state.df, *args)
    return cache[key]


SEARCH_TYPES = {
    "Web": "web", "Image": "image", "Video": "video", "News": "news",
    "Discover": "discover", "Google News": "googleNews",
    "Web multimodal (Lens / Circle to Search)": "webMultimodal",
}
DATE_RANGES = {
    "Last 7 days": 7, "Last 28 days": 28, "Last 3 months": 90, "Last 6 months": 180,
    "Last 12 months": 365, "Last 16 months": 486, "Custom range": None,
}
DIMENSIONS = ["Date", "Query", "Page", "Device", "Country", "BrandedClassification"]
FILTER_OPERATORS = ["contains", "equals", "notContains", "notEquals", "includingRegex", "excludingRegex"]
SECTIONS = {
    "Overview": ":material/monitoring:",
    "Queries": ":material/search:",
    "Pages": ":material/description:",
    "Page optimization": ":material/rocket_launch:",
    "Queries grouper": ":material/category:",
}

_LABEL_SUFFIXES = [("_Change_Pct", " Δ %"), ("_Change", " Δ"), ("_A", " (A)"), ("_B", " (B)")]
_PERCENT_COLUMNS = {"Share_of_Loss", "Cumulative_Share", "Top_Page_Click_Share", "Click_Share", "Coverage"}


def column_config(df: pd.DataFrame) -> dict:
    """Consistent number formats for every table in the app."""
    cfg = {}
    for col in df.columns:
        label = col
        for suffix, text in _LABEL_SUFFIXES:
            if label.endswith(suffix):
                label = label[: -len(suffix)] + text
                break
        label = label.replace("_", " ")
        base = col.split("_")[0]
        if col == "Page":
            cfg[col] = st.column_config.LinkColumn("Page")
        elif col in _PERCENT_COLUMNS or col.endswith("_Change_Pct") or base == "CTR":
            cfg[col] = st.column_config.NumberColumn(label, format="percent")
        elif base == "Position":
            cfg[col] = st.column_config.NumberColumn(label, format="%.1f")
        elif base in ("Clicks", "Impressions", "Potential", "Queries"):
            cfg[col] = st.column_config.NumberColumn(label, format="localized")
        elif label != col:
            cfg[col] = st.column_config.Column(label)
    return cfg


def _request_detail(click_key: str, dim: str, values: list) -> None:
    click = st.session_state.get(click_key)
    if click is not None and 0 <= click.row < len(values):
        st.session_state.detail_request = (dim, values[click.row])


def show_table(df: pd.DataFrame, alt: str, *, details: tuple[str, str] | None = None, **kwargs):
    """Dataframe with the app's number formats.

    details=(dimension, table id) adds a View button on each row that opens
    the detail drawer of that query or page.
    """
    cfg = column_config(df)
    if details is not None and details[0] in df.columns and not df.empty:
        dim, table_id = details
        click_key = f"view_{table_id}"
        df = df.copy()
        df.insert(0, "Details", ":material/visibility: View")
        cfg["Details"] = st.column_config.ButtonColumn(
            "", type="tertiary", pinned=True, help=f"Open the {dim.lower()} details",
            key=click_key, on_click=_request_detail, args=(click_key, dim, df[dim].tolist()),
        )
    return st.dataframe(df, column_config=cfg, hide_index=True, alt=alt, **kwargs)


def short_label(value: str) -> str:
    """URLs as path only, to keep chart labels readable."""
    match = re.match(r"https?://[^/]+(/.*)?$", str(value))
    return (match.group(1) or "/") if match else str(value)


def to_zip(df: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("gsc_data.csv", df.to_csv(index=False))
    return buffer.getvalue()


def fmt_int(value: float) -> str:
    return f"{value:,.0f}"


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
# Same colors and layout as the Search Console chart: clicks on the left axis,
# impressions on the right one, both starting at zero.
_SERIES = {
    "Clicks": (0, "%,d", "#4285F4"), "Impressions": (1, "%,d", "#7E57C2"),
    "CTR": (2, "percent", "#00897B"), "Position": (3, "%.1f", "#E8710A"),
}
PREV_SUFFIX = " · previous period"
MA_NAME = "Clicks · 7-day average"


def trend_chart(daily: pd.DataFrame, alt: str, *, prev: pd.DataFrame | None = None,
                moving_avg: bool = False, mark_date: str | None = None,
                periods: ga.Periods | None = None, height: int = 360) -> None:
    """Clicks/impressions/CTR/position over time.

    prev: Clicks and Impressions of the previous period with dates already
    aligned to `daily` (dashed lines). mark_date: a vertical line at that
    x value. periods: shades comparison periods A and B.
    """
    data = daily[["Date", *ga.METRICS]].copy()
    data["Position"] = data["Position"].round(1)
    selected = {"CTR": False, "Position": False}
    series: list[dict[str, Any]] = []
    for name, (axis, fmt, color) in _SERIES.items():
        series.append({
            "type": "line", "name": name, "yAxisIndex": axis, "showSymbol": False,
            "encode": {"x": "Date", "y": name}, "color": color, "tooltip": {"valueFormatter": fmt},
        })
    if moving_avg:
        data[MA_NAME] = daily["Clicks"].rolling(7, min_periods=7).mean().round(1)
        series.append({
            "type": "line", "name": MA_NAME, "yAxisIndex": 0, "showSymbol": False,
            "encode": {"x": "Date", "y": MA_NAME}, "color": "#1A3A8F", "lineStyle": {"width": 3},
            "tooltip": {"valueFormatter": "%.1f"},
        })
    if prev is not None and not prev.empty:
        renamed = prev[["Date", "Clicks", "Impressions"]].rename(
            columns={"Clicks": f"Clicks{PREV_SUFFIX}", "Impressions": f"Impressions{PREV_SUFFIX}"})
        data = data.merge(renamed, on="Date", how="left")
        for name in ("Clicks", "Impressions"):
            axis, fmt, color = _SERIES[name]
            series.append({
                "type": "line", "name": f"{name}{PREV_SUFFIX}", "yAxisIndex": axis, "showSymbol": False,
                "encode": {"x": "Date", "y": f"{name}{PREV_SUFFIX}"}, "color": color,
                "lineStyle": {"type": "dashed", "opacity": 0.6}, "tooltip": {"valueFormatter": fmt},
            })
        selected[f"Impressions{PREV_SUFFIX}"] = False
    if mark_date:
        series[0]["markLine"] = {
            "silent": True, "symbol": "none", "label": {"formatter": "{b}"},
            "lineStyle": {"type": "dashed", "color": "#5F6368"},
            "data": [{"name": "Period B starts", "xAxis": mark_date}],
        }
    if periods is not None:
        series[0]["markArea"] = {
            "silent": True, "label": {"position": "insideTop", "color": "#5F6368"},
            "data": [
                [{"name": "A", "xAxis": str(periods.first_start), "itemStyle": {"color": "rgba(239,68,68,0.07)"}},
                 {"xAxis": str(periods.first_end)}],
                [{"name": "B", "xAxis": str(periods.second_start), "itemStyle": {"color": "rgba(16,185,129,0.09)"}},
                 {"xAxis": str(periods.second_end)}],
            ],
        }
    st.echarts_chart(
        {
            "dataset": {"source": data},
            "legend": {"selected": selected, "type": "scroll"},
            "tooltip": {"trigger": "axis"},
            "grid": {"left": 16, "right": 16, "top": 48, "bottom": 30, "containLabel": True},
            "xAxis": {"type": "category", "boundaryGap": False},
            "yAxis": [
                {"type": "value", "name": "Clicks", "min": 0, "axisLabel": {"formatter": "compact"}},
                {"type": "value", "name": "Impressions", "min": 0, "position": "right",
                 "splitLine": {"show": False}, "axisLabel": {"formatter": "compact"}},
                {"type": "value", "show": False, "min": 0},
                {"type": "value", "show": False, "inverse": True},
            ],
            "series": series,
        },
        height=height,
        alt=alt,
    )


def bar_breakdown(data: pd.DataFrame, dim: str, alt: str) -> None:
    """Horizontal clicks bars for a dimension, impressions/CTR/position in the tooltip."""
    top = data.head(12).iloc[::-1]
    source = pd.DataFrame({
        dim: top[dim].map(short_label) if dim == "Page" else top[dim].astype(str),
        "Clicks": top["Clicks"], "Impressions": top["Impressions"],
        "CTR %": (top["CTR"] * 100).round(2), "Position": top["Position"].round(1),
    })
    st.echarts_chart(
        {
            "dataset": {"source": source},
            "tooltip": {"trigger": "item"},
            "grid": {"left": 8, "right": 24, "top": 10, "bottom": 10, "containLabel": True},
            "xAxis": {"type": "value", "axisLabel": {"formatter": "compact"}},
            "yAxis": {"type": "category", "axisLabel": {"width": 260, "overflow": "truncate"}},
            "series": [{
                "type": "bar", "color": "#4285F4",
                "encode": {"y": dim, "x": "Clicks", "tooltip": ["Clicks", "Impressions", "CTR %", "Position"]},
            }],
        },
        height=40 + 28 * len(source),
        alt=alt,
    )


def movers_chart(perf: pd.DataFrame, key: str, noun: str) -> None:
    """Top 10 losers and gainers by click change."""
    changed = perf[perf["Clicks_Change"] != 0]
    top = pd.concat([changed.nsmallest(10, "Clicks_Change"), changed.nlargest(10, "Clicks_Change")])
    top = top.drop_duplicates(subset=key).sort_values("Clicks_Change")
    if top.empty:
        return
    data = pd.DataFrame({
        "Name": top[key].map(short_label) if key == "Page" else top[key],
        "Click change": top["Clicks_Change"],
    })
    st.echarts_chart(
        {
            "dataset": {"source": data},
            "tooltip": {"trigger": "axis", "valueFormatter": "%+,d"},
            "grid": {"left": 8, "right": 24, "top": 10, "bottom": 36, "containLabel": True},
            "xAxis": {"type": "value", "name": "Click change (B − A)", "nameLocation": "middle",
                      "nameGap": 28},
            "yAxis": {"type": "category", "axisLabel": {"width": 260, "overflow": "truncate"}},
            "visualMap": {
                "show": False, "dimension": 1,
                "pieces": [{"lt": 0, "color": "#EF4444"}, {"gte": 0, "color": "#10B981"}],
            },
            "series": [{"type": "bar", "encode": {"y": "Name", "x": "Click change"}}],
        },
        height=90 + 24 * len(data),
        alt=f"Top 10 {noun} by clicks lost and gained between period A and period B",
    )


# ---------------------------------------------------------------------------
# Sidebar: data settings
# ---------------------------------------------------------------------------
def performance_settings() -> dict | None:
    """Data settings in the sidebar; returns the request when 'Get data' is clicked."""
    today = date.today()
    search_type_label = st.selectbox("Search type", list(SEARCH_TYPES), key="search_type")
    range_label = st.selectbox("Date range", list(DATE_RANGES), index=2, key="date_range")
    days = DATE_RANGES[range_label]
    start: date | None = None
    end: date | None = None
    if days is None:
        picked = st.date_input(
            "Custom range", value=(today - timedelta(days=89), today),
            min_value=today - timedelta(days=486), max_value=today, key="custom_range",
        )
        if isinstance(picked, (tuple, list)) and len(picked) == 2:
            start, end = picked[0], picked[1]
    else:
        start, end = today - timedelta(days=days - 1), today

    dimensions = st.multiselect(
        "Dimensions", DIMENSIONS, default=["Date", "Query", "Page"], key="dimensions",
        help="Rows are always downloaded day by day, so a Date column is added when not selected "
             "(unless you set a row limit).",
    )

    filters: dict = {}
    filter_lists: dict = {}
    with st.expander("Filters", icon=":material/filter_list:"):
        for dim in [d for d in DIMENSIONS if d != "Date"]:
            if dim == "BrandedClassification":
                choice = st.selectbox("Branded", ["(all)", "BRANDED", "NON_BRANDED"], key="flt_branded")
                if choice != "(all)":
                    filters[dim] = {"operator": "equals", "filter_value": choice}
                continue
            if dim in ("Country", "Device"):
                continue  # handled below as multi-value filters
            op_col, val_col = st.columns([2, 3], vertical_alignment="bottom")
            operator = op_col.selectbox(f"{dim} filter", FILTER_OPERATORS, key=f"flt_op_{dim}")
            value = val_col.text_input(f"{dim} value", key=f"flt_val_{dim}",
                                       label_visibility="hidden", placeholder="value")
            if value.strip():
                filters[dim] = {"operator": operator, "filter_value": value.strip()}
        countries = st.text_input(
            "Countries", key="flt_countries", placeholder="ITA, FRA, DEU",
            help="Comma-separated ISO 3166-1 alpha-3 codes.",
        )
        devices = st.pills("Devices", ["DESKTOP", "MOBILE", "TABLET"], selection_mode="multi", key="flt_devices")
        country_list = [c.strip().upper() for c in countries.split(",") if c.strip()]
        if country_list:
            filter_lists["country"] = country_list
        if devices:
            filter_lists["device"] = list(devices)
        if "BrandedClassification" in filters and "Query" in filters:
            st.warning("The branded filter can't be combined with a query filter.")

    with st.expander("Options", icon=":material/tune:"):
        fresh = st.toggle(
            "Include fresh data", value=True, key="fresh_data",
            help="Includes the last 2-3 days, which Google may still update (the Search Console "
                 "UI shows them too). Turn off for period comparisons on final data only.",
        )
        limited = st.toggle("Set a row limit", value=False, key="limit_rows",
                            help="One request for the whole range, top rows only. Faster, less data.")
        row_limit = (
            st.number_input("Row limit", min_value=1, max_value=api.API_ROW_LIMIT, value=api.API_ROW_LIMIT,
                            key="row_limit")
            if limited else None
        )

    valid = bool(dimensions) and start is not None and end is not None and start <= end
    if not dimensions:
        st.caption(":material/info: Choose at least one dimension.")
    if st.button("Get data", type="primary", icon=":material/download:", width="stretch",
                 disabled=not valid, key="get_data"):
        return {
            "start": start, "end": end, "dimensions": list(dimensions),
            "search_type": SEARCH_TYPES[search_type_label], "search_type_label": search_type_label,
            "filters": filters, "filter_lists": filter_lists,
            "row_limit": int(row_limit) if row_limit else None, "fresh": fresh,
        }
    return None


FETCH_WORKERS = 5  # parallel day downloads; well below the Search Console per-site quota


def run_fetch(service, site: str, req: dict, service_factory=None) -> None:
    clear_data()
    progress = st.progress(0.0, text="Downloading data…")
    prev_start, prev_end = api.previous_range(req["start"], req["end"])
    try:
        df = api.fetch_rows(
            service, site, req["start"], req["end"], req["dimensions"], req["search_type"],
            req["filters"], req["filter_lists"], row_limit=req["row_limit"], fresh_data=req["fresh"],
            on_progress=lambda frac, text: progress.progress(frac, text=f"Downloading… {text}"),
            service_factory=service_factory, workers=FETCH_WORKERS,
        )
        totals = api.fetch_property_totals(
            service, site, req["start"], req["end"], req["search_type"],
            req["filters"], req["filter_lists"], fresh_data=req["fresh"],
        )
    except HttpError as err:
        progress.empty()
        st.error(api.http_error_message(err), icon=":material/error:")
        return
    try:
        prev_totals = api.fetch_property_totals(
            service, site, prev_start, prev_end, req["search_type"],
            req["filters"], req["filter_lists"], fresh_data=req["fresh"],
        )
    except HttpError:
        prev_totals = None  # only used for the optional comparison
    progress.empty()
    if df.empty:
        st.warning("Search Console returned no data for these settings.", icon=":material/warning:")
        return
    st.session_state.df = df
    st.session_state.totals_df = totals
    st.session_state.prev_totals_df = prev_totals
    st.session_state.meta = {**req, "site": site, "rows": len(df), "columns": list(df.columns),
                             "prev_start": prev_start, "prev_end": prev_end}


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
def kpi_row(values: dict, spark: pd.DataFrame | None = None, deltas: dict | None = None,
            helps: dict | None = None) -> None:
    """Clicks, impressions, CTR and position cards."""
    specs: list[tuple[str, str, Literal["normal", "inverse"]]] = [
             ("Clicks", "%,d", "normal"), ("Impressions", "%,d", "normal"),
             ("CTR", "percent", "normal"), ("Position", "%.1f", "inverse")]
    with st.grid(4, gap="small", min_column_width=180):
        for name, fmt, color in specs:
            label = "Average position" if name == "Position" else name
            value, delta = values.get(name), (deltas or {}).get(name)
            value = None if isinstance(value, float) and math.isnan(value) else value
            delta = None if isinstance(delta, float) and math.isnan(delta) else delta
            st.metric(
                label, value, delta=delta, delta_color=color, format=fmt,
                border=True, height="stretch", help=(helps or {}).get(name),
                chart_data=None if spark is None else spark[name].fillna(0).tolist(),
                delta_description=(deltas or {}).get("_description"),
            )


BREAKDOWN_DIMENSIONS = {"Device": "Device", "Country": "Country", "BrandedClassification": "Branded"}


def render_overview(df: pd.DataFrame, totals: pd.DataFrame | None,
                    prev_totals: pd.DataFrame | None, meta: dict) -> None:
    dims = [c for c in df.columns if c not in ga.METRICS and c != "Date"]
    pos_lo, pos_hi = math.floor(df["Position"].min()), math.ceil(df["Position"].max())
    pos_hi = max(pos_hi, pos_lo + 1)

    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader("Performance overview", anchor=False)
        with st.popover("Filter rows", icon=":material/tune:"):
            dimension = st.selectbox("Dimension", dims, key="ov_dim") if dims else None
            pattern = st.text_input("Matches (regex, case-insensitive)", key="ov_pattern",
                                    placeholder="e.g. ^brand|/blog/") if dims else ""
            exclude = st.toggle("Exclude matches", key="ov_exclude") if dims else False
            position_range = st.slider("Position", pos_lo, pos_hi, (pos_lo, pos_hi), key="ov_pos")
            ctr_range = st.slider("CTR (%)", 0, 100, (0, 100), key="ov_ctr")

    active = bool(pattern) or position_range != (pos_lo, pos_hi) or ctr_range != (0, 100)
    try:
        rows = ga.filter_rows(
            df, dimension=dimension, pattern=pattern or None, exclude=exclude,
            position_range=position_range if position_range != (pos_lo, pos_hi) else None,
            ctr_range=(ctr_range[0] / 100, ctr_range[1] / 100) if ctr_range != (0, 100) else None,
        )
    except re.error as exc:
        st.error(f"Invalid regex: {exc}", icon=":material/error:")
        rows = df

    use_totals = totals is not None and not totals.empty and not active
    if use_totals:
        values = ga.summarize(totals)
        daily = totals.sort_values("Date").reset_index(drop=True)
    else:
        values = ga.summarize(rows)
        daily = ga.daily_series(rows) if "Date" in rows.columns and not rows.empty else None

    # The previous period exists only as property totals, so it can't be
    # compared with filtered rows.
    prev_available = use_totals and prev_totals is not None and not prev_totals.empty
    compare_prev = prev_available and bool(st.session_state.get("ov_prev"))

    source = ("Property totals, same as the Search Console chart (anonymized queries included)."
              if use_totals else "Sum of the table rows.")
    deltas = None
    if compare_prev and prev_totals is not None:
        prev_values = ga.summarize(prev_totals)
        deltas = {m: values[m] - prev_values[m] for m in ga.METRICS}
        deltas["_description"] = "vs previous period"
    kpi_row(values, spark=daily, deltas=deltas, helps={k: source for k in ga.METRICS})

    if use_totals:
        row_clicks = float(df["Clicks"].sum())
        hidden = max(values["Clicks"] - row_clicks, 0)
        share = hidden / values["Clicks"] if values["Clicks"] else 0
        st.caption(
            f"Clicks in table rows: **{fmt_int(row_clicks)}** · not attributed to any row "
            f"(anonymized queries, API row limits): **{fmt_int(hidden)} ({share:.1%})**"
        )
    elif active:
        st.caption(f":material/filter_alt: Filters active: {len(rows):,} of {len(df):,} rows. "
                   "Totals are the sum of the filtered rows.")

    with st.container(border=True):
        if daily is not None and not daily.empty:
            overview_chart(daily, prev_totals if compare_prev else None, prev_available, meta)
        else:
            st.caption("Add the Date dimension to see the trend chart.")

    breakdowns = [d for d in BREAKDOWN_DIMENSIONS if d in rows.columns]
    if breakdowns and not rows.empty:
        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown("**Clicks by**")
                dim = st.segmented_control(
                    "Breakdown", breakdowns, default=breakdowns[0], required=True, key="ov_breakdown",
                    format_func=lambda d: BREAKDOWN_DIMENSIONS[d], label_visibility="collapsed",
                ) or breakdowns[0]
            data = ga.aggregate(rows, dim).sort_values("Clicks", ascending=False)
            st.caption("Sum of the table rows (anonymized queries are not included)."
                       + (" Top 12 shown." if len(data) > 12 else ""))
            bar_breakdown(data, dim, alt=f"Clicks by {BREAKDOWN_DIMENSIONS[dim].lower()}")

    show_table(rows, alt="Search Console performance rows", height=420)


def overview_chart(daily: pd.DataFrame, prev_totals: pd.DataFrame | None, prev_available: bool,
                   meta: dict) -> None:
    with st.container(horizontal=True, vertical_alignment="center"):
        granularity = st.segmented_control(
            "Granularity", list(ga.GRANULARITIES), default="Daily", required=True, key="ov_freq",
            label_visibility="collapsed",
        ) or "Daily"
        st.toggle(
            "Compare to previous period", key="ov_prev", disabled=not prev_available,
            help=(f"Dashed lines: {meta['prev_start']} → {meta['prev_end']}, the same number of days "
                  "right before, aligned day by day. KPIs show the change." if prev_available else
                  "Available with property totals only: clear the row filters."),
        )
        moving_avg = st.toggle("7-day average", key="ov_ma", disabled=granularity != "Daily",
                               help="Smooths out the weekday / weekend cycle. Daily view only.")
    freq = ga.GRANULARITIES[granularity]
    n_days = (meta["end"] - meta["start"]).days + 1
    prev = None
    if prev_totals is not None and not prev_totals.empty:
        prev = ga.shift_dates(prev_totals, n_days)
        prev = ga.resample(prev, freq) if freq != "D" else prev
    chart = ga.resample(daily, freq) if freq != "D" else daily

    split = st.session_state.get("_split_date") if st.session_state.get("_compare_mode") == DATE_SPLIT else None
    mark = None
    if split is not None and meta["start"] < split <= meta["end"]:
        mark = ga.period_start(pd.Series([split]), freq).iloc[0]

    unit = {"W": "week", "M": "month"}.get(freq)
    trend_chart(chart, alt=f"{granularity} clicks, impressions, CTR and average position", prev=prev,
                moving_avg=bool(moving_avg) and freq == "D", mark_date=mark)
    notes = []
    if unit and "Complete" in chart.columns:
        if not (chart["Complete"].iloc[0] and chart["Complete"].iloc[-1]):
            notes.append(f"The first or last {unit} is partial (fewer days of data), so it looks lower.")
    if prev is not None:
        prev_days = prev_totals["Date"].nunique() if prev_totals is not None else 0
        notes.append(f"Dashed lines: previous period {meta['prev_start']} → {meta['prev_end']}"
                     + (f" (only {prev_days} of {n_days} days available)." if prev_days < n_days else "."))
    if mark:
        notes.append(f"Vertical line: comparison split date {split} (set in Queries or Pages).")
    if notes:
        st.caption(" ".join(notes))


HALVES = "First half vs second half"
DATE_SPLIT = "Before vs after a date"


def comparison_settings(df: pd.DataFrame) -> date | None:
    """How Traffic changes and Position changes split the data in two periods.

    Returns the split date, or None for two equal halves. The choice is kept
    in "_compare_mode"/"_split_date" so it survives switching sections (and
    marks the overview chart).
    """
    if "Date" not in df.columns:
        return None
    dates = pd.to_datetime(df["Date"]).dt.date
    start, end = dates.min(), dates.max()
    if (end - start).days < 1:
        return None
    lo, hi = start + timedelta(days=1), end
    state = st.session_state
    if state.get("_compare_mode") not in (HALVES, DATE_SPLIT):
        state._compare_mode = HALVES
    if not isinstance(state.get("_split_date"), date) or not lo <= state._split_date <= hi:
        state._split_date = start + (end - start) / 2 + timedelta(days=1)
    # Widgets read their value from the mirrors every run, so the choice
    # survives sections where these widgets are not shown.
    state.compare_mode = state._compare_mode
    state.split_date = state._split_date

    mode = state._compare_mode
    label = ("Compare: first vs second half" if mode == HALVES
             else f"Compare: before vs after {state._split_date}")
    with st.popover(label, icon=":material/compare_arrows:"):
        st.caption("Used by **Traffic changes** and **Position changes**.")
        st.segmented_control("Periods", [HALVES, DATE_SPLIT], required=True, key="compare_mode",
                             on_change=_sync_mirror, args=("compare_mode",))
        if mode == DATE_SPLIT:
            st.date_input(
                "Period B starts on", min_value=lo, max_value=hi, key="split_date",
                on_change=_sync_mirror, args=("split_date",),
                help="For example a Google core update, a migration or a release. Period A is the "
                     "same number of days right before, so the two periods stay comparable.",
            )
    return state._split_date if mode == DATE_SPLIT else None


def _sync_mirror(widget: str) -> None:
    value = st.session_state.get(widget)
    if value is not None:
        st.session_state[f"_{widget}"] = value


def periods_caption(p: ga.Periods, split: date | None) -> str:
    text = (f"**Period A** {p.first_start} → {p.first_end} vs **period B** {p.second_start} → "
            f"{p.second_end} ({p.days} days each).")
    if split is not None:
        text += " The window is as long as the data allows on both sides of the date."
    elif p.skipped_day:
        text += f" {p.skipped_day} is left out so both periods have the same length."
    return text + " Totals are the sum of the table rows."


def render_period_changes(df: pd.DataFrame, key: str, noun: str, split: date | None) -> None:
    """Period A vs period B with loss analysis (shared by queries and pages)."""
    result = memo(f"compare_{key}", ga.compare_periods, key, split)
    if result is None:
        st.info(f"Needs the Date and {key} dimensions and at least 2 days of data.",
                icon=":material/info:")
        return
    perf, summary = result
    p = summary["periods"]
    st.caption(periods_caption(p, split))
    daily = memo("daily_rows", ga.daily_series)
    with st.container(border=True):
        trend_chart(daily, alt="Daily clicks and impressions with period A and period B shaded",
                    periods=p, height=260)
    a, b = summary["A"], summary["B"]
    deltas = {m: b[m] - a[m] for m in ga.METRICS}
    deltas["_description"] = "vs period A"
    kpi_row(b, deltas=deltas)

    counts = summary["counts"]
    st.markdown(
        f":green-badge[:material/trending_up: {counts['Gained']:,} gained "
        f"+{fmt_int(summary['gained_clicks'])} clicks] "
        f":red-badge[:material/trending_down: {counts['Lost']:,} lost "
        f"−{fmt_int(summary['lost_clicks'])} clicks] "
        f":gray-badge[{counts['No change']:,} unchanged]"
    )

    with st.container(border=True):
        st.markdown(f"**What explains the lost clicks**")
        share = st.slider(
            "Share of lost clicks to explain", 10, 100, 80, step=5, format="%d%%",
            key=f"loss_share_{key}",
            help=f"Smallest set of {noun} that together account for this share of all clicks lost "
                 "between period A and B, largest losses first.",
        )
        lost, selected = ga.loss_contributors(perf, share / 100)
        if lost.empty:
            st.success(f"No {noun} lost clicks between the two periods.", icon=":material/check_circle:")
        else:
            explained = selected["Share_of_Loss"].sum()
            st.markdown(
                f"**{len(selected):,}** of {len(lost):,} {noun} that lost clicks explain "
                f"**{explained:.0%}** of the {fmt_int(summary['lost_clicks'])} clicks lost."
            )
            cols = [key, "Clicks_A", "Clicks_B", "Clicks_Change", "Share_of_Loss", "Cumulative_Share",
                    "Impressions_Change", "Position_A", "Position_B", "Position_Change"]
            show_table(selected[cols], alt=f"{noun.capitalize()} that explain most of the lost clicks",
                       details=(key, f"loss_{key}"))

    with st.container(border=True):
        st.markdown(f"**Biggest click changes** · top 10 {noun} by clicks lost and gained")
        st.caption("Change in clicks between period A and period B (B − A). "
                   "Red bars lost clicks, green bars gained clicks.")
        movers_chart(perf, key, noun)

    cols = [key, "Clicks_A", "Clicks_B", "Clicks_Change", "Clicks_Change_Pct",
            "Impressions_A", "Impressions_B", "Impressions_Change",
            "CTR_A", "CTR_B", "Position_A", "Position_B", "Position_Change"]
    lost_tab, gained_tab, same_tab = st.tabs([
        f":material/trending_down: Lost ({counts['Lost']:,})",
        f":material/trending_up: Gained ({counts['Gained']:,})",
        f":material/trending_flat: No change ({counts['No change']:,})",
    ])
    with lost_tab:
        show_table(perf[perf["Status"] == "Lost"][cols], alt=f"{noun.capitalize()} that lost clicks",
                   details=(key, f"lost_{key}"))
    with gained_tab:
        show_table(perf[perf["Status"] == "Gained"].sort_values("Clicks_Change", ascending=False)[cols],
                   alt=f"{noun.capitalize()} that gained clicks", details=(key, f"gained_{key}"))
    with same_tab:
        show_table(perf[perf["Status"] == "No change"].sort_values("Impressions_B", ascending=False)[cols],
                   alt=f"{noun.capitalize()} with unchanged clicks", details=(key, f"same_{key}"))


def render_position_changes(df: pd.DataFrame, key: str, noun: str, split: date | None) -> None:
    result = memo(f"compare_{key}", ga.compare_periods, key, split)
    if result is None:
        st.info(f"Needs the Date and {key} dimensions and at least 2 days of data.",
                icon=":material/info:")
        return
    perf, summary = result
    st.caption(periods_caption(summary["periods"], split))
    with st.container(horizontal=True, vertical_alignment="bottom"):
        tolerance = st.number_input("Ignore moves smaller than", 0.0, 10.0, 0.1, step=0.1,
                                    format="%.1f", key=f"pos_tol_{key}", width=220)
        min_imp = st.number_input("Min. impressions in both periods", 0, 100000, 10, step=10,
                                  key=f"pos_min_imp_{key}", width=240)
    res = ga.position_changes(perf, tolerance=tolerance, min_impressions=min_imp)
    with st.grid(4, gap="small", min_column_width=160):
        st.metric("Average position change", res["avg_change"], format="%+.2f", border=True,
                  height="stretch", help="Weighted by period B impressions. Negative is better.")
        st.metric("Improved", len(res["improved"]), border=True, height="stretch")
        st.metric("Worsened", len(res["worsened"]), border=True, height="stretch")
        st.metric("New / dropped", f"{len(res['new']):,} / {len(res['dropped']):,}", border=True,
                  height="stretch", help=f"{noun.capitalize()} with impressions only in period B / only in period A.")

    cols = [key, "Position_A", "Position_B", "Position_Change", "Clicks_A", "Clicks_B",
            "Impressions_A", "Impressions_B"]
    tabs = st.tabs([
        f":material/arrow_upward: Improved ({len(res['improved']):,})",
        f":material/arrow_downward: Worsened ({len(res['worsened']):,})",
        f":material/drag_handle: Stable ({len(res['stable']):,})",
        f":material/fiber_new: New ({len(res['new']):,})",
        f":material/block: Dropped out ({len(res['dropped']):,})",
    ])
    for tab, name in zip(tabs, ["improved", "worsened", "stable", "new", "dropped"]):
        with tab:
            show_table(res[name][cols], alt=f"{noun.capitalize()} with {name} position",
                       details=(key, f"pos_{name}_{key}"))


_BUCKET_COLORS = {"1–3": "#188038", "4–10": "#4285F4", "11–20": "#F9AB00", "21+": "#BDC1C6"}


def position_distribution_chart(df: pd.DataFrame) -> None:
    if "Date" not in df.columns:
        return
    span = (pd.to_datetime(df["Date"]).max() - pd.to_datetime(df["Date"]).min()).days + 1
    freq, unit = ("W", "week") if span >= 21 else ("D", "day")
    dist = memo("position_distribution", ga.position_distribution, freq)
    if dist.empty:
        return
    with st.container(border=True):
        st.markdown(f"**Queries by position range** · per {unit}")
        st.caption(f"Each query counts once per {unit}, in the range of its average position. "
                   + ("Weeks with fewer than 7 days of data are left out. " if freq == "W" else "")
                   + "Growth in the green and blue bands means more queries on page one.")
        st.echarts_chart(
            {
                "dataset": {"source": dist},
                "legend": {},
                "tooltip": {"trigger": "axis", "valueFormatter": "%,d"},
                "grid": {"left": 16, "right": 16, "top": 40, "bottom": 30, "containLabel": True},
                "xAxis": {"type": "category", "boundaryGap": False},
                "yAxis": {"type": "value", "name": "Queries", "axisLabel": {"formatter": "compact"}},
                "series": [
                    {"type": "line", "name": f"Position {b}", "stack": "queries", "areaStyle": {},
                     "showSymbol": False, "color": color, "encode": {"x": "Date", "y": b}}
                    for b, color in _BUCKET_COLORS.items()
                ],
            },
            height=320,
            alt=f"Number of queries in positions 1-3, 4-10, 11-20 and 21+ per {unit}",
        )


def render_queries(df: pd.DataFrame) -> None:
    if "Query" not in df.columns:
        st.info("Add the Query dimension and get the data again to see query reports.", icon=":material/info:")
        return
    split = comparison_settings(df)
    perf_tab, changes_tab, pos_tab, cannib_tab = st.tabs([
        ":material/bubble_chart: Performance", ":material/swap_vert: Traffic changes",
        ":material/leaderboard: Position changes", ":material/call_split: Cannibalization",
    ])
    with perf_tab:
        queries = memo("agg_Query", ga.aggregate, "Query").sort_values("Clicks", ascending=False)
        s = ga.summarize(df)
        with st.grid(3, gap="small", min_column_width=160):
            st.metric("Queries", len(queries), format="%,d", border=True)
            st.metric("CTR", s["CTR"], format="percent", border=True)
            st.metric("Average position", s["Position"], format="%.1f", border=True)
        top = queries.nlargest(500, ["Clicks", "Impressions"])
        data = pd.DataFrame({
            "CTR %": (top["CTR"] * 100).round(2), "Position": top["Position"].round(1),
            "Clicks": top["Clicks"], "Impressions": top["Impressions"], "Query": top["Query"],
        })
        with st.container(border=True):
            st.markdown("**CTR vs position** · top 500 queries by clicks, bubble size = clicks")
            st.caption(f"Dashed lines: site CTR ({s['CTR']:.2%}) and position 10 (end of page one). "
                       "Bottom-left: ranking on page one but rarely clicked, check title and snippet.")
            st.echarts_chart(
                {
                    "dataset": {"source": data},
                    "tooltip": {"trigger": "item"},
                    "grid": {"left": 16, "right": 24, "top": 30, "bottom": 30, "containLabel": True},
                    "xAxis": {"type": "value", "name": "CTR %", "nameLocation": "middle", "nameGap": 28},
                    "yAxis": {"type": "value", "name": "Position", "inverse": True, "min": 1},
                    "visualMap": {"show": False, "dimension": 2, "min": 0,
                                  "max": float(max(data["Clicks"].max(), 1)),
                                  "inRange": {"symbolSize": [6, 42]}},
                    "series": [{
                        "type": "scatter", "itemStyle": {"opacity": 0.7},
                        "encode": {"x": "CTR %", "y": "Position",
                                   "tooltip": ["Query", "Clicks", "Impressions", "CTR %", "Position"]},
                        "markLine": {
                            "silent": True, "symbol": "none", "label": {"formatter": "{b}"},
                            "lineStyle": {"type": "dashed", "color": "#5F6368"},
                            "data": [{"name": "Site CTR", "xAxis": round(s["CTR"] * 100, 2)},
                                     {"name": "Position 10", "yAxis": 10}],
                        },
                    }],
                },
                height=460,
                alt="CTR versus average position for the top queries, bubble size is clicks",
            )
        position_distribution_chart(df)
        show_table(queries, alt="All queries with clicks, impressions, CTR and position", height=420,
                   details=("Query", "queries"))
    with changes_tab:
        render_period_changes(df, "Query", "queries", split)
    with pos_tab:
        render_position_changes(df, "Query", "queries", split)
    with cannib_tab:
        if "Page" not in df.columns:
            st.info("Add the Page dimension to find queries that rank with more than one URL.",
                    icon=":material/info:")
            return
        min_imp = st.number_input(
            "Count a URL only with at least this many impressions", 0, 100000, 10, step=10,
            key="cannib_min_imp", help="Filters out URLs that appeared once or twice for the query.",
        )
        summary, detail = memo("cannibalization", ga.cannibalization, int(min_imp))
        st.metric("Queries ranking with more than one URL", len(summary), format="%,d", border=True,
                  width="content")
        st.caption("Select a query to see its URLs.")
        event = show_table(summary, alt="Queries with more than one ranking URL", height=360,
                           on_select="rerun", selection_mode="single-row", key="cannib_table")
        if event.selection.rows:
            query_selected = summary.iloc[event.selection.rows[0]]["Query"]
            st.markdown(f"**URLs ranking for** `{query_selected}`")
            show_table(detail[detail["Query"] == query_selected].drop(columns="Query"),
                       alt="URLs ranking for the selected query")


def render_pages(df: pd.DataFrame) -> None:
    if "Page" not in df.columns:
        st.info("Add the Page dimension and get the data again to see page reports.", icon=":material/info:")
        return
    split = comparison_settings(df)
    all_tab, best_tab, opp_tab, changes_tab, pos_tab = st.tabs([
        ":material/list: All pages", ":material/star: Best pages", ":material/lightbulb: Opportunities",
        ":material/swap_vert: Traffic changes", ":material/leaderboard: Position changes",
    ])
    pages, best = memo("best_pages", ga.best_pages)
    site = ga.summarize(df)
    with all_tab:
        with st.grid(4, gap="small", min_column_width=160):
            st.metric("Pages", len(pages), format="%,d", border=True)
            st.metric("Pages with clicks", int((pages["Clicks"] > 0).sum()), format="%,d", border=True)
            st.metric("CTR", site["CTR"], format="percent", border=True)
            st.metric("Average position", site["Position"], format="%.1f", border=True)
        top = pages.head(15).sort_values("Clicks")
        with st.container(border=True):
            st.markdown("**Top 15 pages by clicks**")
            st.echarts_chart(
                {
                    "dataset": {"source": pd.DataFrame({"Page": top["Page"].map(short_label),
                                                        "Clicks": top["Clicks"]})},
                    "tooltip": {"trigger": "axis", "valueFormatter": "%,d"},
                    "grid": {"left": 8, "right": 24, "top": 10, "bottom": 10, "containLabel": True},
                    "xAxis": {"type": "value"},
                    "yAxis": {"type": "category", "axisLabel": {"width": 320, "overflow": "truncate"}},
                    "series": [{"type": "bar", "encode": {"y": "Page", "x": "Clicks"}, "color": "#4285F4"}],
                },
                height=60 + 24 * len(top),
                alt="Pages with the most clicks",
            )
        show_table(pages, alt="All pages with clicks, impressions, CTR, position and number of queries",
                   height=480, details=("Page", "pages"))
    with best_tab:
        st.caption("Pages with CTR above the site average, more clicks and impressions than the "
                   "average page, and an average position in the top 10.")
        show_table(best, alt="Best performing pages", details=("Page", "best"))
    with opp_tab:
        lo, hi = st.slider("Average position", 1, 50, (4, 20), key="opp_pages_pos",
                           help="Pages just outside the top results are usually the easiest to improve.")
        opp = ga.opportunity_pages(pages, site["CTR"], (lo, hi))
        st.caption(
            f"Pages ranking {lo}–{hi} with at least as many impressions as the median page and a CTR below the "
            f"site's ({site['CTR']:.2%}). **Potential clicks** = extra clicks at the site CTR: improve "
            "title and meta description, or the ranking."
        )
        show_table(opp, alt="Pages with many impressions and a low CTR", details=("Page", "opp"))
    with changes_tab:
        render_period_changes(df, "Page", "pages", split)
    with pos_tab:
        render_position_changes(df, "Page", "pages", split)


def render_page_optimization(df: pd.DataFrame) -> None:
    if "Page" not in df.columns or "Query" not in df.columns:
        st.info("Needs the Page and Query dimensions.", icon=":material/info:")
        return
    pages = memo("best_pages", ga.best_pages)[0]
    with st.container(horizontal=True, vertical_alignment="bottom"):
        page = st.selectbox("Page (sorted by clicks)", pages["Page"], key="opt_page")
        analyze = st.button("Analyze page", icon=":material/rocket_launch:", type="primary", key="opt_analyze")
    cache = st.session_state.page_cache
    if analyze:
        with st.spinner("Downloading the page…"):
            html, error = api.fetch_page_html(page)
        if error or html is None:
            st.error(error or "Empty response.", icon=":material/error:")
            return
        cache[page] = {"data": ga.parse_page_html(html), "topics": None}
    entry = cache.get(page)
    if entry is None:
        st.caption("Click **Analyze page** to check which of its queries appear in the title, "
                   "headings and body.")
        return

    page_data = entry["data"]
    for warning in page_data["warnings"]:
        st.warning(warning, icon=":material/warning:")
    queries = ga.aggregate(df[df["Page"] == page], "Query")
    presence = ga.keyword_presence(page_data, queries)
    opportunities = ga.opportunity_queries(presence)

    with st.grid(3, gap="small", min_column_width=160):
        st.metric("Queries", len(presence), format="%,d", border=True)
        st.metric("Used on the page", presence["Covered"].mean() if len(presence) else 0,
                  format="percent", border=True, help="Share of queries found verbatim in any field.")
        st.metric("Opportunities", len(opportunities), format="%,d", border=True,
                  help="Above-average impressions, position 1-20, not used anywhere on the page.")

    view = st.segmented_control(
        "View", ["Opportunities", "Coverage by field", "Topics"], default="Opportunities",
        required=True, key="opt_view", label_visibility="collapsed",
    )
    if view == "Opportunities":
        if opportunities.empty:
            st.success("No uncovered high-impression queries for this page.", icon=":material/check_circle:")
        else:
            show_table(opportunities, alt="Queries to prioritize in the page content")
    elif view == "Coverage by field":
        cfg = column_config(presence)
        cfg.update({f: st.column_config.CheckboxColumn(f) for f in [*ga.PAGE_FIELDS, "Covered"]})
        st.dataframe(presence, column_config=cfg, hide_index=True, height=480,
                     alt="Where each query appears on the page")
    else:
        if entry["topics"] is None:
            with st.spinner("Clustering topics…"):
                clustered = ga.cluster_queries(queries)
                entry["topics"] = ga.topic_summary(clustered, page_data) if clustered is not None else ()
        if not entry["topics"]:
            st.info("At least 3 distinct queries are needed to find topics.", icon=":material/info:")
            return
        topics, members = entry["topics"]
        st.caption("Queries grouped by shared words (TF-IDF + k-means). Select a topic to see its queries.")
        event = show_table(topics.drop(columns="Cluster"), alt="Topics of the page with clicks and coverage",
                           on_select="rerun", selection_mode="single-row", key="topics_table")
        if event.selection.rows:
            cluster = topics.iloc[event.selection.rows[0]]["Cluster"]
            sel = members[members["Cluster"] == cluster].drop(columns="Cluster")
            show_table(sel.sort_values("Impressions", ascending=False), alt="Queries in the selected topic")


STOP_WORDS = {
    "English": ["and", "but", "is", "the", "to", "in", "for", "on", "with", "as", "by", "at", "from", "of", "a", "an"],
    "Italian": ["a", "adesso", "ai", "al", "alla", "allo", "che", "con", "da", "dal", "dei", "del", "della",
                "di", "e", "gli", "il", "in", "la", "le", "lo", "per", "su", "tra", "un", "una", "uno"],
}


def render_grouper(df: pd.DataFrame) -> None:
    if "Query" not in df.columns:
        st.info("Needs the Query dimension.", icon=":material/info:")
        return
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        language = c1.segmented_control("Stop words", list(STOP_WORDS), default="English",
                                        required=True, key="grp_lang")
        min_group_size = c2.slider("Minimum queries per group", 1, 50, 2, key="grp_min")
        ngram_size = c3.slider("Words per group name", 1, 5, 2, key="grp_ngram")
        with st.expander("Customize stop words", icon=":material/edit:"):
            custom = st.text_area("One per line", "\n".join(STOP_WORDS[language]), key=f"grp_stop_{language}")
        stop_words = [w.strip() for w in custom.splitlines() if w.strip()]
        if st.button("Group queries", type="primary", icon=":material/category:", key="grp_run"):
            queries = memo("agg_Query", ga.aggregate, "Query")
            with st.spinner("Grouping…"):
                st.session_state.groups = ga.group_queries(queries, stop_words, min_group_size, ngram_size)

    if st.session_state.groups is None:
        return
    summary, members = st.session_state.groups
    if summary.empty:
        st.info("No groups found. Try fewer words per group name or a smaller minimum group size.",
                icon=":material/info:")
        return
    st.caption(f"{len(summary):,} groups. Select a group to see its queries. A query can belong to "
               "more than one group, so group totals overlap.")
    event = show_table(summary, alt="Query groups with total clicks and impressions", height=420,
                       on_select="rerun", selection_mode="single-row", key="groups_table")
    if event.selection.rows:
        group = summary.iloc[event.selection.rows[0]]["Group"]
        sel = members[members["Group"] == group].drop(columns="Group").sort_values("Clicks", ascending=False)
        st.markdown(f"**Queries in** `{group}`")
        show_table(sel, alt="Queries in the selected group")


def _detail_body(dim: str, value: str) -> None:
    df = st.session_state.df
    if df is None or dim not in df.columns:
        st.info("The data changed, close this panel.", icon=":material/info:")
        return
    rows = df[df[dim] == value]
    st.markdown(f"[{value}]({value})" if dim == "Page" else f"### {value}")
    daily = ga.daily_series(rows) if "Date" in rows.columns and not rows.empty else None
    kpi_row(ga.summarize(rows), spark=daily,
            helps={m: "Sum of the table rows for this " + dim.lower() for m in ga.METRICS})
    if daily is not None and len(daily) > 1:
        with st.container(border=True):
            trend_chart(daily, alt=f"Daily clicks, impressions, CTR and position for this {dim.lower()}",
                        height=300)
    other = "Page" if dim == "Query" else "Query"
    if other in rows.columns:
        related = ga.aggregate(rows, other).sort_values("Clicks", ascending=False)
        st.markdown(f"**{'Pages ranking for this query' if other == 'Page' else 'Queries of this page'}** "
                    f"({len(related):,})")
        show_table(related, alt=f"{other}s related to the selected {dim.lower()}", height=360)
    for extra in ("Device", "Country"):
        if extra in rows.columns:
            st.markdown(f"**By {extra.lower()}**")
            show_table(ga.aggregate(rows, extra).sort_values("Clicks", ascending=False),
                       alt=f"Performance of the selected {dim.lower()} by {extra.lower()}")


def open_detail(dim: str, value: str) -> None:
    icon = ":material/search:" if dim == "Query" else ":material/description:"
    st.dialog(f"{dim} details", width="large", position="right", icon=icon)(_detail_body)(dim, value)


def render_performance(service, site: str, request: dict | None) -> None:
    if request:
        run_fetch(service, site, request, service_factory=lambda: api.build_service(credentials))

    df = st.session_state.df
    meta = st.session_state.meta
    with st.container(horizontal=True, vertical_alignment="center"):
        st.title("Performance", icon=":material/query_stats:")
        if df is not None:
            st.download_button(
                "Download CSV", data=lambda: to_zip(df), file_name="gsc_data.zip",
                mime="application/zip", icon=":material/download:", key="download_zip",
            )
    if df is None or meta is None:
        st.info("Choose the settings in the sidebar and click **Get data**.", icon=":material/arrow_back:")
        return

    filters = [f"{d} {f['operator']} “{f['filter_value']}”" for d, f in meta["filters"].items()]
    filters += [f"{d}: {', '.join(v)}" for d, v in meta["filter_lists"].items()]
    st.caption(
        f"{meta['site']} · {meta['search_type_label']} · {meta['start']} → {meta['end']} · "
        f"{', '.join(meta['dimensions'])} · {meta['rows']:,} rows"
        + (" · final data only" if not meta["fresh"] else "")
    )
    if filters:
        st.warning(
            "Data downloaded with filters, so totals are lower than the unfiltered Search Console "
            "chart: " + " · ".join(f"**{f}**" for f in filters),
            icon=":material/filter_alt:",
        )
    section = st.segmented_control(
        "Report", list(SECTIONS), default="Overview", required=True, key="section",
        format_func=lambda s: f"{SECTIONS[s]} {s}", label_visibility="collapsed",
    )
    if section == "Overview":
        render_overview(df, st.session_state.totals_df, st.session_state.prev_totals_df, meta)
    elif section == "Queries":
        render_queries(df)
    elif section == "Pages":
        render_pages(df)
    elif section == "Page optimization":
        render_page_optimization(df)
    else:
        render_grouper(df)

    detail = st.session_state.pop("detail_request", None)
    if detail is not None:
        open_detail(*detail)


def render_url_inspection(service, site: str) -> None:
    st.title("URL inspection", icon=":material/manage_search:")
    st.caption(f"Property: {site} · Google allows about 2,000 inspections per day per property.")
    text = st.text_area("URLs to inspect, one per line", height=200, key="urls_to_inspect")
    urls = list(dict.fromkeys(u.strip() for u in text.splitlines() if u.strip()))
    if st.button(f"Inspect {len(urls):,} URLs" if urls else "Inspect URLs", type="primary",
                 icon=":material/search:", disabled=not urls, key="inspect_run"):
        progress = st.progress(0.0, text="Inspecting…")
        results = []
        for i, url in enumerate(urls):
            results.append(api.inspect_url(service, site, url))
            progress.progress((i + 1) / len(urls), text=f"Inspected {i + 1:,} of {len(urls):,}")
        progress.empty()
        st.session_state.inspection_results = pd.DataFrame(results)

    results = st.session_state.inspection_results
    if results is not None:
        with st.container(horizontal=True, vertical_alignment="center"):
            if "Verdict" in results.columns:
                for verdict, count in results["Verdict"].value_counts().items():
                    if verdict == "PASS":
                        st.badge(f"{verdict}: {count}", color="green")
                    elif verdict == "FAIL":
                        st.badge(f"{verdict}: {count}", color="red")
                    else:
                        st.badge(f"{verdict or 'ERROR'}: {count}", color="gray")
            st.download_button("Download CSV", results.to_csv(index=False), file_name="inspection_results.csv",
                               mime="text/csv", icon=":material/download:", key="inspect_download")
        st.dataframe(results, hide_index=True, column_config={"URL": st.column_config.LinkColumn("URL")},
                     alt="URL inspection results")


def render_indexing_api() -> None:
    st.title("Indexing API", icon=":material/send:")
    with st.expander("How to set up the Indexing API", icon=":material/help:"):
        st.markdown(
            "1. Create a project on [Google Cloud Console](https://console.cloud.google.com/).\n"
            "2. Enable the **Web Search Indexing API**.\n"
            "3. Create a **service account** and download its JSON key.\n"
            "4. Add the service account email to the Search Console property as an **owner**.\n\n"
            "Google supports the Indexing API only for pages with `JobPosting` or "
            "`BroadcastEvent` structured data."
        )
    key_file = st.file_uploader("Service account JSON key", type=["json"], key="sa_json")
    action = st.segmented_control("Action", ["Update URL", "Remove URL", "Check URL status"],
                                  default="Update URL", required=True, key="indexing_action")
    text = st.text_area("URLs, one per line", key="indexing_urls")
    urls = list(dict.fromkeys(u.strip() for u in text.splitlines() if u.strip()))
    if st.button("Run", type="primary", icon=":material/play_arrow:", disabled=not (urls and key_file),
                 key="indexing_run") and key_file is not None:
        try:
            service = api.build_indexing_service(key_file.getvalue())
        except (ValueError, KeyError) as exc:
            st.error(f"Invalid service account file: {exc}", icon=":material/error:")
            return
        results = []
        for url in urls:
            try:
                response = api.indexing_action(service, url, action)
                results.append({"URL": url, "Result": "OK", "Response": json.dumps(response)})
            except HttpError as err:
                results.append({"URL": url, "Result": api.http_error_message(err), "Response": ""})
        st.session_state.indexing_results = pd.DataFrame(results)
    if st.session_state.indexing_results is not None:
        st.dataframe(st.session_state.indexing_results, hide_index=True, alt="Indexing API results")


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------
credentials = authorize_app()
service = api.build_service(credentials)

if st.session_state.sites is None:
    try:
        st.session_state.sites = api.list_sites(service)
    except HttpError as err:
        st.error(f"Could not list your Search Console properties. {api.http_error_message(err)}",
                 icon=":material/error:")
        st.stop()

with st.sidebar:
    st.markdown("### :material/query_stats: GSC InsightHub")
    if not st.session_state.sites:
        st.warning("No Search Console properties found for this Google account.", icon=":material/warning:")
        st.stop()
    site = st.selectbox("Property", st.session_state.sites, key="site", on_change=clear_data)
    tool = st.segmented_control(
        "Tool", ["Performance", "URL inspection", "Indexing API"], default="Performance",
        required=True, key="tool", width="stretch",
    )
    request = performance_settings() if tool == "Performance" else None
    st.caption("Made by [Cristiano Caggiula](https://www.linkedin.com/in/cristiano-caggiula/)")

if tool == "Performance":
    render_performance(service, site, request)
elif tool == "URL inspection":
    render_url_inspection(service, site)
else:
    render_indexing_api()
