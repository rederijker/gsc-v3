"""Google Search Console / Indexing API access for GSC InsightHub."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from typing import Any, Callable

import pandas as pd
import requests
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

API_ROW_LIMIT = 25000
RETRY_STATUSES = {429, 500, 502, 503, 504}

# Dimensions whose API name differs from lowercase(label)
API_DIMENSION_NAMES = {"BrandedClassification": "brandedClassification"}

# byProperty aggregation is not supported for these search types
NO_BY_PROPERTY = {"discover", "googleNews"}

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36 GSC-InsightHub"
)


def api_dimension(label: str) -> str:
    return API_DIMENSION_NAMES.get(label, label.lower())


def build_service(credentials):
    return build("searchconsole", "v1", credentials=credentials, cache_discovery=False)


def _execute(request, retries: int = 4):
    """Execute a Google API request, retrying quota and server errors."""
    for attempt in range(retries):
        try:
            return request.execute()
        except HttpError as err:
            if err.resp.status in RETRY_STATUSES and attempt < retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise


def list_sites(service) -> list[str]:
    response = _execute(service.sites().list())
    return sorted(site["siteUrl"] for site in response.get("siteEntry", []))


def build_request_body(
    start: date, end: date, dimensions: list[str], search_type: str,
    filters: dict | None = None, filter_lists: dict | None = None,
    start_row: int = 0, row_limit: int = API_ROW_LIMIT,
    aggregation_type: str = "auto", fresh_data: bool = True,
) -> dict:
    """Search Analytics request body.

    filters: {dimension label: {"operator": ..., "filter_value": ...}}
    filter_lists: {api dimension: [values]} (OR within a dimension)
    """
    body = {
        "startDate": start.strftime("%Y-%m-%d"),
        "endDate": end.strftime("%Y-%m-%d"),
        "dimensions": [api_dimension(d) for d in dimensions],
        "type": search_type,
        "startRow": start_row,
        "rowLimit": min(row_limit, API_ROW_LIMIT),
        "aggregationType": aggregation_type,
        # "all" includes fresh (not yet final) data, like the Search Console UI
        "dataState": "all" if fresh_data else "final",
    }
    groups = []
    for dimension, info in (filters or {}).items():
        if info.get("filter_value"):
            groups.append({"filters": [{
                "dimension": api_dimension(dimension),
                "operator": info["operator"],
                "expression": info["filter_value"],
            }]})
    active_lists = [
        {"dimension": dim, "expressions": values}
        for dim, values in (filter_lists or {}).items() if values
    ]
    if active_lists:
        groups.append({"groupType": "and", "filterLists": active_lists})
    if groups:
        body["dimensionFilterGroups"] = groups
    return body


def query(service, site_url: str, body: dict) -> list[dict]:
    response = _execute(service.searchanalytics().query(siteUrl=site_url, body=body))
    return response.get("rows", [])


def rows_to_dataframe(rows: list[dict], dimensions: list[str]) -> pd.DataFrame:
    records = []
    for row in rows:
        entry = dict(zip(dimensions, row["keys"]))
        entry.update({
            "Clicks": row["clicks"],
            "Impressions": row["impressions"],
            "CTR": row["ctr"],
            "Position": row["position"],
        })
        records.append(entry)
    return pd.DataFrame(records, columns=[*dimensions, "Clicks", "Impressions", "CTR", "Position"])


def fetch_rows(
    service, site_url: str, start: date, end: date, dimensions: list[str],
    search_type: str, filters: dict, filter_lists: dict,
    row_limit: int | None = None, fresh_data: bool = True,
    on_progress: Callable[[float, str], object] | None = None,
    service_factory: Callable[[], Any] | None = None, workers: int = 1,
) -> pd.DataFrame:
    """Download performance rows.

    With a row limit: one request over the whole range.
    Without: one day at a time, paging through every 25k-row block. This
    returns far more long-tail rows than a single request, because the
    API caps rows per request and per day. The day is always kept as a
    Date column so the data can be charted and compared over time.

    With service_factory and workers > 1 the days are downloaded in
    parallel, each thread with its own service from service_factory().
    """
    common: dict[str, Any] = dict(search_type=search_type, filters=filters, filter_lists=filter_lists,
                  fresh_data=fresh_data)
    if row_limit is not None:
        body = build_request_body(start, end, dimensions, row_limit=row_limit, **common)
        df = rows_to_dataframe(query(service, site_url, body), dimensions)
        if on_progress:
            on_progress(1.0, f"{len(df):,} rows")
        return df

    day_dims = dimensions if "Date" in dimensions else ["Date", *dimensions]
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]

    def fetch_day(svc, day: date) -> list[pd.DataFrame]:
        frames, start_row = [], 0
        while True:
            body = build_request_body(day, day, day_dims, start_row=start_row, **common)
            rows = query(svc, site_url, body)
            if not rows:
                break
            frames.append(rows_to_dataframe(rows, day_dims))
            start_row += len(rows)
            if len(rows) < API_ROW_LIMIT:
                break
        return frames

    by_day: dict[date, list[pd.DataFrame]] = {}
    total_rows = 0

    def done(day: date, frames: list[pd.DataFrame]) -> None:
        nonlocal total_rows
        by_day[day] = frames
        total_rows += sum(len(f) for f in frames)
        if on_progress:
            on_progress(len(by_day) / len(days), f"{len(by_day):,} of {len(days):,} days · {total_rows:,} rows")

    if service_factory is None or workers <= 1 or len(days) == 1:
        for day in days:
            done(day, fetch_day(service, day))
    else:
        # googleapiclient services (httplib2) are not thread-safe: one per thread
        local = threading.local()

        def worker(day: date) -> list[pd.DataFrame]:
            if not hasattr(local, "service"):
                local.service = service_factory()
            return fetch_day(local.service, day)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(worker, day): day for day in days}
            try:
                # Progress is reported from the calling thread (Streamlit needs it)
                for future in as_completed(futures):
                    done(futures[future], future.result())
            except BaseException:
                for future in futures:
                    future.cancel()
                raise

    frames = [f for day in days for f in by_day.get(day, [])]
    if not frames:
        return rows_to_dataframe([], day_dims)
    return pd.concat(frames, ignore_index=True)


def fetch_property_totals(
    service, site_url: str, start: date, end: date, search_type: str,
    filters: dict, filter_lists: dict, fresh_data: bool = True,
) -> pd.DataFrame:
    """Daily totals by property, the same numbers as the Search Console chart.

    Requested with the Date dimension only, so clicks from anonymized
    queries (which never appear as rows when Query is a dimension) are
    included.
    """
    aggregation = "auto" if search_type in NO_BY_PROPERTY else "byProperty"
    body = build_request_body(
        start, end, ["Date"], search_type, filters, filter_lists,
        aggregation_type=aggregation, fresh_data=fresh_data,
    )
    return rows_to_dataframe(query(service, site_url, body), ["Date"])


def previous_range(start: date, end: date) -> tuple[date, date]:
    """The same number of days right before [start, end]."""
    n = (end - start).days + 1
    return start - timedelta(days=n), start - timedelta(days=1)


# ---------------------------------------------------------------------------
# URL inspection
# ---------------------------------------------------------------------------
INSPECTION_FIELDS = {
    "verdict": "Verdict",
    "coverageState": "Coverage",
    "robotsTxtState": "Robots.txt",
    "indexingState": "Indexing",
    "lastCrawlTime": "Last crawl",
    "pageFetchState": "Page fetch",
    "googleCanonical": "Google canonical",
    "userCanonical": "User canonical",
    "crawledAs": "Crawled as",
}


def inspect_url(service, site_url: str, url: str) -> dict:
    result = {"URL": url}
    try:
        response = _execute(service.urlInspection().index().inspect(
            body={"inspectionUrl": url, "siteUrl": site_url}
        ))
    except HttpError as err:
        result["Error"] = _http_error_message(err)
        return result
    status = response.get("inspectionResult", {}).get("indexStatusResult", {})
    for key, label in INSPECTION_FIELDS.items():
        result[label] = status.get(key, "")
    result["Sitemaps"] = ", ".join(status.get("sitemap", []))
    result["Referring URLs"] = ", ".join(status.get("referringUrls", []))
    result["Error"] = ""
    return result


# ---------------------------------------------------------------------------
# Indexing API
# ---------------------------------------------------------------------------
INDEXING_SCOPES = ["https://www.googleapis.com/auth/indexing"]


def build_indexing_service(service_account_json: bytes):
    info = json.loads(service_account_json)
    creds = service_account.Credentials.from_service_account_info(info, scopes=INDEXING_SCOPES)
    return build("indexing", "v3", credentials=creds, cache_discovery=False)


def indexing_action(service, url: str, action: str) -> dict:
    notifications = service.urlNotifications()
    if action == "Update URL":
        return _execute(notifications.publish(body={"url": url, "type": "URL_UPDATED"}))
    if action == "Remove URL":
        return _execute(notifications.publish(body={"url": url, "type": "URL_DELETED"}))
    return _execute(notifications.getMetadata(url=url))


def _http_error_message(err: HttpError) -> str:
    try:
        return f"HTTP {err.resp.status}: {json.loads(err.content)['error']['message']}"
    except (ValueError, KeyError, TypeError):
        return f"HTTP {err.resp.status}: {err.reason}"


http_error_message = _http_error_message


# ---------------------------------------------------------------------------
# Page download (on-page analysis)
# ---------------------------------------------------------------------------
def fetch_page_html(url: str) -> tuple[bytes | None, str | None]:
    """Return (html, error). Uses a browser-like User-Agent: many sites block
    the default python-requests one."""
    try:
        response = requests.get(url, timeout=30, headers={"User-Agent": USER_AGENT})
    except requests.RequestException as exc:
        return None, f"Could not fetch the page: {exc}"
    if response.status_code != 200:
        return None, f"Could not fetch the page: HTTP {response.status_code}"
    return response.content, None
