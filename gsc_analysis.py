"""Pure data analysis for GSC InsightHub (no Streamlit calls, unit-testable)."""

from __future__ import annotations

import itertools
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd
from bs4 import BeautifulSoup

METRICS = ["Clicks", "Impressions", "CTR", "Position"]


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def aggregate(df: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    """Group rows the way Search Console does.

    Clicks and impressions are summed, CTR is clicks / impressions and
    position is the impression-weighted average (a plain mean of row
    positions over-weights rows with few impressions).
    """
    by = [by] if isinstance(by, str) else list(by)
    if df.empty:
        return pd.DataFrame(columns=by + METRICS)
    work = df[by + ["Clicks", "Impressions", "Position"]].copy()
    work["_pos_w"] = work["Position"] * work["Impressions"]
    out = work.groupby(by, as_index=False, dropna=False).agg(
        Clicks=("Clicks", "sum"), Impressions=("Impressions", "sum"), _pos_w=("_pos_w", "sum")
    )
    imp = out["Impressions"].where(out["Impressions"] > 0)
    out["CTR"] = (out["Clicks"] / imp).fillna(0.0)
    out["Position"] = out["_pos_w"] / imp
    return out.drop(columns="_pos_w")


def summarize(df: pd.DataFrame) -> dict:
    """Totals for a set of rows: clicks, impressions, CTR, weighted position."""
    clicks = float(df["Clicks"].sum()) if not df.empty else 0.0
    impressions = float(df["Impressions"].sum()) if not df.empty else 0.0
    if impressions > 0:
        position = float((df["Position"] * df["Impressions"]).sum() / impressions)
        ctr = clicks / impressions
    else:
        position, ctr = float("nan"), 0.0
    return {"Clicks": clicks, "Impressions": impressions, "CTR": ctr, "Position": position}


def daily_series(df: pd.DataFrame) -> pd.DataFrame:
    """Daily clicks, impressions, CTR and weighted position from rows that have a Date."""
    daily = aggregate(df, "Date").sort_values("Date").reset_index(drop=True)
    return daily


GRANULARITIES = {"Daily": "D", "Weekly": "W", "Monthly": "M"}


def period_start(dates: pd.Series, freq: str) -> pd.Series:
    """First day ("YYYY-MM-DD") of the day / ISO week (Monday) / month of each date."""
    dt = pd.to_datetime(dates)
    if freq == "W":
        dt = dt - pd.to_timedelta(dt.dt.day_of_week, unit="D")
    elif freq == "M":
        dt = dt.dt.to_period("M").dt.start_time
    return dt.dt.strftime("%Y-%m-%d")


def resample(daily: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Daily rows (Date + metrics) rolled up by day, week or month.

    Clicks and impressions are summed, CTR recomputed and position
    impression-weighted. "Days" is how many days of data each bucket
    holds, so partial first/last weeks or months can be spotted.
    """
    work = daily[["Date", "Clicks", "Impressions", "Position"]].copy()
    work["Date"] = period_start(work["Date"], freq)
    out = aggregate(work, "Date")
    days = work.groupby("Date").size().rename("Days").reset_index()
    out = out.merge(days, on="Date").sort_values("Date").reset_index(drop=True)
    out["Complete"] = out["Days"] >= _expected_days(out["Date"], freq)
    return out


def _expected_days(period_starts: pd.Series, freq: str) -> list[int]:
    """Days in each bucket of a full period (1, 7 or the days of the month)."""
    if freq == "W":
        return [7] * len(period_starts)
    if freq == "M":
        return [int(pd.Period(p, "M").days_in_month) for p in period_starts]
    return [1] * len(period_starts)


def shift_dates(df: pd.DataFrame, days: int) -> pd.DataFrame:
    """Copy of df with the Date column moved forward by `days` days."""
    out = df.copy()
    out["Date"] = (pd.to_datetime(out["Date"]) + pd.Timedelta(days=days)).dt.strftime("%Y-%m-%d")
    return out


POSITION_BUCKETS = ["1–3", "4–10", "11–20", "21+"]


def position_distribution(df: pd.DataFrame, freq: str = "W") -> pd.DataFrame:
    """How many queries rank in positions 1-3, 4-10, 11-20 and 21+ per period.

    Each query's position is its impression-weighted average within the
    period. Incomplete periods at the edges (a week with fewer than 7
    days of data) are dropped, as they would show a false dip.
    """
    if "Date" not in df.columns or "Query" not in df.columns or df.empty:
        return pd.DataFrame(columns=["Date", *POSITION_BUCKETS])
    work = df[["Date", "Query", "Clicks", "Impressions", "Position"]].copy()
    work["Period"] = period_start(work["Date"], freq)
    if freq != "D":
        days = work.groupby("Period")["Date"].nunique()
        expected = pd.Series(_expected_days(pd.Series(days.index), freq), index=days.index)
        work = work[work["Period"].isin(days[days >= expected].index)]
    per_query = aggregate(work.drop(columns="Date"), ["Period", "Query"])
    per_query = per_query[per_query["Impressions"] > 0]
    per_query["Bucket"] = pd.cut(per_query["Position"], [0, 3.5, 10.5, 20.5, float("inf")],
                                 labels=POSITION_BUCKETS)
    counts = (per_query.groupby(["Period", "Bucket"], observed=False).size()
              .unstack(fill_value=0).reindex(columns=POSITION_BUCKETS, fill_value=0))
    counts.columns = list(counts.columns)
    return counts.reset_index().rename(columns={"Period": "Date"})


def filter_rows(
    df: pd.DataFrame,
    *,
    dimension: str | None = None,
    pattern: str | None = None,
    exclude: bool = False,
    position_range: tuple[float, float] | None = None,
    ctr_range: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Row-level filters used by the overview.

    `pattern` is a case-insensitive regex matched against `dimension`
    (rows matching are kept, or dropped with exclude=True). CTR range is
    in 0-1 units. Raises re.error for an invalid pattern.
    """
    out = df
    if dimension and pattern and dimension in out.columns:
        re.compile(pattern)
        match = out[dimension].astype(str).str.contains(pattern, case=False, regex=True, na=False)
        out = out[~match] if exclude else out[match]
    if position_range is not None:
        lo, hi = position_range
        out = out[(out["Position"] >= lo) & (out["Position"] <= hi)]
    if ctr_range is not None:
        lo, hi = ctr_range
        # Small tolerance so slider rounding never drops the min/max rows
        out = out[(out["CTR"] >= lo - 1e-9) & (out["CTR"] <= hi + 1e-9)]
    return out


# ---------------------------------------------------------------------------
# Period comparison
# ---------------------------------------------------------------------------
@dataclass
class Periods:
    first_start: date
    first_end: date
    second_start: date
    second_end: date
    days: int
    skipped_day: date | None


def split_periods(start: date, end: date) -> Periods:
    """Split [start, end] into two halves of equal length.

    With an odd number of days the middle day is left out, otherwise the
    second half would be a day shorter (or longer) and every click
    comparison would be biased.
    """
    n_days = (end - start).days + 1
    half = n_days // 2
    first_end = start + timedelta(days=half - 1)
    second_start = end - timedelta(days=half - 1)
    skipped = start + timedelta(days=half) if n_days % 2 else None
    return Periods(start, first_end, second_start, end, half, skipped)


def split_at(start: date, end: date, split_date: date) -> Periods | None:
    """Equal windows before and after `split_date` (e.g. an update or a migration).

    Period B starts on split_date. Both periods get N days, where N is the
    largest window that fits on both sides, so clicks stay comparable.
    Returns None when split_date leaves no day on one side.
    """
    before = (split_date - start).days
    after = (end - split_date).days + 1
    n = min(before, after)
    if n < 1:
        return None
    return Periods(split_date - timedelta(days=n), split_date - timedelta(days=1),
                   split_date, split_date + timedelta(days=n - 1), n, None)


def compare_periods(df: pd.DataFrame, key: str,
                    split_date: date | None = None) -> tuple[pd.DataFrame, dict] | None:
    """Compare two periods of the loaded data for each `key`.

    Without split_date: first vs second half of the date range. With it:
    the N days before vs the N days from split_date on (see split_at).
    Returns (per-entity table, overall summary) or None when there is not
    enough data (needs Date and `key` columns and at least 2 days).
    """
    if "Date" not in df.columns or key not in df.columns or df.empty:
        return None
    dates = pd.to_datetime(df["Date"]).dt.date
    start, end = dates.min(), dates.max()
    if (end - start).days < 1:
        return None
    p = split_at(start, end, split_date) if split_date else split_periods(start, end)
    if p is None:
        return None
    first = df[(dates >= p.first_start) & (dates <= p.first_end)]
    second = df[(dates >= p.second_start) & (dates <= p.second_end)]

    a = aggregate(first, key)
    b = aggregate(second, key)
    perf = a.merge(b, on=key, how="outer", suffixes=("_A", "_B"))
    for col in ["Clicks", "Impressions", "CTR"]:
        perf[f"{col}_A"] = perf[f"{col}_A"].fillna(0)
        perf[f"{col}_B"] = perf[f"{col}_B"].fillna(0)
        perf[f"{col}_Change"] = perf[f"{col}_B"] - perf[f"{col}_A"]
    # Position stays NaN where the entity had no impressions in a period
    perf["Position_Change"] = perf["Position_B"] - perf["Position_A"]
    perf["Clicks_Change_Pct"] = (perf["Clicks_Change"] / perf["Clicks_A"].where(perf["Clicks_A"] > 0))

    has_a = perf["Impressions_A"] > 0
    has_b = perf["Impressions_B"] > 0
    perf["Status"] = "No change"
    perf.loc[perf["Clicks_Change"] > 0, "Status"] = "Gained"
    perf.loc[perf["Clicks_Change"] < 0, "Status"] = "Lost"
    perf["New"] = ~has_a & has_b
    perf["Dropped"] = has_a & ~has_b
    perf = perf.sort_values("Clicks_Change").reset_index(drop=True)

    sa, sb = summarize(first), summarize(second)
    summary = {
        "periods": p,
        "A": sa,
        "B": sb,
        "lost_clicks": float(-perf.loc[perf["Clicks_Change"] < 0, "Clicks_Change"].sum()),
        "gained_clicks": float(perf.loc[perf["Clicks_Change"] > 0, "Clicks_Change"].sum()),
        "counts": perf["Status"].value_counts().reindex(["Gained", "Lost", "No change"], fill_value=0).to_dict(),
    }
    return perf, summary


def loss_contributors(perf: pd.DataFrame, share: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Entities that together explain `share` (0-1) of all clicks lost.

    Every entity that lost clicks gets its share of the total loss and the
    cumulative share (largest losses first). The selection is the smallest
    set of entities whose cumulative share reaches `share`.
    """
    lost = perf[perf["Clicks_Change"] < 0].sort_values("Clicks_Change").copy()
    total = -lost["Clicks_Change"].sum()
    if total <= 0:
        lost["Share_of_Loss"] = pd.Series(dtype=float)
        lost["Cumulative_Share"] = pd.Series(dtype=float)
        return lost, lost.iloc[0:0]
    lost["Share_of_Loss"] = -lost["Clicks_Change"] / total
    lost["Cumulative_Share"] = lost["Share_of_Loss"].cumsum()
    # Include the entity that crosses the threshold
    n = int((lost["Cumulative_Share"] < share - 1e-9).sum()) + 1
    return lost, lost.head(min(n, len(lost)))


def position_changes(perf: pd.DataFrame, tolerance: float = 0.1, min_impressions: int = 0) -> dict:
    """Split entities by how their weighted average position moved."""
    both = perf[(perf["Impressions_A"] > 0) & (perf["Impressions_B"] > 0)]
    if min_impressions:
        both = both[(both["Impressions_A"] >= min_impressions) & (both["Impressions_B"] >= min_impressions)]
    change = both["Position_Change"]
    return {
        "improved": both[change < -tolerance].sort_values("Position_Change"),
        "worsened": both[change > tolerance].sort_values("Position_Change", ascending=False),
        "stable": both[change.abs() <= tolerance],
        "new": perf[perf["New"]].sort_values("Impressions_B", ascending=False),
        "dropped": perf[perf["Dropped"]].sort_values("Impressions_A", ascending=False),
        "avg_change": float(
            ((both["Position_Change"] * both["Impressions_B"]).sum() / both["Impressions_B"].sum())
            if both["Impressions_B"].sum() > 0 else float("nan")
        ),
    }


# ---------------------------------------------------------------------------
# Cannibalization & pages
# ---------------------------------------------------------------------------
def cannibalization(df: pd.DataFrame, min_impressions: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Queries for which more than one URL (fragments removed) gets impressions."""
    work = df[["Query", "Page", "Clicks", "Impressions", "Position"]].copy()
    work["Page"] = work["Page"].str.split("#").str[0]
    qp = aggregate(work, ["Query", "Page"])
    if min_impressions:
        qp = qp[qp["Impressions"] >= min_impressions]
    pages_per_query = qp.groupby("Query")["Page"].transform("nunique")
    detail = qp[pages_per_query > 1].copy()
    if detail.empty:
        return pd.DataFrame(columns=["Query", "Pages", "Clicks", "Impressions", "Top_Page_Click_Share"]), detail
    detail["Click_Share"] = detail["Clicks"] / detail.groupby("Query")["Clicks"].transform("sum").where(lambda s: s > 0)
    summary = detail.groupby("Query").agg(
        Pages=("Page", "nunique"), Clicks=("Clicks", "sum"), Impressions=("Impressions", "sum"),
        Top_Page_Click_Share=("Click_Share", "max"),
    ).reset_index().sort_values(["Impressions", "Pages"], ascending=False)
    detail = detail.sort_values(["Query", "Clicks"], ascending=[True, False])
    return summary.reset_index(drop=True), detail.reset_index(drop=True)


def best_pages(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pages above the site's CTR, average clicks and impressions, ranking in top 10."""
    pages = aggregate(df, "Page")
    if "Query" in df.columns:
        pages = pages.merge(
            df.groupby("Page", as_index=False).agg(Queries=("Query", "nunique")), on="Page", how="left"
        )
    site = summarize(df)
    best = pages[
        (pages["CTR"] > site["CTR"])
        & (pages["Clicks"] > pages["Clicks"].mean())
        & (pages["Impressions"] > pages["Impressions"].mean())
        & (pages["Position"] < 10)
    ].sort_values("Clicks", ascending=False)
    return pages.sort_values("Clicks", ascending=False), best


def opportunity_pages(pages: pd.DataFrame, site_ctr: float,
                      position_range: tuple[float, float] = (4, 20)) -> pd.DataFrame:
    """Pages close to the top with lots of impressions but a CTR below the site's.

    `pages` is the output of best_pages()[0]. Sorted by the clicks the page
    would gain at the site CTR ("Potential_Clicks"), a rough upside estimate.
    """
    lo, hi = position_range
    opp = pages[
        pages["Position"].between(lo, hi)
        & (pages["Impressions"] >= pages["Impressions"].median())
        & (pages["CTR"] < site_ctr)
    ].copy()
    opp["Potential_Clicks"] = (opp["Impressions"] * site_ctr - opp["Clicks"]).round()
    return opp.sort_values("Potential_Clicks", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Page optimization (on-page coverage)
# ---------------------------------------------------------------------------
PAGE_FIELDS = {
    "Title": "meta_title",
    "Meta Description": "meta_description",
    "H1": "h1", "H2": "h2", "H3": "h3", "H4": "h4", "H5": "h5", "H6": "h6",
    "Body Content": "body",
    "Alt Tags": "alt",
}


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def parse_page_html(html: bytes | str) -> dict:
    """Extract the on-page text fields used to check query coverage."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    data: dict = {"warnings": []}
    data["meta_title"] = clean_text(soup.title.get_text()) if soup.title else ""
    desc = soup.find("meta", attrs={"name": re.compile("^description$", re.I)})
    data["meta_description"] = clean_text(str(desc.get("content") or "")) if desc else ""
    for level in range(1, 7):
        data[f"h{level}"] = " | ".join(
            dict.fromkeys(clean_text(t.get_text(" ")) for t in soup.find_all(f"h{level}"))
        )
    body = soup.body or soup
    data["body"] = clean_text(body.get_text(" "))
    data["alt"] = " | ".join(dict.fromkeys(clean_text(str(i.get("alt") or "")) for i in soup.find_all("img")))
    for label, key in [("Meta title", "meta_title"), ("Meta description", "meta_description"),
                       ("H1", "h1"), ("H2", "h2")]:
        if not data[key]:
            data["warnings"].append(f"{label} is missing.")
    return data


def keyword_presence(page: dict, queries: pd.DataFrame) -> pd.DataFrame:
    """For each query, whether it appears verbatim in each on-page field."""
    rows = []
    for q in queries.to_dict("records"):
        kw = clean_text(str(q["Query"]))
        entry = {m: q[m] for m in ["Query", *METRICS]}
        for label, key in PAGE_FIELDS.items():
            entry[label] = kw in page.get(key, "")
        rows.append(entry)
    out = pd.DataFrame(rows, columns=["Query", *METRICS, *PAGE_FIELDS])
    out["Covered"] = out[list(PAGE_FIELDS)].any(axis=1) if not out.empty else pd.Series(dtype=bool)
    return out.sort_values("Impressions", ascending=False).reset_index(drop=True)


def opportunity_queries(presence: pd.DataFrame) -> pd.DataFrame:
    """Above-average impressions, position 1-20 and not used anywhere on the page."""
    if presence.empty:
        return presence
    avg_imp = presence["Impressions"].mean()
    return presence[
        (presence["Impressions"] > avg_imp)
        & presence["Position"].between(1, 20)
        & ~presence["Covered"]
    ][["Query", *METRICS]]


def cluster_queries(queries: pd.DataFrame, max_clusters: int = 20) -> pd.DataFrame | None:
    """Group a page's queries into topics with TF-IDF + KMeans (silhouette-picked k)."""
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import silhouette_score

    if len(queries) < 3:
        return None
    try:
        X = TfidfVectorizer().fit_transform(queries["Query"])
    except ValueError:  # empty vocabulary
        return None
    best_k, best_score = 1, -1.0
    for k in range(2, min(max_clusters, X.shape[0] - 1) + 1):
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X)
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(X, labels)
        if score > best_score:
            best_k, best_score = k, score
    out = queries.copy()
    out["Cluster"] = KMeans(n_clusters=best_k, random_state=42, n_init=10).fit_predict(X) if best_k > 1 else 0
    return out


def topic_summary(clustered: pd.DataFrame, page: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per topic: name (top query by impressions), clicks, coverage.

    Returns (topics summary, queries with their Cluster and Covered flag).
    """
    full = " ".join(page.get(k, "") for k in PAGE_FIELDS.values())
    work = clustered.copy()
    work["Covered"] = work["Query"].map(lambda q: clean_text(q) in full)
    rows = []
    for cluster, grp in work.groupby("Cluster"):
        rows.append({
            "Cluster": cluster,
            "Topic": grp.loc[grp["Impressions"].idxmax(), "Query"],
            "Queries": len(grp),
            "Clicks": grp["Clicks"].sum(),
            "Impressions": grp["Impressions"].sum(),
            "Coverage": grp["Covered"].mean(),
        })
    return pd.DataFrame(rows).sort_values("Impressions", ascending=False).reset_index(drop=True), work


# ---------------------------------------------------------------------------
# Queries grouper (n-gram groups)
# ---------------------------------------------------------------------------
_WORD = re.compile(r"\b\w+\b", re.UNICODE)


def group_queries(
    queries: pd.DataFrame, stop_words: list[str], min_group_size: int, ngram_size: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group queries by shared n-grams made of recurring, non-stop words.

    `queries` must be one row per query (Query, Clicks, Impressions...).
    Returns (groups summary, group-query membership).
    """
    stop = {w.lower() for w in stop_words}
    tokens = {q: _WORD.findall(q.lower()) for q in queries["Query"]}
    freq = Counter(itertools.chain.from_iterable(tokens.values()))
    common = {w for w, c in freq.items() if c > 1 and w not in stop and len(w) > 2}

    pairs = []
    for q, words in tokens.items():
        if len(words) < ngram_size:
            continue
        grams = {
            " ".join(words[i:i + ngram_size])
            for i in range(len(words) - ngram_size + 1)
            if all(t in common or t.isdigit() for t in words[i:i + ngram_size])
        }
        pairs.extend((g, q) for g in grams)
    members = pd.DataFrame(pairs, columns=["Group", "Query"])
    if members.empty:
        return pd.DataFrame(columns=["Group", "Queries", "Clicks", "Impressions"]), members
    members = members.merge(queries, on="Query", how="left")
    sizes = members.groupby("Group")["Query"].transform("nunique")
    members = members[sizes >= min_group_size]
    summary = members.groupby("Group").agg(
        Queries=("Query", "nunique"), Clicks=("Clicks", "sum"), Impressions=("Impressions", "sum")
    ).reset_index().sort_values(["Clicks", "Impressions"], ascending=False)
    return summary.reset_index(drop=True), members.reset_index(drop=True)
