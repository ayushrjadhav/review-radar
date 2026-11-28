"""Data loading and window construction for the Review Radar notebook."""

import json
from hashlib import sha256
from itertools import islice
from urllib.request import urlopen

import numpy as np
import pandas as pd

DATA_URL = (
    "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/"
    "resolve/main/raw/review_categories/Appliances.jsonl"
)
NUMERIC_FEATURES = ["mean_rating", "low_rating_share", "review_count", "trend_per_30_days"]


def load_sample(cache_dir, max_rows, max_mib):
    """Read complete JSONL records up to either cap and reuse the local prefix."""
    if max_rows < 1 or max_mib < 1:
        raise ValueError("Both sample limits must be positive.")
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"appliances-{max_rows}-{max_mib}MiB.jsonl"
    byte_budget = max_mib * 1024**2
    if not path.exists():
        partial = path.with_suffix(".part")
        try:
            with urlopen(DATA_URL, timeout=60) as response, partial.open("wb") as output:
                for _ in range(max_rows):
                    line = response.readline(byte_budget)
                    byte_budget -= len(line)
                    if not line or (byte_budget == 0 and not line.endswith(b"\n")):
                        break
                    json.loads(line)  # Reject error pages or broken lines before caching.
                    output.write(line)
                    if byte_budget == 0:
                        break
            if not partial.stat().st_size:
                raise ValueError("The sample contains no complete review records.")
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)

    fields = ("parent_asin", "timestamp", "rating", "title", "text")
    digest = sha256()
    rows = []
    with path.open("rb") as stream:
        for line in islice(stream, max_rows):
            digest.update(line)
            review = json.loads(line)
            rows.append({field: review.get(field) for field in fields})

    reviews = pd.DataFrame(rows, columns=fields)
    reviews["date"] = (
        pd.to_datetime(pd.to_numeric(reviews.pop("timestamp"), errors="coerce"),
                       unit="ms", utc=True, errors="coerce")
        .dt.tz_localize(None)
        .dt.normalize()
    )
    reviews["rating"] = pd.to_numeric(reviews["rating"], errors="coerce")
    reviews = reviews.dropna(subset=["date", "parent_asin"])
    reviews = reviews.loc[reviews["rating"].between(1, 5)].copy()
    reviews["low_rating"] = reviews["rating"].le(2)
    reviews["review_text"] = (
        reviews.pop("title").fillna("") + " " + reviews.pop("text").fillna("")
    ).str.strip()
    return reviews.sort_values(["parent_asin", "date"]), len(rows), digest.hexdigest()


def build_examples(reviews, min_reviews, window_days, decline_stars):
    """Use adjacent half-open windows on a fixed 90-day grid by default."""
    span = pd.Timedelta(days=window_days)
    origin = pd.Timestamp("1970-01-01")
    first_day, last_day = reviews["date"].min(), reviews["date"].max()
    # Count only calendar windows fully inside the sample's observed date span.
    first_block = -((origin - first_day) // span)
    last_block = (last_day - origin) // span - 1
    blocks = (reviews["date"] - origin) // span
    eligible = reviews.loc[blocks.between(first_block, last_block)].copy()
    eligible["block"] = blocks.loc[eligible.index]

    rows = []
    for parent_asin, product in eligible.groupby("parent_asin", sort=False):
        windows = {
            block: window for block, window in product.groupby("block", sort=False)
            if len(window) >= min_reviews
        }
        for block, past in windows.items():
            future = windows.get(block + 1)
            if future is None:
                continue
            elapsed_days = (past["date"] - past["date"].iloc[0]).dt.days
            centered_days = elapsed_days - elapsed_days.mean()
            day_variation = centered_days.pow(2).sum()
            average = past["rating"].mean()
            slope = 0.0
            if day_variation:
                slope = (centered_days * (past["rating"] - average)).sum() / day_variation
            cutoff = origin + (block + 1) * span
            rows.append({
                "parent_asin": parent_asin,
                "cutoff": cutoff,
                "label_end": cutoff + span,
                "decline": int(average - future["rating"].mean() >= decline_stars - 1e-12),
                "mean_rating": average,
                "low_rating_share": past["low_rating"].mean(),
                "review_count": len(past),
                "trend_per_30_days": 30 * slope,
                "complaint_text": "\n".join(
                    past.loc[past["low_rating"], "review_text"].str.slice(0, 2000)
                ),
            })

    return pd.DataFrame(rows, columns=[
        "parent_asin", "cutoff", "label_end", "decline", *NUMERIC_FEATURES, "complaint_text"
    ]).sort_values(["cutoff", "parent_asin"], ignore_index=True)


def chronological_split(examples, test_fraction, window_days):
    """Keep training labels complete before the first evaluation lookback."""
    cutoffs = examples["cutoff"].unique()
    if len(cutoffs) < 3:
        raise ValueError("Need at least three eligible cutoff dates. Try a larger sample.")
    test_periods = min(len(cutoffs) - 2, max(1, int(np.ceil(len(cutoffs) * test_fraction))))
    test_start = cutoffs[-test_periods]
    first_test_feature = test_start - pd.Timedelta(days=window_days)
    train = examples.loc[examples["label_end"] <= first_test_feature]
    test = examples.loc[examples["cutoff"] >= test_start]
    if train["decline"].nunique() < 2 or test["decline"].nunique() < 2:
        raise ValueError(
            "Training and evaluation each need declines and non-declines. "
            "Try increasing both sample limits before interpreting results."
        )
    return train, test
