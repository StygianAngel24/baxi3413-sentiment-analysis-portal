"""Analytics features Role 3 for the review sentiment portal.

Step 1: mock sentiment prediction and rule-based aspect detection.
Dataset: Amazon Fine Food Reviews (Reviews.csv, columns `Text` and `Score`).
"""

from __future__ import annotations

import os
import re
import tempfile
from collections.abc import Callable

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from wordcloud import STOPWORDS, WordCloud

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _normalize(text: object) -> str:
    """Return lowercase, clean text; non-strings (e.g. NaN) become ""."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)  # Reviews contain tags like <br />
    text = text.lower().replace("\u2019", "'")  # Unify curly apostrophes
    return re.sub(r"\s+", " ", text).strip()


def _compile(patterns: list[str]) -> re.Pattern:
    """Combine patterns into one regex that matches whole words only."""
    return re.compile(r"\b(?:" + "|".join(patterns) + r")\b")


# ---------------------------------------------------------------------------
# Sentiment prediction (MOCK)
# ---------------------------------------------------------------------------

_POSITIVE = _compile([
    "good", "great", "love[ds]?", "excellent", "delicious", "tasty",
    "best", "perfect", "amazing", "wonderful", "recommend(?:ed)?",
])
_NEGATIVE = _compile([
    "bad", "terrible", "awful", "worst", "horrible", "stale", "expired",
    "mou?ldy?", "disappoint(?:ed|ing)?", "broken", "leak(?:ed|ing)?",
    "late", "overpriced",
])


def _mock_predict(text: str) -> tuple[str, float]:
    """Guess (label, confidence) by counting cue words. Not a real model."""
    clean = _normalize(text)
    score = len(_POSITIVE.findall(clean)) - len(_NEGATIVE.findall(clean))

    if score == 0:
        return "neutral", 0.50

    label = "positive" if score > 0 else "negative"
    confidence = min(0.60 + 0.10 * abs(score), 0.95)  # Stronger cues, higher value
    return label, round(confidence, 2)


def mock_predict_batch(texts: list[str]) -> list[tuple[str, float]]:
    """Predict sentiment for a list of reviews.

    Args:
        texts: Raw review strings.

    Returns:
        One (label, confidence) tuple per review, in input order. Labels are
        "positive", "neutral" or "negative"; confidence is between 0 and 1.
    """
    # >>> ROLE 2 SWAP POINT <<<
    # Import Role 2's function at the top of this file, for example:
    #     from model import predict   # module name to be confirmed
    # Then replace _mock_predict(text) below with predict(text).
    # predict(text) must return (label, confidence). If Role 2 returns another
    # format (e.g. a dict or "Positive"), convert it here.
    return [_mock_predict(text) for text in texts]


# ---------------------------------------------------------------------------
# Aspect detection (multi-label, rule-based)
# ---------------------------------------------------------------------------

ASPECT_PATTERNS: dict[str, re.Pattern] = {
    "delivery": _compile([
        "deliver(?:y|ed|ies|ing)?", "shipping", "shipped", "shipment",
        "courier", "late", "delay(?:ed|s)?", "arriv(?:e|ed|al|ing)",
        "on time", "tracking",
    ]),
    "quality": _compile([
        "quality", "tast(?:e|es|ed|y|eless)", "flavou?r(?:s|ed|ful|less)?",
        "fresh(?:ness)?", "stale", "expired?", "expiration", "rancid",
        "spoil(?:ed|t)", "rott(?:en|ing)", "mou?ld(?:y)?", "delicious",
        "yummy", "bland", "texture", "smell(?:s|ed)?",
    ]),
    "price": _compile([
        "pric(?:e|es|ed|ey|ing)", "pricy", "expensive", "cheap(?:er)?",
        "value", "overpriced", "cost(?:s|ly)?", "afford(?:able)?",
        "bargain", "money", "worth (?:it|the)",
    ]),
    "packaging": _compile([
        "packag(?:e|es|ed|ing)", "leak(?:s|ed|ing)?", "crush(?:ed)?",
        "seal(?:ed)?", "unsealed", "dent(?:s|ed)?", "torn", "wrapper",
        "container", "(?:damaged|broken) (?:box|bag|can|jar|bottle|lid)",
        "(?:box|bag|can|jar|bottle|lid) (?:was |were )?"
        "(?:damaged|broken|open(?:ed)?|ripped|cracked)",
    ]),
}

# "$" is not a word character, so the leading \b would miss prices like "$5".
ASPECT_PATTERNS["price"] = re.compile(
    ASPECT_PATTERNS["price"].pattern + r"|\$\d+"
)


def detect_aspects(text: str) -> list[str]:
    """Find every aspect mentioned in one review.

    Args:
        text: Raw review string.

    Returns:
        Matching aspects in the order delivery, quality, price, packaging,
        or ["general"] if none match.
    """
    clean = _normalize(text)
    found = [name for name, rx in ASPECT_PATTERNS.items() if rx.search(clean)]
    return found or ["general"]


def detect_aspects_batch(texts: list[str]) -> list[list[str]]:
    """Run detect_aspects on each review, keeping input order."""
    return [detect_aspects(text) for text in texts]


# ---------------------------------------------------------------------------
# CSV processing and export
# ---------------------------------------------------------------------------

TEXT_COLUMN_CANDIDATES = ["Text", "text", "review", "comment", "Review"]
OUTPUT_COLUMNS = ["review", "sentiment", "confidence", "aspects"]
VALID_LABELS = {"positive", "neutral", "negative"}
BATCH_SIZE = 64


def _read_csv(file_path: str) -> pd.DataFrame:
    """Read a CSV as UTF-8, falling back to Windows-1252 (common from Excel)."""
    if not file_path or not os.path.isfile(file_path):
        raise FileNotFoundError(f"CSV file not found: {file_path!r}")

    try:
        try:
            return pd.read_csv(file_path, encoding="utf-8-sig")
        except UnicodeDecodeError:
            return pd.read_csv(file_path, encoding="cp1252")
    except pd.errors.EmptyDataError as err:
        raise ValueError("The CSV file is empty.") from err
    except (pd.errors.ParserError, UnicodeDecodeError) as err:
        raise ValueError(f"Could not read the file as a CSV: {err}") from err


def _find_text_column(columns: list, text_column: str | None) -> str:
    """Return the review column name, or raise ValueError listing the columns."""
    candidates = [text_column] if text_column else TEXT_COLUMN_CANDIDATES
    for name in candidates:
        if name in columns:
            return name
    raise ValueError(
        f"No review text column found. Looked for: {candidates}. "
        f"Columns in the file: {list(columns)}."
    )


def process_csv(
    file_path: str,
    text_column: str | None = None,
    predict_fn: Callable = mock_predict_batch,
) -> pd.DataFrame:
    """Analyse every review in a CSV file.

    Args:
        file_path: Path to the uploaded CSV.
        text_column: Review column name; auto-detected if None.
        predict_fn: Takes a list of texts and returns one (label, confidence)
            tuple per text.

    Returns:
        DataFrame with columns review, sentiment, confidence and aspects
        (aspects is a list of strings).

    Raises:
        FileNotFoundError: The file does not exist.
        TypeError: predict_fn is not callable.
        ValueError: The CSV is unreadable, has no usable reviews or text
            column, or predict_fn returns invalid results.
    """
    if not callable(predict_fn):
        raise TypeError("predict_fn must be callable.")

    data = _read_csv(file_path)
    column = _find_text_column(list(data.columns), text_column)

    # Drop nulls, blank rows, then duplicates (ignoring case, spacing, HTML tags)
    reviews = data[column].dropna().astype(str).str.strip()
    keys = reviews.map(_normalize)
    reviews = reviews[(keys != "") & ~keys.duplicated()].tolist()
    if not reviews:
        raise ValueError(f"Column {column!r} contains no usable reviews.")

    # Predict in batches to limit model memory use
    predictions = []
    for start in range(0, len(reviews), BATCH_SIZE):
        batch = reviews[start:start + BATCH_SIZE]
        results = predict_fn(batch)
        if len(results) != len(batch):
            raise ValueError("predict_fn must return one result per review.")
        predictions.extend(results)

    labels = [str(label).lower() for label, _ in predictions]
    if not set(labels) <= VALID_LABELS:
        raise ValueError(f"Unexpected labels: {set(labels) - VALID_LABELS}")

    return pd.DataFrame(
        {
            "review": reviews,
            "sentiment": labels,
            "confidence": [float(score) for _, score in predictions],
            "aspects": detect_aspects_batch(reviews),
        },
        columns=OUTPUT_COLUMNS,
    )


def export_report(df: pd.DataFrame, output_path: str = "sentiment_report.csv") -> str:
    """Save processed results as a UTF-8 CSV for Gradio's download component.

    Args:
        df: DataFrame returned by process_csv.
        output_path: Destination file path.

    Returns:
        The path of the saved file.

    Raises:
        TypeError: df is not a DataFrame.
        ValueError: Required columns are missing or output_path is not a .csv.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    missing = [col for col in OUTPUT_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing columns: {missing}")
    if not str(output_path).lower().endswith(".csv"):
        raise ValueError("output_path must end with .csv")

    report = df[OUTPUT_COLUMNS].copy()
    # Lists become readable text, e.g. "delivery, quality"
    report["aspects"] = report["aspects"].map(", ".join)
    # Stop spreadsheet apps from running uploaded text as a formula
    report["review"] = report["review"].map(
        lambda t: "'" + t if t.startswith(("=", "+", "-", "@")) else t
    )
    # utf-8-sig adds a marker so Excel displays non-English characters correctly
    report.to_csv(output_path, index=False, encoding="utf-8-sig")
    return str(output_path)


def _test_step2() -> None:
    """3-row end-to-end check of process_csv and export_report."""
    with tempfile.TemporaryDirectory() as folder:
        source = os.path.join(folder, "reviews.csv")
        pd.DataFrame(
            {
                "Text": [
                    "Delicious and great value.",
                    "Arrived late and the chips were stale.",
                    "It is a box of tea.",
                ]
            }
        ).to_csv(source, index=False)

        result = process_csv(source)
        assert list(result.columns) == OUTPUT_COLUMNS
        assert result["sentiment"].tolist() == ["positive", "negative", "neutral"]
        assert result["aspects"].iloc[2] == ["general"]

        saved = export_report(result, os.path.join(folder, "report.csv"))
        assert len(pd.read_csv(saved)) == 3
    print("Step 2 test passed.")


# ---------------------------------------------------------------------------
# Dashboard charts
# ---------------------------------------------------------------------------

SENTIMENT_COLORS = {
    "positive": "#2e9e6a",
    "neutral": "#9aa0a6",
    "negative": "#d9534f",
}
COMPLAINT_COLUMNS = ["aspect", "complaint_count", "sample_review"]
EXTRA_STOPWORDS = {"br", "one", "will", "product", "amazon"}


def _check_columns(df: pd.DataFrame, required: list[str]) -> None:
    """Raise a clear error if df is not a DataFrame with the required columns."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing columns: {missing}")


def _new_figure(width: float = 7, height: float = 4.5) -> tuple:
    """Create a figure and axes without pyplot, so Gradio calls don't pile up."""
    fig = Figure(figsize=(width, height), dpi=120, facecolor="white",
                 layout="constrained")
    return fig, fig.subplots()


def _message_figure(message: str) -> Figure:
    """Return a blank figure that explains why there is no chart."""
    fig, ax = _new_figure()
    ax.text(0.5, 0.5, message, ha="center", va="center", color="#555555")
    ax.axis("off")
    return fig


def plot_sentiment_pie(df: pd.DataFrame) -> Figure:
    """Pie chart of review counts and percentages per sentiment.

    Classes with no reviews get no slice but stay in the legend with 0.
    """
    _check_columns(df, ["sentiment"])
    counts = df["sentiment"].value_counts().reindex(
        list(SENTIMENT_COLORS), fill_value=0
    )
    total = int(counts.sum())
    if total == 0:
        return _message_figure("No sentiment data to display.")

    present = counts[counts > 0]  # Zero-size slices would overlap labels
    fig, ax = _new_figure()
    ax.pie(present, colors=[SENTIMENT_COLORS[name] for name in present.index],
           startangle=90, wedgeprops={"edgecolor": "white", "linewidth": 2})

    # Counts live in the legend so that small slices stay readable
    handles = [
        Patch(color=color,
              label=f"{name.title()}: {counts[name]:,} ({counts[name] / total:.1%})")
        for name, color in SENTIMENT_COLORS.items()
    ]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1, 0.5),
              frameon=False)
    ax.set_title("Sentiment distribution")
    return fig


def plot_wordcloud(df: pd.DataFrame, sentiment_filter: str | None = None) -> Figure:
    """Word cloud of review text.

    Args:
        df: Processed DataFrame.
        sentiment_filter: "positive", "neutral", "negative", or None for all.

    Returns:
        A figure with the cloud, or a message if there are no usable words.
    """
    _check_columns(df, ["review", "sentiment"])
    if sentiment_filter is not None:
        if sentiment_filter not in SENTIMENT_COLORS:
            raise ValueError(f"sentiment_filter must be one of "
                             f"{list(SENTIMENT_COLORS)} or None.")
        df = df[df["sentiment"] == sentiment_filter]

    text = " ".join(_normalize(review) for review in df["review"])
    cloud = WordCloud(width=1000, height=550, background_color="white",
                      stopwords=STOPWORDS | EXTRA_STOPWORDS, max_words=100,
                      collocations=False, random_state=42)
    try:
        cloud.generate(text)
    except ValueError:  # Raised when no words remain after filtering
        return _message_figure("Not enough text to build a word cloud.")

    fig, ax = _new_figure(8, 4.8)
    ax.imshow(cloud, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(f"Common words: {sentiment_filter or 'all'} reviews")
    return fig


def get_top_complaints(df: pd.DataFrame, top_n: int = 5) -> tuple[Figure, pd.DataFrame]:
    """Rank aspects by the number of negative reviews that mention them.

    A review with several aspects counts once for each. "general" is excluded,
    so at most four aspects can appear.

    Args:
        df: Processed DataFrame.
        top_n: Maximum number of aspects to return.

    Returns:
        (bar chart, table with columns aspect, complaint_count, sample_review).
        The sample is the aspect's highest-confidence negative review.
    """
    _check_columns(df, OUTPUT_COLUMNS)
    if not isinstance(top_n, int) or top_n < 1:
        raise ValueError("top_n must be a positive integer.")

    negative = df[df["sentiment"] == "negative"]
    negative = negative.sort_values("confidence", ascending=False, kind="stable")
    exploded = negative.explode("aspects")  # One row per (review, aspect)
    exploded = exploded[exploded["aspects"].isin(list(ASPECT_PATTERNS))]

    rows = []
    for aspect, group in exploded.groupby("aspects", sort=False):
        sample = re.sub(r"<[^>]+>", " ", group["review"].iloc[0])
        sample = " ".join(sample.split())
        if len(sample) > 150:
            sample = sample[:147].rstrip() + "..."
        rows.append((aspect, len(group), sample))

    table = pd.DataFrame(rows, columns=COMPLAINT_COLUMNS)
    table = table.sort_values(["complaint_count", "aspect"],
                              ascending=[False, True])
    table = table.head(top_n).reset_index(drop=True)
    if table.empty:
        return _message_figure("No aspect-specific complaints found."), table

    fig, ax = _new_figure(7, 3.8)
    bars = ax.barh(table["aspect"].str.title(), table["complaint_count"],
                   color=SENTIMENT_COLORS["negative"])
    ax.invert_yaxis()  # Largest at the top
    ax.bar_label(bars, padding=4)
    ax.set_title("Top complaint areas (negative reviews)")
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.set_xticks([])  # Bar labels already show the counts
    ax.margins(x=0.1)
    return fig, table


# Quick manual check: python analytics.py
if __name__ == "__main__":
    samples = [
        "Delicious cookies, great value for the price!",
        "Arrived late and the box was crushed.<br />The chips were stale.",
        "Paid $12 and the jar leaked.",
        "My dog seems okay with it.",
        None,
    ]
    for review, result in zip(samples, mock_predict_batch(samples)):
        print(result, detect_aspects(review), review)

    _test_step2()