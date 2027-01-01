import io
import os
import tempfile

import sys

import pandas as pd

# analytics.py lives in the app folder
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app"))
from analytics import (
    export_report,
    get_top_complaints,
    plot_sentiment_pie,
    plot_wordcloud,
    process_csv,
)

REVIEWS = [
    "Delicious cookies, great value for the price!",
    "Arrived late and the chips were stale.",
    "The bottle leaked during shipping. Terrible.",
    "Overpriced and the taste is bad.",
    "Excellent coffee, I love the flavor.",
    "It is a box of tea.",
    "The jar was broken and the sauce was mouldy.",
    "Fast delivery and good packaging.",
    "My dog seems okay with these treats.",
    "Best honey I have bought, highly recommend.",
]


def main() -> None:
    """Run the whole pipeline in a temporary folder."""
    with tempfile.TemporaryDirectory() as folder:
        source = os.path.join(folder, "dummy.csv")
        pd.DataFrame({"Text": REVIEWS}).to_csv(source, index=False)

        df = process_csv(source)
        assert len(df) == 10

        complaint_fig, table = get_top_complaints(df)
        assert not table.empty

        figures = [plot_sentiment_pie(df), plot_wordcloud(df), complaint_fig]
        for figure in figures:
            figure.savefig(io.BytesIO(), format="png")  # Forces a full render

        report = export_report(df, os.path.join(folder, "report.csv"))
        assert len(pd.read_csv(report)) == 10

    print(df["sentiment"].value_counts().to_string())
    print(table[["aspect", "complaint_count"]].to_string(index=False))
    print("All checks passed.")


if __name__ == "__main__":
    main()
