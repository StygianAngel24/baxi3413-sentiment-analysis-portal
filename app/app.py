"""
app.py - ReviewSense, a sentiment analysis portal for online sellers
(owner: Role 4, Alia)

Run locally:   python app.py   then open http://127.0.0.1:7860

Tabs: Home, Analyse, Upload CSV, About the Model, Chatbot.

The portal only calls these functions from teammates' files, so each person
can change their own file without touching this one:
    model.predict(text)                  - Harith (Role 2)
    analytics.process_csv(), export_report(), plot_sentiment_pie(),
    plot_wordcloud(), get_top_complaints(), detect_aspects()  - Raga (Role 3)
    chatbot.get_reply(message)           - Alia (Role 4)
"""

import os
import tempfile

import gradio as gr
import pandas as pd

from analytics import (
    detect_aspects,
    export_report,
    get_top_complaints,
    plot_sentiment_pie,
    plot_wordcloud,
    process_csv,
)
from chatbot import SUGGESTIONS, TAB_NAMES, get_reply
from model import predict

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE_CSV = os.path.join(HERE, "demo_reviews.csv")

# ---------------------------------------------------------------------------
# Look and feel
# ---------------------------------------------------------------------------
# To change the look, set THEME_CHOICE to one of the keys in THEMES below.

THEME_CHOICE = "frost"


def _font(name):
    return [gr.themes.GoogleFont(name), "ui-sans-serif", "system-ui", "sans-serif"]


def _local_font_css():
    """Embed the fonts in app/fonts into the page, so the frost theme looks the
    same with or without internet (for example on a lab PC during the demo)."""
    import base64
    faces = [("Questrial", 400, "questrial-latin-400-normal.woff2"),
             ("Archivo Narrow", 700, "archivo-narrow-latin-700-normal.woff2")]
    css = ""
    for family, weight, file in faces:
        path = os.path.join(HERE, "fonts", file)
        if not os.path.exists(path):
            continue
        with open(path, "rb") as f:
            data = base64.b64encode(f.read()).decode("ascii")
        css += (f"@font-face {{font-family: '{family}'; font-weight: {weight}; font-style: normal; "
                f"font-display: swap; src: url(data:font/woff2;base64,{data}) format('woff2');}}\n")
    return css


NAVY = "#173b5c"
STEEL = "#2f6690"

# Same values for light and dark mode, so the frosted look stays the same
# even when the visitor's computer is in dark mode
_FROST_COLORS = {}
for _key, _value in {
    "body_text_color": NAVY,
    "body_text_color_subdued": "#4a6b85",
    "block_title_text_color": NAVY,
    "block_label_text_color": NAVY,
    "block_label_background_fill": "rgba(255,255,255,0.7)",
    "block_background_fill": "rgba(255,255,255,0.55)",
    "block_border_color": "rgba(255,255,255,0.85)",
    "border_color_primary": "rgba(23,59,92,0.15)",
    "background_fill_primary": "rgba(255,255,255,0.6)",
    "background_fill_secondary": "rgba(255,255,255,0.35)",
    "input_background_fill": "rgba(255,255,255,0.8)",
    "button_primary_background_fill": STEEL,
    "button_primary_background_fill_hover": "#24527a",
    "button_primary_text_color": "#ffffff",
    "button_secondary_background_fill": "rgba(255,255,255,0.7)",
    "button_secondary_background_fill_hover": "rgba(255,255,255,0.95)",
    "button_secondary_text_color": NAVY,
    "color_accent": STEEL,
    "color_accent_soft": "rgba(47,102,144,0.15)",
}.items():
    _FROST_COLORS[_key] = _value
    if hasattr(gr.themes.Base(), _key + "_dark"):  # not every setting has a dark version
        _FROST_COLORS[_key + "_dark"] = _value

THEMES = {
    # White background, blue buttons, Inter font
    "clean": gr.themes.Base(primary_hue="blue", neutral_hue="slate", font=_font("Inter")),
    # Blue-green gradient buttons, Poppins font
    "ocean": gr.themes.Ocean(font=_font("Poppins")),
    # Purple buttons, soft grey background, DM Sans font
    "violet": gr.themes.Default(primary_hue="violet", neutral_hue="gray", font=_font("DM Sans")),
    # Warm orange buttons, rounded Nunito font
    "warm": gr.themes.Citrus(font=_font("Nunito")),
    # Frosted light-blue background, navy condensed headings, Questrial body font
    # (styled after a Canva presentation template the team liked)
    "frost": gr.themes.Base(primary_hue="blue", neutral_hue="slate",
                            font=[gr.themes.Font("Questrial"), "ui-sans-serif", "system-ui", "sans-serif"],
                            radius_size=gr.themes.sizes.radius_lg).set(**_FROST_COLORS),
}

THEME = THEMES[THEME_CHOICE]

BASE_CSS = """
#header h1 {margin-bottom: 0;}
#header p {margin-top: 4px; opacity: 0.75;}
footer {display: none !important;}
"""

FROST_CSS = """
.gradio-container {
    background:
        radial-gradient(circle at 98% 95%, rgba(31, 98, 160, 0.55), transparent 30%),
        radial-gradient(circle at 0% 0%, rgba(255, 255, 255, 0.9), transparent 40%),
        linear-gradient(120deg, #eef3f5 0%, #dde9ef 45%, #c9dce7 75%, #a9cade 100%) !important;
    min-height: 100vh;
}
.gradio-container h1, .gradio-container h2, .gradio-container h3 {
    font-family: 'Archivo Narrow', sans-serif !important;
    color: #173b5c !important;
    font-weight: 700 !important;
}
.feature {
    background: rgba(255, 255, 255, 0.55); border: 1px solid rgba(255, 255, 255, 0.85);
    border-radius: 16px; padding: 4px 16px;
}
.feature * {background: transparent !important; border: none !important; box-shadow: none !important;}
.block, .form {backdrop-filter: blur(10px);}
#topbar {
    display: flex; justify-content: space-between;
    padding: 14px 28px; margin-bottom: 8px;
    background: rgba(241, 241, 241, 0.85); border-radius: 16px;
    font-size: 14px; color: #173b5c;
}
#hero {display: flex; justify-content: space-between; align-items: flex-start; padding: 8px 28px 4px;}
#hero h1 {font-size: 64px !important; line-height: 1; margin: 0;}
#hero p {font-size: 16px; color: #4a6b85; margin: 6px 0 0;}
#hero .stars {font-size: 34px; color: #ffffff; letter-spacing: 2px;}
"""

CSS = BASE_CSS + (_local_font_css() + FROST_CSS if THEME_CHOICE == "frost" else "")

# ---------------------------------------------------------------------------
# Page text
# ---------------------------------------------------------------------------

HERO_HTML = """
<div id="topbar"><span>ReviewSense</span><span>BAXI 3413 Natural Language Processing</span></div>
<div id="hero">
  <div><h1>ReviewSense</h1><p>Sentiment analysis for online sellers</p></div>
  <div class="stars">&#10059;&#10059;&#10059;</div>
</div>
"""

HEADER_MD = """
# ReviewSense
Sentiment analysis for online sellers
"""

HOME_INTRO_MD = """
## Know what your customers feel, without reading every review

Online sellers collect hundreds of customer reviews, and nobody has time to read
them all. ReviewSense reads them for you. It labels each review as **positive**,
**neutral** or **negative** and shows which parts of your product customers
complain about.
"""

FEATURES = [
    ("Analyse one review", "Paste a review and get its sentiment with a confidence score."),
    ("Upload a CSV", "Label hundreds of reviews at once and see the overall picture."),
    ("Download the results", "Get your file back with a sentiment label on every row."),
    ("Ask the chatbot", "Not sure where to start? The chatbot answers questions and takes you to the right page."),
]

HOW_IT_WORKS_MD = """
## How it works
1. **Clean the text.** The review is lowercased, and links, HTML tags and emojis are removed.
   Negation words such as *not* and *never* are kept, because they change the meaning.
2. **Turn words into numbers.** The model converts the text into features it can read.
3. **Predict the sentiment.** A model trained on 100,000 labelled Amazon food reviews
   decides whether the review is positive, neutral or negative.
"""

# Harith fills in the real numbers once training is done
ABOUT_MD = """
## Dataset
**Amazon Fine Food Reviews** (Kaggle, published by SNAP). We used a random sample of
100,000 reviews. Labels came from the star rating:

| Stars | Label |
|---|---|
| 4 to 5 | Positive |
| 3 | Neutral |
| 1 to 2 | Negative |

About 78% of the reviews are positive, 14% negative and 7% neutral, so we report the
macro F1 score alongside accuracy. Macro F1 gives each class equal weight, so a model
cannot score well by guessing "positive" every time.

## Models
| Model | Accuracy | Macro F1 |
|---|---|---|
| TF-IDF + Logistic Regression (baseline) | 0.820 | 0.668 |
| TF-IDF + LinearSVC | 0.875 | 0.632 |
| DistilBERT (fine-tuned, used in this portal) | 0.899 | 0.730 |

All three models were tested on the same 20,000 held-out reviews. DistilBERT scored
highest on both measures, so the portal uses it. Neutral is the weakest class
(F1 0.44, against 0.80 for negative and 0.96 for positive).

## Limitations
- Trained on English food reviews, so other languages and product types may get less accurate labels.
- Sarcasm and mixed reviews ("great taste but terrible packaging") are hard to label.
- Neutral is the smallest class and the hardest one to predict.

## Team
Built for BAXI 3413 Natural Language Processing, Universiti Teknikal Malaysia Melaka.

| Member | Role |
|---|---|
| Kavindra | Data collection and preprocessing |
| Harith | Model development |
| Raga | Analytics features |
| Alia | Portal, chatbot and integration |
"""

UPLOAD_HELP_MD = """
Upload a **.csv** file with one review per row. Name the review column **review**
(the columns *TextReview* and *Text* also work). Empty rows and repeated reviews are
skipped. Not sure about the format? Download the sample file, look at it, or upload it
as it is.
"""

# Column names accepted as the review text, in order of preference
TEXT_COLUMNS = ["review", "Review", "TextReview", "Text", "text", "comment"]

WORDCLOUD_CHOICES = ["All", "Positive", "Neutral", "Negative"]

# ---------------------------------------------------------------------------
# Functions behind each tab
# ---------------------------------------------------------------------------


def explain(label, conf):
    """Return a one-line, plain-language reading of a prediction."""
    pct = round(conf * 100)
    if conf < 0.6:
        return f"The model leans **{label}** but is unsure ({pct}%). This review is worth reading yourself."
    return f"The model is fairly sure this review is **{label}** ({pct}%)."


def analyse_one(text):
    """Analyse tab: return {label: confidence} for gr.Label, plus an explanation."""
    if not text or not text.strip():
        raise gr.Error("Type or paste a review first.")
    label, conf = predict(text)
    aspects = [a for a in detect_aspects(text) if a != "general"]
    note = explain(label, conf)
    if aspects:
        note += f" It talks about: **{', '.join(aspects)}**."
    return {label.capitalize(): float(conf)}, note


def predict_batch(texts):
    """Connect Harith's predict() to Raga's process_csv(), which expects a
    function that takes a list of reviews and returns one (label, confidence)
    per review."""
    return [predict(text) for text in texts]


def _pick_text_column(file):
    """Return the review column of the uploaded CSV, or raise a friendly error."""
    try:
        header = pd.read_csv(file, nrows=0, encoding="utf-8-sig").columns
    except Exception:
        try:
            header = pd.read_csv(file, nrows=0, encoding="cp1252").columns
        except Exception:
            raise gr.Error("That file could not be read as a CSV.")
    for name in TEXT_COLUMNS:
        if name in header:
            return name
    raise gr.Error('No review text column found. Name the column "review".')


def _summary(df):
    """Short text summary of the labelled reviews."""
    total = len(df)
    counts = df["sentiment"].value_counts()
    lines = [f"**{total:,} reviews analysed**", ""]
    for label in ["positive", "neutral", "negative"]:
        n = int(counts.get(label, 0))
        lines.append(f"- {label.capitalize()}: {n:,} ({100 * n / total:.1f}%)")
    return "\n".join(lines)


def analyse_csv(file):
    """Upload CSV tab: run Raga's pipeline and fill every output on the tab."""
    if file is None:
        raise gr.Error("Upload a .csv file first.")
    column = _pick_text_column(file)
    try:
        df = process_csv(file, text_column=column, predict_fn=predict_batch)
    except (ValueError, FileNotFoundError) as err:
        raise gr.Error(str(err))

    complaints_fig, complaints_table = get_top_complaints(df)
    out = tempfile.NamedTemporaryFile(delete=False, prefix="reviewsense_", suffix="_report.csv")
    out.close()
    export_report(df, out.name)

    # Label columns first so they stay visible next to long reviews
    preview = df.head(50)[["sentiment", "confidence", "aspects", "review"]].copy()
    preview["aspects"] = preview["aspects"].map(", ".join)
    preview["review"] = preview["review"].str.replace(r"<[^>]+>", " ", regex=True)  # hide <br /> etc.
    return (
        df,                              # kept in gr.State for the word cloud filter
        _summary(df),
        plot_sentiment_pie(df),
        complaints_fig,
        complaints_table,
        plot_wordcloud(df),
        gr.Radio(value="All", interactive=True),
        preview,
        out.name,
    )


def update_wordcloud(df, choice):
    """Redraw the word cloud for one sentiment, using the last analysed file."""
    if df is None:
        raise gr.Error("Analyse a file first.")
    return plot_wordcloud(df, None if choice == "All" else choice.lower())


def chat(message, history):
    """Chatbot tab: add the reply to the history and show a 'go to tab' button if needed."""
    if not message or not message.strip():
        return history, "", None, gr.Button(visible=False)
    answer, tab, _ = get_reply(message)
    history = history + [{"role": "user", "content": message},
                         {"role": "assistant", "content": answer}]
    if tab:
        button = gr.Button(f"Go to {TAB_NAMES[tab]} tab", visible=True)
    else:
        button = gr.Button(visible=False)
    return history, "", tab, button


def go_to(tab):
    """Switch to the tab with this id."""
    return gr.Tabs(selected=tab)


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

# analytics_enabled=False: Gradio's usage statistics compare our custom theme with its
# built-in themes, and that comparison crashes on custom font lists (AttributeError:
# 'str' object has no attribute 'name'). Turning it off also stops data being sent to Gradio.
with gr.Blocks(title="ReviewSense", analytics_enabled=False) as demo:
    if THEME_CHOICE == "frost":
        gr.HTML(HERO_HTML)
    else:
        gr.Markdown(HEADER_MD, elem_id="header")

    with gr.Tabs() as tabs:
        # Home ---------------------------------------------------------------
        with gr.Tab("Home", id="home"):
            gr.Markdown(HOME_INTRO_MD)
            with gr.Row():
                start_one = gr.Button("Analyse a review", variant="primary")
                start_csv = gr.Button("Upload a CSV")
                start_chat = gr.Button("Ask the chatbot")
            with gr.Row(equal_height=True):
                for title, text in FEATURES:
                    gr.Markdown(f"**{title}**\n\n{text}", elem_classes="feature")
            gr.Markdown(HOW_IT_WORKS_MD)

        # Analyse ------------------------------------------------------------
        with gr.Tab("Analyse", id="analyse"):
            review_in = gr.Textbox(label="Customer review", lines=4,
                                   placeholder="The cookies arrived fresh and taste great.")
            with gr.Row():
                analyse_btn = gr.Button("Analyse", variant="primary")
                clear_btn = gr.Button("Clear")
            result = gr.Label(label="Sentiment")
            result_note = gr.Markdown()
            gr.Examples(["The cookies arrived fresh and taste great.",
                         "Not worth the price, the coffee tastes stale.",
                         "It's okay, nothing special.",
                         "I don't recommend this, it tastes awful."],
                        inputs=review_in, label="Try an example")

        # Upload CSV ---------------------------------------------------------
        with gr.Tab("Upload CSV", id="upload"):
            gr.Markdown(UPLOAD_HELP_MD)
            gr.DownloadButton("Download sample CSV", value=SAMPLE_CSV, size="sm")
            file_in = gr.File(label="Reviews CSV", file_types=[".csv"])
            csv_btn = gr.Button("Analyse file", variant="primary")
            results_state = gr.State(None)
            summary_out = gr.Markdown()
            with gr.Row(equal_height=True):
                pie_out = gr.Plot(show_label=False)
                complaints_out = gr.Plot(show_label=False)
            complaints_table = gr.Dataframe(label="Top complaints, with the most confident negative review for each",
                                             wrap=True, column_widths=["15%", "15%", "70%"])
            wordcloud_choice = gr.Radio(WORDCLOUD_CHOICES, value="All", label="Word cloud for",
                                        interactive=False)
            wordcloud_out = gr.Plot(show_label=False)
            table_out = gr.Dataframe(label="Preview (first 50 rows)", wrap=True,
                                     column_widths=["12%", "12%", "16%", "60%"])
            download_out = gr.File(label="Download report (CSV)")

        # About --------------------------------------------------------------
        with gr.Tab("About the Model", id="about"):
            gr.Markdown(ABOUT_MD)

        # Chatbot ------------------------------------------------------------
        with gr.Tab("Chatbot", id="chat"):
            chatbot = gr.Chatbot(label="ReviewSense helper", height=380,
                                 value=[{"role": "assistant",
                                         "content": "Hi! Ask me anything about ReviewSense, or pick a question below."}])
            with gr.Row():
                msg = gr.Textbox(placeholder="How do I upload a CSV?", show_label=False, scale=4)
                send = gr.Button("Send", variant="primary", scale=1)
            with gr.Row():
                suggestion_btns = [gr.Button(q, size="sm") for q in SUGGESTIONS]
            go_btn = gr.Button(visible=False)
            target_tab = gr.State(None)

    # Events -----------------------------------------------------------------
    start_one.click(lambda: go_to("analyse"), None, tabs)
    start_csv.click(lambda: go_to("upload"), None, tabs)
    start_chat.click(lambda: go_to("chat"), None, tabs)

    analyse_btn.click(analyse_one, review_in, [result, result_note])
    review_in.submit(analyse_one, review_in, [result, result_note])
    clear_btn.click(lambda: ("", None, ""), None, [review_in, result, result_note])

    csv_btn.click(analyse_csv, file_in,
                  [results_state, summary_out, pie_out, complaints_out, complaints_table,
                   wordcloud_out, wordcloud_choice, table_out, download_out])
    wordcloud_choice.change(update_wordcloud, [results_state, wordcloud_choice], wordcloud_out)

    chat_outputs = [chatbot, msg, target_tab, go_btn]
    send.click(chat, [msg, chatbot], chat_outputs)
    msg.submit(chat, [msg, chatbot], chat_outputs)
    for btn, question in zip(suggestion_btns, SUGGESTIONS):
        btn.click(lambda h, q=question: chat(q, h), chatbot, chat_outputs)
    go_btn.click(go_to, target_tab, tabs)

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS)
