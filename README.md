# ReviewSense system manual

ReviewSense is a web portal that labels customer reviews as positive, neutral or negative. It is built for online sellers who receive more reviews than they can read. The portal runs on Gradio and was built for the BAXI 3413 Natural Language Processing group project at Universiti Teknikal Malaysia Melaka.

## Features

The portal has five tabs. Home explains what the system does and links to the other tabs. Analyse labels a single review and shows the model's confidence. Upload CSV labels every review in a CSV file and finds the aspects each review talks about. It then shows a sentiment pie chart, the aspects with the most complaints, a word cloud that can be filtered by sentiment, and a report the user can download. About the Model describes the dataset, the two models and their results. Chatbot answers common questions about the portal and offers a button that opens the tab the question is about.

## Folder structure

```
baxi3413-sentiment-analysis-portal/
├── data/                  training data (Kavindra)
├── notebooks/             preprocessing and training notebooks
├── models/                saved model files (Harith)
├── app/
│   ├── app.py             Gradio layout and events (Alia)
│   ├── chatbot.py         help chatbot (Alia)
│   ├── model.py           predict() function (Harith)
│   ├── analytics.py       CSV processing, aspect detection and charts (Raga)
│   ├── demo_reviews.csv   sample file offered on the Upload CSV tab
│   ├── fonts/             font files for the frost theme
│   └── requirements.txt   Python packages the portal needs
├── tests/
│   ├── test_chatbot.py    checks the chatbot against reworded questions
│   └── test_analytics.py  runs the analytics pipeline on 10 sample reviews (Raga)
└── README.md              this manual
```

## Requirements

The portal needs Python 3.10 or newer and the packages in `app/requirements.txt`: Gradio 6, pandas, scikit-learn, Matplotlib and WordCloud. A computer with 4 GB of RAM is enough for the TF-IDF model. The DistilBERT model needs more memory and also needs the `transformers` and `torch` packages, which Harith adds to `requirements.txt` when that model is plugged in.

## Installing and running on your own computer

1. Download or clone the repository.

   ```
   git clone https://github.com/StygianAngel24/baxi3413-sentiment-analysis-portal.git
   cd baxi3413-sentiment-analysis-portal
   ```

2. (Optional) Create a virtual environment so the packages do not mix with other projects.

   ```
   python -m venv venv
   venv\Scripts\activate        (Windows)
   source venv/bin/activate     (macOS or Linux)
   ```

3. Install the packages.

   ```
   pip install -r app/requirements.txt
   ```

4. Start the portal.

   ```
   cd app
   python app.py
   ```

5. Open http://127.0.0.1:7860 in a web browser. Press Ctrl+C in the terminal to stop the portal.

## Running on Google Colab

Upload the `app` folder to Colab, then run these two cells.

```
!pip install -q -r app/requirements.txt
```

```
%cd app
import app
app.demo.launch(share=True, theme=app.THEME, css=app.CSS)
```

Colab prints a public link ending in `gradio.live`. The link works for 72 hours, or until the Colab session stops.

## Using the portal

To check one review, open the Analyse tab, paste the review and press Analyse. The label and confidence appear below the box. A confidence under 60% means the model is unsure.

To check many reviews, open the Upload CSV tab. The file must be a CSV with one review per row in a column named `review`. Columns named `TextReview` or `Text` are also accepted. Press Analyse file. Empty rows and repeated reviews are skipped, and the rest are analysed in batches of 64. The tab then shows a summary, a sentiment pie chart, a bar chart and table of the aspects with the most complaints, a word cloud, a preview of the first 50 rows and a download link. Choosing Positive, Neutral or Negative above the word cloud redraws it for that sentiment only. The downloaded report has four columns (review, sentiment, confidence and aspects) and opens correctly in Excel. The Download sample CSV button gives a ready-made file in the correct format.

The Analyse tab also lists the aspects a single review talks about.

To ask a question, open the Chatbot tab and type it, or press one of the suggested questions. When the answer is about another tab, a button appears that opens that tab.

## How the parts connect

`app.py` calls the functions below and does not depend on how they work inside. Each owner can change their own file as long as the function keeps the same inputs and outputs.

| Function | File | Input | Output |
|---|---|---|---|
| `predict(text)` | model.py | one review as a string | `(label, confidence)`, where label is "positive", "neutral" or "negative" and confidence is between 0 and 1 |
| `process_csv(path, text_column, predict_fn)` | analytics.py | the uploaded file, its review column, and a function that labels a list of reviews | DataFrame with columns review, sentiment, confidence and aspects |
| `plot_sentiment_pie(df)`, `plot_wordcloud(df, sentiment)`, `get_top_complaints(df)` | analytics.py | the DataFrame from `process_csv` | Matplotlib figures (and a table for the complaints) |
| `export_report(df, path)` | analytics.py | the DataFrame and a file path | the path of the saved CSV |
| `detect_aspects(text)` | analytics.py | one review | list of aspects, or `["general"]` |
| `get_reply(message)` | chatbot.py | the user's question | `(answer, tab_id, intent_name)`, where tab_id is None when no tab applies |

`app.py` passes Harith's model to Raga's pipeline through `predict_batch()`, which calls `predict()` once per review. So when `predict()` changes, the Upload CSV tab uses the new model automatically.

The TF-IDF model must clean each review with the same `clean_and_tokenize()` function that was used on the training data. If the cleaning differs, the words the model sees when predicting will not match the words it learned from.

## How the chatbot works

The chatbot is retrieval based. Each intent in `chatbot.py` has a few example questions and one answer. The user's message and the example questions are turned into TF-IDF vectors made of character n-grams, two to four characters long. Character n-grams let the chatbot match words with small typos, such as "uplod" for "upload". The chatbot picks the intent whose example has the highest cosine similarity to the message. When the highest similarity is below 0.45, it gives a fallback answer instead of guessing.

The chatbot has 19 intents. `tests/test_chatbot.py` checks it against 32 questions that do not appear in `chatbot.py`, 26 about the portal and 6 off-topic. On 26 December 2026 it answered 30 of the 32 correctly. One miss was "does it work for malay reviews", which matched the model intent. The other was "recommend a good movie", which should have fallen back but matched the accuracy intent because it shares many letter patterns with the example "how good is the model". To run the check:

```
python tests/test_chatbot.py
```

To add a question, add an entry to `INTENTS` in `chatbot.py` with a name, a few example questions, an answer and, if it fits, a tab id. Run the test again afterwards.

## Deploying to Hugging Face Spaces

1. Sign in at huggingface.co and create a new Space. Choose Gradio as the SDK and the free CPU hardware.
2. Upload the contents of the `app` folder (not the folder itself) and any model files `model.py` loads. The training data is not needed.
3. Make sure `requirements.txt` lists every package the model needs.
4. Spaces builds the portal and gives it a public address in the form `https://huggingface.co/spaces/<username>/<space-name>`.

Model files larger than 100 MB, such as DistilBERT, should be stored in a Hugging Face model repository and downloaded by `model.py` when the portal starts.

## Changing the look

The theme and font are set near the top of `app.py`. The default, `"frost"`, has a frosted light-blue background with Archivo Narrow headings and Questrial body text. Both fonts are stored in `app/fonts` and embedded in the page, so the portal looks the same without an internet connection. They are released under the SIL Open Font License (see the licence files in that folder). To use another look, change `THEME_CHOICE` to `"clean"` (Inter font, blue), `"ocean"` (Poppins font, blue-green), `"violet"` (DM Sans font, purple) or `"warm"` (Nunito font, orange), then restart the portal.

## Troubleshooting

| Problem | Cause and fix |
|---|---|
| `ModuleNotFoundError: No module named 'gradio'` | The packages are not installed. Run `pip install -r app/requirements.txt`. |
| `ModuleNotFoundError: No module named 'model'` | The portal was started from the wrong folder. Run `python app.py` inside the `app` folder. |
| Port 7860 is already in use | Another copy of the portal is running. Stop it, or run `demo.launch(server_port=7861)`. |
| "No review text column found" | The CSV has no column named `review`, `TextReview` or `Text`. Rename the review column. |
| "That file could not be read as a CSV" | The file is not a valid CSV, for example an Excel file renamed to .csv. Save it again as CSV from Excel or Google Sheets. |
| Labels look wrong for most reviews | `model.py` may still hold the word-list placeholder, or the TF-IDF model is getting text cleaned differently from the training data. |
