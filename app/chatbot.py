"""
chatbot.py - portal help chatbot (owner: Role 4, Alia)

How it works
------------
Each intent has a few example questions. The user's message and every example
question are turned into TF-IDF vectors built from character n-grams (2 to 4
characters inside word boundaries), so small typos such as "uplod" still match.
The intent whose example is most similar by cosine similarity is chosen.

If the best similarity is below THRESHOLD, the bot gives a fallback answer
instead of guessing. THRESHOLD was set with tests/test_chatbot.py: questions
about the portal score above it and unrelated questions score below it.

Each intent can name a target tab. The portal then shows a button that takes
the user to that tab, which covers the brief's requirement that the chatbot
"redirect or guide the user to relevant sections/pages of the website".

To add a question, add an entry to INTENTS with a name, a few example
questions, an answer and (optionally) a tab id from TAB_NAMES. Then run
tests/test_chatbot.py to check nothing else broke.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

TAB_NAMES = {
    "home": "Home",
    "analyse": "Analyse",
    "upload": "Upload CSV",
    "about": "About the Model",
}

THRESHOLD = 0.45

# Short questions shown as clickable buttons under the chat box
SUGGESTIONS = [
    "What is ReviewSense?",
    "How do I upload a CSV?",
    "What model do you use?",
    "What does confidence mean?",
]

INTENTS = [
    {
        "name": "greeting",
        "examples": ["hi", "hello", "hey there", "good morning", "assalamualaikum", "hai"],
        "answer": "Hi! I can help you use ReviewSense. Ask me how to analyse a review, how to upload a CSV, or which model we use.",
        "tab": None,
    },
    {
        "name": "what_is",
        "examples": ["what is reviewsense", "what is this website", "what does reviewsense do",
                     "what is this portal for", "explain this system", "what can this app do"],
        "answer": "ReviewSense reads customer reviews and labels each one as positive, neutral or negative. It is built for online sellers who have too many reviews to read one by one.",
        "tab": "home",
    },
    {
        "name": "who_for",
        "examples": ["who is this for", "who should use this", "target users", "is this for sellers"],
        "answer": "It is made for online sellers, for example shops on Shopee, Lazada or Amazon, who want a quick picture of what customers think about their products.",
        "tab": "home",
    },
    {
        "name": "single_review",
        "examples": ["how do i analyse a review", "check one review", "test a sentence",
                     "where can i type a review", "analyse my text", "try one review"],
        "answer": "Open the Analyse tab, paste one review into the box and press Analyse. You will see the sentiment and how confident the model is.",
        "tab": "analyse",
    },
    {
        "name": "upload_csv",
        "examples": ["how to upload csv", "how do i upload a csv", "analyse many reviews", "upload a file",
                     "bulk analysis", "batch reviews", "analyse all my reviews at once"],
        "answer": "Open the Upload CSV tab and upload a .csv file of reviews. The portal labels every row and shows a summary.",
        "tab": "upload",
    },
    {
        "name": "csv_format",
        "examples": ["what format should my csv be", "which column name", "csv columns required",
                     "file format", "how should i prepare my file", "what should the csv look like"],
        "answer": "Use a .csv file with one review per row. Name the review column \"review\" (\"TextReview\" or \"Text\" also work). Empty rows and repeated reviews are skipped.",
        "tab": "upload",
    },
    {
        "name": "sample_file",
        "examples": ["do you have a sample file", "example csv", "sample data", "can i get a template",
                     "demo file"],
        "answer": "Yes. The Upload CSV tab has a \"Download sample CSV\" button. You can use it as a template or upload it straight away to try the portal.",
        "tab": "upload",
    },
    {
        "name": "download",
        "examples": ["can i download the results", "download report", "export results", "save the output",
                     "get the labelled file"],
        "answer": "Yes. After a CSV is analysed, a report appears under \"Download report (CSV)\" in the Upload CSV tab. It lists each review with its sentiment, confidence and aspects, and opens in Excel.",
        "tab": "upload",
    },
    {
        "name": "confidence",
        "examples": ["what does confidence mean", "what is the confidence score", "what is the percentage",
                     "how sure is the model"],
        "answer": "Confidence is how sure the model is about its label, from 0 to 100%. Below about 60% the model is unsure, so it is worth reading that review yourself.",
        "tab": "analyse",
    },
    {
        "name": "aspects",
        "examples": ["what is aspect detection", "what do customers complain about", "which part of the product",
                     "top complaints", "delivery price packaging"],
        "answer": "Aspect detection finds what a review talks about: delivery, quality (including taste and freshness), price or packaging. The Upload CSV tab shows which aspects get the most complaints, and the Analyse tab lists the aspects in a single review.",
        "tab": "upload",
    },
    {
        "name": "model",
        "examples": ["what model do you use", "which algorithm", "how does it work", "what technique is used",
                     "what is distilbert", "machine learning used"],
        "answer": "We trained two models: TF-IDF with Logistic Regression as the baseline, and a fine-tuned DistilBERT. The About the Model tab compares them.",
        "tab": "about",
    },
    {
        "name": "accuracy",
        "examples": ["how accurate is it", "what is the accuracy", "f1 score", "how good is the model",
                     "model performance"],
        "answer": "The accuracy and F1 score of each model are listed in the About the Model tab.",
        "tab": "about",
    },
    {
        "name": "labels",
        "examples": ["what does neutral mean", "what are the labels", "meaning of positive negative",
                     "sentiment categories", "how are reviews classified"],
        "answer": "Positive means the customer is happy, negative means they are unhappy, and neutral means the review is mixed or has no clear feeling. In our training data, 4-5 stars was positive, 3 stars neutral and 1-2 stars negative.",
        "tab": "about",
    },
    {
        "name": "dataset",
        "examples": ["what data was used", "which dataset", "where is the training data from", "training data",
                     "amazon reviews"],
        "answer": "The models were trained on the Amazon Fine Food Reviews dataset from Kaggle (a 100,000-review sample).",
        "tab": "about",
    },
    {
        "name": "limitations",
        "examples": ["can it detect sarcasm", "is it always correct", "what are the limitations",
                     "why is the result wrong", "weakness of the system"],
        "answer": "The model can be wrong with sarcasm, very short reviews and mixed reviews. It also learned from food reviews, so other product types may get less accurate labels.",
        "tab": "about",
    },
    {
        "name": "language",
        "examples": ["does it support malay", "can it read bahasa melayu", "which languages", "rojak reviews",
                     "other languages"],
        "answer": "The current models were trained on English reviews only, so Malay or mixed-language reviews may get wrong labels.",
        "tab": "about",
    },
    {
        "name": "privacy",
        "examples": ["is my data saved", "do you store my reviews", "privacy", "is my file safe",
                     "do you keep my data"],
        "answer": "Uploaded files are only used to produce your results during the session. They are not stored by the portal.",
        "tab": "home",
    },
    {
        "name": "team",
        "examples": ["who built this", "who made this website", "who are the developers", "team members"],
        "answer": "ReviewSense was built by Alia, Kavindra, Raga and Harith for the BAXI 3413 Natural Language Processing group project at UTeM.",
        "tab": "about",
    },
    {
        "name": "thanks",
        "examples": ["thank you", "thanks", "thx", "bye", "ok thanks", "terima kasih"],
        "answer": "You're welcome. Good luck with your reviews!",
        "tab": None,
    },
]

FALLBACK = ("Sorry, I'm not sure about that. I can answer questions about analysing a review, "
            "uploading a CSV, downloading results, the model, the dataset and accuracy.")

# Build the TF-IDF index once, when the module is imported
_examples, _owner = [], []
for _idx, _intent in enumerate(INTENTS):
    for _ex in _intent["examples"]:
        _examples.append(_ex)
        _owner.append(_idx)

_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=True)
_example_vectors = _vectorizer.fit_transform(_examples)


def match(message):
    """Return (intent_index, similarity) of the closest example question."""
    sims = cosine_similarity(_vectorizer.transform([message]), _example_vectors)[0]
    best = int(sims.argmax())
    return _owner[best], float(sims[best])


def get_reply(message):
    """Return (answer, tab_id or None, intent_name) for a user message."""
    if not str(message).strip():
        return FALLBACK, None, "empty"
    idx, score = match(message)
    if score < THRESHOLD:
        return FALLBACK, None, "fallback"
    intent = INTENTS[idx]
    return intent["answer"], intent["tab"], intent["name"]
