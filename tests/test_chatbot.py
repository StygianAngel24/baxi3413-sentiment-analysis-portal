"""
test_chatbot.py - checks how well the chatbot matches questions to intents.

None of the questions below appear in chatbot.py. They are reworded the way a
real user might ask, some with typos, so the result shows how the chatbot copes
with new wording. Off-topic questions should get the fallback answer.

Run from the project folder:   python tests/test_chatbot.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app"))
from chatbot import THRESHOLD, get_reply, match, INTENTS  # noqa: E402

CASES = [
    ("hello there", "greeting"),
    ("what's this site about", "what_is"),
    ("what is review sense", "what_is"),
    ("who is this tool made for", "who_for"),
    ("how can i check a single review", "single_review"),
    ("where do i type my review", "single_review"),
    ("how do i uplod my csv file", "upload_csv"),
    ("can i analyse lots of reviews together", "upload_csv"),
    ("what column name should the csv have", "csv_format"),
    ("how do i format my file", "csv_format"),
    ("is there an example csv i can use", "sample_file"),
    ("how can i download my results", "download"),
    ("can i export the labelled data", "download"),
    ("what does the confidence score mean", "confidence"),
    ("what do my customers complain about most", "aspects"),
    ("which model is used", "model"),
    ("what algorithm does it use", "model"),
    ("how accurate is the model", "accuracy"),
    ("what's the f1 score", "accuracy"),
    ("what does neutral mean here", "labels"),
    ("which dataset did you train on", "dataset"),
    ("can it understand sarcasm", "limitations"),
    ("does it work for malay reviews", "language"),
    ("do you save my data", "privacy"),
    ("who made this website", "team"),
    ("thanks a lot", "thanks"),
    # off-topic: should fall back
    ("what is the weather today", "fallback"),
    ("how to cook rice", "fallback"),
    ("who won the football match", "fallback"),
    ("tell me a joke", "fallback"),
    ("recommend a good movie", "fallback"),
    ("what time is it", "fallback"),
]


def main():
    correct = 0
    print(f"Threshold: {THRESHOLD}\n")
    print(f"{'question':45} {'expected':14} {'got':14} score")
    for question, expected in CASES:
        _, _, got = get_reply(question)
        _, score = match(question)
        ok = got == expected
        correct += ok
        print(f"{question:45} {expected:14} {got:14} {score:.2f} {'' if ok else '  <-- wrong'}")
    print(f"\n{correct}/{len(CASES)} correct ({100 * correct / len(CASES):.0f}%), "
          f"{len(INTENTS)} intents")


if __name__ == "__main__":
    main()
