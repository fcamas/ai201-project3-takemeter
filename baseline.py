"""Zero-shot baseline using Groq llama-3.3-70b-versatile on the test set."""
import os, json, csv, random, time, requests
from sklearn.metrics import classification_report, accuracy_score
import numpy as np

SEED = 42
random.seed(SEED)

API_KEY = os.environ.get("GROQ_API_KEY") or open(".env").read().split("=",1)[1].strip()
URL = "https://api.groq.com/openai/v1/chat/completions"
HEADERS = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}

LABEL2ID = {"analysis": 0, "hot_take": 1, "reaction": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
LABEL_NAMES = ["analysis", "hot_take", "reaction"]

PROMPT = """Classify this NBA Reddit comment into exactly one of these labels:

- analysis: structured argument backed by statistics, historical comparison, or tactical observation
- hot_take: bold confident opinion stated without supporting evidence
- reaction: immediate emotional response to a game/event, no argument

Respond with ONLY the label name. No explanation, no punctuation, just the label.

Comment: {text}
Label:"""

def classify(text):
    payload = {
        "model": "llama-3.3-70b-versatile",
        "messages": [{"role": "user", "content": PROMPT.format(text=text[:500])}],
        "temperature": 0,
        "max_tokens": 10,
    }
    for attempt in range(3):
        try:
            r = requests.post(URL, headers=HEADERS, json=payload, timeout=30)
            r.raise_for_status()
            label = r.json()["choices"][0]["message"]["content"].strip().lower()
            label = label.strip(".,!?\"'")
            if label in LABEL2ID:
                return label
            # fuzzy match
            for l in LABEL_NAMES:
                if l in label:
                    return l
            print(f"  Unparseable: '{label}'")
            return None
        except Exception as e:
            print(f"  Error attempt {attempt+1}: {e}")
            time.sleep(2)
    return None

def load_test_split(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["label"] in LABEL2ID:
                rows.append((r["text"].strip(), r["label"]))
    random.shuffle(rows)
    n = len(rows)
    val_end = int(0.85 * n)
    return rows[val_end:]  # same 15% split as train.py

def main():
    test = load_test_split("data/labeled_data.csv")
    print(f"Test set size: {len(test)}")

    preds, trues = [], []
    unparseable = 0

    for i, (text, true_label) in enumerate(test):
        if i % 5 == 0:
            print(f"  {i}/{len(test)}...")
        pred = classify(text)
        if pred is None:
            unparseable += 1
            pred = "hot_take"  # fallback
        preds.append(pred)
        trues.append(true_label)
        time.sleep(0.3)  # rate limit

    acc = accuracy_score(trues, preds)
    report = classification_report(trues, preds, target_names=LABEL_NAMES, output_dict=True)
    print(f"\n--- Baseline (zero-shot llama-3.3-70b) ---")
    print(f"Accuracy: {acc:.3f}")
    print(f"Unparseable: {unparseable}/{len(test)}")
    print(classification_report(trues, preds, target_names=LABEL_NAMES))

    results = {"baseline": {
        "model": "llama-3.3-70b-versatile (zero-shot)",
        "accuracy": acc,
        "per_class": {k: v for k, v in report.items() if k in LABEL_NAMES},
        "unparseable": unparseable,
    }}

    if os.path.exists("evaluation_results.json"):
        with open("evaluation_results.json") as f:
            existing = json.load(f)
        existing.update(results)
        results = existing

    with open("evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Results saved to evaluation_results.json")

if __name__ == "__main__":
    main()
