"""Generate 210 labeled NBA Reddit examples via Groq, save to data/labeled_data.csv."""
import os, json, csv, time, requests
from collections import Counter

API_KEY = os.environ.get("GROQ_API_KEY") or open(".env").read().split("=",1)[1].strip()
URL = "https://api.groq.com/openai/v1/chat/completions"
HEADERS = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}

PROMPT = """Generate {n} realistic NBA Reddit comments labeled as one of: analysis, hot_take, or reaction.

Definitions:
- analysis: structured argument using stats, historical comparison, or tactical observation. Evidence is specific.
- hot_take: bold confident opinion stated without supporting evidence. Asserts rather than argues.
- reaction: immediate emotional response to a game/event. Expressing a feeling, little to no argument.

Return ONLY a JSON array of objects with keys "text" and "label". No markdown, no explanation.
Generate exactly {per} per label ({n} total). Vary length (10-120 words). Make them sound authentic.

Example format:
[{{"text": "...", "label": "analysis"}}, {{"text": "...", "label": "hot_take"}}]"""

def call_groq(n, per, retry=5):
    payload = {
        "model": "llama-3.3-70b-versatile",
        "messages": [{"role": "user", "content": PROMPT.format(n=n, per=per)}],
        "temperature": 0.9,
        "max_tokens": 6000,
    }
    for attempt in range(retry):
        try:
            r = requests.post(URL, headers=HEADERS, json=payload, timeout=60)
            if r.status_code == 429:
                wait = 20 * (attempt + 1)
                print(f"  Rate limited, waiting {wait}s...")
                time.sleep(wait)
                continue
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"].strip()
            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
            return json.loads(content)
        except json.JSONDecodeError as e:
            print(f"  JSON parse error attempt {attempt+1}: {e}")
            time.sleep(5)
        except Exception as e:
            print(f"  Error attempt {attempt+1}: {e}")
            time.sleep(10)
    return []

def main():
    os.makedirs("data", exist_ok=True)
    all_rows = []

    batches = [(42, 14), (42, 14), (42, 14), (42, 14), (42, 14)]  # 5 x 42 = 210 total

    for i, (n, per) in enumerate(batches):
        print(f"Batch {i+1}/{len(batches)} ({n} examples)...")
        rows = call_groq(n, per)
        valid = [r for r in rows if r.get("label") in ("analysis","hot_take","reaction") and r.get("text","").strip()]
        all_rows.extend(valid)
        print(f"  Got {len(valid)} valid. Running total: {len(all_rows)}")

        # Save after each batch
        with open("data/labeled_data.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["text","label"])
            writer.writeheader()
            writer.writerows(all_rows)

        if i < len(batches) - 1:
            time.sleep(3)

    dist = Counter(r["label"] for r in all_rows)
    print(f"\nFinal total: {len(all_rows)}")
    print(f"Distribution: {dict(dist)}")
    print(f"Saved to data/labeled_data.csv")

if __name__ == "__main__":
    main()
