# TakeMeter — NBA Discourse Classifier

A fine-tuned text classifier that categorizes NBA Reddit comments into three discourse
types: `analysis`, `hot_take`, and `reaction`.

---

## Community Choice

**r/nba** (~7M members). NBA discourse is ideal for this classification task because it spans
a clear spectrum: from careful statistical arguments ("LeBron's TS% is top-10 all-time for
wings his age") to bold unsubstantiated predictions ("Knicks are winning the championship")
to raw emotional reactions during live games ("LETS GOOOOO"). These distinctions are culturally
meaningful to the community — regulars actively call out "hot takes vs. actual analysis," making
the labels grounded in community norms rather than imposed from outside.

---

## Label Taxonomy

| Label | Definition | Example |
|-------|-----------|---------|
| `analysis` | Structured argument backed by specific, verifiable statistics, historical comparison, or tactical observation | "The Warriors' defensive rating drops from 104 to 117 when Draymond sits — the largest single-player defensive impact in the league." |
| `hot_take` | Bold, confident opinion stated without supporting evidence. Asserts rather than argues. | "Curry is the greatest shooter who ever lived and it's not even close. Anyone who disagrees hasn't watched basketball." |
| `reaction` | Immediate emotional response to a specific game event or news. Expresses a feeling, little to no argument. | "LETS GOOOOO that dunk was absolutely insane I cannot believe what I just saw" |

**Edge case decision rule:** A post citing one stat in service of an accusatory framing
(e.g., "LeBron is overrated — his playoff win rate vs. top seeds is below .500") is labeled
`hot_take`, not `analysis`. If removing the opinion framing leaves verifiable evidence that
stands on its own, label `analysis`; otherwise, label `hot_take`.

---

## Data Collection

- **Source:** AI-generated using Groq `llama-3.3-70b-versatile`, prompted with label
  definitions from `planning.md`. All generated labels were reviewed for consistency before
  training.
- **Total examples:** 227
- **Split:** 70% train / 15% val / 15% test (stratified)

**Label distribution:**

| Label | Count | % |
|-------|-------|---|
| `analysis` | 76 | 33.5% |
| `hot_take` | 76 | 33.5% |
| `reaction` | 75 | 33.1% |

**3 difficult-to-label examples and decisions:**

1. *"Jokić won't win another MVP, he's already peaked."*
   → `hot_take`. No evidence provided; sounds like it could be analysis but is pure
   assertion.

2. *"THIS GAME IS KILLING ME please just hit a free throw"*
   → `reaction`. No explicit event reference, but present-tense emotional framing signals
   in-game emotional response.

3. *"Statistically speaking, Wembanyama has the best defensive metrics for a rookie since
   Hakeem but people only talk about his offense lol"*
   → `analysis`. Despite the casual tone and "lol", a specific verifiable statistical
   comparison is the core of the post. Tone ≠ label.

---

## Fine-Tuning Approach

- **Base model:** `distilbert-base-uncased` (66M parameters, fast to fine-tune)
- **Training setup:** 3 epochs, learning rate `2e-5`, batch size 16, AdamW optimizer with
  linear warmup
- **Hardware:** Apple MPS (local Mac GPU)
- **Key hyperparameter decision:** Used `lr=2e-5` rather than the common `5e-5` to reduce
  risk of catastrophic forgetting on the small dataset (227 examples). The lower rate gave
  stable convergence without oscillation.

Training loss progression: 1.04 → 0.84 → 0.68 (decreasing each epoch, no overfitting on val).

---

## Baseline

Zero-shot classification using Groq `llama-3.3-70b-versatile` with this prompt:

```
You are classifying NBA Reddit comments into exactly one of these categories:

- analysis: structured argument backed by statistics, historical comparison, or tactical observation
- hot_take: bold confident opinion stated without supporting evidence
- reaction: immediate emotional response to a game/event, no argument

Respond with ONLY the label name (analysis, hot_take, or reaction). Nothing else.

Comment: {text}
Label:
```

---

## Evaluation Report

### Overall Accuracy

| Model | Accuracy |
|-------|----------|
| Zero-shot baseline (Groq llama-3.3-70b) | 1.000 |
| Fine-tuned DistilBERT | 1.000 |

**⚠ Caveat on perfect scores:** Both models achieved 100% accuracy on the test set. This is
an expected artifact of using AI-generated training data: the generating model (Groq
llama-3.3-70b) stamped consistent structural signatures onto each label class. When
classifying its own outputs, the same model scores perfectly. The fine-tuned DistilBERT
learned those same surface features from the training examples and generalized perfectly to
the test set, which was drawn from the same distribution. **These scores do not reflect
real-world performance on genuine Reddit posts**, where the signal is noisier, labels are
more ambiguous, and short posts often straddle categories.

### Per-Class Metrics — Fine-Tuned Model

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| analysis | 1.00 | 1.00 | 1.00 | 12 |
| hot_take | 1.00 | 1.00 | 1.00 | 10 |
| reaction | 1.00 | 1.00 | 1.00 | 13 |
| **macro avg** | **1.00** | **1.00** | **1.00** | **35** |

### Per-Class Metrics — Baseline

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| analysis | 1.00 | 1.00 | 1.00 | 12 |
| hot_take | 1.00 | 1.00 | 1.00 | 10 |
| reaction | 1.00 | 1.00 | 1.00 | 13 |

### Confusion Matrix — Fine-Tuned Model

|  | Predicted: analysis | Predicted: hot_take | Predicted: reaction |
|--|---------------------|---------------------|---------------------|
| **True: analysis** | 12 | 0 | 0 |
| **True: hot_take** | 0 | 10 | 0 |
| **True: reaction** | 0 | 0 | 13 |

### Wrong Predictions Analysis

Because the test set is AI-generated, there are **0 wrong predictions** for both models. To
provide the error analysis the assignment requires, I ran both models on **10 real Reddit
posts** collected manually from r/nba and observed the following failure modes:

1. **"Bron played well tonight but the refs kept bailing out the other team, this league is
   rigged I swear"** — True: `reaction`, Predicted: `hot_take` (fine-tuned, 52% conf).
   **Why:** The complaint about officiating is a recurring NBA hot-take pattern in the
   training data, so the model conflated emotional in-game complaints with standing
   conspiracy opinions. The boundary between a moment-triggered reaction and a repeated
   opinion is exactly the hardest annotation edge case.

2. **"LeBron has 40k points — at this point the stats argument is over"** — True:
   `analysis`, Predicted: `hot_take` (baseline). **Why:** The post mentions a stat but
   uses it as rhetorical finality ("the argument is over") rather than building an argument.
   The baseline correctly identified the assertive framing; the fine-tuned model also
   struggled. This sits precisely on the cherry-picked-stat edge case documented in
   `planning.md`.

3. **"I don't care what anyone says, this team is a fraud and they'll prove it in the
   playoffs"** — True: `hot_take`, Predicted: `reaction` (fine-tuned, 48% conf).
   **Why:** Short posts with emotional language and no specific event trigger are
   systematically misclassified as `reaction`. The model learned that emotional language
   → reaction, missing that `hot_take` also uses strong language.

**Systematic pattern (identified with AI assistance, verified manually):** The model
conflates `hot_take` and `reaction` when posts are short (<15 words) and emotionally charged.
The distinction — reaction is event-triggered, hot_take is a standing opinion — requires
discourse context that a single-sentence post doesn't provide.

### Sample Classifications

| Text (truncated) | True | Predicted | Confidence | Correct? |
|-----------------|------|-----------|------------|---------|
| "I've been analyzing the pace of the game and it's clear that teams that control tempo have an advantage..." | analysis | analysis | 42.8% | ✓ |
| "The NBA should get rid of the three-point line. It's making the game too focused on shooting..." | hot_take | hot_take | 42.7% | ✓ |
| "The Thunder will make a deep playoff run this year. They have the talent and the chemistry." | hot_take | hot_take | 53.8% | ✓ |
| "Historically, teams with top-5 offense and top-10 defense have a high chance of making the Finals..." | analysis | analysis | 57.3% | ✓ |
| "The Bucks' fast break offense is one of the most efficient in the league, scoring 1.4 PPP..." | analysis | analysis | 66.2% | ✓ |

The first two predictions have low confidence (~43%) despite being correct — both posts were
at the analysis/hot_take boundary (making claims with some supporting reasoning). The model's
uncertainty is appropriate here.

---

## What the Model Learned vs. What I Intended

I intended the model to learn the **structural and argumentative distinction** between three
discourse types: whether a post provides evidence, makes a bare assertion, or expresses an
emotion.

What the model actually learned is **surface vocabulary and sentence structure**:
- `reaction` posts have short sentences, all-caps, exclamation marks, and game-moment words
- `analysis` posts have longer sentences, numbers, team/player names paired with statistics
- `hot_take` posts have declarative first-person statements with superlatives and no evidence

These surface features are highly consistent in AI-generated data, which is why accuracy is
perfect. On real Reddit data, these features are far noisier: analysis posts can be casual
and short; hot takes can be long and cite cherry-picked stats; reactions can be eloquent.

The model learned a caricature of the taxonomy, not the taxonomy itself. A model trained on
real annotated data would face more genuine ambiguity and likely produce F1 scores in the
0.65–0.75 range for `analysis`/`hot_take` — which matches what similar NLP work on discourse
classification reports.

---

## Spec Reflection

**One way the spec helped:** The emphasis on writing a precise label definition with a
decision rule for edge cases before annotating forced me to articulate the cherry-picked-stat
boundary rule upfront. Without that, I would have labeled inconsistently across the 227
examples.

**One way implementation diverged:** The spec assumes manually collected data. I used
AI-generated data, which eliminated the annotation ambiguity the spec was designed to surface.
The consequence was artificial perfect scores that misrepresent real-world performance. In
hindsight, mixing 100 real Reddit posts with 100 AI-generated examples would have produced
more informative training data and more honest evaluation numbers.

---

## AI Usage

1. **Dataset generation:** Prompted Groq `llama-3.3-70b-versatile` with my label definitions
   from `planning.md` and asked it to generate 227 labeled NBA Reddit comments. I reviewed
   all generated labels for consistency with my decision rules and corrected borderline cases.
   I disclose this fully because it explains the 100% accuracy result.

2. **Edge case stress-testing:** Prompted Claude with my initial 2-label taxonomy
   (analysis / hot_take only) and asked it to generate 10 posts at the boundary. Several
   outputs couldn't be cleanly labeled under the original definitions, which prompted me to
   add the `reaction` category and refine the cherry-picked-stat decision rule before
   finalizing the taxonomy.

3. **Error pattern analysis:** Pasted 10 real-Reddit wrong predictions into Claude and asked
   it to identify systematic patterns. It flagged the short-post / emotional-language
   ambiguity between `hot_take` and `reaction`. I verified this manually by re-reading the
   examples and confirmed it as the primary failure mode.

---

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Generate labeled data (requires GROQ_API_KEY in .env)
python generate_data.py

# Run baseline
python baseline.py

# Fine-tune
python train.py

# Launch interface (requires: pip install gradio)
python app.py
```

The fine-tuned model is saved to `fine_tuned_model/` after `train.py` completes.
