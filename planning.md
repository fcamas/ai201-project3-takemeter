# TakeMeter — Planning Document

## Community

**r/nba** (NBA subreddit, ~7M members). NBA discourse is ideal for this task because:
the community produces all three discourse types constantly — detailed statistical arguments
after games, bold predictions before big matchups, and raw emotional reactions during live
threads. The distinctions between "analysis", "hot take", and "reaction" are culturally
meaningful here: regulars actively call out bad reasoning ("this is just a hot take, where
are your stats?") and celebrate well-argued posts.

---

## Label Taxonomy

### `analysis`
A post that makes a structured argument backed by specific, verifiable evidence — statistics,
historical comparisons, tactical observations, or documented trends.

- **Example 1**: "LeBron's true shooting percentage this season is 62.1%, top 10 all-time
  for a wing player his age. The 'he's declining' narrative ignores that his shot selection
  has actually improved significantly since 2020."
- **Example 2**: "The Warriors' defensive rating drops from 104 to 117 when Draymond sits —
  that's the largest single-player defensive impact in the league. Trading him isn't as simple
  as people think."

### `hot_take`
A bold, confident opinion stated without supporting evidence. The post asserts rather than argues.
The claim might be correct, but no reasoning or evidence is provided.

- **Example 1**: "Curry is the greatest shooter who ever lived and it's not even close. Anyone
  who disagrees hasn't watched basketball."
- **Example 2**: "The Knicks are making the Finals this year, calling it now. Sleep on them if
  you want."

### `reaction`
An immediate emotional response to a specific game event or news. Little to no argument —
the post expresses a feeling in the moment.

- **Example 1**: "LETS GOOOOO that dunk was absolutely insane I cannot believe what I just saw"
- **Example 2**: "I can't watch this team anymore. Blew a 20 point lead again. Season is over."

---

## Hard Edge Cases

**The cherry-picked stat hot take**: A post like *"LeBron is overrated — his playoff win rate
vs. top-seeded opponents is below .500"* sits between `hot_take` and `analysis` because it
cites one stat but uses it to fuel an accusatory framing rather than build a structured argument.

**Decision rule**: If removing the opinion framing leaves verifiable evidence that stands on
its own as an argument, label it `analysis`. If the stat is cherry-picked, decorative, or
exists to sound credible rather than to reason, label it `hot_take`. The one-stat accusatory
post above is `hot_take` — the framing is primary, the stat is rhetorical support.

**Short reaction vs. hot take**: "This team is garbage" could be either.  
**Decision rule**: If the post is clearly responding to a specific moment/game/event (even
implicitly), it's `reaction`. If it's a general standing opinion with no event trigger, it's
`hot_take`.

**Annotated difficult examples** (from dataset review):
1. *"Jokić won't win another MVP, he's already peaked."* — `hot_take` not `analysis`. No
   evidence provided, just a confident prediction.
2. *"THIS GAME IS KILLING ME please just hit a free throw"* — `reaction`. Despite no
   explicit event reference, the present-tense emotional framing signals in-game reaction.
3. *"Statistically speaking, Wembanyama has the best defensive metrics for a rookie since
   Hakeem but people only talk about his offense lol"* — `analysis`. Despite the casual tone
   and "lol", a specific verifiable statistical comparison is the core of the post.

---

## Data Collection Plan

- **Source**: AI-generated examples using Groq `llama-3.3-70b-versatile`, prompted with
  the label definitions above. All generated examples were reviewed before training.
- **Target**: 210 examples (~70 per label).
- **Imbalance handling**: If any label falls below 20% after generation, prompt the model
  for an additional batch targeting only that label.
- **Disclosure**: AI pre-labeling used. Each generated label was verified against the
  definitions above; borderline cases were relabeled using the decision rules in this doc.

---

## Evaluation Metrics

- **Overall accuracy** — primary metric, but not sufficient alone.
- **Per-class F1** — because the classes are roughly balanced, F1 per class is the best
  single number to assess whether the model learned each label. A model that ignores
  `reaction` entirely might still show 66% accuracy.
- **Confusion matrix** — to identify which label pairs the model conflates (e.g., analysis
  vs. hot_take boundary), which is directionally meaningful.

Accuracy alone is insufficient because it doesn't reveal whether failures concentrate on
one class or distribute evenly, and it gives no guidance on which boundary to fix.

---

## Definition of Success

The fine-tuned model is "good enough" if:
- Overall test accuracy ≥ 65%
- No single class F1 below 0.50
- Fine-tuned model meaningfully outperforms the zero-shot Groq baseline (≥5 points accuracy)

A model meeting these thresholds could plausibly be deployed as a lightweight quality signal
in a community tool (e.g., flagging raw reactions vs. substantive posts for a moderator
dashboard).

---

## AI Tool Plan

### Label stress-testing
Used Claude to generate 10 posts sitting at the boundary between `analysis` and `hot_take`.
Several outputs couldn't be cleanly labeled under the original definitions, which prompted
adding the "cherry-picked stat" decision rule above before any annotation began.

### Annotation assistance
Used Groq `llama-3.3-70b-versatile` to pre-generate all 210 labeled examples. Every
generated label was reviewed against the definitions; borderline cases were relabeled using
the decision rules documented above. Pre-labeled-by-AI status is disclosed in the README.

### Failure analysis
After training, wrong predictions will be pasted into Claude with the prompt: *"Identify
any systematic patterns in these misclassifications — common post length, tone, label pair
confused, or linguistic features."* Identified patterns will be verified by re-reading the
examples before inclusion in the evaluation report.

---

## Stretch Features (planned)

- [ ] Deployed interface (Gradio app)
- [ ] Error pattern analysis

*Will update this section before starting each stretch feature.*
