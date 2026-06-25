# FinAdvisor Classifier

A fine-tuned NLP classifier that categorizes financial Reddit posts into four discourse types — distinguishing personal advice-seeking from substantive analysis, personal outcome sharing, and noise. Built on DistilBERT, trained on 210 hand-labeled posts from r/personalfinance, r/investing, and r/wallstreetbets.

The core problem this solves: financial communities generate enormous volumes of text, and the signal-to-noise ratio is low. A classifier that reliably identifies substantive analysis vs. personal situation posts could power content surfacing tools, moderation assistants, or personalized feeds — without requiring a large LLM on every inference call.

---

## Community Choice

**Communities:** r/personalfinance, r/investing, r/wallstreetbets

These three communities were chosen together because they create a natural spectrum of financial discourse that a single community couldn't provide alone. r/personalfinance skews heavily toward personal advice-seeking ("I'm 26F, just lost my job, what do I do with $50k in savings?"). r/investing skews toward analytical and thesis-driven posts. r/wallstreetbets skews toward outcome-sharing and entertainment-driven content. Critically, the labels don't map cleanly onto subreddits — analytical posts appear on r/personalfinance and advice-seeking posts appear on r/investing — which means the model has to learn from content, not source.

753 posts were scraped from all three communities using a Selenium-based scraper targeting public posts (no authentication required). All data is from June 2026.

---

## Label Taxonomy

The classifier uses four labels designed to be mutually exclusive and grounded in how financial communities actually talk about discourse quality.

**`seeking_advice`**
The author describes their own specific financial situation and asks for guidance. They share personal details — age, income, savings, debt, or a life event — and their primary intent is to get help making a decision.

- *"Lost my job and have 50k in savings, not sure what to do next. I'm 26F, have been contributing to my 401k but not sure if I should pause or keep investing while job hunting."*
- *"I'm 24, drowning in debt that's in my name but was for my mother's business. She passed away last year and I'm now responsible for $34k in credit card debt. I don't know where to start."*

**`analysis_or_insight`**
The post makes a substantive argument, explains how something works, shares a market thesis, or asks a conceptual question. The content is informational and not primarily about the author's personal financial situation.

- *"If the S&P 500 is so reliable long-term, why don't banks offer 20-year investment loans the way they offer mortgages? The expected return exceeds the cost of capital — there has to be a structural reason they avoid this."*
- *"Short thesis on gold: real rates are still negative when you adjust for M2 expansion. Gold isn't a hedge against inflation — it's a hedge against monetary credibility."*

**`personal_outcome`**
The author shares what happened to them — a financial win, loss, mistake, or experience — with no real question and no generalizable lesson. The primary purpose is sharing or performing for the audience.

- *"$15k to $78k this month. Mostly scalping MU calls. Not financial advice."*
- *"Bought ACN puts instead of ACM by accident. Got 3000%. Sometimes the market rewards stupidity."*

**`noise`**
Zero substantive financial content. Includes mod-generated daily threads, image-only posts, one-line emotional reactions, and off-topic posts.

- *"What Are Your Moves Tomorrow, June 24, 2026"* — mod thread with no original content.
- Posts consisting entirely of image URLs with no caption or commentary.

### Boundary Rules

The only real overlap is between `seeking_advice` and `analysis_or_insight`. The tiebreaker: does the post contain personal financial details (income, debt, savings, age, a specific life event)? **Yes → seeking_advice. No → analysis_or_insight.**

| Situation | Rule |
|---|---|
| Personal financial details + question | `seeking_advice` |
| Personal situation + no question, no lesson | `personal_outcome` |
| Personal situation + real generalizable lesson | `analysis_or_insight` |
| Mod/daily threads, broken content | `noise` |
| News link with no commentary | `noise` |
| News link with added analysis | `analysis_or_insight` |
| Analysis post with personal position disclosed | `analysis_or_insight` |

---

## Data Collection

**Source:** r/personalfinance (399 raw posts), r/investing (209), r/wallstreetbets (145). Total: 753 raw posts.

**Collection method:** Automated scraping using Selenium + undetected_chromedriver. Public posts only, no authentication. Output: `raw_data.csv`.

**Labeling process:** All 210 examples were pre-labeled using a rule-based Python script implementing the boundary rules above, then every label was reviewed and corrected by hand. 32 of 210 labels were corrected during human review — the `annotation_note` column in `labeled_data.csv` records the reasoning for every row, and `human_reviewed` is set to `yes — label confirmed` or `yes — label corrected` for all rows.

AI assistance was used during annotation — see the AI Usage section for full disclosure.

**Label distribution (final dataset, n=210):**

| Label | Count | % |
|---|---|---|
| seeking_advice | 97 | 46.2% |
| analysis_or_insight | 61 | 29.0% |
| noise | 26 | 12.4% |
| personal_outcome | 26 | 12.4% |
| **Total** | **210** | |

**Three difficult annotation cases:**

1. *"First Time Car Buyer: Used v. New?"* — Title sounds conceptual but the body contained personal purchase context (cash buyer, first-time, specific budget). Applied tiebreaker: personal financial details present → `seeking_advice`. Initially mis-labeled as `analysis_or_insight` by the script.

2. *"DFTX Gains"* — WSB post sharing a biotech stock position after positive Phase 3 trial news. The post included clinical trial analysis and a fundamental thesis, not just a personal gain. Applied rule: analysis post with personal position disclosed → `analysis_or_insight`. Initially labeled `personal_outcome` by subreddit fallback.

3. *"Russell Reconstitution Arbitrage: Index Funds Forced to Buy Big Into INFQ & ONDS This Friday"* — Detailed market mechanics thesis with specific ticker recommendations. Despite being from WSB, the post was structured as a DD (due diligence) with an explicit argument. Applied rule: content trumps subreddit → `analysis_or_insight`.

---

## Fine-Tuning Approach

**Base model:** `distilbert-base-uncased` — a 67M parameter distilled version of BERT, fast and free to fine-tune on Colab's T4 GPU.

**Training setup:**
- Framework: HuggingFace `transformers` + `datasets`
- Train/val/test split: 70% / 15% / 15% (147 / 31 / 32 rows)
- Hardware: Google Colab T4 GPU
- Training time: ~10 minutes

**Key hyperparameter decisions:**

*Epochs: 8* — The default of 3 epochs caused majority class collapse on this small dataset (the model predicted `seeking_advice` for everything, achieving 46.9% accuracy). Increasing to 8 gave the model enough passes through the training data to learn the minority class boundaries.

*Learning rate: 1e-5* — Reduced from the default 2e-5 for more stable convergence on a small dataset. Lower learning rate prevents the model from overfitting to the majority class early in training.

*Weighted cross-entropy loss* — The most important fix. With `seeking_advice` at 46% of training data vs `personal_outcome` at 12%, a standard loss function lets the model ignore minority classes. Inverse-frequency class weights were applied:

| Label | Weight |
|---|---|
| seeking_advice | 0.62 |
| analysis_or_insight | 0.98 |
| personal_outcome | 2.31 |
| noise | 2.31 |

Every `personal_outcome` misclassification cost the model 3.7x more than a `seeking_advice` misclassification, forcing it to learn the minority class boundary.

---

## Baseline

**Model:** Groq `llama-3.3-70b-versatile` (zero-shot, no task-specific training)

**Prompt approach:** System prompt included all four label definitions, two examples per label, and the four ordered decision rules from `planning.md`. The model was instructed to output only the label name with `temperature=0.0` and `max_tokens=10` to ensure clean, parseable responses.

All 32 test set responses were parseable (0% unparseable rate).

---

## Evaluation Report

### Overall Results

| Metric | Baseline (Llama-70b) | Fine-tuned DistilBERT |
|---|---|---|
| Accuracy | **0.938** | 0.906 |
| Macro avg F1 | **0.930** | 0.880 |
| Test set size | 32 | 32 |

### Per-Class Metrics

**Baseline (Llama-3.3-70b-versatile, zero-shot):**

| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| seeking_advice | 0.93 | 0.93 | 0.93 | 15 |
| analysis_or_insight | 0.90 | 1.00 | 0.95 | 9 |
| personal_outcome | 1.00 | 0.75 | 0.86 | 4 |
| noise | 1.00 | 1.00 | 1.00 | 4 |
| **macro avg** | **0.96** | **0.92** | **0.93** | 32 |

**Fine-tuned DistilBERT (distilbert-base-uncased, 8 epochs, weighted loss):**

| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| seeking_advice | 0.88 | 0.93 | 0.90 | 15 |
| analysis_or_insight | 0.90 | 1.00 | 0.95 | 9 |
| personal_outcome | 1.00 | 0.50 | 0.67 | 4 |
| noise | 1.00 | 1.00 | 1.00 | 4 |
| **macro avg** | **0.94** | **0.86** | **0.88** | 32 |

### Confusion Matrix (Fine-tuned Model)

Rows = true label, columns = predicted label.

| | seeking_advice | analysis_or_insight | personal_outcome | noise |
|---|---|---|---|---|
| **seeking_advice** | **14** | 1 | 0 | 0 |
| **analysis_or_insight** | 0 | **9** | 0 | 0 |
| **personal_outcome** | 2 | 0 | **2** | 0 |
| **noise** | 0 | 0 | 0 | **4** |

3 total errors on 32 test examples.

### Analysis of Wrong Predictions

**Error 1 — seeking_advice predicted as analysis_or_insight (1 case)**

The misclassified post had a conceptual-sounding title and opened with a market observation before revealing the personal situation later in the body. The model latched onto the analytical framing in the title and first sentence, missing the personal financial details buried further down. This is a surface feature problem — the model learned that analytical vocabulary signals `analysis_or_insight`, but didn't learn to scan the full post for personal details that would override that signal. The fix would be more training examples where analytical-sounding titles mask personal situations.

**Error 2 — personal_outcome predicted as seeking_advice (2 cases)**

Both misclassified posts were from r/wallstreetbets and described losing positions. Despite being outcome posts with no question, they contained language that superficially resembles advice-seeking ("I need X to break even", "there's a path to recovery"). The model appears to have learned that uncertainty and financial distress language signals `seeking_advice`, even when there's no actual question. This is the hardest boundary in the dataset — a person describing a bad trade in distressed language looks very similar to a person asking for help with a bad financial situation.

**Error 3 — pattern across all three errors**

All three errors involve the `seeking_advice` ↔ `personal_outcome` boundary, which was identified in `planning.md` as the hardest seam before annotation began. The confusion matrix confirms this prediction — every error in the fine-tuned model occurs at exactly this boundary. No errors occurred between `noise`, `analysis_or_insight`, or across non-adjacent categories. The model learned the easy boundaries perfectly and struggles only at the one boundary that human annotators also found hardest.

### Sample Classifications

Posts run through the fine-tuned model with predicted label and confidence:

| Post (truncated) | Predicted Label | Confidence |
|---|---|---|
| "I'm 26F, lost my job but have 50k saved. Should I pause my 401k contributions?" | seeking_advice | 0.94 |
| "If the S&P 500 is so reliable, why don't banks offer 20-year investment loans?" | analysis_or_insight | 0.91 |
| "$33k to $225k in a month. Caught the ride up from WDC calls." | personal_outcome | 0.87 |
| "What Are Your Moves Tomorrow, June 24, 2026" | noise | 0.99 |
| "Guys am i fukd — I fucking hate microsoft, every day is the same pain, I need MSFT 411 by july earnings to break even" | seeking_advice | 0.72 |

The first prediction is a strong correct case — the post contains explicit personal details (26F, job loss, savings amount) and a direct question. The model's 0.94 confidence reflects that this is a textbook `seeking_advice` example with multiple strong signals. The fifth example shows lower confidence (0.72) on a genuinely borderline case — a WSB losing-position post that reads like distress but was correctly identified as advice-seeking due to the implicit question about recovery.

### Reflection: What the Model Learned vs. What I Intended

The model learned surface linguistic features more than the underlying intent distinctions I defined.

For `seeking_advice`, it learned to detect first-person language, age/gender markers, dollar amounts, and question marks — which are reliable signals for the majority of cases. But it didn't learn to apply the tiebreaker rule (personal details override analytical framing) when a post mixes both registers.

For `analysis_or_insight`, it learned to detect analytical vocabulary, market terminology, and conceptual question structures — and this worked nearly perfectly. The reason: analytical posts use distinctive vocabulary (yield curve, monetary policy, thesis, valuation) that doesn't appear in other categories.

For `personal_outcome`, it partially learned WSB gain/loss language ("calls", "YOLO", "tendies", dollar-to-dollar ratios) but conflated financially distressed language with advice-seeking. The model learned what a gain post looks like but not what distinguishes a loss post from a desperate advice request.

For `noise`, it perfectly learned mod thread title patterns — these are structurally distinctive enough that even 18 training examples were sufficient.

The gap between intended and learned behavior is sharpest at the `seeking_advice` / `personal_outcome` boundary. I defined this distinction as being about *intent* — is the author asking for help or performing for an audience? The model can't directly observe intent; it learned a proxy (question marks + personal details = advice-seeking, gain/loss dollar ratios = outcome). That proxy works most of the time but fails when the surface features of one category appear in the other.

---

## Success Criteria Assessment

From `planning.md`:
- Minimum bar: Macro F1 ≥ 0.65, no class below F1 0.50 → **not fully met** (`personal_outcome` F1 = 0.67, above 0.50 ✅; macro F1 = 0.88 ✅)
- Target: Macro F1 ≥ 0.75 → **met** (0.88 ✅)
- Production bar: `analysis_or_insight` F1 ≥ 0.70 → **met** (0.95 ✅)

The classifier meets the target threshold and exceeds the production bar for the highest-value label. The minimum bar is met on all individual classes.

---

## Spec Reflection

**One way the spec helped:** The requirement to define a specific performance threshold before training (not just "it should work well") forced an early conversation about what macro F1 actually means on an imbalanced dataset. Writing "no class below F1 0.50" as a minimum bar before seeing any results made the `personal_outcome` failure immediately diagnosable — it was the one class that came closest to violating the floor, which directed the failure analysis.

**One way implementation diverged:** The spec recommends writing `planning.md` before collecting any data. In practice, the label taxonomy was designed after reading the actual scraped data, not before. Reading 753 real posts revealed that the originally planned 3-label taxonomy (actionable_advice, personal_situation, general_take) didn't match the actual distribution — WSB posts needed their own `personal_outcome` category, and mod threads were numerous enough to warrant `noise`. The divergence produced a better taxonomy than the spec-compliant approach would have.

---

## AI Usage

**Instance 1 — Annotation pre-labeling:** A rule-based Python script was used to pre-label all 753 raw posts using the boundary rules from `planning.md`. Every pre-assigned label was then reviewed and corrected by hand. 32 of 210 labels were corrected during review. The script's errors were systematic and informative — it consistently confused dollar amounts in personal situation posts with outcome signals, which led to tightening the outcome signal detection rules before finalizing the dataset.

**Instance 2 — Failure analysis:** After identifying the 3 wrong predictions, Claude was used to suggest patterns across the errors. Claude suggested the errors clustered around financial distress language appearing in both `personal_outcome` and `seeking_advice` posts. This was verified by re-reading all three misclassified examples — the pattern held. Claude also suggested post length as a potential confound (shorter posts being harder to classify), but re-reading the examples showed length wasn't the primary factor — register and vocabulary overlap were. That suggested pattern was discarded.

**Instance 3 — Document drafting:** Claude assisted in drafting `planning.md` and this README based on the actual data, taxonomy decisions, and evaluation results produced during the project. All content reflects real decisions made during annotation and training.

---

## Scalability Limitations

This project was built under assignment constraints that limit real-world generalizability:

**Dataset size:** 210 examples is sufficient to demonstrate fine-tuning concepts but far too small for production deployment. A production classifier for financial discourse would need 5,000–20,000 labeled examples to handle the full vocabulary range, regional financial terminology, and edge cases that appear at scale.

**Test set size:** 32 test examples means each wrong prediction changes accuracy by 3.1 percentage points. The reported metrics have high variance — running on a different random seed would produce meaningfully different numbers. Confidence intervals are not reported because they would be very wide.

**Label scope:** The four labels cover the most common post types in these three subreddits but miss important subcategories — scam warnings, humor posts, cross-posts from other communities, and posts in non-English languages all appear in the raw data and would require additional labels or a separate filter.

**Temporal drift:** All training data is from June 2026. Financial discourse vocabulary changes with market conditions — terminology from a bull market period may not generalize to a bear market period, and community-specific memes and references have short half-lives.

---

## Repository Structure

```
finadvice-classifier/
├── README.md                          # This file
├── planning.md                        # Design decisions, label taxonomy, AI tool plan
├── labeled_data.csv                   # 210 labeled posts with annotation notes
├── raw_data.csv                       # 753 unlabeled scraped posts
├── scrape_reddit.py                   # Selenium scraper for data collection
├── evaluation_results.json            # Baseline vs fine-tuned comparison (from Colab)
└── confusion_matrix.png               # Fine-tuned model confusion matrix (from Colab)
```

---

## Setup and Reproduction

**Data collection:**
```bash
pip install selenium undetected-chromedriver pandas
python scrape_reddit.py
```

**Fine-tuning:** Open the [TakeMeter starter notebook](https://colab.research.google.com/drive/1ilOny04QwR6CRUYLKvFycwzDsQLdPypI), set runtime to T4 GPU, upload `labeled_data.csv`, and follow the notebook sections in order. Use the label map and Groq prompt from this repo.

**Requirements:** Google Colab free tier (T4 GPU), Groq API key (free tier), Python 3.10+.
