# FinAdvisor Classifier — Planning Document

## Project Overview

FinAdvisor Classifier is a fine-tuned text classifier that evaluates the nature and quality of financial discourse across Reddit communities. The classifier distinguishes between four types of posts: people seeking personal financial advice, substantive analysis or conceptual insight, personal outcome sharing (wins/losses/experiences), and noise. The goal is to make a tool that could realistically surface high-signal content in financial communities and filter low-value posts — a problem that matters to anyone building financial literacy tools, community moderation systems, or personalized content feeds.

---

## 1. Community Choice

**Communities:** r/personalfinance, r/investing, r/wallstreetbets

**Why this combination works for a classification task:**

r/personalfinance is one of Reddit's most active communities (~18M members) and its discourse is naturally varied — you get first-time investors asking basic questions, experienced users sharing detailed analyses, and everything in between. Adding r/investing introduces more thesis-driven and market-oriented posts. Adding r/wallstreetbets introduces gain/loss entertainment posts and high-confidence opinions with little reasoning — a category that's genuinely distinct from the others.

The three communities together create a natural spectrum from highly personal and advice-seeking (r/personalfinance) to analytical and conceptual (r/investing) to entertainment-driven and outcome-sharing (r/wallstreetbets). This variance is what makes the classification task interesting — the labels don't map cleanly onto subreddits, which means the model has to learn from content, not source.

**Data collection:** 753 posts scraped from all three subreddits using a Selenium-based scraper targeting public posts. All data is from June 2026. No authentication required; all posts are publicly visible.

---

## 2. Label Taxonomy

### Label 1: `seeking_advice`

**Definition:** The post describes a specific personal financial situation and asks for guidance. The author shares personal details (age, income, savings, debt, life event) and their primary intent is to get help making a decision.

**Clear Example 1:**
> "Lost my job and have 50k in savings, not sure what to do next. I'm 26F, have been contributing to my 401k but not sure if I should pause, keep investing, or use savings to cover bills while job hunting."

**Clear Example 2:**
> "I'm 24, drowning in debt that's in my name but was for my mother's business. She passed away last year and I'm now responsible for $34k in credit card debt. I don't know where to start."

**Uncertain case:**
> "Are you factoring in the likely overvalued market into your projections? I'm 58 and retiring in 7 years and not sure if I should shift my allocation now."

This contains a macro thesis (overvalued market) but the primary intent is personal retirement decision-making. **Decision rule: seeking_advice** — personal financial details + a question about their own situation trump the presence of a market opinion.

---

### Label 2: `analysis_or_insight`

**Definition:** The post makes a substantive argument, explains how something works, shares a market thesis, or asks a conceptual question. The content is informational and not primarily about the author's personal financial situation. Quality varies but intent is analytical or educational.

**Clear Example 1:**
> "If the S&P 500 is so reliable long-term, why don't banks offer 20-year investment loans the way they offer mortgages? The expected return exceeds the cost of capital — there has to be a structural reason they avoid this."

**Clear Example 2:**
> "Short thesis on gold: real rates are still negative when you adjust for M2 expansion. Gold isn't a hedge against inflation — it's a hedge against monetary credibility. The moment the Fed credibly commits to tightening, the trade unwinds."

**Uncertain case:**
> "I don't trust where the economy is going so I'm trying something new with my allocation."

This sounds analytical but contains no actual argument. There's nothing to evaluate independently of the author's personal feeling. **Decision rule: personal_outcome** — a declaration without reasoning is not analysis. If the same post continued with specific reasoning ("because M2 supply is up 40% and real rates are still negative"), it would be `analysis_or_insight`.

---

### Label 3: `personal_outcome`

**Definition:** The post shares what happened to the author — a financial win, loss, mistake, or experience — with no real question and no generalizable lesson. The primary purpose is sharing or performing for the audience.

**Clear Example 1:**
> "$15k to $78k this month. Mostly scalping MU calls. Not financial advice."

**Clear Example 2:**
> "Bought ACN puts instead of ACM by accident. Got 3000%. Sometimes the market rewards stupidity."

**Uncertain case:**
> "My MU trade journey since January — learning from conviction and position sizing."

This narrates gains but contains genuine reflection on trading psychology and position management. **Decision rule: analysis_or_insight** — if the post contains lessons that a reader could apply independently of the author's specific outcome, the content trumps the personal framing. Pure outcome posts with no transferable insight stay as `personal_outcome`.

---

### Label 4: `noise`

**Definition:** Zero substantive financial content. Includes mod threads, daily discussion boilerplates, memes, broken links (image-only posts with no text), pure reactions with no content, and off-topic posts.

**Clear Example 1:**
> "What Are Your Moves Tomorrow, June 24, 2026" — mod-generated daily thread with no original content.

**Clear Example 2:**
> Post consisting entirely of image URLs with no caption or commentary.

**Uncertain case:**
> WSB gain screenshot post with the caption: "Seeing two commas does something for me."

One-line emotional reaction with no financial content beyond the screenshot. **Decision rule: noise** — a caption must contain some reflection, reasoning, or narrative to qualify as `personal_outcome`. A single-sentence emotional reaction with no content is noise.

---

## 3. Hard Edge Cases and Decision Rules

The following boundary rules are applied consistently during annotation:

| Situation | Rule |
|---|---|
| Personal situation + asks a question | `seeking_advice` |
| Personal situation + no question, no lesson | `personal_outcome` |
| Personal situation + real lesson or generalizable insight | `analysis_or_insight` |
| Mod/daily threads, broken content | `noise` |
| Off-topic (not finance-related) | `noise` |
| Analysis post with personal position disclosed | `analysis_or_insight` (content trumps personal stake) |
| News link with no commentary | `noise` |
| News link with added analysis | `analysis_or_insight` |

**The only real overlap** is between `seeking_advice` and `analysis_or_insight`. Tiebreaker: does the post contain personal financial details (income, debt, savings, age, a specific life event)? **Yes → seeking_advice. No → analysis_or_insight.**

---

## 4. Data Collection Plan

**Source:** Reddit — r/personalfinance (399 posts), r/investing (209 posts), r/wallstreetbets (145 posts). Total: 753 raw posts.

**Collection method:** Automated scraping using Selenium + undetected_chromedriver targeting public posts. No authentication. Outputs to `raw_data.csv` with columns: `id`, `subreddit`, `type`, `post_title`, `text`, `author`, `upvotes`, `num_comments`, `url`, `collected_at`, `label`.

**Target per label:**
- `seeking_advice`: ~100 examples (natural majority in r/personalfinance)
- `analysis_or_insight`: ~60 examples
- `personal_outcome`: ~50 examples
- `noise`: ~30 examples (enough to teach the model but capped — too many would imbalance toward easy cases)

**If a label is underrepresented after 200 examples:** Re-scrape r/wallstreetbets for more `personal_outcome` posts, or r/investing for more `analysis_or_insight`. The scraper targets these communities specifically and can be re-run with adjusted parameters.

**Final dataset target:** 240 examples after filtering noise-heavy rows from raw data. The notebook handles the 70/15/15 train/validation/test split automatically.

---

## 5. Evaluation Metrics

**Accuracy** alone is not sufficient because the dataset has class imbalance — `seeking_advice` is the natural majority class (~50%+ of posts). A model that predicts `seeking_advice` for everything would achieve ~50% accuracy while being completely useless. 

**Metrics I'll report:**

- **Per-class F1** — the primary metric. F1 is the harmonic mean of precision and recall, and it penalizes both over-predicting and missing a class. This is the right metric when class sizes are unequal and all classes matter.
- **Per-class Precision and Recall** — reported separately to distinguish between "model is too conservative" (high precision, low recall) and "model over-predicts this class" (high recall, low precision).
- **Macro-averaged F1** — averages F1 across all classes without weighting by class size. This gives equal weight to `noise` and `seeking_advice`, which is appropriate here — getting `noise` right matters even though it's a small class.
- **Confusion matrix** — shows which label pairs the model confuses and in which direction. The most expected confusion is `seeking_advice` ↔ `analysis_or_insight`, which is also the hardest boundary.

**What I won't rely on:** Accuracy as a primary metric (misleading with imbalance), and weighted-average F1 without per-class breakdown (hides poor performance on minority classes).

---

## 6. Definition of Success

**Minimum bar for "useful":** Macro-averaged F1 ≥ 0.65 across all four classes on the test set, with no individual class F1 below 0.50. A classifier that works well on three labels but completely fails on one is not deployable.

**Target performance:** Macro-averaged F1 ≥ 0.75. At this level the classifier is accurate enough to be used as a content surfacing tool — surfacing `analysis_or_insight` posts and filtering `noise` — with human review for flagged edge cases.

**What would make it genuinely useful in production:** Consistent F1 ≥ 0.70 on `analysis_or_insight` specifically. This is the highest-value label for a content surfacing tool — if the model can reliably identify substantive financial analysis, it could power a "best of" feed or a moderation assist tool. `seeking_advice` performance matters less because it's the majority class and easier to identify.

**Ceiling check:** If accuracy exceeds 95% on a task this subjective, I'll check for test set leakage before reporting it.

---

## 7. AI Tool Plan

### Label stress-testing
Before annotating 200 examples, I will give Claude the label definitions and the 4 uncertain cases above and ask it to generate 10 additional boundary posts — posts that sit at the hardest seams (seeking_advice ↔ analysis_or_insight, personal_outcome ↔ noise). If Claude produces posts I can't classify cleanly under my own rules, I'll tighten the definitions before annotation begins.

### Annotation assistance
I will use Claude to pre-label a batch of 100 examples by providing the full boundary rules table and asking for one label per post. I will review and correct every pre-assigned label — skimming without review would produce noisy training data. All AI-assisted pre-labels will be disclosed in the AI usage section of the README. My corrections to the pre-labels are part of the annotation record.

### Failure analysis
After the fine-tuned model produces wrong predictions, I will paste the full list of misclassified examples into Claude and ask it to identify systematic patterns — shared post length, use of first-person, specific label pairs being confused, posts with no financial numbers, etc. I will verify each suggested pattern by re-reading the examples myself before writing it up. Any patterns I discard or correct will be noted in the evaluation report.

---

## 8. Stretch Features (Pre-planned)

- **Inter-annotator reliability:** Have one other person label 30 examples independently using the boundary rules table, then compute Cohen's kappa and document where we disagreed.
- **Error pattern analysis:** Go beyond individual wrong predictions — identify whether errors cluster around post length, subreddit of origin, use of first-person, or specific label pairs.
- **Deployed interface:** Build a simple Gradio or Streamlit interface that accepts a post, runs it through the classifier, and returns the label and confidence score.

*This section will be updated before starting any stretch feature.*
