# User Authentication using Biometric Features
**Assignment 1 — Advanced Biometric Systems and Security (AI461)**
DoAI, SVNIT

## 1. What this project does

This project evaluates a biometric authentication system using a dataset of
**100 users**, each with **10 image samples**, each represented by a
**144-dimensional feature vector**. For every user, the **first 5 samples**
are treated as **enrollment (training)** data and the **last 5 samples** as
**test** data.

For each user, the 5 enrollment vectors are averaged into a single
**template**. Every test sample is then compared against **all 100
templates**:

- comparing a test sample to **its own user's** template produces a
  **genuine score**
- comparing a test sample to **any other user's** template produces an
  **imposter score**

This gives:
- 500 genuine comparisons (100 users × 5 test samples, each vs. its own template)
- 49,500 imposter comparisons (500 test samples × 99 other templates)

Two matching criteria are computed independently and compared:
1. **Euclidean distance** — smaller = more similar
2. **Cosine similarity** — larger = more similar

## 2. Files

| File | Purpose |
|---|---|
| `main.py` | The full pipeline: loads data, builds templates, computes scores, generates all plots and the results summary. **This is the script that was run to produce the results below.** |
| `biomes_data.csv` | The real dataset provided for this assignment: a tab-separated, header-less file, 144 rows (one per feature) × 1000 columns (one per image sample). `main.py` transposes it internally into 1000 samples × 144 features, then splits it into 100 users × 10 samples (columns 1–10 = user 1, 11–20 = user 2, etc.). |
| `results/` | All output plots (PNG) and `summary.txt` — the actual graded results, generated from the real dataset above. |

## 3. How to run

```bash
# 1. Make sure your real biomes_data.csv is in this folder
#    (replace the demo/synthetic one if present)

# 2. Install dependencies if needed
pip install numpy pandas matplotlib

# 3. Run
python3 main.py
```

All figures and `summary.txt` are (re)generated in `results/`.

### CSV layout handled
`main.py` first tries the exact layout of the dataset provided for this
assignment: tab-separated, no header, **144 rows (features) × 1000 columns
(samples)**. It transposes this internally to 1000 samples × 144 features
and splits it into 100 users of 10 consecutive sample-columns each (columns
1–10 → user 1, columns 11–20 → user 2, ...), with the first 5 of each user's
10 samples used for enrollment and the last 5 for testing — exactly as the
assignment specifies. If a differently-formatted `biomes_data.csv` is ever
substituted (comma-separated, with header/id columns, etc.), the loader
falls back to auto-detecting user-id/sample-id columns, so the script keeps
working without code changes.

> **The results in `results/` were generated from the real dataset you
> provided** (`biomet_data.csv`), not placeholder data.

## 4. Methodology (what each step computes)

### A/B — Genuine and Imposter Score Distributions
For each matching criterion, we plot a normalized histogram of the 500
genuine scores against the 49,500 imposter scores.
- **Euclidean:** genuine distances cluster near 0 (a person's test sample
  should be close to their own template); imposter distances are larger.
- **Cosine:** genuine similarities cluster near 1; imposter similarities are
  lower.
The degree of *overlap* between these two histograms is the single most
important visual indicator of how well the system can separate "same
person" from "different person" — less overlap means a more discriminative
feature/metric combination.

### C/D — FAR and FRR vs Threshold
A decision threshold `t` is swept across the full range of observed scores.
At each threshold:
- **FAR (False Accept Rate)** = fraction of **imposter** scores that get
  wrongly accepted as a match at that threshold.
- **FRR (False Reject Rate)** = fraction of **genuine** scores that get
  wrongly rejected at that threshold.

For a distance metric (Euclidean), "accept" means `score ≤ t` (close enough).
For a similarity metric (cosine), "accept" means `score ≥ t` (similar
enough). As the threshold is relaxed (more permissive), FAR rises and FRR
falls, and vice versa — this trade-off is the core operating characteristic
of any biometric system, and the plots make that trade-off explicit.

### E — Receiver Operating Characteristic (ROC)
The ROC curve plots **TAR (True Accept Rate = 1 − FRR)** against **FAR** as
the threshold varies. A curve that hugs the top-left corner (TAR → 1 while
FAR → 0) indicates a highly discriminative system; the diagonal line
represents chance-level performance. The **Area Under the Curve (AUC)** is
reported as a single-number summary — closer to 1.0 is better.

### F — Equal Error Rate (EER) and Decidability Index (d′)
- **EER** is the operating point where FAR and FRR are equal (the curves in
  plot C/D cross). It's the standard single-number way to summarize a
  system's accuracy — a **lower EER is better**.
- **Decidability index (d′)** measures how well-separated the genuine and
  imposter distributions are, independent of any specific threshold:

  d′ = |μ_genuine − μ_imposter| / sqrt((σ²_genuine + σ²_imposter) / 2)

  A **higher d′** means the two distributions are more cleanly separated
  (less overlap), which generally corresponds to a lower achievable EER.

## 5. Results obtained on this dataset

| Metric | Genuine mean ± std | Imposter mean ± std | EER | Decidability d′ | ROC AUC |
|---|---|---|---|---|---|
| **Euclidean distance** | 291.62 ± 135.46 | 703.82 ± 301.79 | **11.59%** | 1.762 | 0.9496 |
| **Cosine similarity** | 0.9895 ± 0.0110 | 0.9604 ± 0.0184 | **8.21%** | 1.926 | 0.9689 |

(500 genuine comparisons, 49,500 imposter comparisons, for each metric.)

**Conclusion: Cosine similarity is the better-performing matching
criterion** on this dataset — it achieves a lower EER (8.21% vs. 11.59%),
a higher decidability index (1.926 vs. 1.762, meaning better separation
between genuine and imposter distributions), and a higher ROC AUC (0.9689
vs. 0.9496). This is visible directly in the distribution plots: the
cosine-similarity genuine and imposter histograms have less overlap than
the Euclidean-distance ones.

A plausible explanation (see §6 below): cosine similarity discards the
magnitude of each feature vector and only compares direction, which makes
it less sensitive to sample-to-sample scale variation (e.g. differences in
sensor gain, lighting, or capture conditions) — variation that Euclidean
distance picks up and that inflates its imposter/genuine overlap here.

`results/summary.txt` contains this same breakdown in plain text form, for
inclusion in the submission.

### Why one metric might outperform the other (general reasoning)
- **Euclidean distance** is sensitive to the *magnitude* of the feature
  vectors, not just their direction. If per-sample variations (lighting,
  pose, sensor noise) shift the overall scale/magnitude of the feature
  vector even when the underlying "shape" of the features is preserved,
  Euclidean distance can be thrown off by that scale shift.
- **Cosine similarity** only measures the *angle* between two vectors,
  ignoring magnitude. This makes it more robust when feature vectors from
  the same person vary in overall energy/scale across captures, but it can
  be less discriminative when the *magnitude itself* carries useful
  identity information that cosine similarity discards.
- In practice, whichever criterion produces **better-separated genuine vs.
  imposter distributions (higher d′) and a lower EER on this dataset** is
  the empirically better choice — that determination is made directly from
  the numbers in `summary.txt` rather than assumed in advance, since it
  depends on how this particular 144-dimensional feature extractor encodes
  identity.

## 6. Reproducibility notes
- Random seed is only used in `generate_synthetic_data.py` (the placeholder
  data generator) — the actual analysis in `main.py` is fully deterministic
  given a fixed `biomes_data.csv`.
- All 6 required deliverables (A–F) are produced automatically as PNG files
  in `results/`, one set per matching criterion (Euclidean and Cosine), plus
  `summary.txt` with the numeric results and conclusion.
