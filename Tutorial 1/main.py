"""
main.py
-------
Assignment 1 - Advanced Biometric Systems and Security (AI461)
User Authentication using Biometric Features

Pipeline:
  1.  Load biomes_data.csv  (100 users x 10 samples x 144 features)
  2.  Split each user's 10 samples -> first 5 = enrollment (train),
      last 5 = test
  3.  Build one template per user by averaging the 5 enrollment vectors
  4.  Score every TEST sample against every TEMPLATE using
        (a) Euclidean distance
        (b) Cosine similarity
      -> genuine scores (test sample vs. its own user's template)
      -> imposter scores (test sample vs. every other user's template)
  5.  Plot / save:
        A. Genuine score distribution
        B. Imposter score distribution
        C. FAR vs threshold
        D. FRR vs threshold
        E. ROC curve (TAR vs FAR)
        F. EER + Decidability index (d')
  6.  Write a text summary (results/summary.txt) comparing the two
      matching criteria.

Run:
    python3 main.py
Expects biomes_data.csv in the same folder. All figures + summary are
written to ./results/
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_FILE = "biomes_data.csv"
RESULTS_DIR = "results"
N_USERS_EXPECTED = 100
N_SAMPLES_EXPECTED = 10
N_FEATURES_EXPECTED = 144

os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Flexible data loading
# ---------------------------------------------------------------------------
def load_data(path):
    """
    Loads biomes_data.csv and returns:
        templates_train : dict[user_id] -> (5, 144) ndarray  (enrollment)
        samples_test     : dict[user_id] -> (5, 144) ndarray  (test)

    Handles the real dataset layout used by this course: a
    tab-separated file with NO header, 144 ROWS (one per feature) and
    1000 COLUMNS (one per image sample), i.e. shape (144, 1000). This
    matches the assignment's "144 features acquired from each of the
    1000 image samples" description almost literally -- the file is
    features-by-samples, so it needs to be TRANSPOSED to samples x
    features before use. Sample columns are assumed to be ordered
    consecutively per user: columns 0-9 = user 1's 10 samples,
    columns 10-19 = user 2's, etc. (users 1..100, samples 1..10 each).

    Falls back to a more generic loader (with header / id columns) if
    the file doesn't match this exact shape, so the script still works
    if a differently-formatted biomes_data.csv is dropped in later.
    """
    # --- Try the real dataset's exact layout first: tab-separated, no
    # header, 144 feature-rows x 1000 sample-columns. ---
    try:
        raw = pd.read_csv(path, sep="\t", header=None)
        raw = raw.dropna(axis=1, how="all")  # drop trailing empty col from trailing tabs
        if raw.shape == (N_FEATURES_EXPECTED, N_USERS_EXPECTED * N_SAMPLES_EXPECTED):
            data = raw.to_numpy(dtype=float).T  # -> (1000 samples, 144 features)
            templates_train, samples_test = {}, {}
            for i, uid in enumerate(range(1, N_USERS_EXPECTED + 1)):
                block = data[i * N_SAMPLES_EXPECTED:(i + 1) * N_SAMPLES_EXPECTED]
                templates_train[uid] = block[:5]
                samples_test[uid] = block[5:]
            feature_cols = [f"f{i+1}" for i in range(N_FEATURES_EXPECTED)]
            return templates_train, samples_test, feature_cols
    except Exception:
        pass

    # --- Generic fallback: comma-separated, with header, possibly
    # containing explicit user_id / sample_id columns. ---
    df = pd.read_csv(path)

    user_col = None
    sample_col = None
    for col in df.columns:
        vals = df[col]
        if not np.issubdtype(vals.dtype, np.number):
            continue
        vc = vals.value_counts()
        if len(vc) == N_USERS_EXPECTED and set(vc.unique()) == {N_SAMPLES_EXPECTED}:
            user_col = col
        elif len(vc) == N_SAMPLES_EXPECTED and vals.between(0, N_SAMPLES_EXPECTED).all():
            sample_col = col

    if user_col is not None:
        feature_cols = [c for c in df.columns if c not in (user_col, sample_col)]
        feature_cols = [c for c in feature_cols if np.issubdtype(df[c].dtype, np.number)]
        df = df.sort_values(by=[user_col] + ([sample_col] if sample_col else []))
        grouped = df.groupby(user_col)
        user_ids = sorted(df[user_col].unique())
    else:
        feature_cols = [c for c in df.columns if np.issubdtype(df[c].dtype, np.number)]
        if len(feature_cols) != N_FEATURES_EXPECTED:
            feature_cols = feature_cols[-N_FEATURES_EXPECTED:]
        n_rows = len(df)
        n_users = n_rows // N_SAMPLES_EXPECTED
        user_ids = list(range(1, n_users + 1))
        df = df.reset_index(drop=True)
        df["__user__"] = np.repeat(np.arange(1, n_users + 1), N_SAMPLES_EXPECTED)[:n_rows]
        grouped = df.groupby("__user__")

    templates_train, samples_test = {}, {}
    for uid in user_ids:
        block = grouped.get_group(uid)[feature_cols].to_numpy(dtype=float)
        if block.shape[0] != N_SAMPLES_EXPECTED:
            raise ValueError(
                f"User {uid} has {block.shape[0]} samples, expected {N_SAMPLES_EXPECTED}. "
                f"Check that biomes_data.csv matches the expected layout."
            )
        templates_train[uid] = block[:5]
        samples_test[uid] = block[5:]

    return templates_train, samples_test, feature_cols


# ---------------------------------------------------------------------------
# 2. Distance / similarity functions
# ---------------------------------------------------------------------------
def euclidean_distance(a, b):
    return np.linalg.norm(a - b)


def cosine_similarity(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# ---------------------------------------------------------------------------
# 3. Build templates + genuine / imposter score sets
# ---------------------------------------------------------------------------
def build_scores(templates_train, samples_test):
    user_ids = list(templates_train.keys())
    templates = {uid: templates_train[uid].mean(axis=0) for uid in user_ids}

    genuine_euc, imposter_euc = [], []
    genuine_cos, imposter_cos = [], []

    for uid in user_ids:
        for test_vec in samples_test[uid]:
            for tid in user_ids:
                d = euclidean_distance(test_vec, templates[tid])
                s = cosine_similarity(test_vec, templates[tid])
                if tid == uid:
                    genuine_euc.append(d)
                    genuine_cos.append(s)
                else:
                    imposter_euc.append(d)
                    imposter_cos.append(s)

    return {
        "euclidean": {
            "genuine": np.array(genuine_euc),
            "imposter": np.array(imposter_euc),
            "higher_is_more_similar": False,  # smaller distance = better match
        },
        "cosine": {
            "genuine": np.array(genuine_cos),
            "imposter": np.array(imposter_cos),
            "higher_is_more_similar": True,   # larger similarity = better match
        },
    }


# ---------------------------------------------------------------------------
# 4. Plot A/B: genuine & imposter distributions
# ---------------------------------------------------------------------------
def plot_distributions(genuine, imposter, metric_name, higher_is_better):
    plt.figure(figsize=(7, 4.5))
    bins = 50
    plt.hist(genuine, bins=bins, alpha=0.6, density=True, color="#2a9d8f", label="Genuine")
    plt.hist(imposter, bins=bins, alpha=0.6, density=True, color="#e76f51", label="Imposter")
    xlabel = "Similarity score" if higher_is_better else "Distance score"
    plt.xlabel(xlabel)
    plt.ylabel("Density")
    plt.title(f"Genuine vs Imposter Score Distribution ({metric_name})")
    plt.legend()
    plt.tight_layout()
    fname = os.path.join(RESULTS_DIR, f"A_B_genuine_imposter_distribution_{metric_name}.png")
    plt.savefig(fname, dpi=150)
    plt.close()
    return fname


# ---------------------------------------------------------------------------
# 5. FAR / FRR / ROC / EER / d'
# ---------------------------------------------------------------------------
def compute_far_frr(genuine, imposter, higher_is_better, n_points=500):
    """
    Sweeps a threshold across the combined score range and computes, at
    each threshold:
        FAR = fraction of IMPOSTER scores that are (wrongly) ACCEPTED
        FRR = fraction of GENUINE scores that are (wrongly) REJECTED

    "Accepted" means the score indicates a match:
        - for similarity (cosine): score >= threshold  => accept
        - for distance  (euclidean): score <= threshold => accept
    """
    all_scores = np.concatenate([genuine, imposter])
    lo, hi = all_scores.min(), all_scores.max()
    thresholds = np.linspace(lo, hi, n_points)

    far, frr = [], []
    for t in thresholds:
        if higher_is_better:
            accept_genuine = genuine >= t
            accept_imposter = imposter >= t
        else:
            accept_genuine = genuine <= t
            accept_imposter = imposter <= t
        far.append(np.mean(accept_imposter))     # imposters wrongly accepted
        frr.append(1.0 - np.mean(accept_genuine))  # genuines wrongly rejected

    return thresholds, np.array(far), np.array(frr)


def plot_far_frr(thresholds, far, frr, metric_name):
    plt.figure(figsize=(7, 4.5))
    plt.plot(thresholds, far, label="FAR", color="#e63946")
    plt.plot(thresholds, frr, label="FRR", color="#457b9d")
    plt.xlabel("Threshold")
    plt.ylabel("Error rate")
    plt.title(f"FAR & FRR vs Threshold ({metric_name})")
    plt.legend()
    plt.tight_layout()
    fname = os.path.join(RESULTS_DIR, f"C_D_FAR_FRR_{metric_name}.png")
    plt.savefig(fname, dpi=150)
    plt.close()
    return fname


def plot_roc(far, frr, metric_name):
    tar = 1 - frr
    order = np.argsort(far)
    far_sorted, tar_sorted = far[order], tar[order]
    _trapz = getattr(np, "trapezoid", None) or np.trapz
    auc = _trapz(tar_sorted, far_sorted)

    plt.figure(figsize=(6, 6))
    plt.plot(far_sorted, tar_sorted, color="#1d3557", label=f"ROC (AUC={auc:.4f})")
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Chance level")
    plt.xlabel("False Accept Rate (FAR)")
    plt.ylabel("True Accept Rate (TAR = 1 - FRR)")
    plt.title(f"ROC Curve ({metric_name})")
    plt.legend()
    plt.tight_layout()
    fname = os.path.join(RESULTS_DIR, f"E_ROC_{metric_name}.png")
    plt.savefig(fname, dpi=150)
    plt.close()
    return fname, auc


def compute_eer(thresholds, far, frr):
    diff = np.abs(far - frr)
    idx = np.argmin(diff)
    eer = (far[idx] + frr[idx]) / 2.0
    return eer, thresholds[idx]


def compute_decidability(genuine, imposter):
    mu_g, mu_i = genuine.mean(), imposter.mean()
    var_g, var_i = genuine.var(), imposter.var()
    denom = np.sqrt((var_g + var_i) / 2.0)
    if denom == 0:
        return 0.0
    return abs(mu_g - mu_i) / denom


def plot_eer_and_decidability(thresholds, far, frr, genuine, imposter, metric_name, eer, eer_thresh, dprime):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # EER plot: FAR & FRR vs threshold with EER point marked
    axes[0].plot(thresholds, far, label="FAR", color="#e63946")
    axes[0].plot(thresholds, frr, label="FRR", color="#457b9d")
    axes[0].axvline(eer_thresh, linestyle="--", color="black", alpha=0.6)
    axes[0].scatter([eer_thresh], [eer], color="black", zorder=5,
                     label=f"EER = {eer*100:.2f}%")
    axes[0].set_xlabel("Threshold")
    axes[0].set_ylabel("Error rate")
    axes[0].set_title(f"Equal Error Rate ({metric_name})")
    axes[0].legend()

    # Decidability: overlapping distributions annotated with d'
    axes[1].hist(genuine, bins=50, alpha=0.6, density=True, color="#2a9d8f", label="Genuine")
    axes[1].hist(imposter, bins=50, alpha=0.6, density=True, color="#e76f51", label="Imposter")
    axes[1].set_title(f"Decidability Index d' = {dprime:.3f}")
    axes[1].legend()

    plt.tight_layout()
    fname = os.path.join(RESULTS_DIR, f"F_EER_decidability_{metric_name}.png")
    plt.savefig(fname, dpi=150)
    plt.close()
    return fname


# ---------------------------------------------------------------------------
# 6. Main
# ---------------------------------------------------------------------------
def main():
    print(f"Loading {DATA_FILE} ...")
    templates_train, samples_test, feature_cols = load_data(DATA_FILE)
    print(f"Loaded {len(templates_train)} users, {len(feature_cols)} features per sample.")

    scores = build_scores(templates_train, samples_test)

    summary_lines = []
    summary_lines.append("Assignment 1 - User Authentication using Biometric Features")
    summary_lines.append("=" * 65)
    summary_lines.append(f"Users: {len(templates_train)} | Features/sample: {len(feature_cols)}")
    summary_lines.append("Enrollment samples/user: 5 (train) | Test samples/user: 5\n")

    metrics_summary = {}

    for metric_name, d in scores.items():
        genuine, imposter = d["genuine"], d["imposter"]
        higher_is_better = d["higher_is_more_similar"]

        print(f"\n--- {metric_name.upper()} ---")
        f_ab = plot_distributions(genuine, imposter, metric_name, higher_is_better)
        print("Saved:", f_ab)

        thresholds, far, frr = compute_far_frr(genuine, imposter, higher_is_better)
        f_cd = plot_far_frr(thresholds, far, frr, metric_name)
        print("Saved:", f_cd)

        f_e, auc = plot_roc(far, frr, metric_name)
        print("Saved:", f_e, f"(AUC={auc:.4f})")

        eer, eer_thresh = compute_eer(thresholds, far, frr)
        dprime = compute_decidability(genuine, imposter)
        f_f = plot_eer_and_decidability(thresholds, far, frr, genuine, imposter,
                                         metric_name, eer, eer_thresh, dprime)
        print("Saved:", f_f)
        print(f"EER = {eer*100:.2f}%  | Threshold@EER = {eer_thresh:.4f} | "
              f"Decidability d' = {dprime:.3f} | AUC = {auc:.4f}")

        metrics_summary[metric_name] = dict(eer=eer, eer_thresh=eer_thresh, dprime=dprime, auc=auc)

        summary_lines.append(f"[{metric_name.upper()}]")
        summary_lines.append(f"  Genuine scores  : mean={genuine.mean():.4f}, std={genuine.std():.4f}, n={len(genuine)}")
        summary_lines.append(f"  Imposter scores : mean={imposter.mean():.4f}, std={imposter.std():.4f}, n={len(imposter)}")
        summary_lines.append(f"  EER             : {eer*100:.2f}%  (threshold = {eer_thresh:.4f})")
        summary_lines.append(f"  Decidability d' : {dprime:.3f}")
        summary_lines.append(f"  ROC AUC         : {auc:.4f}")
        summary_lines.append("")

    # Decide which performs best: lower EER + higher d' + higher AUC = better
    best_metric = min(metrics_summary, key=lambda m: metrics_summary[m]["eer"])
    summary_lines.append("=" * 65)
    summary_lines.append(f"CONCLUSION: '{best_metric.upper()}' achieves the lower EER "
                          f"({metrics_summary[best_metric]['eer']*100:.2f}%) and is therefore "
                          f"the better-performing matching criterion on this dataset.")

    summary_path = os.path.join(RESULTS_DIR, "summary.txt")
    with open(summary_path, "w") as f:
        f.write("\n".join(summary_lines))
    print("\nSaved summary:", summary_path)
    print("\nAll results are in:", os.path.abspath(RESULTS_DIR))


if __name__ == "__main__":
    main()
