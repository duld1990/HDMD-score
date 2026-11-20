# Manuscript panel: Fig S3J support
# Renamed for bioRxiv figure order (Du et al., 2026)
# ============================================================
# Figure 5C
# 15-min bin ROC comparison across feature spaces
# For 6mo / 9mo / 12mo
# ============================================================
#
# Purpose:
#   Show why the best feature block was selected for each age.
#
# Main logic:
#   1. Read saved prediction table
#   2. Filter to 15-min bin predictions
#   3. Compute ROC / AUC for each age x feature block
#   4. Plot one ROC panel per age
#   5. Highlight the best feature block in each age
#
# No retraining in this script.
#
# Inputs:
#   ../Figure5A_B_temporal_bin_resolution/output/re15/pred_15_re.csv
#   or
#   ../Figure5A_B_temporal_bin_resolution/output/pred_blocks.csv
#
# Outputs:
#   output/S3_017.csv
#   output/FigS3_ROC_15min_ROC_feature_space_comparison_by_age.png
#   output/S3_016.pdf
#   output/FigS3_ROC_15min_ROC_feature_space_comparison_by_age.tiff
# ============================================================

from pathlib import Path

import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

from sklearn.metrics import roc_curve, roc_auc_score


# ============================================================
# 1. Load configuration
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_FILE = SCRIPT_DIR / "cfg.yaml"

with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

RECHECK_PRED_CSV = (
    SCRIPT_DIR / config["input_files"]["recheck_predictions"]
).resolve()

ORIGINAL_PRED_CSV = (
    SCRIPT_DIR / config["input_files"]["original_predictions"]
).resolve()

OUT_DIR = (SCRIPT_DIR / config["output_dir"]).resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)

AGE_ORDER = [str(x) for x in config["analysis"]["age_order"]]
TARGET_WINDOW = int(config["analysis"]["target_window_minutes"])

DPI = int(config["figure"]["dpi"])
FONT = config["figure"]["font"]

FIG_W = float(config["figure"]["figsize_width"])
FIG_H = float(config["figure"]["figsize_height"])

XLIM_MIN = float(config["figure"]["xlim_min"])
XLIM_MAX = float(config["figure"]["xlim_max"])
YLIM_MIN = float(config["figure"]["ylim_min"])
YLIM_MAX = float(config["figure"]["ylim_max"])

BEST_LINE_WIDTH = float(config["figure"]["best_line_width"])
OTHER_LINE_WIDTH = float(config["figure"]["other_line_width"])

BEST_ALPHA = float(config["figure"]["best_alpha"])
OTHER_ALPHA = float(config["figure"]["other_alpha"])

FEATURE_BLOCK_NAMES = config["feature_block_names"]
FEATURE_BLOCK_COLORS = config["feature_block_colors"]


# ============================================================
# 2. Matplotlib style
# ============================================================

mpl.rcParams["font.family"] = FONT
mpl.rcParams["font.sans-serif"] = [FONT]
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["axes.unicode_minus"] = False


# ============================================================
# 3. Helper functions
# ============================================================

def normalize_age(x):
    """Normalize age labels."""
    s = str(x).strip().lower().replace(" ", "")

    if s in ["6m", "6mo", "6month", "6months"]:
        return "6mo"

    if s in ["9m", "9mo", "9month", "9months"]:
        return "9mo"

    if s in ["12m", "12mo", "12month", "12months"]:
        return "12mo"

    return str(x).strip()


def normalize_group(x):
    """Normalize genotype labels."""
    s = str(x).strip().upper()

    if s in ["WT", "CTRL", "CONTROL", "WILDTYPE", "WILD_TYPE"]:
        return "WT"

    if s in ["HD", "TG", "HET", "MUTANT", "MUT"]:
        return "HD"

    return s


def detect_col(df, candidates, required=True, label="column"):
    """
    Detect the first available column from candidate names.
    """
    for col in candidates:
        if col in df.columns:
            return col

    if required:
        raise ValueError(
            f"Cannot find {label}. Tried: {candidates}\n"
            f"Available columns:\n{df.columns.tolist()}"
        )

    return None


def load_prediction_table():
    """
    Automatically choose prediction CSV.

    Priority:
        1. 15-min recheck prediction table
        2. Original temporal-resolution prediction table
    """
    if RECHECK_PRED_CSV.exists():
        pred_csv = RECHECK_PRED_CSV
        source = "recheck"
        print("Using recheck prediction table:")
        print(pred_csv)

    elif ORIGINAL_PRED_CSV.exists():
        pred_csv = ORIGINAL_PRED_CSV
        source = "original"
        print("Using original temporal-resolution prediction table:")
        print(pred_csv)

    else:
        raise FileNotFoundError(
            "Cannot find prediction CSV. Tried:\n"
            f"1) {RECHECK_PRED_CSV}\n"
            f"2) {ORIGINAL_PRED_CSV}\n\n"
            "Please run either the 15-min recheck script or the "
            "temporal-bin resolution comparison script first."
        )

    pred_df = pd.read_csv(pred_csv)

    print("\nLoaded prediction table:")
    print("Source:", source)
    print("Shape:", pred_df.shape)
    print("Columns:")
    print(pred_df.columns.tolist())

    return pred_df, pred_csv, source


def detect_prediction_columns(pred_df):
    """
    Detect age, feature block, window, true label, group, and score columns.
    """
    age_col = detect_col(
        pred_df,
        ["age"],
        required=True,
        label="age",
    )

    feature_col = detect_col(
        pred_df,
        ["feature_block", "feature_set", "block"],
        required=True,
        label="feature block",
    )

    window_col = detect_col(
        pred_df,
        ["window_minutes", "window_min", "bin_minutes"],
        required=False,
        label="window",
    )

    y_col = detect_col(
        pred_df,
        ["y_HD", "y_true", "label", "true_label"],
        required=False,
        label="true label",
    )

    group_col = detect_col(
        pred_df,
        ["group"],
        required=False,
        label="group",
    )

    score_col = detect_col(
        pred_df,
        [
            "score_HD_oriented",
            "score_HD",
            "prob_HD_raw",
            "prob_HD",
            "pred_prob_HD",
            "pred_score",
            "HD_probability",
            "prediction_score",
            "probability_HD",
            "score",
        ],
        required=True,
        label="prediction score",
    )

    print("\nDetected columns:")
    print("age_col:", age_col)
    print("feature_col:", feature_col)
    print("window_col:", window_col)
    print("y_col:", y_col)
    print("group_col:", group_col)
    print("score_col:", score_col)

    return {
        "age_col": age_col,
        "feature_col": feature_col,
        "window_col": window_col,
        "y_col": y_col,
        "group_col": group_col,
        "score_col": score_col,
    }


def clean_and_filter_prediction_table(pred_df, cols):
    """
    Clean prediction table and filter to 15-min predictions.
    """
    df = pred_df.copy()

    age_col = cols["age_col"]
    feature_col = cols["feature_col"]
    window_col = cols["window_col"]
    y_col = cols["y_col"]
    group_col = cols["group_col"]
    score_col = cols["score_col"]

    df[age_col] = df[age_col].map(normalize_age)
    df[feature_col] = df[feature_col].astype(str)

    # Filter to 15-min predictions.
    if window_col is not None:
        df[window_col] = pd.to_numeric(
            df[window_col],
            errors="coerce",
        )

        df = df[df[window_col] == TARGET_WINDOW].copy()

    else:
        df["window_minutes"] = TARGET_WINDOW
        window_col = "window_minutes"
        cols["window_col"] = window_col

    # Build y label if needed.
    if y_col is None:
        if group_col is None:
            raise ValueError(
                "Neither y_HD / y_true nor group was found. "
                "Cannot build ROC labels."
            )

        df[group_col] = df[group_col].map(normalize_group)
        df["y_HD_tmp"] = (df[group_col] == "HD").astype(int)
        y_col = "y_HD_tmp"
        cols["y_col"] = y_col

    df[y_col] = pd.to_numeric(
        df[y_col],
        errors="coerce",
    )

    df[score_col] = pd.to_numeric(
        df[score_col],
        errors="coerce",
    )

    df = df[df[y_col].isin([0, 1])].copy()
    df = df[np.isfinite(df[score_col])].copy()
    df = df[df[age_col].isin(AGE_ORDER)].copy()

    if df.empty:
        raise ValueError(
            "Prediction table is empty after filtering to target window and ages."
        )

    print(f"\nAfter filtering to {TARGET_WINDOW} min:")
    print("Shape:", df.shape)

    print("\nBin counts by age and feature block:")
    print(
        df.groupby([age_col, feature_col])
        .agg(
            n_bins=(y_col, "size"),
            WT_bins=(y_col, lambda x: int((x == 0).sum())),
            HD_bins=(y_col, lambda x: int((x == 1).sum())),
        )
        .reset_index()
    )

    return df, cols


def orient_score_to_HD(y_true, score):
    """
    Orient score so higher score = more HD-like.
    """
    y_true = np.asarray(y_true, dtype=int)
    score = np.asarray(score, dtype=float)

    auc_raw = roc_auc_score(y_true, score)

    if auc_raw < 0.5:
        score_oriented = 1 - score
        auc_oriented = roc_auc_score(y_true, score_oriented)
        reversed_flag = True

    else:
        score_oriented = score
        auc_oriented = auc_raw
        reversed_flag = False

    return score_oriented, auc_oriented, reversed_flag


def pretty_block_name(block):
    """
    Convert internal feature block name to display name.
    """
    block = str(block)

    if block in FEATURE_BLOCK_NAMES:
        return FEATURE_BLOCK_NAMES[block]

    return block.replace("_", " ")


def compute_roc_results(df, cols):
    """
    Compute ROC results for each age x feature block.
    """
    age_col = cols["age_col"]
    feature_col = cols["feature_col"]
    y_col = cols["y_col"]
    score_col = cols["score_col"]

    roc_results = []

    for age in AGE_ORDER:
        df_age = df[df[age_col] == age].copy()

        if df_age.empty:
            continue

        for block in sorted(df_age[feature_col].dropna().unique()):
            sub = df_age[df_age[feature_col] == block].copy()

            y_true = sub[y_col].astype(int).values
            score = sub[score_col].astype(float).values

            if len(np.unique(y_true)) < 2:
                continue

            score_oriented, auc_oriented, reversed_flag = orient_score_to_HD(
                y_true=y_true,
                score=score,
            )

            fpr, tpr, _ = roc_curve(
                y_true,
                score_oriented,
            )

            roc_results.append(
                {
                    "age": age,
                    "feature_block": block,
                    "auc": auc_oriented,
                    "score_reversed": reversed_flag,
                    "fpr": fpr,
                    "tpr": tpr,
                    "n_bins": len(sub),
                    "WT_n_bins": int((y_true == 0).sum()),
                    "HD_n_bins": int((y_true == 1).sum()),
                }
            )

    if len(roc_results) == 0:
        raise ValueError(
            "No ROC results were computed. "
            "Please check whether each age x feature block contains both WT and HD bins."
        )

    return roc_results


def save_roc_summary(roc_results):
    """
    Save ROC summary table.
    """
    roc_summary_df = pd.DataFrame(
        [
            {
                "age": result["age"],
                "feature_block": result["feature_block"],
                "auc": result["auc"],
                "score_reversed": result["score_reversed"],
                "n_bins": result["n_bins"],
                "WT_n_bins": result["WT_n_bins"],
                "HD_n_bins": result["HD_n_bins"],
            }
            for result in roc_results
        ]
    )

    roc_summary_csv = OUT_DIR / "S3_017.csv"
    roc_summary_df.to_csv(roc_summary_csv, index=False)

    print("\nROC summary:")
    print(
        roc_summary_df
        .sort_values(["age", "auc"], ascending=[True, False])
    )

    print("\nSaved ROC summary:")
    print(roc_summary_csv)

    return roc_summary_df, roc_summary_csv


def plot_roc_panels(roc_results):
    """
    Plot Figure 5C ROC panels.
    """
    fig, axes = plt.subplots(
        1,
        len(AGE_ORDER),
        figsize=(FIG_W, FIG_H),
        sharex=True,
        sharey=True,
    )

    if len(AGE_ORDER) == 1:
        axes = [axes]

    for ax, age in zip(axes, AGE_ORDER):
        age_results = [
            result for result in roc_results
            if result["age"] == age
        ]

        if len(age_results) == 0:
            ax.axis("off")
            continue

        age_results = sorted(
            age_results,
            key=lambda result: result["auc"],
            reverse=True,
        )

        best_block = age_results[0]["feature_block"]
        best_auc = age_results[0]["auc"]

        for result in age_results:
            block = result["feature_block"]
            auc_value = result["auc"]

            is_best = block == best_block

            color = FEATURE_BLOCK_COLORS.get(block, None)

            ax.plot(
                result["fpr"],
                result["tpr"],
                linewidth=BEST_LINE_WIDTH if is_best else OTHER_LINE_WIDTH,
                alpha=BEST_ALPHA if is_best else OTHER_ALPHA,
                color=color,
                label=f"{pretty_block_name(block)} AUC={auc_value:.2f}",
            )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            linewidth=1.0,
            color="gray",
            alpha=0.8,
        )

        ax.set_xlim(XLIM_MIN, XLIM_MAX)
        ax.set_ylim(YLIM_MIN, YLIM_MAX)

        ax.set_xlabel(
            "False positive rate",
            fontsize=11,
        )

        if ax == axes[0]:
            ax.set_ylabel(
                "True positive rate",
                fontsize=11,
            )

        ax.set_title(
            f"{age}\nBest: {pretty_block_name(best_block)}\nAUC={best_auc:.2f}",
            fontsize=12,
        )

        ax.legend(
            frameon=False,
            fontsize=8.5,
            loc="lower right",
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "15-min bin ROC comparison across feature spaces",
        fontsize=14,
        y=1.05,
    )

    plt.tight_layout()

    out_png = OUT_DIR / "FigS3_ROC_15min_ROC_feature_space_comparison_by_age.png"
    out_pdf = OUT_DIR / "S3_016.pdf"
    out_tiff = OUT_DIR / "FigS3_ROC_15min_ROC_feature_space_comparison_by_age.tiff"

    fig.savefig(
        out_png,
        dpi=DPI,
        bbox_inches="tight",
    )

    fig.savefig(
        out_pdf,
        bbox_inches="tight",
    )

    fig.savefig(
        out_tiff,
        dpi=DPI,
        bbox_inches="tight",
        format="tiff",
        pil_kwargs={"compression": "tiff_lzw"},
    )

    plt.show()

    print("\nSaved Figure 5C ROC figure:")
    print(out_png)
    print(out_pdf)
    print(out_tiff)


# ============================================================
# 4. Main
# ============================================================

def main():
    print("==============================================")
    print("Figure 5C")
    print("15-min ROC comparison across feature spaces")
    print("No retraining in this script")
    print("==============================================")

    print("\nOutput dir:")
    print(OUT_DIR)

    pred_df, pred_csv, source = load_prediction_table()

    cols = detect_prediction_columns(pred_df)

    df, cols = clean_and_filter_prediction_table(
        pred_df=pred_df,
        cols=cols,
    )

    filtered_csv = OUT_DIR / "S3_018.csv"
    df.to_csv(filtered_csv, index=False)

    print("\nSaved filtered prediction table used for ROC:")
    print(filtered_csv)

    roc_results = compute_roc_results(
        df=df,
        cols=cols,
    )

    roc_summary_df, roc_summary_csv = save_roc_summary(
        roc_results=roc_results,
    )

    plot_roc_panels(
        roc_results=roc_results,
    )

    print("\nDone.")


if __name__ == "__main__":
    main()