# Manuscript panel: Fig 5B–C
# Renamed for bioRxiv figure order (Du et al., 2026)
# ============================================================
# Figure 5F
# Predicted HD probability distribution
# ============================================================
#
# This script generates Figure 5F:
# predicted HD probability distribution for WT and HD bins.
#
# Main logic:
#   1. Read the best feature block table selected by Figure 5D
#   2. Read prediction table from 15-min recheck or original temporal-resolution comparison
#   3. Match each age with the exact same best feature block used in Figure 5D
#   4. Plot predicted HD probability / oriented HD score distribution
#
# Each point = one 15-min bin
# x-axis = true genotype label
# y-axis = predicted HD probability / oriented HD score
#
# Inputs:
#   ../Fig5A_confusion_matrices_and_Table1/output/5A_012.csv
#   ../Figure5A_B_temporal_bin_resolution/output/re15/pred_15_re.csv
#   or
#   ../Figure5A_B_temporal_bin_resolution/output/pred_blocks.csv
#
# Outputs:
#   output/5B_015.csv
#   output/5B_014.png
#   output/5B.pdf
#   output/Fig5B_C_predicted_HD_probability_distribution.tiff
# ============================================================

from pathlib import Path

import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

from scipy.stats import mannwhitneyu


# ============================================================
# 1. Load configuration
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_FILE = SCRIPT_DIR / "cfg.yaml"

with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

BEST_FEATURE_TABLE = (
    SCRIPT_DIR / config["input_files"]["best_feature_table"]
).resolve()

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

X_WT = float(config["figure"]["x_wt"])
X_HD = float(config["figure"]["x_hd"])
BOX_WIDTH = float(config["figure"]["box_width"])
JITTER_WIDTH = float(config["figure"]["jitter_width"])

YLIM_MIN = float(config["figure"]["ylim_min"])
YLIM_MAX = float(config["figure"]["ylim_max"])

WT_COLOR = config["colors"]["WT"]
HD_COLOR = config["colors"]["HD"]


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


def p_to_star(p):
    """Convert p-value to significance stars."""
    if pd.isna(p):
        return "ns"
    elif p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    else:
        return "ns"


def get_first_existing(row, candidates, default=np.nan):
    """Get first non-NA value from candidate columns."""
    for col in candidates:
        if col in row.index:
            value = row[col]
            if pd.notna(value):
                return value

    return default


def load_best_feature_table():
    """
    Load Figure 5D selected best feature block table.
    """
    global BEST_FEATURE_TABLE
    generated = SCRIPT_DIR.parent / "5A" / "res" / "5A_012.csv"
    if generated.exists():
        BEST_FEATURE_TABLE = generated
    if not BEST_FEATURE_TABLE.exists():
        raise FileNotFoundError(
            f"Cannot find best feature table:\n{BEST_FEATURE_TABLE}\n\n"
            "Please run Figure 5D / Table 1 script first."
        )

    best_df = pd.read_csv(BEST_FEATURE_TABLE)

    required_cols = [
        "age",
        "feature_block",
    ]

    missing = [c for c in required_cols if c not in best_df.columns]

    if missing:
        raise ValueError(
            f"Best feature table missing required columns: {missing}\n"
            f"Current columns: {best_df.columns.tolist()}"
        )

    best_df["age"] = best_df["age"].map(normalize_age)
    best_df["feature_block"] = best_df["feature_block"].astype(str)

    best_df = best_df[best_df["age"].isin(AGE_ORDER)].copy()

    if best_df.empty:
        raise ValueError(
            "Best feature table is empty after filtering age_order."
        )

    return best_df


def load_prediction_table():
    """
    Load prediction table.

    Priority:
        1. Recheck prediction table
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
        print("Using original prediction table:")
        print(pred_csv)

    else:
        raise FileNotFoundError(
            "Cannot find either prediction CSV:\n"
            f"1) {RECHECK_PRED_CSV}\n"
            f"2) {ORIGINAL_PRED_CSV}\n\n"
            "Please run the 15-min recheck or temporal-resolution comparison first."
        )

    pred_df = pd.read_csv(pred_csv)

    required_cols = [
        "age",
        "feature_block",
    ]

    missing = [c for c in required_cols if c not in pred_df.columns]

    if missing:
        raise ValueError(
            f"Prediction table missing required columns: {missing}\n"
            f"Current columns: {pred_df.columns.tolist()}"
        )

    print("\nPrediction table loaded:")
    print("Source:", source)
    print("Shape:", pred_df.shape)
    print("Columns:")
    print(pred_df.columns.tolist())

    return pred_df, pred_csv, source


def add_true_group_column(pred_df):
    """
    Add true_group column from group or y_HD.
    """
    work = pred_df.copy()

    if "group" in work.columns:
        work["true_group"] = work["group"].map(normalize_group)

    elif "y_HD" in work.columns:
        y = pd.to_numeric(work["y_HD"], errors="coerce")
        work["true_group"] = np.where(y == 1, "HD", "WT")

    else:
        raise ValueError(
            "Cannot find true label column. Need either 'group' or 'y_HD'."
        )

    work = work[work["true_group"].isin(["WT", "HD"])].copy()

    return work


def get_probability_column(pred_df):
    """
    Detect HD probability / oriented score column.
    """
    if "score_HD_oriented" in pred_df.columns:
        return "score_HD_oriented"

    if "prob_HD_raw" in pred_df.columns:
        return "prob_HD_raw"

    candidates = [
        "prob_HD",
        "pred_prob_HD",
        "HD_probability",
    ]

    for col in candidates:
        if col in pred_df.columns:
            return col

    raise ValueError(
        "Cannot find HD probability column. Expected one of:\n"
        "score_HD_oriented, prob_HD_raw, prob_HD, pred_prob_HD, HD_probability."
    )


def prepare_plot_dataframe(best_df, pred_df):
    """
    Match prediction rows to Figure 5D selected best feature blocks.
    """
    pred_work = add_true_group_column(pred_df)

    prob_col = get_probability_column(pred_work)
    print("\nUsing probability column:", prob_col)

    pred_work["age"] = pred_work["age"].map(normalize_age)
    pred_work["feature_block"] = pred_work["feature_block"].astype(str)

    if "window_minutes" in pred_work.columns:
        pred_work["window_minutes"] = pd.to_numeric(
            pred_work["window_minutes"],
            errors="coerce",
        )
    else:
        pred_work["window_minutes"] = TARGET_WINDOW

    plot_list = []

    for _, row in best_df.iterrows():
        age = str(row["age"])
        block = str(row["feature_block"])

        auc = float(get_first_existing(row, ["AUC_oriented", "AUC"], np.nan))
        acc = float(get_first_existing(row, ["accuracy"], np.nan))
        bal_acc = float(get_first_existing(row, ["balanced_accuracy"], np.nan))
        f1 = float(get_first_existing(row, ["F1_HD", "F1"], np.nan))

        sub = pred_work[
            (pred_work["window_minutes"] == TARGET_WINDOW)
            & (pred_work["age"].astype(str) == age)
            & (pred_work["feature_block"].astype(str) == block)
        ].copy()

        if sub.empty:
            print(f"\nWarning: no prediction rows found for {age}, {block}.")
            print("Available feature blocks for this age at target window:")

            available = (
                pred_work[
                    (pred_work["window_minutes"] == TARGET_WINDOW)
                    & (pred_work["age"].astype(str) == age)
                ]["feature_block"]
                .dropna()
                .unique()
                .tolist()
            )

            print(available)
            continue

        sub["pred_prob_hd"] = pd.to_numeric(
            sub[prob_col],
            errors="coerce",
        )

        sub = sub.dropna(subset=["pred_prob_hd"]).copy()

        sub["best_block"] = block
        sub["best_auc"] = auc
        sub["best_acc"] = acc
        sub["best_bal_acc"] = bal_acc
        sub["best_f1"] = f1

        plot_list.append(sub)

    if len(plot_list) == 0:
        raise ValueError(
            "No data available for plotting. This usually means the "
            "best-feature table and prediction table come from different runs "
            "or use different feature_block names."
        )

    plot_df = pd.concat(plot_list, ignore_index=True)

    return plot_df


def plot_predicted_hd_probability(plot_df):
    """
    Plot predicted HD probability distribution.
    """
    fig, axes = plt.subplots(
        1,
        len(AGE_ORDER),
        figsize=(FIG_W, FIG_H),
        sharey=True,
    )

    if len(AGE_ORDER) == 1:
        axes = [axes]

    rng = np.random.default_rng(123)

    for ax, age in zip(axes, AGE_ORDER):
        sub = plot_df[plot_df["age"].astype(str) == age].copy()

        if sub.empty:
            ax.set_visible(False)
            continue

        block = sub["best_block"].iloc[0]
        auc = sub["best_auc"].iloc[0]
        acc = sub["best_acc"].iloc[0]

        wt_vals = (
            sub.loc[sub["true_group"] == "WT", "pred_prob_hd"]
            .astype(float)
            .values
        )

        hd_vals = (
            sub.loc[sub["true_group"] == "HD", "pred_prob_hd"]
            .astype(float)
            .values
        )

        # ----------------------------------------------------
        # Boxplot
        # ----------------------------------------------------
        boxplot = ax.boxplot(
            [wt_vals, hd_vals],
            positions=[X_WT, X_HD],
            widths=BOX_WIDTH,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(
                color="black",
                linewidth=1.35,
            ),
            whiskerprops=dict(
                color="black",
                linewidth=1.05,
            ),
            capprops=dict(
                color="black",
                linewidth=1.05,
            ),
            boxprops=dict(
                linewidth=1.05,
                color="black",
            ),
        )

        boxplot["boxes"][0].set_facecolor(WT_COLOR)
        boxplot["boxes"][0].set_alpha(0.30)

        boxplot["boxes"][1].set_facecolor(HD_COLOR)
        boxplot["boxes"][1].set_alpha(0.30)

        # ----------------------------------------------------
        # Jittered dots
        # ----------------------------------------------------
        x_wt = X_WT + rng.normal(
            0,
            JITTER_WIDTH,
            size=len(wt_vals),
        )

        x_hd = X_HD + rng.normal(
            0,
            JITTER_WIDTH,
            size=len(hd_vals),
        )

        ax.scatter(
            x_wt,
            wt_vals,
            s=18,
            color=WT_COLOR,
            alpha=0.78,
            edgecolor="white",
            linewidth=0.30,
            zorder=3,
        )

        ax.scatter(
            x_hd,
            hd_vals,
            s=18,
            color=HD_COLOR,
            alpha=0.78,
            edgecolor="white",
            linewidth=0.30,
            zorder=3,
        )

        # ----------------------------------------------------
        # Threshold line
        # ----------------------------------------------------
        ax.axhline(
            0.5,
            linestyle="--",
            color="gray",
            linewidth=1.0,
            alpha=0.85,
            zorder=1,
        )

        # ----------------------------------------------------
        # Mann-Whitney U test and significance bar
        # ----------------------------------------------------
        if len(wt_vals) > 0 and len(hd_vals) > 0:
            stat, p_value = mannwhitneyu(
                wt_vals,
                hd_vals,
                alternative="two-sided",
            )

            star = p_to_star(p_value)

            y_max_data = max(
                np.nanmax(wt_vals),
                np.nanmax(hd_vals),
            )

            y_bar = max(y_max_data + 0.06, 1.04)
            y_bar = min(y_bar, 1.08)

            h = 0.025
            y_text = y_bar + 0.012

            ax.plot(
                [X_WT, X_WT, X_HD, X_HD],
                [y_bar - h, y_bar, y_bar, y_bar - h],
                color="black",
                lw=1.20,
                clip_on=False,
            )

            ax.text(
                (X_WT + X_HD) / 2,
                y_text,
                star,
                ha="center",
                va="bottom",
                fontsize=12.5,
                fontweight="bold",
                clip_on=False,
            )

        # ----------------------------------------------------
        # Titles and axes
        # ----------------------------------------------------
        pretty_block = block.replace("_", " ")

        ax.set_title(
            f"{age}\nBest: {pretty_block}\nAUC={auc:.2f}, Acc={acc:.2f}",
            fontsize=12.5,
            pad=24,
        )

        ax.set_xticks([X_WT, X_HD])
        ax.set_xticklabels(
            ["WT", "HD"],
            fontsize=11,
        )

        ax.set_xlabel(
            "True label",
            fontsize=11,
        )

        ax.set_xlim(
            X_WT - 0.12,
            X_HD + 0.10,
        )

        ax.set_ylim(
            YLIM_MIN,
            YLIM_MAX,
        )

        ax.tick_params(axis="y", labelsize=10)
        ax.tick_params(axis="x", labelsize=11)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel(
        "Predicted HD probability",
        fontsize=12,
    )

    plt.tight_layout(w_pad=5.0)

    out_png = OUT_DIR / "5B_014.png"
    out_pdf = OUT_DIR / "5B.pdf"
    out_tiff = OUT_DIR / "Fig5B_C_predicted_HD_probability_distribution.tiff"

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

    print("\nSaved Figure 5F:")
    print(out_png)
    print(out_pdf)
    print(out_tiff)


# ============================================================
# 4. Main
# ============================================================

def main():
    print("==============================================")
    print("Figure 5F: predicted HD probability distribution")
    print("==============================================")
    print("Output dir:")
    print(OUT_DIR)

    best_df = load_best_feature_table()

    print("\nUsing best feature table:")
    print(BEST_FEATURE_TABLE)

    display_cols = [
        c for c in [
            "age",
            "feature_block",
            "n_features",
            "AUC_oriented",
            "accuracy",
            "balanced_accuracy",
            "precision_HD",
            "recall_HD",
            "F1_HD",
            "WT_n_bins",
            "HD_n_bins",
            "WT_n_mice",
            "HD_n_mice",
        ]
        if c in best_df.columns
    ]

    print(best_df[display_cols])

    pred_df, pred_csv, source = load_prediction_table()

    plot_df = prepare_plot_dataframe(
        best_df=best_df,
        pred_df=pred_df,
    )

    plot_df_csv = OUT_DIR / "5B_015.csv"
    plot_df.to_csv(plot_df_csv, index=False)

    print("\nSaved plot dataframe:")
    print(plot_df_csv)

    print("\nPlot dataframe preview:")
    preview_cols = [
        c for c in [
            "age",
            "name",
            "true_group",
            "feature_block",
            "pred_prob_hd",
            "best_block",
            "best_auc",
            "best_acc",
        ]
        if c in plot_df.columns
    ]

    print(plot_df[preview_cols].head())

    print("\nBin counts used for plotting:")
    print(
        plot_df
        .groupby(["age", "feature_block", "true_group"])
        .size()
        .reset_index(name="n_bins")
    )

    plot_predicted_hd_probability(plot_df)

    print("\nDone.")


if __name__ == "__main__":
    main()