# Manuscript panel: Fig 6A
# Renamed for bioRxiv figure order (Du et al., 2026)
# ============================================================
# Figure 6A
# Feature-type contribution in 12mo combined classifier
# ============================================================
#
# Goal:
#   Summarize which feature classes contribute most strongly
#   to the 12mo combined HD vs WT classifier.
#
# Input:
#   oof_contribution.csv
#   oof_feature_values.csv
#   oof_prediction_metadata.csv
#
# Main output:
#   Fig6A_feature_type_contribution.png
#   6A.pdf
#   Fig6A_feature_type_contribution.tiff
#
# Tables:
#   Fig6A_feature_importance_linear_contribution.csv
#   Fig6A_feature_type_contribution_full.csv
#   Fig6A_feature_type_contribution_summary.csv
# ============================================================

from pathlib import Path
import yaml

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl


# ============================================================
# 1. Load configuration
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_FILE = SCRIPT_DIR / "cfg.yaml"

with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

CONTRIB_CSV = (
    SCRIPT_DIR / config["input_files"]["contribution_matrix"]
).resolve()

X_VALUES_CSV = (
    SCRIPT_DIR / config["input_files"]["feature_values"]
).resolve()

PRED_META_CSV = (
    SCRIPT_DIR / config["input_files"]["prediction_metadata"]
).resolve()

OUT_DIR = (SCRIPT_DIR / config["output_dir"]).resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = int(config["figure"]["dpi"])
FONT = config["figure"]["font"]

FIG_W = float(config["figure"]["figsize_width"])
FIG_H = float(config["figure"]["figsize_height"])

BAR_COLOR = config["figure"].get("bar_color", "#B8C4D8")
EDGE_COLOR = config["figure"].get("edge_color", "black")

FEATURE_TYPE_ORDER = config.get(
    "feature_type_order",
    [
        "Syllable transition",
        "Cluster transition",
        "Syllable occurrence",
        "Syllable frequency",
        "Syllable duration",
        "Cluster occurrence",
        "Kinematics",
        "Motif",
        "Network",
        "Other",
    ],
)


# ============================================================
# 2. Style
# ============================================================

mpl.rcParams["font.family"] = FONT
mpl.rcParams["font.sans-serif"] = [FONT]
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["axes.unicode_minus"] = False


# ============================================================
# 3. Helper functions
# ============================================================

def assign_feature_type(feat):
    """
    Assign each feature to a manuscript-level feature type.
    Modify this function if you later rename features.
    """
    feat = str(feat)

    # ----------------------------
    # Syllable-level features
    # ----------------------------
    if feat.startswith("syllable_occurrence_") or feat.startswith("syllable_usage_"):
        return "Syllable occurrence"

    if (
        feat.startswith("syllable_bout_freq_")
        or feat.startswith("syllable_frequency_")
        or feat.startswith("frequency_")
    ):
        return "Syllable frequency"

    if feat.startswith("syllable_mean_duration_"):
        return "Syllable duration"

    if (
        feat.startswith("syll_trans_")
        or feat.startswith("syllable_trans_")
        or feat.startswith("syllable_transition_")
    ):
        return "Syllable transition"

    # ----------------------------
    # Cluster-level features
    # ----------------------------
    if feat.startswith("cluster_occurrence_") or feat.startswith("cluster_usage_"):
        return "Cluster occurrence"

    if feat.startswith("cluster_trans_"):
        return "Cluster transition"

    # ----------------------------
    # Kinematic features
    # ----------------------------
    if (
        feat.startswith("velocity")
        or feat.startswith("speed")
        or feat.startswith("angular_velocity")
        or feat.startswith("centroid")
        or feat.startswith("heading")
        or feat.startswith("distance")
        or feat.startswith("acceleration")
    ):
        return "Kinematics"

    # ----------------------------
    # Motif features
    # ----------------------------
    if (
        feat.startswith("motif_")
        or "motif" in feat
        or "repeated_sequence" in feat
        or "top5" in feat
        or "top_5" in feat
    ):
        return "Motif"

    # ----------------------------
    # Network features
    # ----------------------------
    if (
        "pagerank" in feat.lower()
        or "centrality" in feat.lower()
        or "hub" in feat.lower()
        or "entropy" in feat.lower()
        or "network" in feat.lower()
    ):
        return "Network"

    return "Other"


def save_fig(fig, out_prefix):
    png_path = OUT_DIR / f"{out_prefix}.png"
    pdf_path = OUT_DIR / f"{out_prefix}.pdf"
    tiff_path = OUT_DIR / f"{out_prefix}.tiff"

    fig.savefig(
        png_path,
        dpi=DPI,
        bbox_inches="tight",
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    fig.savefig(
        tiff_path,
        dpi=DPI,
        bbox_inches="tight",
        format="tiff",
        pil_kwargs={"compression": "tiff_lzw"},
    )

    print("\nSaved figure:")
    print(png_path)
    print(pdf_path)
    print(tiff_path)


# ============================================================
# 4. Load data
# ============================================================

def load_inputs():
    if not CONTRIB_CSV.exists():
        raise FileNotFoundError(f"Cannot find contribution matrix:\n{CONTRIB_CSV}")

    if not X_VALUES_CSV.exists():
        raise FileNotFoundError(f"Cannot find feature value matrix:\n{X_VALUES_CSV}")

    if not PRED_META_CSV.exists():
        raise FileNotFoundError(f"Cannot find prediction metadata:\n{PRED_META_CSV}")

    contrib_oof_df = pd.read_csv(CONTRIB_CSV, index_col=0)
    X_oof = pd.read_csv(X_VALUES_CSV, index_col=0)
    pred_meta = pd.read_csv(PRED_META_CSV)

    print("Contribution matrix:", contrib_oof_df.shape)
    print("Feature value matrix:", X_oof.shape)
    print("Prediction metadata:", pred_meta.shape)

    print("\nMetadata columns:")
    print(pred_meta.columns.tolist())

    if "group" in pred_meta.columns:
        print("\nGroup counts:")
        print(pred_meta["group"].value_counts())

    # Basic consistency check
    if contrib_oof_df.shape[1] != X_oof.shape[1]:
        print(
            "\nWarning: contribution matrix and feature value matrix "
            "do not have the same number of columns."
        )

    return contrib_oof_df, X_oof, pred_meta


# ============================================================
# 5. Compute feature-level contribution importance
# ============================================================

def compute_feature_importance(contrib_oof_df):
    mean_abs_contrib = contrib_oof_df.abs().mean(axis=0)
    mean_signed_contrib = contrib_oof_df.mean(axis=0)

    feature_importance = pd.DataFrame(
        {
            "feature": mean_abs_contrib.index,
            "mean_abs_contribution": mean_abs_contrib.values,
            "mean_signed_contribution": mean_signed_contrib.loc[
                mean_abs_contrib.index
            ].values,
        }
    )

    feature_importance = (
        feature_importance
        .sort_values("mean_abs_contribution", ascending=False)
        .reset_index(drop=True)
    )

    feature_importance["rank"] = np.arange(
        1,
        len(feature_importance) + 1,
    )

    feature_importance = feature_importance[
        [
            "rank",
            "feature",
            "mean_abs_contribution",
            "mean_signed_contribution",
        ]
    ]

    out_csv = OUT_DIR / "Fig6A_feature_importance_linear_contribution.csv"
    feature_importance.to_csv(out_csv, index=False)

    print("\nTop 30 features:")
    print(feature_importance.head(30))

    print("\nSaved feature importance table:")
    print(out_csv)

    return feature_importance


# ============================================================
# 6. Compute feature-type contribution summary
# ============================================================

def compute_feature_type_summary(contrib_oof_df):
    feature_type_df = pd.DataFrame(
        {
            "feature": contrib_oof_df.columns,
            "feature_type": [
                assign_feature_type(f)
                for f in contrib_oof_df.columns
            ],
            "mean_abs_contribution": contrib_oof_df.abs().mean(axis=0).values,
            "mean_signed_contribution": contrib_oof_df.mean(axis=0).values,
        }
    )

    type_importance = (
        feature_type_df
        .groupby("feature_type", as_index=False)
        .agg(
            summed_mean_abs_contribution=(
                "mean_abs_contribution",
                "sum",
            ),
            mean_abs_contribution=(
                "mean_abs_contribution",
                "mean",
            ),
            mean_signed_contribution=(
                "mean_signed_contribution",
                "mean",
            ),
            n_features=(
                "feature",
                "count",
            ),
        )
    )

    # Add order column
    order_map = {
        ftype: i
        for i, ftype in enumerate(FEATURE_TYPE_ORDER)
    }

    type_importance["feature_type_order"] = type_importance[
        "feature_type"
    ].map(order_map)

    type_importance["feature_type_order"] = type_importance[
        "feature_type_order"
    ].fillna(999)

    type_importance = (
        type_importance
        .sort_values(
            [
                "summed_mean_abs_contribution",
                "feature_type_order",
            ],
            ascending=[False, True],
        )
        .reset_index(drop=True)
    )

    full_csv = OUT_DIR / "Fig6A_feature_type_contribution_full.csv"
    summary_csv = OUT_DIR / "Fig6A_feature_type_contribution_summary.csv"

    feature_type_df.to_csv(full_csv, index=False)
    type_importance.to_csv(summary_csv, index=False)

    print("\nFeature-type contribution summary:")
    print(type_importance)

    print("\nSaved feature-type tables:")
    print(full_csv)
    print(summary_csv)

    return feature_type_df, type_importance


# ============================================================
# 7. Plot Figure 6A
# ============================================================

def plot_feature_type_contribution(type_importance):
    plot_df = (
        type_importance
        .sort_values("summed_mean_abs_contribution", ascending=True)
        .copy()
    )

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))

    bars = ax.barh(
        plot_df["feature_type"],
        plot_df["summed_mean_abs_contribution"],
        color=BAR_COLOR,
        edgecolor=EDGE_COLOR,
        linewidth=0.7,
    )

    # Add value labels
    xmax = plot_df["summed_mean_abs_contribution"].max()

    if not np.isfinite(xmax) or xmax <= 0:
        xmax = 1.0

    for bar, val in zip(bars, plot_df["summed_mean_abs_contribution"]):
        ax.text(
            val + 0.015 * xmax,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}",
            ha="left",
            va="center",
            fontsize=8,
        )

    ax.set_xlabel(
        "Summed mean absolute linear contribution",
        fontsize=11,
    )

    ax.set_ylabel("")

    ax.set_title(
        "Contribution by feature type\n12mo combined classifier",
        fontsize=12,
    )

    ax.tick_params(axis="both", labelsize=10)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_xlim(0, xmax * 1.18)

    ax.text(
        -0.16,
        1.06,
        "A",
        transform=ax.transAxes,
        fontsize=18,
        fontweight="bold",
        va="bottom",
    )

    plt.tight_layout()

    save_fig(
        fig,
        "Fig6A_feature_type_contribution",
    )

    plt.show()


# ============================================================
# 8. Main
# ============================================================

def main():
    print("==============================================")
    print("Figure 6A")
    print("Feature-type contribution in 12mo classifier")
    print("==============================================")

    print("\nInput files:")
    print("Contribution matrix:", CONTRIB_CSV)
    print("Feature values:", X_VALUES_CSV)
    print("Prediction metadata:", PRED_META_CSV)

    print("\nOutput dir:")
    print(OUT_DIR)

    contrib_oof_df, X_oof, pred_meta = load_inputs()

    compute_feature_importance(
        contrib_oof_df=contrib_oof_df,
    )

    _, type_importance = compute_feature_type_summary(
        contrib_oof_df=contrib_oof_df,
    )

    plot_feature_type_contribution(
        type_importance=type_importance,
    )

    print("\nDone.")


if __name__ == "__main__":
    main()