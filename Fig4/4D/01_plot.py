# Manuscript panel: Fig 4D
# Renamed for bioRxiv figure order (Du et al., 2026)
# ============================================================
# Figure 4D
# Age-dependent cluster occurrence bubble heatmap
# ============================================================
#
# This script generates Figure 4D:
# age-dependent HD vs WT cluster occurrence bubble heatmap.
#
# Main logic:
#   1. Read discovery_12bin_unified_feature_matrix.csv
#   2. Detect or construct cluster-level occurrence columns
#   3. Convert bin-level cluster occurrence to mouse-level occurrence
#   4. Remove IQR outliers within age x cluster x group
#   5. Perform HD vs WT t-test for each age x cluster
#   6. Compute log2FC = log2(HD mean / WT mean)
#   7. Plot bubble heatmap:
#        color = log2FC
#        size  = p-value category
#
# Inputs:
#   ../../../data/feat_12bin.csv
#
# Outputs:
#   output/Fig4D_age_cluster_occurrence_log2FC_bubble_heatmap.png
#   output/4D.pdf
#   output/Fig4D_age_cluster_occurrence_log2FC_bubble_heatmap.tiff
#
#   output/Fig4D_mouse_level_cluster_occurrence_from_12bin_feature_matrix.csv
#   output/Fig4D_cluster_occurrence_long_before_outlier.csv
#   output/Fig4D_cluster_occurrence_long_with_outlier_flag.csv
#   output/Fig4D_cluster_occurrence_long_after_outlier_removal.csv
#   output/Fig4D_age_cluster_occurrence_log2FC_pvalue_summary.csv
# ============================================================

from pathlib import Path
import textwrap

import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

from scipy.stats import ttest_ind


# ============================================================
# 1. Load configuration
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_FILE = SCRIPT_DIR / "cfg.yaml"

with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

FEATURE_CSV = (
    SCRIPT_DIR / config["input_files"]["discovery_feature_matrix"]
).resolve()

OUT_DIR = (SCRIPT_DIR / config["output_dir"]).resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)

AGE_ORDER = [str(x) for x in config["analysis"]["age_order"]]
GROUP_ORDER = [str(x) for x in config["analysis"]["group_order"]]

REMOVE_OUTLIERS = bool(config["analysis"]["remove_outliers"])
IQR_MULTIPLIER = float(config["analysis"]["iqr_multiplier"])
USE_EQUAL_VAR = bool(config["analysis"]["use_equal_var"])
PSEUDOCOUNT = float(config["analysis"]["pseudocount"])

DPI = int(config["figure"]["dpi"])
FONT = config["figure"]["font"]

Y_GAP = float(config["figure"]["y_gap"])
VMIN = float(config["figure"]["vmin"])
VMAX = float(config["figure"]["vmax"])

FIGSIZE_WIDTH = float(config["figure"]["figsize_width"])
FIGSIZE_HEIGHT = float(config["figure"]["figsize_height"])

PVALUE_LEGEND_X = float(config["figure"]["pvalue_legend_x"])
PVALUE_LEGEND_Y = float(config["figure"]["pvalue_legend_y"])

CMAP = config["colors"]["cmap"]


# ============================================================
# 2. Matplotlib style
# ============================================================

mpl.rcParams["font.family"] = FONT
mpl.rcParams["font.sans-serif"] = [FONT]
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["axes.unicode_minus"] = False


# ============================================================
# 3. Cluster annotation
# ============================================================

COMMUNITY_TABLE = pd.DataFrame(
    {
        "community_final": [-1, 0, 1, 2, 3, 4, 5, 7, 8],
        "community_label": [
            "Rear",
            "C0",
            "C1",
            "C2",
            "C3",
            "C4",
            "C5",
            "C7",
            "C8",
        ],
        "syllables": [
            [37],
            [41, 43],
            [38, 40],
            [23, 30, 32, 33, 42, 44],
            [4, 5, 9, 18, 31, 34],
            [6, 7, 11, 12, 19, 22, 26, 28, 39],
            [0, 1, 2, 10, 15, 17, 25, 29],
            [8, 20, 27, 35],
            [3, 13, 14, 16, 21, 24, 36, 45],
        ],
    }
)

CLUSTER_ORDER = [0, 1, 5, 2, 7, 3, 4, 8, -1]

CLUSTER_NAME_MAP = {
    -1: "Upright activity",
    0: "Head turning",
    1: "Body turning",
    2: "Turning locomotion",
    3: "Slow rotation",
    4: "Grooming",
    5: "Segmented locomotion",
    7: "Fast rotation",
    8: "Low activity",
}

CLUSTER_SHORT_LABEL_MAP = {
    -1: "Rear",
    0: "C0",
    1: "C1",
    2: "C2",
    3: "C3",
    4: "C4",
    5: "C5",
    7: "C7",
    8: "C8",
}

CLUSTER_LABEL_FOR_COL = {
    -1: "Rear",
    0: "C0",
    1: "C1",
    2: "C2",
    3: "C3",
    4: "C4",
    5: "C5",
    7: "C7",
    8: "C8",
}

CLUSTER_PLOT_LABELS = [
    textwrap.fill(CLUSTER_NAME_MAP[c], width=10)
    for c in CLUSTER_ORDER
]


# ============================================================
# 4. Helper functions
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


def p_to_size(p):
    """Map p-value to bubble size."""
    if pd.isna(p):
        return 45
    elif p < 0.001:
        return 420
    elif p < 0.01:
        return 300
    elif p < 0.05:
        return 190
    else:
        return 70


def p_to_label(p):
    """Map p-value to category label."""
    if pd.isna(p):
        return "NA"
    elif p < 0.001:
        return "< 0.001"
    elif p < 0.01:
        return "< 0.01"
    elif p < 0.05:
        return "< 0.05"
    else:
        return "> 0.05"


def mark_iqr_outliers(df_sub, value_col="occurrence", multiplier=1.5):
    """Mark IQR outliers within one age x cluster x group."""
    df_sub = df_sub.copy()
    vals = df_sub[value_col].dropna().astype(float)

    if len(vals) < 4:
        df_sub["is_outlier"] = False
        df_sub["outlier_low"] = np.nan
        df_sub["outlier_high"] = np.nan
        return df_sub

    q1 = vals.quantile(0.25)
    q3 = vals.quantile(0.75)
    iqr = q3 - q1

    if iqr == 0 or not np.isfinite(iqr):
        df_sub["is_outlier"] = False
        df_sub["outlier_low"] = np.nan
        df_sub["outlier_high"] = np.nan
        return df_sub

    low = q1 - multiplier * iqr
    high = q3 + multiplier * iqr

    df_sub["outlier_low"] = low
    df_sub["outlier_high"] = high

    df_sub["is_outlier"] = (
        (df_sub[value_col] < low)
        | (df_sub[value_col] > high)
    )

    return df_sub


def load_feature_matrix(csv_path):
    """Load and clean discovery feature matrix."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Feature matrix not found:\n{csv_path}\n\n"
            "Please check cfg.yaml."
        )

    feature_df = pd.read_csv(csv_path)

    required_cols = ["age", "group", "name", "time_bin_idx"]
    missing = [c for c in required_cols if c not in feature_df.columns]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}\n"
            f"Current columns: {feature_df.columns.tolist()}"
        )

    feature_df["age"] = feature_df["age"].map(normalize_age)
    feature_df["group"] = feature_df["group"].map(normalize_group)
    feature_df["name"] = feature_df["name"].astype(str)

    feature_df = feature_df[feature_df["age"].isin(AGE_ORDER)].copy()
    feature_df = feature_df[feature_df["group"].isin(GROUP_ORDER)].copy()

    if feature_df.empty:
        raise ValueError(
            "Feature matrix is empty after filtering age and group."
        )

    return feature_df


def detect_or_build_cluster_occurrence_columns(feature_df):
    """
    Detect direct cluster_occurrence / cluster_occurrence columns.

    If missing, build cluster-level occurrence by summing
    syllable_occurrence_* columns within each cluster.

    Note:
        The original feature matrix may still use usage-column names.
        In this script, these values are interpreted as occurrence.
    """
    cluster_occurrence_cols = {}

    for community in CLUSTER_ORDER:
        label = CLUSTER_LABEL_FOR_COL[community]

        candidate_cols = [
            f"cluster_occurrence_{label}",
            f"cluster_occurrence_{label}_bin",
            f"cluster_occurrence_{community}",
            f"cluster_occurrence_{community}_bin",
            f"cluster_occurrence_{label}",
            f"cluster_occurrence_{label}_bin",
            f"cluster_occurrence_{community}",
            f"cluster_occurrence_{community}_bin",
        ]

        found = None

        for col in candidate_cols:
            if col in feature_df.columns:
                found = col
                break

        if found is not None:
            cluster_occurrence_cols[community] = found

    print("\nDetected direct cluster occurrence columns:")
    print(cluster_occurrence_cols)

    if len(cluster_occurrence_cols) < len(CLUSTER_ORDER):
        print(
            "\nSome direct cluster occurrence columns are missing. "
            "Building cluster occurrence from syllable_occurrence_* columns."
        )

        for community in CLUSTER_ORDER:
            if community in cluster_occurrence_cols:
                continue

            syllables = COMMUNITY_TABLE.loc[
                COMMUNITY_TABLE["community_final"] == community,
                "syllables",
            ].iloc[0]

            syllable_cols = []

            for syllable in syllables:
                candidate = f"syllable_occurrence_{syllable}"

                if candidate in feature_df.columns:
                    syllable_cols.append(candidate)

            if len(syllable_cols) == 0:
                raise ValueError(
                    f"No syllable_occurrence columns found for cluster "
                    f"{community} / {CLUSTER_SHORT_LABEL_MAP[community]}.\n"
                    f"Expected columns like syllable_occurrence_0, "
                    f"syllable_occurrence_1, ..."
                )

            new_col = f"cluster_occurrence_{CLUSTER_LABEL_FOR_COL[community]}"
            feature_df[new_col] = feature_df[syllable_cols].sum(axis=1)

            cluster_occurrence_cols[community] = new_col

    print("\nFinal cluster occurrence columns:")
    print(cluster_occurrence_cols)

    return feature_df, cluster_occurrence_cols


def build_mouse_level_cluster_occurrence(feature_df, cluster_occurrence_cols):
    """
    Convert bin-level features to mouse-level cluster occurrence.

    If total_duration_frames_bin exists, use weighted average across bins.
    Otherwise, use simple mean across bins.
    """
    weight_col = None

    if "total_duration_frames_bin" in feature_df.columns:
        weight_col = "total_duration_frames_bin"

    print("\nWeight column:", weight_col)

    mouse_cluster_rows = []

    for (age, group, name), sub in feature_df.groupby(["age", "group", "name"]):
        row = {
            "age": age,
            "group": group,
            "name": name,
        }

        if weight_col is not None:
            weights = pd.to_numeric(
                sub[weight_col],
                errors="coerce",
            ).fillna(0).values

            if np.nansum(weights) <= 0:
                weights = np.ones(len(sub))
        else:
            weights = np.ones(len(sub))

        for community in CLUSTER_ORDER:
            col = cluster_occurrence_cols[community]

            vals = pd.to_numeric(
                sub[col],
                errors="coerce",
            ).fillna(0).values

            row[f"cluster_occurrence_{CLUSTER_LABEL_FOR_COL[community]}"] = (
                np.average(vals, weights=weights)
            )

        mouse_cluster_rows.append(row)

    mouse_cluster_df = pd.DataFrame(mouse_cluster_rows)

    return mouse_cluster_df


def build_long_occurrence_table(mouse_cluster_df):
    """Convert mouse-level wide table to long table."""
    long_rows = []

    for _, row in mouse_cluster_df.iterrows():
        for community in CLUSTER_ORDER:
            label = CLUSTER_LABEL_FOR_COL[community]

            long_rows.append(
                {
                    "age": row["age"],
                    "group": row["group"],
                    "name": row["name"],
                    "community": community,
                    "cluster_label": CLUSTER_SHORT_LABEL_MAP[community],
                    "cluster_name": CLUSTER_NAME_MAP[community],
                    "occurrence": row[f"cluster_occurrence_{label}"],
                }
            )

    long_df = pd.DataFrame(long_rows)

    long_df["occurrence"] = pd.to_numeric(
        long_df["occurrence"],
        errors="coerce",
    ).fillna(0)

    return long_df


def apply_outlier_removal(long_df):
    """Apply IQR outlier removal."""
    if REMOVE_OUTLIERS:
        flagged_df = (
            long_df
            .groupby(["age", "community", "group"], group_keys=False)
            .apply(
                lambda x: mark_iqr_outliers(
                    x,
                    value_col="occurrence",
                    multiplier=IQR_MULTIPLIER,
                )
            )
            .reset_index(drop=True)
        )

        stats_df = (
            flagged_df[~flagged_df["is_outlier"]]
            .copy()
            .reset_index(drop=True)
        )

    else:
        flagged_df = long_df.copy()
        flagged_df["is_outlier"] = False
        flagged_df["outlier_low"] = np.nan
        flagged_df["outlier_high"] = np.nan
        stats_df = long_df.copy()

    return flagged_df, stats_df


def summarize_age_cluster_difference(stats_df):
    """
    Compute HD vs WT statistics per age x cluster.
    """
    summary_rows = []

    for age in AGE_ORDER:
        for community in CLUSTER_ORDER:
            sub = stats_df[
                (stats_df["age"] == age)
                & (stats_df["community"] == community)
            ].copy()

            wt_vals = (
                sub.loc[sub["group"] == "WT", "occurrence"]
                .astype(float)
                .values
            )

            hd_vals = (
                sub.loc[sub["group"] == "HD", "occurrence"]
                .astype(float)
                .values
            )

            wt_vals = wt_vals[np.isfinite(wt_vals)]
            hd_vals = hd_vals[np.isfinite(hd_vals)]

            wt_mean = np.mean(wt_vals) if len(wt_vals) > 0 else np.nan
            hd_mean = np.mean(hd_vals) if len(hd_vals) > 0 else np.nan

            if pd.notna(wt_mean) and pd.notna(hd_mean):
                log2fc = np.log2(
                    (hd_mean + PSEUDOCOUNT)
                    / (wt_mean + PSEUDOCOUNT)
                )
            else:
                log2fc = np.nan

            if len(wt_vals) >= 2 and len(hd_vals) >= 2:
                result = ttest_ind(
                    hd_vals,
                    wt_vals,
                    equal_var=USE_EQUAL_VAR,
                    nan_policy="omit",
                )
                t_stat = result.statistic
                p_value = result.pvalue
            else:
                t_stat = np.nan
                p_value = np.nan

            summary_rows.append(
                {
                    "age": age,
                    "community": community,
                    "cluster_label": CLUSTER_SHORT_LABEL_MAP[community],
                    "cluster_name": CLUSTER_NAME_MAP[community],
                    "WT_n": len(wt_vals),
                    "HD_n": len(hd_vals),
                    "WT_mean_occurrence": wt_mean,
                    "HD_mean_occurrence": hd_mean,
                    "log2FC_HD_vs_WT": log2fc,
                    "t_stat": t_stat,
                    "p_value": p_value,
                    "p_category": p_to_label(p_value),
                    "bubble_size": p_to_size(p_value),
                }
            )

    summary_df = pd.DataFrame(summary_rows)

    summary_df["age"] = pd.Categorical(
        summary_df["age"],
        categories=AGE_ORDER,
        ordered=True,
    )

    summary_df["cluster_order"] = summary_df["community"].map(
        {c: i for i, c in enumerate(CLUSTER_ORDER)}
    )

    summary_df = (
        summary_df
        .sort_values(["age", "cluster_order"])
        .reset_index(drop=True)
    )

    return summary_df


def plot_bubble_heatmap(summary_df):
    """Plot age-dependent cluster occurrence bubble heatmap."""
    x_map = {c: i for i, c in enumerate(CLUSTER_ORDER)}

    custom_y_positions = {
        age: i * Y_GAP
        for i, age in enumerate(AGE_ORDER)
    }

    plot_df = summary_df.copy()
    plot_df["x"] = plot_df["community"].map(x_map)
    plot_df["y"] = plot_df["age"].astype(str).map(custom_y_positions)

    fig, ax = plt.subplots(
        figsize=(FIGSIZE_WIDTH, FIGSIZE_HEIGHT)
    )

    scatter = ax.scatter(
        plot_df["x"],
        plot_df["y"],
        s=plot_df["bubble_size"],
        c=plot_df["log2FC_HD_vs_WT"],
        cmap=CMAP,
        vmin=VMIN,
        vmax=VMAX,
        edgecolor="none",
        alpha=0.95,
    )

    # --------------------------------------------------------
    # x-axis
    # --------------------------------------------------------
    ax.set_xticks(np.arange(len(CLUSTER_ORDER)))
    ax.set_xticklabels(
        CLUSTER_PLOT_LABELS,
        rotation=0,
        ha="center",
        fontsize=9,
        fontstyle="normal",
    )

    ax.tick_params(axis="x", pad=6)

    # --------------------------------------------------------
    # y-axis
    # --------------------------------------------------------
    ax.set_yticks([custom_y_positions[a] for a in AGE_ORDER])
    ax.set_yticklabels(AGE_ORDER, fontsize=11)

    # Make 6mo appear on top.
    ax.invert_yaxis()

    ax.set_xlabel("Cluster", fontsize=12)
    ax.set_ylabel("Age", fontsize=12)

    ax.set_title(
        "Age-dependent HD vs WT cluster occurrence changes",
        fontsize=14,
        pad=20,
    )

    # --------------------------------------------------------
    # Style
    # --------------------------------------------------------
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)

    ax.set_ylim(
        custom_y_positions[AGE_ORDER[-1]] + 0.10,
        -0.10,
    )

    # --------------------------------------------------------
    # Colorbar
    # --------------------------------------------------------
    colorbar = plt.colorbar(
        scatter,
        ax=ax,
        fraction=0.035,
        pad=0.02,
    )

    colorbar.set_label(
        r"$\log_2$(HD / WT)",
        fontsize=11,
    )

    # --------------------------------------------------------
    # Size legend
    # --------------------------------------------------------
    legend_sizes = [
        (70, "> 0.05"),
        (190, "< 0.05"),
        (300, "< 0.01"),
        (420, "< 0.001"),
    ]

    size_handles = [
        plt.scatter(
            [],
            [],
            s=size,
            color="black",
            alpha=1,
            label=label,
        )
        for size, label in legend_sizes
    ]

    ax.legend(
        handles=size_handles,
        title="p-value",
        frameon=False,
        loc="center left",
        bbox_to_anchor=(PVALUE_LEGEND_X, PVALUE_LEGEND_Y),
        borderaxespad=0,
        fontsize=10,
        title_fontsize=11,
        labelspacing=1.2,
        handletextpad=0.8,
        borderpad=0.4,
    )

    plt.tight_layout(rect=[0, 0, 0.84, 1])

    return fig, ax


def save_figure(fig, out_dir, prefix, dpi=600):
    """Save figure as PNG, PDF, and TIFF."""
    png_path = out_dir / f"{prefix}.png"
    pdf_path = out_dir / f"{prefix}.pdf"
    tiff_path = out_dir / f"{prefix}.tiff"

    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(
        tiff_path,
        dpi=dpi,
        bbox_inches="tight",
        format="tiff",
        pil_kwargs={"compression": "tiff_lzw"},
    )

    print("\nSaved Figure 4D:")
    print(png_path)
    print(pdf_path)
    print(tiff_path)


# ============================================================
# 5. Main
# ============================================================

def main():
    print("==============================================")
    print("Figure 4D: age-dependent cluster occurrence bubble")
    print("==============================================")
    print(f"Input file: {FEATURE_CSV}")
    print(f"Output dir: {OUT_DIR}")

    feature_df = load_feature_matrix(FEATURE_CSV)

    print("\nFeature matrix shape:")
    print(feature_df.shape)

    print("\nAge x group counts:")
    print(
        feature_df
        .groupby(["age", "group"])
        .agg(
            n_mice=("name", "nunique"),
            n_bins=("time_bin_idx", "size"),
        )
        .reset_index()
    )

    feature_df, cluster_occurrence_cols = (
        detect_or_build_cluster_occurrence_columns(feature_df)
    )

    mouse_cluster_df = build_mouse_level_cluster_occurrence(
        feature_df=feature_df,
        cluster_occurrence_cols=cluster_occurrence_cols,
    )

    mouse_cluster_csv = (
        OUT_DIR
        / "Fig4D_mouse_level_cluster_occurrence_from_12bin_feature_matrix.csv"
    )

    mouse_cluster_df.to_csv(mouse_cluster_csv, index=False)

    print("\nMouse-level cluster occurrence:")
    print(mouse_cluster_df.shape)
    print(mouse_cluster_df.head())

    print("\nMouse counts:")
    print(
        mouse_cluster_df
        .groupby(["age", "group"])
        .agg(n_mice=("name", "nunique"))
        .reset_index()
    )

    long_df = build_long_occurrence_table(mouse_cluster_df)

    long_before_csv = (
        OUT_DIR / "Fig4D_cluster_occurrence_long_before_outlier.csv"
    )

    long_df.to_csv(long_before_csv, index=False)

    flagged_df, stats_df = apply_outlier_removal(long_df)

    flagged_csv = (
        OUT_DIR / "Fig4D_cluster_occurrence_long_with_outlier_flag.csv"
    )

    after_outlier_csv = (
        OUT_DIR
        / "Fig4D_cluster_occurrence_long_after_outlier_removal.csv"
    )

    flagged_df.to_csv(flagged_csv, index=False)
    stats_df.to_csv(after_outlier_csv, index=False)

    summary_df = summarize_age_cluster_difference(stats_df)

    summary_csv = (
        OUT_DIR
        / "Fig4D_age_cluster_occurrence_log2FC_pvalue_summary.csv"
    )

    summary_df.to_csv(summary_csv, index=False)

    print("\nSaved tables:")
    print(mouse_cluster_csv)
    print(long_before_csv)
    print(flagged_csv)
    print(after_outlier_csv)
    print(summary_csv)

    print("\nSummary preview:")
    print(summary_df)

    fig, ax = plot_bubble_heatmap(summary_df)

    save_figure(
        fig=fig,
        out_dir=OUT_DIR,
        prefix="Fig4D_age_cluster_occurrence_log2FC_bubble_heatmap",
        dpi=DPI,
    )

    plt.show()

    print("\nDone.")


if __name__ == "__main__":
    main()