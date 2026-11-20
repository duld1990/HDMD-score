# Manuscript panel: Fig 2B
# Renamed for bioRxiv figure order (Du et al., 2026)
# ============================================================
# Figure 2B
# 12mo cluster-level occurrence plot
# ============================================================
#
# This script generates Figure 2B:
# WT vs HD cluster-level occurrence in 12-month mice.
#
# Input:
#   data/processed/12mo_mouse_level_syllable_occurrence_long.csv
#
# Required columns:
#   name
#   group
#   syllable
#   usage
#
# Note:
#   The input column is named "occurrence" because it comes from
#   syllable_occurrence features. In the final figure, it is displayed as
#   "occurrence" for reader-facing clarity.
#
# Outputs:
#   output/Fig2B_cluster_occurrence_barplot.png
#   output/2B.pdf
#   output/Fig2B_cluster_occurrence_barplot.tiff
#   output/2B_001.csv
#   output/Fig2B_cluster_occurrence_with_outlier_flag.csv
#   output/Fig2B_cluster_occurrence_after_outlier_removal.csv
# ============================================================

from pathlib import Path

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

USAGE_CSV = (
    SCRIPT_DIR / config["input_files"].get("occurrence", config["input_files"].get("usage"))
).resolve()

OUT_DIR = (SCRIPT_DIR / config["output_dir"]).resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)

REMOVE_OUTLIERS = bool(config["analysis"]["remove_outliers"])
IQR_MULTIPLIER = float(config["analysis"]["iqr_multiplier"])
USE_EQUAL_VAR = bool(config["analysis"]["use_equal_var"])

DPI = int(config["figure"]["dpi"])
FONT = config["figure"]["font"]

COLORS = config["colors"]

WT_COLOR = COLORS["WT_main"]
HD_COLOR = COLORS["HD_main"]

WT_FILL = COLORS["WT_fill"]
HD_FILL = COLORS["HD_fill"]

WT_DOT = COLORS["WT_dot"]
HD_DOT = COLORS["HD_dot"]


# ============================================================
# 2. Matplotlib style
# ============================================================

mpl.rcParams["font.family"] = FONT
mpl.rcParams["font.sans-serif"] = [FONT]
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["axes.unicode_minus"] = False


# ============================================================
# 3. Cluster definitions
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

CLUSTER_COLOR_MAP = {
    0: config["cluster_colors"]["C0"],
    1: config["cluster_colors"]["C1"],
    5: config["cluster_colors"]["C5"],
    2: config["cluster_colors"]["C2"],
    7: config["cluster_colors"]["C7"],
    3: config["cluster_colors"]["C3"],
    4: config["cluster_colors"]["C4"],
    8: config["cluster_colors"]["C8"],
    -1: config["cluster_colors"]["Rear"],
}

CLUSTER_DISPLAY_NAME_MAP = {
    0: "Head\nturning",
    1: "Body\nturning",
    5: "Segmented\nlocomotion",
    2: "Turning\nlocomotion",
    7: "Fast\nrotation",
    3: "Slow\nrotation",
    4: "Grooming",
    8: "Low\nactivity",
    -1: "Upright\nactivity",
}


# ============================================================
# 4. Helper functions
# ============================================================

def normalize_group(x):
    """Normalize genotype labels to WT or HD."""
    s = str(x).strip().upper()

    if s in ["WT", "CTRL", "CONTROL", "WILDTYPE", "WILD_TYPE"]:
        return "WT"
    if s in ["HD", "TG", "HET", "MUTANT"]:
        return "HD"

    return s


def load_occurrence_table(csv_path):
    """Load mouse-level syllable occurrence table."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Input file not found:\n{csv_path}\n\n"
            "Please check cfg.yaml."
        )

    df = pd.read_csv(csv_path)

    if "occurrence" not in df.columns and "usage" in df.columns:
        df = df.rename(columns={"usage": "occurrence"})

    required_cols = {"name", "group", "syllable", "occurrence"}
    missing = required_cols - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}\n"
            f"Current columns: {df.columns.tolist()}"
        )

    df["name"] = df["name"].astype(str)
    df["group"] = df["group"].map(normalize_group)
    df["syllable"] = pd.to_numeric(df["syllable"], errors="coerce")
    df["occurrence"] = pd.to_numeric(df["occurrence"], errors="coerce")

    df = df.dropna(subset=["syllable", "occurrence"]).copy()
    df["syllable"] = df["syllable"].astype(int)

    df = df[df["group"].isin(["WT", "HD"])].copy()

    return df


def build_syllable_to_cluster_map():
    """Create syllable-to-cluster mapping."""
    syllable_to_cluster = {}

    for _, row in COMMUNITY_TABLE.iterrows():
        community = int(row["community_final"])

        for syllable in row["syllables"]:
            syllable_to_cluster[int(syllable)] = community

    return syllable_to_cluster


def build_cluster_occurrence_table(occurrence_df):
    """
    Convert syllable occurrence to cluster occurrence.

    Cluster-level value is calculated as the sum of occurrence values
    across all syllables assigned to the same cluster.
    """
    syllable_to_cluster = build_syllable_to_cluster_map()

    df = occurrence_df.copy()
    df["community"] = df["syllable"].map(syllable_to_cluster)

    cluster_occurrence_df = (
        df.dropna(subset=["community"])
        .groupby(["name", "group", "community"], as_index=False)["occurrence"]
        .sum()
    )

    cluster_occurrence_df["community"] = cluster_occurrence_df["community"].astype(int)

    # Make sure every mouse has every cluster.
    all_mice = cluster_occurrence_df[["name", "group"]].drop_duplicates().copy()
    all_clusters = pd.DataFrame({"community": CLUSTER_ORDER})

    cluster_occurrence_df = all_mice.merge(
        all_clusters,
        how="cross",
    ).merge(
        cluster_occurrence_df[["name", "group", "community", "occurrence"]],
        on=["name", "group", "community"],
        how="left",
    )

    cluster_occurrence_df["occurrence"] = cluster_occurrence_df["occurrence"].fillna(0)

    cluster_occurrence_df["cluster_label"] = cluster_occurrence_df["community"].map(
        CLUSTER_SHORT_LABEL_MAP
    )

    cluster_occurrence_df["cluster_name"] = cluster_occurrence_df["community"].map(
        CLUSTER_NAME_MAP
    )

    cluster_occurrence_df["plot_order"] = cluster_occurrence_df["community"].map(
        {community: i for i, community in enumerate(CLUSTER_ORDER)}
    )

    cluster_occurrence_df = (
        cluster_occurrence_df
        .sort_values(["plot_order", "group", "name"])
        .reset_index(drop=True)
    )

    return cluster_occurrence_df


def mark_iqr_outliers(df_sub, value_col="occurrence", multiplier=1.5):
    """Mark IQR outliers within cluster x genotype group."""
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


def remove_outliers(cluster_occurrence_df):
    """Remove IQR outliers if enabled."""
    if REMOVE_OUTLIERS:
        flagged_df = (
            cluster_occurrence_df
            .groupby(["community", "group"], group_keys=False)
            .apply(
                lambda x: mark_iqr_outliers(
                    x,
                    value_col="occurrence",
                    multiplier=IQR_MULTIPLIER,
                )
            )
            .reset_index(drop=True)
        )

        clean_df = (
            flagged_df[~flagged_df["is_outlier"]]
            .copy()
            .reset_index(drop=True)
        )
    else:
        flagged_df = cluster_occurrence_df.copy()
        flagged_df["is_outlier"] = False
        flagged_df["outlier_low"] = np.nan
        flagged_df["outlier_high"] = np.nan
        clean_df = cluster_occurrence_df.copy()

    return clean_df, flagged_df


def p_to_star(p):
    """Convert p-value into significance stars."""
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def summarize_cluster_occurrence(cluster_occurrence_for_stats):
    """Compute WT/HD mean, SEM, and t-test for each cluster."""
    summary_rows = []

    for community in CLUSTER_ORDER:
        sub = cluster_occurrence_for_stats[
            cluster_occurrence_for_stats["community"] == community
        ].copy()

        wt_vals = (
            sub.loc[sub["group"] == "WT", "occurrence"]
            .dropna()
            .astype(float)
            .values
        )

        hd_vals = (
            sub.loc[sub["group"] == "HD", "occurrence"]
            .dropna()
            .astype(float)
            .values
        )

        wt_mean = np.mean(wt_vals) if len(wt_vals) > 0 else np.nan
        hd_mean = np.mean(hd_vals) if len(hd_vals) > 0 else np.nan

        wt_sem = (
            np.std(wt_vals, ddof=1) / np.sqrt(len(wt_vals))
            if len(wt_vals) > 1 else np.nan
        )

        hd_sem = (
            np.std(hd_vals, ddof=1) / np.sqrt(len(hd_vals))
            if len(hd_vals) > 1 else np.nan
        )

        if len(wt_vals) >= 2 and len(hd_vals) >= 2:
            res = ttest_ind(
                hd_vals,
                wt_vals,
                equal_var=USE_EQUAL_VAR,
                nan_policy="omit",
            )
            t_stat = res.statistic
            p_value = res.pvalue
        else:
            t_stat = np.nan
            p_value = np.nan

        summary_rows.append(
            {
                "community": community,
                "cluster_label": CLUSTER_SHORT_LABEL_MAP.get(
                    community,
                    f"C{community}",
                ),
                "cluster_name": CLUSTER_NAME_MAP.get(
                    community,
                    "Unknown",
                ),
                "WT_n": len(wt_vals),
                "HD_n": len(hd_vals),
                "WT_mean_occurrence": wt_mean,
                "HD_mean_occurrence": hd_mean,
                "WT_sem_occurrence": wt_sem,
                "HD_sem_occurrence": hd_sem,
                "t_stat": t_stat,
                "p_value": p_value,
                "star": p_to_star(p_value),
            }
        )

    summary_df = pd.DataFrame(summary_rows)

    summary_df["plot_order"] = summary_df["community"].map(
        {community: i for i, community in enumerate(CLUSTER_ORDER)}
    )

    summary_df = (
        summary_df
        .sort_values("plot_order")
        .reset_index(drop=True)
    )

    return summary_df


def plot_cluster_occurrence_barplot(summary_df, cluster_occurrence_for_stats):
    """Plot WT vs HD cluster occurrence bar plot."""
    plot_df = summary_df.copy()

    x = np.arange(len(plot_df))
    bar_width = 0.34

    wt_means = plot_df["WT_mean_occurrence"].astype(float).values
    hd_means = plot_df["HD_mean_occurrence"].astype(float).values

    wt_sems = plot_df["WT_sem_occurrence"].astype(float).values
    hd_sems = plot_df["HD_sem_occurrence"].astype(float).values

    stars = plot_df["star"].fillna("").astype(str).values
    communities = plot_df["community"].astype(int).tolist()

    fig, ax = plt.subplots(figsize=(11.2, 6.4))

    # --------------------------------------------------------
    # Y limit
    # --------------------------------------------------------
    ymax_candidates = np.concatenate(
        [
            wt_means + np.nan_to_num(wt_sems, nan=0),
            hd_means + np.nan_to_num(hd_sems, nan=0),
        ]
    )

    if len(ymax_candidates) > 0 and np.isfinite(np.nanmax(ymax_candidates)):
        ymax_data = np.nanmax(ymax_candidates)
    else:
        ymax_data = 1

    ylim_top = ymax_data * 2.0 if ymax_data > 0 else 1
    ax.set_ylim(0, ylim_top)

    # --------------------------------------------------------
    # Background cluster blocks
    # --------------------------------------------------------
    start = 0

    for i in range(1, len(plot_df) + 1):
        is_end = i == len(plot_df)

        if not is_end:
            changed = communities[i] != communities[start]
        else:
            changed = True

        if changed:
            community = communities[start]

            ax.axvspan(
                start - 0.5,
                i - 0.5,
                ymin=0,
                ymax=1,
                color=CLUSTER_COLOR_MAP.get(community, "#f0f0f0"),
                alpha=0.45,
                zorder=0,
                linewidth=0,
            )

            start = i

    # --------------------------------------------------------
    # Bars
    # --------------------------------------------------------
    ax.bar(
        x - bar_width / 2,
        wt_means,
        bar_width,
        yerr=wt_sems,
        capsize=3,
        color=WT_FILL,
        edgecolor="black",
        linewidth=1.0,
        label="WT",
        zorder=2,
        alpha=0.95,
    )

    ax.bar(
        x + bar_width / 2,
        hd_means,
        bar_width,
        yerr=hd_sems,
        capsize=3,
        color=HD_FILL,
        edgecolor="black",
        linewidth=1.0,
        label="HD",
        zorder=2,
        alpha=0.95,
    )

    # --------------------------------------------------------
    # Individual mouse points
    # --------------------------------------------------------
    rng = np.random.default_rng(42)

    for i, community in enumerate(plot_df["community"].astype(int).values):
        sub = cluster_occurrence_for_stats[
            cluster_occurrence_for_stats["community"].astype(int) == int(community)
        ].copy()

        wt_vals = (
            sub.loc[sub["group"] == "WT", "occurrence"]
            .dropna()
            .astype(float)
            .values
        )

        hd_vals = (
            sub.loc[sub["group"] == "HD", "occurrence"]
            .dropna()
            .astype(float)
            .values
        )

        wt_jitter = rng.normal(0, 0.03, size=len(wt_vals))
        hd_jitter = rng.normal(0, 0.03, size=len(hd_vals))

        ax.scatter(
            np.full(len(wt_vals), x[i] - bar_width / 2) + wt_jitter,
            wt_vals,
            s=20,
            color=WT_DOT,
            alpha=0.8,
            zorder=3,
        )

        ax.scatter(
            np.full(len(hd_vals), x[i] + bar_width / 2) + hd_jitter,
            hd_vals,
            s=20,
            color=HD_DOT,
            alpha=0.8,
            zorder=3,
        )

    # --------------------------------------------------------
    # Significance annotation
    # --------------------------------------------------------
    for i, star in enumerate(stars):
        if star.strip() == "":
            continue

        community = int(plot_df["community"].iloc[i])

        sub = cluster_occurrence_for_stats[
            cluster_occurrence_for_stats["community"].astype(int) == community
        ].copy()

        wt_vals = (
            sub.loc[sub["group"] == "WT", "occurrence"]
            .dropna()
            .astype(float)
            .values
        )

        hd_vals = (
            sub.loc[sub["group"] == "HD", "occurrence"]
            .dropna()
            .astype(float)
            .values
        )

        point_max_candidates = []

        if len(wt_vals) > 0:
            point_max_candidates.append(np.nanmax(wt_vals))

        if len(hd_vals) > 0:
            point_max_candidates.append(np.nanmax(hd_vals))

        point_max = (
            np.nanmax(point_max_candidates)
            if len(point_max_candidates) > 0
            else np.nan
        )

        bar_max_candidates = [
            wt_means[i] + (wt_sems[i] if np.isfinite(wt_sems[i]) else 0),
            hd_means[i] + (hd_sems[i] if np.isfinite(hd_sems[i]) else 0),
        ]

        bar_max = np.nanmax(bar_max_candidates)
        local_max = np.nanmax([point_max, bar_max])

        if not np.isfinite(local_max):
            continue

        y = local_max + ylim_top * 0.045
        h = ylim_top * 0.010

        ax.plot(
            [
                x[i] - bar_width / 2,
                x[i] - bar_width / 2,
                x[i] + bar_width / 2,
                x[i] + bar_width / 2,
            ],
            [y, y + h, y + h, y],
            color="black",
            linewidth=0.8,
            zorder=5,
        )

        ax.text(
            x[i],
            y + h + ylim_top * 0.010,
            star,
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            zorder=6,
        )

    # --------------------------------------------------------
    # X labels
    # --------------------------------------------------------
    cluster_xtick_labels = [
        CLUSTER_DISPLAY_NAME_MAP.get(
            int(community),
            CLUSTER_NAME_MAP.get(
                int(community),
                f"Cluster {int(community)}",
            ).replace(" ", "\n"),
        )
        for community in plot_df["community"].astype(int).tolist()
    ]

    ax.set_xticks(x)

    ax.set_xticklabels(
        cluster_xtick_labels,
        rotation=0,
        ha="center",
        fontsize=10,
        fontstyle="normal",
    )

    ax.tick_params(
        axis="x",
        which="both",
        bottom=True,
        top=False,
        labelbottom=True,
        length=3,
    )

    ax.set_xlabel("")

    ax.set_ylabel(
        "% Cluster occurrence",
        fontsize=12,
    )

    ax.set_title(
        "WT and HD cluster occurrence in 12-month mice",
        fontsize=13,
    )

    ax.legend(
        frameon=False,
        fontsize=11,
        loc="upper right",
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["bottom"].set_bounds(
        x[0] - 0.5,
        x[-1] + 0.5,
    )

    plt.tight_layout()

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

    print("\nSaved plot:")
    print(png_path)
    print(pdf_path)
    print(tiff_path)


# ============================================================
# 5. Main
# ============================================================

def main():
    print("==============================================")
    print("Figure 2B: 12mo cluster-level occurrence plot")
    print("==============================================")
    print(f"Input file: {USAGE_CSV}")
    print(f"Output dir: {OUT_DIR}")

    occurrence_df = load_occurrence_table(USAGE_CSV)

    print("\nInput occurrence table shape:", occurrence_df.shape)
    print(occurrence_df.head())

    cluster_occurrence_df = build_cluster_occurrence_table(occurrence_df)

    print("\nCluster occurrence table shape:", cluster_occurrence_df.shape)
    print(cluster_occurrence_df.head())

    cluster_occurrence_df.to_csv(
        OUT_DIR / "Fig2B_cluster_occurrence_mouse_level.csv",
        index=False,
    )

    cluster_occurrence_for_stats, cluster_occurrence_flagged = remove_outliers(
        cluster_occurrence_df
    )

    print("\nBefore outlier removal:", cluster_occurrence_df.shape)
    print("After outlier removal:", cluster_occurrence_for_stats.shape)

    cluster_occurrence_flagged.to_csv(
        OUT_DIR / "Fig2B_cluster_occurrence_with_outlier_flag.csv",
        index=False,
    )

    cluster_occurrence_for_stats.to_csv(
        OUT_DIR / "Fig2B_cluster_occurrence_after_outlier_removal.csv",
        index=False,
    )

    summary_df = summarize_cluster_occurrence(cluster_occurrence_for_stats)

    summary_df.to_csv(
        OUT_DIR / "2B_001.csv",
        index=False,
    )

    print("\nSummary table:")
    print(summary_df)

    fig, ax = plot_cluster_occurrence_barplot(
        summary_df=summary_df,
        cluster_occurrence_for_stats=cluster_occurrence_for_stats,
    )

    save_figure(
        fig=fig,
        out_dir=OUT_DIR,
        prefix="Fig2B_cluster_occurrence_barplot",
        dpi=DPI,
    )

    plt.show()


if __name__ == "__main__":
    main()