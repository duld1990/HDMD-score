# Manuscript panel: Fig 2 support
# Renamed for bioRxiv figure order (Du et al., 2026)
# ============================================================
# Figure 2D
# WT-normalized syllable occurrence line plot
# ============================================================
#
# This script generates Figure 2D:
# WT-normalized syllable occurrence across ordered syllables.
#
# Input:
#   data/processed/12mo_syllable_bouts.csv
#
# Required columns:
#   name
#   group
#   syllable
#   start_frame
#   end_frame
#   duration_frames
#
# Main analysis:
#   1. Compute mouse-level syllable occurrence
#      occurrence = syllable duration frames / total recording frames
#   2. Remove IQR outliers within syllable x genotype group
#   3. Compute HD / WT normalized occurrence
#   4. Perform Student t-test after outlier removal
#   5. Plot WT baseline = 1 and HD = HD/WT occurrence ratio
#
# Outputs:
#   output/Fig2D_WT_normalized_syllable_occurrence_lineplot.png
#   output/2D.pdf
#   output/Fig2D_WT_normalized_syllable_occurrence_lineplot.tiff
#   output/Fig2D_mouse_level_syllable_occurrence_before_outlier_removal.csv
#   output/Fig2D_mouse_level_syllable_occurrence_with_IQR_outlier_flag.csv
#   output/Fig2D_mouse_level_syllable_occurrence_after_IQR_outlier_removal.csv
#   output/Fig2D_WT_normalized_syllable_occurrence_summary.csv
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

BOUT_CSV = (
    SCRIPT_DIR / config["input_files"]["syllable_bouts"]
).resolve()

OUT_DIR = (SCRIPT_DIR / config["output_dir"]).resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)

AGE_LABEL = config["analysis"]["age"]
REMOVE_OUTLIERS = bool(config["analysis"]["remove_outliers"])
IQR_MULTIPLIER = float(config["analysis"]["iqr_multiplier"])
USE_EQUAL_VAR = bool(config["analysis"]["use_equal_var"])
PSEUDOCOUNT = float(config["analysis"]["pseudocount"])

DPI = int(config["figure"]["dpi"])
FONT = config["figure"]["font"]
X_SPACING = float(config["figure"]["x_spacing"])

WT_COLOR = config["colors"]["WT"]
HD_COLOR = config["colors"]["HD"]
WT_LIGHT = config["colors"]["WT_light"]
HD_LIGHT = config["colors"]["HD_light"]


# ============================================================
# 2. Matplotlib style
# ============================================================

mpl.rcParams["font.family"] = FONT
mpl.rcParams["font.sans-serif"] = [FONT]
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["axes.unicode_minus"] = False


# ============================================================
# 3. Community / cluster definition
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
        "community_name": [
            "Upright\nactivity",
            "Head\nturning",
            "Body\nturning",
            "Turning\nlocomotion",
            "Slow\nrotation",
            "Grooming",
            "Fragmented\nlocomotion",
            "Fast\nrotation",
            "Low\nmovement",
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


def build_cluster_maps():
    """Build syllable-to-cluster and cluster label maps."""
    syllable_to_cluster = {}
    cluster_short_label_map = {}
    cluster_name_map = {}

    for _, row in COMMUNITY_TABLE.iterrows():
        community = int(row["community_final"])

        cluster_short_label_map[community] = row["community_label"]
        cluster_name_map[community] = row["community_name"]

        for syllable in row["syllables"]:
            syllable_to_cluster[int(syllable)] = community

    return syllable_to_cluster, cluster_short_label_map, cluster_name_map


SYLLABLE_TO_CLUSTER, CLUSTER_SHORT_LABEL_MAP, CLUSTER_NAME_MAP = build_cluster_maps()


def get_ordered_syllables_and_clusters():
    """Order syllables according to the final cluster order."""
    ordered_syllables = []
    ordered_clusters = []

    for community in CLUSTER_ORDER:
        syllables = COMMUNITY_TABLE.loc[
            COMMUNITY_TABLE["community_final"] == community,
            "syllables",
        ].iloc[0]

        for syllable in syllables:
            ordered_syllables.append(int(syllable))
            ordered_clusters.append(int(community))

    return ordered_syllables, ordered_clusters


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


def p_to_star(p):
    """Convert p-value into significance stars."""
    if pd.isna(p) or not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def mark_iqr_outliers(df_sub, value_col="occurrence", multiplier=1.5):
    """Mark IQR outliers within syllable x genotype group."""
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


def safe_sem(values):
    """Calculate SEM safely."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) <= 1:
        return np.nan

    return np.std(values, ddof=1) / np.sqrt(len(values))


def load_bout_table(csv_path, ordered_syllables):
    """Load bout-level syllable table."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Input file not found:\n{csv_path}\n\n"
            "Please check cfg.yaml."
        )

    bout_df = pd.read_csv(csv_path)

    required_cols = [
        "name",
        "group",
        "syllable",
        "start_frame",
        "end_frame",
        "duration_frames",
    ]

    missing = [c for c in required_cols if c not in bout_df.columns]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}\n"
            f"Current columns: {bout_df.columns.tolist()}"
        )

    bout_df["name"] = bout_df["name"].astype(str)
    bout_df["group"] = bout_df["group"].map(normalize_group)

    bout_df["syllable"] = pd.to_numeric(
        bout_df["syllable"],
        errors="coerce",
    )

    bout_df["start_frame"] = pd.to_numeric(
        bout_df["start_frame"],
        errors="coerce",
    )

    bout_df["end_frame"] = pd.to_numeric(
        bout_df["end_frame"],
        errors="coerce",
    )

    bout_df["duration_frames"] = pd.to_numeric(
        bout_df["duration_frames"],
        errors="coerce",
    )

    bout_df = bout_df.dropna(
        subset=[
            "syllable",
            "start_frame",
            "end_frame",
            "duration_frames",
        ]
    ).copy()

    bout_df["syllable"] = bout_df["syllable"].astype(int)
    bout_df["start_frame"] = bout_df["start_frame"].astype(int)
    bout_df["end_frame"] = bout_df["end_frame"].astype(int)
    bout_df["duration_frames"] = bout_df["duration_frames"].astype(float)

    bout_df = bout_df[
        bout_df["group"].isin(["WT", "HD"])
        & bout_df["syllable"].isin(ordered_syllables)
    ].copy()

    return bout_df


def compute_mouse_level_syllable_occurrence(
    bout_df,
    ordered_syllables,
):
    """
    Compute mouse-level syllable occurrence.

    occurrence = syllable duration frames / total recording frames
    """
    mouse_range = (
        bout_df
        .groupby(["name", "group"], as_index=False)
        .agg(
            min_frame=("start_frame", "min"),
            max_frame=("end_frame", "max"),
        )
    )

    mouse_range["total_frames"] = (
        mouse_range["max_frame"] - mouse_range["min_frame"] + 1
    )

    mouse_syllable_frames = (
        bout_df
        .groupby(["name", "group", "syllable"], as_index=False)
        .agg(n_frames=("duration_frames", "sum"))
    )

    all_mice = mouse_range[
        ["name", "group", "total_frames"]
    ].drop_duplicates()

    all_syllables = pd.DataFrame({"syllable": ordered_syllables})

    occurrence_df = all_mice.merge(
        all_syllables,
        how="cross",
    )

    occurrence_df = occurrence_df.merge(
        mouse_syllable_frames,
        on=["name", "group", "syllable"],
        how="left",
    )

    occurrence_df["n_frames"] = occurrence_df["n_frames"].fillna(0)

    occurrence_df["occurrence"] = (
        occurrence_df["n_frames"]
        / occurrence_df["total_frames"]
    )

    occurrence_df["cluster"] = (
        occurrence_df["syllable"]
        .map(SYLLABLE_TO_CLUSTER)
        .astype(int)
    )

    occurrence_df["cluster_label"] = occurrence_df["cluster"].map(
        CLUSTER_SHORT_LABEL_MAP
    )

    occurrence_df["cluster_name"] = occurrence_df["cluster"].map(
        CLUSTER_NAME_MAP
    )

    return occurrence_df


def remove_outliers(occurrence_df):
    """Remove IQR outliers within syllable x genotype group."""
    if REMOVE_OUTLIERS:
        occurrence_flagged = (
            occurrence_df
            .groupby(["syllable", "group"], group_keys=False)
            .apply(
                lambda x: mark_iqr_outliers(
                    x,
                    value_col="occurrence",
                    multiplier=IQR_MULTIPLIER,
                )
            )
            .reset_index(drop=True)
        )

        occurrence_clean = (
            occurrence_flagged[~occurrence_flagged["is_outlier"]]
            .copy()
            .reset_index(drop=True)
        )

    else:
        occurrence_flagged = occurrence_df.copy()
        occurrence_flagged["is_outlier"] = False
        occurrence_flagged["outlier_low"] = np.nan
        occurrence_flagged["outlier_high"] = np.nan
        occurrence_clean = occurrence_df.copy()

    return occurrence_clean, occurrence_flagged


def compute_wt_normalized_summary(
    occurrence_clean,
    ordered_syllables,
):
    """Compute HD/WT normalized occurrence and statistics."""
    summary_rows = []

    for syllable in ordered_syllables:
        sub = occurrence_clean[
            occurrence_clean["syllable"] == syllable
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

        wt_sem = safe_sem(wt_vals)
        hd_sem = safe_sem(hd_vals)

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

        hd_over_wt = (
            (hd_mean + PSEUDOCOUNT)
            / (wt_mean + PSEUDOCOUNT)
        )

        # Approximate SEM of ratio using the delta method.
        if (
            pd.notna(wt_mean)
            and pd.notna(hd_mean)
            and wt_mean > 0
            and hd_mean > 0
            and pd.notna(wt_sem)
            and pd.notna(hd_sem)
        ):
            ratio_sem = hd_over_wt * np.sqrt(
                (hd_sem / hd_mean) ** 2
                + (wt_sem / wt_mean) ** 2
            )
        else:
            ratio_sem = np.nan

        cluster = SYLLABLE_TO_CLUSTER[syllable]

        summary_rows.append(
            {
                "syllable": syllable,
                "cluster": cluster,
                "cluster_label": CLUSTER_SHORT_LABEL_MAP[cluster],
                "cluster_name": CLUSTER_NAME_MAP[cluster],
                "WT_n_after_outlier": len(wt_vals),
                "HD_n_after_outlier": len(hd_vals),
                "WT_mean_occurrence": wt_mean,
                "HD_mean_occurrence": hd_mean,
                "WT_sem_occurrence": wt_sem,
                "HD_sem_occurrence": hd_sem,
                "HD_over_WT_occurrence": hd_over_wt,
                "HD_over_WT_sem": ratio_sem,
                "t_stat": t_stat,
                "p_value": p_value,
                "star": p_to_star(p_value),
            }
        )

    summary_df = pd.DataFrame(summary_rows)

    summary_df["plot_order"] = summary_df["syllable"].map(
        {syllable: i for i, syllable in enumerate(ordered_syllables)}
    )

    summary_df = (
        summary_df
        .sort_values("plot_order")
        .reset_index(drop=True)
    )

    return summary_df


def plot_wt_normalized_lineplot(summary_df):
    """Plot WT-normalized syllable occurrence line plot."""
    plot_df = summary_df.copy()

    x = np.arange(len(plot_df)) * X_SPACING

    syllable_labels = plot_df["syllable"].astype(str).tolist()
    clusters = plot_df["cluster"].astype(int).tolist()

    wt_y = np.ones(len(plot_df))
    hd_y = plot_df["HD_over_WT_occurrence"].astype(float).values
    hd_sem = plot_df["HD_over_WT_sem"].astype(float).values
    stars = plot_df["star"].fillna("").astype(str).values

    fig_width = max(16, len(plot_df) * 0.48)

    fig, ax = plt.subplots(figsize=(fig_width, 5.8))

    # --------------------------------------------------------
    # Background cluster blocks
    # --------------------------------------------------------
    start = 0

    for i in range(1, len(plot_df) + 1):
        is_end = i == len(plot_df)

        if not is_end:
            changed = clusters[i] != clusters[start]
        else:
            changed = True

        if changed:
            community = clusters[start]

            ax.axvspan(
                x[start] - X_SPACING / 2,
                x[i - 1] + X_SPACING / 2,
                color=CLUSTER_COLOR_MAP.get(community, "#f0f0f0"),
                alpha=0.50,
                zorder=0,
            )

            block_label = CLUSTER_NAME_MAP.get(
                community,
                f"Cluster {community}",
            )

            block_label = block_label.replace(" ", "\n")

            ax.text(
                (x[start] + x[i - 1]) / 2,
                0.98,
                block_label,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=10,
                fontweight="bold",
                linespacing=0.9,
            )

            start = i

    # --------------------------------------------------------
    # WT reference line
    # --------------------------------------------------------
    ax.plot(
        x,
        wt_y,
        marker="o",
        markersize=3.8,
        linewidth=2.0,
        color=WT_COLOR,
        markerfacecolor=WT_COLOR,
        markeredgecolor=WT_COLOR,
        label="WT",
        zorder=3,
    )

    # --------------------------------------------------------
    # HD / WT normalized line
    # --------------------------------------------------------
    ax.plot(
        x,
        hd_y,
        marker="o",
        markersize=4.0,
        linewidth=2.3,
        color=HD_COLOR,
        markerfacecolor=HD_COLOR,
        markeredgecolor=HD_COLOR,
        label="HD",
        zorder=4,
    )

    # SEM shade for HD normalized ratio
    ax.fill_between(
        x,
        hd_y - np.nan_to_num(hd_sem, nan=0),
        hd_y + np.nan_to_num(hd_sem, nan=0),
        color=HD_LIGHT,
        alpha=0.35,
        linewidth=0,
        zorder=2,
    )

    # WT baseline
    ax.axhline(
        1,
        linestyle="-",
        linewidth=1.1,
        color=WT_COLOR,
        alpha=0.45,
        zorder=1,
    )

    # --------------------------------------------------------
    # Y-axis limit
    # --------------------------------------------------------
    valid_y = hd_y[np.isfinite(hd_y)]

    if len(valid_y) > 0:
        ymax_data = max(
            np.nanmax(valid_y + np.nan_to_num(hd_sem, nan=0)),
            1.2,
        )
    else:
        ymax_data = 1.2

    ylim_top = ymax_data * 1.35
    ax.set_ylim(0, ylim_top)

    # --------------------------------------------------------
    # Significance stars
    # --------------------------------------------------------
    for i, star in enumerate(stars):
        if star == "":
            continue

        local_y = hd_y[i]
        local_sem = hd_sem[i] if np.isfinite(hd_sem[i]) else 0

        if not np.isfinite(local_y):
            continue

        ax.text(
            x[i],
            local_y + local_sem + ylim_top * 0.035,
            star,
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="black",
            zorder=5,
        )

    # --------------------------------------------------------
    # Axis labels and title
    # --------------------------------------------------------
    ax.set_xticks(x)
    ax.set_xticklabels(
        syllable_labels,
        rotation=55,
        ha="right",
        fontsize=7,
    )

    ax.set_xlabel("Cluster order", fontsize=12)

    ax.set_ylabel(
        "Normalized syllable occurrence",
        fontsize=12,
    )

    ax.set_title(
        "Up- and downregulated syllables in 12-month HD mice\n",
        fontsize=14,
    )

    ax.legend(
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.00),
        borderaxespad=0,
        fontsize=11,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0, 0, 0.86, 1])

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

    print("\nSaved Figure 2D:")
    print(png_path)
    print(pdf_path)
    print(tiff_path)


# ============================================================
# 5. Main
# ============================================================

def main():
    print("==============================================")
    print("Figure 2D: WT-normalized syllable occurrence")
    print("==============================================")
    print(f"Input file: {BOUT_CSV}")
    print(f"Output dir: {OUT_DIR}")

    ordered_syllables, ordered_clusters = get_ordered_syllables_and_clusters()

    print("\nOrdered syllables:")
    print(ordered_syllables)

    bout_df = load_bout_table(
        csv_path=BOUT_CSV,
        ordered_syllables=ordered_syllables,
    )

    print("\nLoaded bout table:", bout_df.shape)

    group_summary = (
        bout_df
        .groupby("group")
        .agg(
            n_mice=("name", "nunique"),
            n_bouts=("syllable", "size"),
        )
        .reset_index()
    )

    print("\nGroup summary:")
    print(group_summary)

    occurrence_df = compute_mouse_level_syllable_occurrence(
        bout_df=bout_df,
        ordered_syllables=ordered_syllables,
    )

    occurrence_before_csv = (
        OUT_DIR / "Fig2D_mouse_level_syllable_occurrence_before_outlier_removal.csv"
    )

    occurrence_df.to_csv(occurrence_before_csv, index=False)

    occurrence_clean, occurrence_flagged = remove_outliers(
        occurrence_df
    )

    occurrence_flagged_csv = (
        OUT_DIR / "Fig2D_mouse_level_syllable_occurrence_with_IQR_outlier_flag.csv"
    )

    occurrence_clean_csv = (
        OUT_DIR / "Fig2D_mouse_level_syllable_occurrence_after_IQR_outlier_removal.csv"
    )

    occurrence_flagged.to_csv(occurrence_flagged_csv, index=False)
    occurrence_clean.to_csv(occurrence_clean_csv, index=False)

    print("\nBefore outlier removal:", occurrence_df.shape)
    print("After outlier removal:", occurrence_clean.shape)

    summary_df = compute_wt_normalized_summary(
        occurrence_clean=occurrence_clean,
        ordered_syllables=ordered_syllables,
    )

    summary_csv = (
        OUT_DIR / "Fig2D_WT_normalized_syllable_occurrence_summary.csv"
    )

    summary_df.to_csv(summary_csv, index=False)

    print("\nSaved tables:")
    print(occurrence_before_csv)
    print(occurrence_flagged_csv)
    print(occurrence_clean_csv)
    print(summary_csv)

    print("\nSummary preview:")
    print(summary_df.head())

    fig, ax = plot_wt_normalized_lineplot(summary_df)

    save_figure(
        fig=fig,
        out_dir=OUT_DIR,
        prefix="Fig2D_WT_normalized_syllable_occurrence_lineplot",
        dpi=DPI,
    )

    plt.show()

    print("\nDone.")


if __name__ == "__main__":
    main()