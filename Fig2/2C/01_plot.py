# Manuscript panel: Fig 2C–E
# Renamed for bioRxiv figure order (Du et al., 2026)
# ============================================================
# Figure 2C
# Syllable-level occurrence within significant clusters
# ============================================================
#
# This script generates Figure 2C:
# WT vs HD syllable-level occurrence within selected clusters.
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
#   1. Select target clusters: C5, C3, C4, C8
#   2. Extract syllables belonging to these clusters
#   3. Compute per-mouse % syllable occurrence
#      occurrence = syllable duration frames / total video frames * 100
#   4. Remove IQR outliers within syllable x genotype group
#   5. Perform Student t-test between WT and HD
#   6. Plot WT vs HD syllable occurrence within each cluster
#
# Outputs:
#   output/Fig2C_syllable_occurrence_within_clusters.png
#   output/2C.pdf
#   output/Fig2C_syllable_occurrence_within_clusters.tiff
#   output/Fig2C_syllable_occurrence_per_mouse.csv
#   output/Fig2C_syllable_occurrence_with_outlier_flag.csv
#   output/Fig2C_syllable_occurrence_after_outlier_removal.csv
#   output/Fig2C_syllable_occurrence_ttest_summary.csv
#   output/Fig2C_significant_syllables.csv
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
ALPHA = float(config["analysis"]["alpha"])
REMOVE_OUTLIERS = bool(config["analysis"]["remove_outliers"])
IQR_MULTIPLIER = float(config["analysis"]["iqr_multiplier"])
USE_EQUAL_VAR = bool(config["analysis"]["use_equal_var"])

TARGET_CLUSTERS = [int(x) for x in config["target_clusters"]]

DPI = int(config["figure"]["dpi"])
FONT = config["figure"]["font"]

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
            "Rearing",
            "Head turning",
            "Body turning",
            "Turning locomotion",
            "Slow rotation",
            "Grooming",
            "Fragmented locomotion",
            "Fast rotation",
            "Low activity",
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


def get_target_syllables(target_clusters):
    """Get all syllables belonging to the selected target clusters."""
    target_syllables = []

    for community in target_clusters:
        matched = COMMUNITY_TABLE.loc[
            COMMUNITY_TABLE["community_final"] == community,
            "syllables",
        ]

        if matched.empty:
            raise ValueError(f"Target cluster {community} not found.")

        target_syllables.extend(matched.iloc[0])

    target_syllables = sorted(
        list(set(int(syllable) for syllable in target_syllables))
    )

    return target_syllables


def build_motif_annotation(target_syllables):
    """Create annotation table for target syllables."""
    motif_annot = pd.DataFrame({"syllable": target_syllables})

    motif_annot["community"] = (
        motif_annot["syllable"]
        .map(SYLLABLE_TO_CLUSTER)
        .astype(int)
    )

    motif_annot["cluster_label"] = motif_annot["community"].map(
        CLUSTER_SHORT_LABEL_MAP
    )

    motif_annot["cluster_name"] = motif_annot["community"].map(
        CLUSTER_NAME_MAP
    )

    return motif_annot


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


def mean_sem(vals):
    """Return mean and SEM."""
    vals = pd.Series(vals).dropna().astype(float)

    if len(vals) == 0:
        return np.nan, np.nan

    if len(vals) == 1:
        return vals.mean(), np.nan

    return vals.mean(), vals.std(ddof=1) / np.sqrt(len(vals))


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


def load_bout_table(csv_path):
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
            f"Missing required columns in bout table: {missing}\n"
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

    bout_df = bout_df[bout_df["group"].isin(["WT", "HD"])].copy()

    return bout_df


def compute_mouse_level_syllable_occurrence(
    bout_df,
    target_syllables,
    motif_annot,
):
    """
    Compute per-mouse syllable occurrence.

    occurrence = syllable duration frames / total video frame range * 100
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
        bout_df[bout_df["syllable"].isin(target_syllables)]
        .groupby(["name", "group", "syllable"], as_index=False)
        .agg(n_frames=("duration_frames", "sum"))
    )

    all_mice = mouse_range[
        ["name", "group", "total_frames"]
    ].drop_duplicates()

    all_syllables = pd.DataFrame({"syllable": target_syllables})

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
        * 100.0
    )

    occurrence_df = occurrence_df.merge(
        motif_annot,
        on="syllable",
        how="left",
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

        occurrence_for_stats = (
            occurrence_flagged[~occurrence_flagged["is_outlier"]]
            .copy()
            .reset_index(drop=True)
        )
    else:
        occurrence_flagged = occurrence_df.copy()
        occurrence_flagged["is_outlier"] = False
        occurrence_flagged["outlier_low"] = np.nan
        occurrence_flagged["outlier_high"] = np.nan
        occurrence_for_stats = occurrence_df.copy()

    return occurrence_for_stats, occurrence_flagged


def compute_syllable_statistics(
    occurrence_for_stats,
    target_syllables,
    motif_annot,
):
    """Compute WT vs HD statistics for each target syllable."""
    stats_rows = []

    for syllable in target_syllables:
        sub = occurrence_for_stats[
            occurrence_for_stats["syllable"] == syllable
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

        wt_mean, wt_sem = mean_sem(wt_vals)
        hd_mean, hd_sem = mean_sem(hd_vals)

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

        annot_row = motif_annot[
            motif_annot["syllable"] == syllable
        ].iloc[0]

        stats_rows.append(
            {
                "syllable": syllable,
                "community": annot_row["community"],
                "cluster_label": annot_row["cluster_label"],
                "cluster_name": annot_row["cluster_name"],
                "WT_n": len(wt_vals),
                "HD_n": len(hd_vals),
                "WT_mean": wt_mean,
                "WT_sem": wt_sem,
                "HD_mean": hd_mean,
                "HD_sem": hd_sem,
                "HD_minus_WT": (
                    hd_mean - wt_mean
                    if pd.notna(hd_mean) and pd.notna(wt_mean)
                    else np.nan
                ),
                "t_stat": t_stat,
                "p_value": p_value,
                "star": p_to_star(p_value),
            }
        )

    stats_df = pd.DataFrame(stats_rows)

    cluster_rank = {
        community: i for i, community in enumerate(TARGET_CLUSTERS)
    }

    stats_df["cluster_rank"] = stats_df["community"].map(cluster_rank)

    stats_df = (
        stats_df
        .sort_values(["cluster_rank", "syllable"])
        .reset_index(drop=True)
    )

    return stats_df


def plot_syllable_occurrence_within_clusters(
    stats_df,
    occurrence_for_stats,
):
    """Plot Figure 2C."""
    n_panels = len(TARGET_CLUSTERS)
    ncols = n_panels
    nrows = 1

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(4.1 * ncols, 3.3),
        squeeze=False,
        sharey=False,
    )

    axes = axes.flatten()

    for ax_idx, community in enumerate(TARGET_CLUSTERS):
        ax = axes[ax_idx]

        sub_stats = (
            stats_df[stats_df["community"] == community]
            .sort_values("syllable")
            .reset_index(drop=True)
        )

        syllables_here = sub_stats["syllable"].astype(int).tolist()
        x = np.arange(len(syllables_here))

        wt_means = sub_stats["WT_mean"].astype(float).values
        hd_means = sub_stats["HD_mean"].astype(float).values

        wt_sems = sub_stats["WT_sem"].astype(float).values
        hd_sems = sub_stats["HD_sem"].astype(float).values

        stars = sub_stats["star"].fillna("").astype(str).values

        # WT mean ± SEM
        ax.errorbar(
            x - 0.10,
            wt_means,
            yerr=wt_sems,
            fmt="o",
            color=WT_COLOR,
            ecolor=WT_COLOR,
            elinewidth=1.0,
            capsize=2.5,
            markersize=4.5,
            label="WT" if ax_idx == 0 else None,
            zorder=4,
        )

        # HD mean ± SEM
        ax.errorbar(
            x + 0.10,
            hd_means,
            yerr=hd_sems,
            fmt="o",
            color=HD_COLOR,
            ecolor=HD_COLOR,
            elinewidth=1.0,
            capsize=2.5,
            markersize=4.5,
            label="HD" if ax_idx == 0 else None,
            zorder=4,
        )

        # Individual mouse dots
        rng = np.random.default_rng(100 + ax_idx)

        for i, syllable in enumerate(syllables_here):
            sub_raw = occurrence_for_stats[
                occurrence_for_stats["syllable"] == syllable
            ].copy()

            wt_vals = (
                sub_raw.loc[sub_raw["group"] == "WT", "occurrence"]
                .dropna()
                .astype(float)
                .values
            )

            hd_vals = (
                sub_raw.loc[sub_raw["group"] == "HD", "occurrence"]
                .dropna()
                .astype(float)
                .values
            )

            ax.scatter(
                np.full(len(wt_vals), x[i] - 0.10)
                + rng.normal(0, 0.025, len(wt_vals)),
                wt_vals,
                s=16,
                color=WT_COLOR,
                alpha=0.65,
                edgecolor="none",
                zorder=3,
            )

            ax.scatter(
                np.full(len(hd_vals), x[i] + 0.10)
                + rng.normal(0, 0.025, len(hd_vals)),
                hd_vals,
                s=16,
                color=HD_COLOR,
                alpha=0.65,
                edgecolor="none",
                zorder=3,
            )

            # Significance bracket and star
            if stars[i] != "":
                vals_all = np.concatenate([wt_vals, hd_vals])
                point_max = np.nanmax(vals_all) if len(vals_all) > 0 else 0

                bar_top = np.nanmax(
                    [
                        wt_means[i]
                        + (wt_sems[i] if np.isfinite(wt_sems[i]) else 0),
                        hd_means[i]
                        + (hd_sems[i] if np.isfinite(hd_sems[i]) else 0),
                    ]
                )

                local_max = max(point_max, bar_top)

                y = local_max + max(0.08 * local_max, 0.15)
                h = max(0.04 * local_max, 0.06)

                ax.plot(
                    [
                        x[i] - 0.10,
                        x[i] - 0.10,
                        x[i] + 0.10,
                        x[i] + 0.10,
                    ],
                    [y, y + h, y + h, y],
                    color="black",
                    linewidth=0.8,
                )

                ax.text(
                    x[i],
                    y + h + 0.02,
                    stars[i],
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                )

        cluster_label = CLUSTER_SHORT_LABEL_MAP[community]
        cluster_name = CLUSTER_NAME_MAP[community]

        ax.set_title(
            f"{cluster_label}: {cluster_name}",
            fontsize=11,
            fontweight="bold",
        )

        ax.set_xticks(x)
        ax.set_xticklabels(
            [str(syllable) for syllable in syllables_here],
            rotation=45,
            ha="right",
            fontsize=9,
        )

        ax.set_xlabel("Syllable #", fontsize=10)

        if ax_idx == 0:
            ax.set_ylabel("% Syllable occurrence", fontsize=10)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        frameon=False,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        ncol=1,
        fontsize=11,
    )

    fig.suptitle(
        "Syllable occurrence within significant communities",
        fontsize=14,
        y=1.04,
    )

    plt.tight_layout(rect=[0, 0, 0.88, 1])

    return fig, axes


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

    print("\nSaved Figure 2C:")
    print(png_path)
    print(pdf_path)
    print(tiff_path)


# ============================================================
# 5. Main
# ============================================================

def main():
    print("==============================================")
    print("Figure 2C: syllable occurrence within clusters")
    print("==============================================")
    print(f"Input file: {BOUT_CSV}")
    print(f"Output dir: {OUT_DIR}")

    target_syllables = get_target_syllables(TARGET_CLUSTERS)

    motif_annot = build_motif_annotation(target_syllables)

    motif_annot_csv = OUT_DIR / "2C_002.csv"
    motif_annot.to_csv(motif_annot_csv, index=False)

    print("\nTarget clusters:")
    print(TARGET_CLUSTERS)

    print("\nTarget syllables:")
    print(target_syllables)

    print("\nTarget syllable annotation:")
    print(motif_annot)

    bout_df = load_bout_table(BOUT_CSV)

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
        target_syllables=target_syllables,
        motif_annot=motif_annot,
    )

    occurrence_csv = OUT_DIR / "Fig2C_syllable_occurrence_per_mouse.csv"
    occurrence_df.to_csv(occurrence_csv, index=False)

    occurrence_for_stats, occurrence_flagged = remove_outliers(
        occurrence_df
    )

    occurrence_flagged_csv = (
        OUT_DIR / "Fig2C_syllable_occurrence_with_outlier_flag.csv"
    )

    occurrence_clean_csv = (
        OUT_DIR / "Fig2C_syllable_occurrence_after_outlier_removal.csv"
    )

    occurrence_flagged.to_csv(occurrence_flagged_csv, index=False)
    occurrence_for_stats.to_csv(occurrence_clean_csv, index=False)

    print("\nBefore outlier removal:", occurrence_df.shape)
    print("After outlier removal:", occurrence_for_stats.shape)

    stats_df = compute_syllable_statistics(
        occurrence_for_stats=occurrence_for_stats,
        target_syllables=target_syllables,
        motif_annot=motif_annot,
    )

    stats_csv = OUT_DIR / "Fig2C_syllable_occurrence_ttest_summary.csv"
    stats_df.to_csv(stats_csv, index=False)

    sig_syllable_df = stats_df[stats_df["p_value"] < ALPHA].copy()

    sig_csv = OUT_DIR / "Fig2C_significant_syllables.csv"
    sig_syllable_df.to_csv(sig_csv, index=False)

    print("\nSaved tables:")
    print(motif_annot_csv)
    print(occurrence_csv)
    print(occurrence_flagged_csv)
    print(occurrence_clean_csv)
    print(stats_csv)
    print(sig_csv)

    print("\nSignificant syllables:")
    print(
        sig_syllable_df["syllable"]
        .astype(int)
        .drop_duplicates()
        .sort_values()
        .tolist()
    )

    print("\nStatistics summary:")
    print(stats_df)

    fig, axes = plot_syllable_occurrence_within_clusters(
        stats_df=stats_df,
        occurrence_for_stats=occurrence_for_stats,
    )

    save_figure(
        fig=fig,
        out_dir=OUT_DIR,
        prefix="Fig2C_syllable_occurrence_within_clusters",
        dpi=DPI,
    )

    plt.show()

    print("\nDone.")


if __name__ == "__main__":
    main()