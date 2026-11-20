# Manuscript panel: Fig 2F
# Renamed for bioRxiv figure order (Du et al., 2026)
# ============================================================
# Figure 2E
# Representative syllable time-bin evolution
# ============================================================
#
# This script generates Figure 2E:
# Time evolution of representative significant syllables.
#
# Main logic:
#   1. Read significant syllables from Figure 2C output.
#   2. For each significant cluster/community, select the syllable
#      with the smallest p-value as the representative syllable.
#   3. Split each 1h recording into 12 time bins.
#   4. Compute per-bin syllable occurrence.
#   5. Remove IQR outliers within syllable x time_bin x group.
#   6. Compute WT/HD mean ± SEM and Student t-test.
#   7. Plot mean ± SEM only, no individual mouse scatter.
#
# Inputs:
#   data/processed/12mo_syllable_bouts.csv
#   Fig2C_E_syllable_occurrence_within_clusters/output/Fig2C_significant_syllables.csv
#
# Required columns in 12mo_syllable_bouts.csv:
#   name
#   group
#   syllable
#   start_frame
#   end_frame
#   duration_frames
#
# Required columns in Fig2C_significant_syllables.csv:
#   syllable
#   community
#   p_value
#
# Outputs:
#   output/Fig2F_representative_syllable_time_evolution.png
#   output/2F.pdf
#   output/Fig2F_representative_syllable_time_evolution.tiff
#   output/2F_004.csv
#   output/Fig2F_mouse_12_time_bins.csv
#   output/2F_005.csv
#   output/2F_008.csv
#   output/2F_007.csv
#   output/2F_006.csv
#   output/2F_009.csv
# ============================================================

from pathlib import Path
import math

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

SIGNIFICANT_SYLLABLES_CSV = (
    SCRIPT_DIR / config["input_files"]["significant_syllables"]
).resolve()

OUT_DIR = (SCRIPT_DIR / config["output_dir"]).resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)

AGE_LABEL = config["analysis"]["age"]
N_BINS = int(config["analysis"]["n_bins"])
REMOVE_OUTLIERS = bool(config["analysis"]["remove_outliers"])
IQR_MULTIPLIER = float(config["analysis"]["iqr_multiplier"])
USE_EQUAL_VAR = bool(config["analysis"]["use_equal_var"])

AUTO_SELECT_REPRESENTATIVE_SYLLABLES = bool(
    config["analysis"]["auto_select_representative_syllables"]
)

MANUAL_SELECTED_SYLLABLES = [
    int(x) for x in config["selected_syllables"]
]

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
            "Upright activity",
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


def mean_sem(values):
    """Return mean and SEM."""
    values = pd.Series(values).dropna().astype(float)

    if len(values) == 0:
        return np.nan, np.nan

    if len(values) == 1:
        return values.mean(), np.nan

    return values.mean(), values.std(ddof=1) / np.sqrt(len(values))


def mark_iqr_outliers(df_sub, value_col="occurrence", multiplier=1.5):
    """Mark IQR outliers."""
    df_sub = df_sub.copy()
    values = df_sub[value_col].dropna().astype(float)

    if len(values) < 4:
        df_sub["is_outlier"] = False
        df_sub["outlier_low"] = np.nan
        df_sub["outlier_high"] = np.nan
        return df_sub

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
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


def load_representative_syllables_from_fig2c(csv_path):
    """
    Select one representative syllable per significant cluster.

    Rule:
        Within each significant community,
        select the syllable with the smallest p-value.
    """
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Significant syllable file not found:\n{csv_path}\n\n"
            "Please run Figure 2C first, or set "
            "auto_select_representative_syllables: false in cfg.yaml."
        )

    sig_df = pd.read_csv(csv_path)

    required_cols = ["syllable", "community", "p_value"]
    missing = [c for c in required_cols if c not in sig_df.columns]

    if missing:
        raise ValueError(
            f"Missing required columns in {csv_path.name}: {missing}\n"
            f"Current columns: {sig_df.columns.tolist()}"
        )

    sig_df["syllable"] = pd.to_numeric(sig_df["syllable"], errors="coerce")
    sig_df["community"] = pd.to_numeric(sig_df["community"], errors="coerce")
    sig_df["p_value"] = pd.to_numeric(sig_df["p_value"], errors="coerce")

    sig_df = sig_df.dropna(
        subset=["syllable", "community", "p_value"]
    ).copy()

    sig_df["syllable"] = sig_df["syllable"].astype(int)
    sig_df["community"] = sig_df["community"].astype(int)

    if sig_df.empty:
        raise ValueError(
            "Fig2C_significant_syllables.csv is empty. "
            "No representative syllables can be selected."
        )

    selected_df = (
        sig_df
        .sort_values(["community", "p_value"])
        .groupby("community", as_index=False)
        .head(1)
        .sort_values("community")
        .reset_index(drop=True)
    )

    selected_syllables = (
        selected_df["syllable"]
        .astype(int)
        .tolist()
    )

    return selected_syllables, selected_df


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

    bout_df = bout_df[bout_df["group"].isin(["WT", "HD"])].copy()

    return bout_df


def build_time_bins(bout_df, n_bins=12):
    """Split each mouse recording into equal time bins."""
    mouse_range = (
        bout_df
        .groupby(["name", "group"], as_index=False)
        .agg(
            min_frame=("start_frame", "min"),
            max_frame=("end_frame", "max"),
        )
    )

    bin_rows = []

    for _, row in mouse_range.iterrows():
        name = row["name"]
        group = row["group"]

        min_frame = int(row["min_frame"])
        max_frame = int(row["max_frame"])

        edges = np.linspace(min_frame, max_frame + 1, n_bins + 1)

        for bin_idx in range(n_bins):
            bin_start = int(np.floor(edges[bin_idx]))
            bin_end_exclusive = int(np.floor(edges[bin_idx + 1]))
            bin_end = bin_end_exclusive - 1

            if bin_idx == n_bins - 1:
                bin_end = max_frame

            bin_rows.append(
                {
                    "name": name,
                    "group": group,
                    "time_bin": bin_idx + 1,
                    "bin_start": bin_start,
                    "bin_end": bin_end,
                    "bin_total_frames": bin_end - bin_start + 1,
                }
            )

    return pd.DataFrame(bin_rows)


def compute_bin_syllable_occurrence(
    bout_df,
    bin_df,
    selected_syllables,
):
    """
    Compute time-bin syllable occurrence.

    occurrence = overlapping syllable frames / bin total frames * 100
    """
    overlap_rows = []

    for _, bin_row in bin_df.iterrows():
        name = bin_row["name"]
        group = bin_row["group"]
        time_bin = int(bin_row["time_bin"])
        bin_start = int(bin_row["bin_start"])
        bin_end = int(bin_row["bin_end"])

        sub_bouts = bout_df[
            (bout_df["name"] == name)
            & (bout_df["group"] == group)
        ].copy()

        sub_bouts = sub_bouts[
            (sub_bouts["end_frame"] >= bin_start)
            & (sub_bouts["start_frame"] <= bin_end)
        ].copy()

        if sub_bouts.empty:
            continue

        overlap_start = np.maximum(
            sub_bouts["start_frame"].values,
            bin_start,
        )

        overlap_end = np.minimum(
            sub_bouts["end_frame"].values,
            bin_end,
        )

        overlap_frames = overlap_end - overlap_start + 1
        overlap_frames = np.maximum(overlap_frames, 0)

        tmp = pd.DataFrame(
            {
                "name": name,
                "group": group,
                "time_bin": time_bin,
                "syllable": sub_bouts["syllable"].values,
                "overlap_frames": overlap_frames,
            }
        )

        overlap_rows.append(tmp)

    if len(overlap_rows) == 0:
        raise ValueError("No bout-bin overlaps were found.")

    overlap_df = pd.concat(overlap_rows, ignore_index=True)

    overlap_df = overlap_df[
        overlap_df["syllable"].isin(selected_syllables)
    ].copy()

    bin_syllable_frames = (
        overlap_df
        .groupby(["name", "group", "time_bin", "syllable"], as_index=False)
        .agg(n_frames=("overlap_frames", "sum"))
    )

    all_mouse_bins = bin_df[
        ["name", "group", "time_bin", "bin_total_frames"]
    ].drop_duplicates()

    all_syllables = pd.DataFrame({"syllable": selected_syllables})

    bin_occurrence_df = all_mouse_bins.merge(
        all_syllables,
        how="cross",
    )

    bin_occurrence_df = bin_occurrence_df.merge(
        bin_syllable_frames,
        on=["name", "group", "time_bin", "syllable"],
        how="left",
    )

    bin_occurrence_df["n_frames"] = bin_occurrence_df["n_frames"].fillna(0)

    bin_occurrence_df["occurrence"] = (
        bin_occurrence_df["n_frames"]
        / bin_occurrence_df["bin_total_frames"]
        * 100.0
    )

    bin_occurrence_df["cluster"] = (
        bin_occurrence_df["syllable"]
        .map(SYLLABLE_TO_CLUSTER)
        .astype(int)
    )

    bin_occurrence_df["cluster_label"] = bin_occurrence_df["cluster"].map(
        CLUSTER_SHORT_LABEL_MAP
    )

    bin_occurrence_df["cluster_name"] = bin_occurrence_df["cluster"].map(
        CLUSTER_NAME_MAP
    )

    return bin_occurrence_df, overlap_df


def remove_outliers(bin_occurrence_df):
    """Remove IQR outliers within syllable x time_bin x genotype group."""
    if REMOVE_OUTLIERS:
        flagged_df = (
            bin_occurrence_df
            .groupby(
                ["syllable", "time_bin", "group"],
                group_keys=False,
            )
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
        flagged_df = bin_occurrence_df.copy()
        flagged_df["is_outlier"] = False
        flagged_df["outlier_low"] = np.nan
        flagged_df["outlier_high"] = np.nan
        clean_df = bin_occurrence_df.copy()

    return clean_df, flagged_df


def summarize_time_bins(clean_df, selected_syllables):
    """Summarize WT/HD mean ± SEM and t-test per syllable per time bin."""
    rows = []

    for syllable in selected_syllables:
        for time_bin in range(1, N_BINS + 1):
            sub = clean_df[
                (clean_df["syllable"] == syllable)
                & (clean_df["time_bin"] == time_bin)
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

            cluster = SYLLABLE_TO_CLUSTER[syllable]

            rows.append(
                {
                    "syllable": syllable,
                    "time_bin": time_bin,
                    "cluster": cluster,
                    "cluster_label": CLUSTER_SHORT_LABEL_MAP[cluster],
                    "cluster_name": CLUSTER_NAME_MAP[cluster],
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

    return pd.DataFrame(rows)


def plot_time_bin_evolution(summary_df, selected_syllables):
    """Plot Figure 2E: mean ± SEM only, no scatter."""
    n_panels = len(selected_syllables)
    ncols = min(4, n_panels)
    nrows = int(np.ceil(n_panels / ncols))

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(4.2 * ncols, 3.2 * nrows),
        sharex=True,
        sharey=False,
        squeeze=False,
    )

    axes = axes.flatten()

    for ax_idx, syllable in enumerate(selected_syllables):
        ax = axes[ax_idx]

        cluster = int(SYLLABLE_TO_CLUSTER[syllable])
        cluster_label = CLUSTER_SHORT_LABEL_MAP.get(
            cluster,
            f"C{cluster}",
        )

        cluster_name = CLUSTER_NAME_MAP.get(
            cluster,
            f"Cluster {cluster}",
        )

        sub_summary = (
            summary_df[summary_df["syllable"] == syllable]
            .sort_values("time_bin")
            .reset_index(drop=True)
        )

        x = sub_summary["time_bin"].astype(int).values

        wt_mean = sub_summary["WT_mean"].astype(float).values
        hd_mean = sub_summary["HD_mean"].astype(float).values

        wt_sem = sub_summary["WT_sem"].astype(float).values
        hd_sem = sub_summary["HD_sem"].astype(float).values

        stars = sub_summary["star"].fillna("").astype(str).values

        ax.errorbar(
            x,
            wt_mean,
            yerr=wt_sem,
            color=WT_COLOR,
            marker="o",
            markersize=4.5,
            linewidth=1.8,
            capsize=3,
            capthick=1.0,
            label="WT" if ax_idx == 0 else None,
            zorder=3,
        )

        ax.errorbar(
            x,
            hd_mean,
            yerr=hd_sem,
            color=HD_COLOR,
            marker="o",
            markersize=4.5,
            linewidth=1.8,
            capsize=3,
            capthick=1.0,
            label="HD" if ax_idx == 0 else None,
            zorder=3,
        )

        y_candidates = np.concatenate(
            [
                wt_mean + np.nan_to_num(wt_sem, nan=0),
                hd_mean + np.nan_to_num(hd_sem, nan=0),
            ]
        )

        y_candidates = y_candidates[np.isfinite(y_candidates)]

        if len(y_candidates) > 0:
            y_max = np.nanmax(y_candidates)
        else:
            y_max = 1

        if not np.isfinite(y_max) or y_max <= 0:
            y_max = 1

        ylim_top = y_max * 1.45
        ax.set_ylim(0, ylim_top)

        for _, row in sub_summary.iterrows():
            star = str(row["star"])

            if star == "":
                continue

            time_bin = int(row["time_bin"])

            wt_top = row["WT_mean"] + (
                row["WT_sem"] if pd.notna(row["WT_sem"]) else 0
            )

            hd_top = row["HD_mean"] + (
                row["HD_sem"] if pd.notna(row["HD_sem"]) else 0
            )

            local_max = np.nanmax([wt_top, hd_top])

            if not np.isfinite(local_max):
                continue

            y = local_max + ylim_top * 0.06

            ax.text(
                time_bin,
                y,
                star,
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
                zorder=5,
            )

        ax.set_xticks(np.arange(1, N_BINS + 1))
        ax.set_xticklabels(
            [str(i) for i in range(1, N_BINS + 1)],
            fontsize=8,
        )

        ax.set_xlabel("Time bin", fontsize=9)
        ax.set_ylabel("% Syllable occurrence", fontsize=9)

        ax.set_title(
            f"Syllable {syllable}",
            fontsize=10,
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for j in range(n_panels, len(axes)):
        fig.delaxes(axes[j])

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        frameon=False,
        loc="center left",
        bbox_to_anchor=(0.94, 0.5),
        fontsize=11,
    )

    fig.suptitle(
        "Time evolution of significant syllables",
        fontsize=14,
        y=1.03,
    )

    plt.tight_layout(rect=[0, 0, 0.93, 0.98])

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

    print("\nSaved Figure 2E:")
    print(png_path)
    print(pdf_path)
    print(tiff_path)


# ============================================================
# 5. Main
# ============================================================

def main():
    print("==============================================")
    print("Figure 2E: representative syllable time evolution")
    print("==============================================")
    print(f"Input file: {BOUT_CSV}")
    print(f"Significant syllable file: {SIGNIFICANT_SYLLABLES_CSV}")
    print(f"Output dir: {OUT_DIR}")

    if AUTO_SELECT_REPRESENTATIVE_SYLLABLES:
        selected_syllables, selected_df = load_representative_syllables_from_fig2c(
            SIGNIFICANT_SYLLABLES_CSV
        )

        selected_csv = (
            OUT_DIR / "2F_004.csv"
        )

        selected_df.to_csv(selected_csv, index=False)

        print("\nRepresentative syllables selected from Figure 2C:")
        print(selected_syllables)
        print(selected_df)
        print("\nSaved representative syllable selection:")
        print(selected_csv)

    else:
        selected_syllables = MANUAL_SELECTED_SYLLABLES

        print("\nManually selected syllables:")
        print(selected_syllables)

    for syllable in selected_syllables:
        if syllable not in SYLLABLE_TO_CLUSTER:
            raise ValueError(
                f"Syllable {syllable} is not found in the cluster mapping."
            )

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

    bin_df = build_time_bins(
        bout_df=bout_df,
        n_bins=N_BINS,
    )

    bin_csv = OUT_DIR / "Fig2F_mouse_12_time_bins.csv"
    bin_df.to_csv(bin_csv, index=False)

    bin_occurrence_df, overlap_df = compute_bin_syllable_occurrence(
        bout_df=bout_df,
        bin_df=bin_df,
        selected_syllables=selected_syllables,
    )

    bin_occurrence_csv = (
        OUT_DIR / "2F_005.csv"
    )

    overlap_csv = (
        OUT_DIR / "2F_008.csv"
    )

    bin_occurrence_df.to_csv(bin_occurrence_csv, index=False)
    overlap_df.to_csv(overlap_csv, index=False)

    clean_df, flagged_df = remove_outliers(bin_occurrence_df)

    flagged_csv = (
        OUT_DIR / "2F_007.csv"
    )

    clean_csv = (
        OUT_DIR / "2F_006.csv"
    )

    flagged_df.to_csv(flagged_csv, index=False)
    clean_df.to_csv(clean_csv, index=False)

    print("\nBefore outlier removal:", bin_occurrence_df.shape)
    print("After outlier removal:", clean_df.shape)

    summary_df = summarize_time_bins(
        clean_df=clean_df,
        selected_syllables=selected_syllables,
    )

    summary_csv = (
        OUT_DIR / "2F_009.csv"
    )

    summary_df.to_csv(summary_csv, index=False)

    print("\nSaved tables:")
    print(bin_csv)
    print(bin_occurrence_csv)
    print(overlap_csv)
    print(flagged_csv)
    print(clean_csv)
    print(summary_csv)

    print("\nSummary preview:")
    print(summary_df.head())

    fig, axes = plot_time_bin_evolution(
        summary_df=summary_df,
        selected_syllables=selected_syllables,
    )

    save_figure(
        fig=fig,
        out_dir=OUT_DIR,
        prefix="Fig2F_representative_syllable_time_evolution",
        dpi=DPI,
    )

    plt.show()

    print("\nDone.")


if __name__ == "__main__":
    main()