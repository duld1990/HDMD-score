# Manuscript panel: Fig 7A–B, 7F (+ S6 support)
# Renamed for bioRxiv figure order (Du et al., 2026)
# ============================================================
# Figure 8D add-on
# 02_calculate_age_adjusted_hdmd_score.py
# ============================================================
#
# Put this script in:
#   Figure8/Figure7_hdmd_score/
#
# Run AFTER:
#   01_calculate_and_plot_fig7B_hdmd_score.py
#
# This script reads the mouse-level output from script 01:
#   output/Fig7_hdmd_score_mouse_level_for_pathology_correlation.csv
#
# Then calculates:
#   age_adjusted_hdmd_abnormality_score
#
# Definition:
#   For each age and each component:
#       ageWT_z = (mouse_value - same-age WT mean) / same-age WT SD
#
#   age_adjusted_hdmd_abnormality_score =
#       mean absolute value of:
#           duration_remodeling_score_ageWT_z
#           hub_shift_score_ageWT_z
#           transition_entropy_ageWT_z
#
# Main output:
#   output/adj/
#       age_adjusted_hdmd_score_mouse_level_for_pathology.csv
#
# This output is used by:
#   03_plot_mouse_human_mapping_regression.py
# ============================================================

from pathlib import Path

import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

from scipy.stats import mannwhitneyu


# ============================================================
# 1. Paths and config
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
DATA_DIR = REPO_ROOT / "data" / "HDMD_uhdrs"
RES_DIR = REPO_ROOT / "figures" / "Fig7" / "7" / "res"
CONFIG_FILE = SCRIPT_DIR / "cfg.yaml"

if CONFIG_FILE.exists():
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
else:
    config = {}

RAW_OUT_DIR = SCRIPT_DIR / str(config.get("output_dir", "output"))
RAW_OUT_DIR = RAW_OUT_DIR.resolve()

# Try both common names, so the script works with your current output
# and also with a manually renamed file.
CANDIDATE_INPUTS = [
    RES_DIR / "upstream" / "Fig7_hdmd_score_mouse_level_for_pathology_correlation.csv",
    DATA_DIR / "7_hdmd_score_ml_path.csv",
]

IN_CSV = None
for p in CANDIDATE_INPUTS:
    if p.exists():
        IN_CSV = p.resolve()
        break

if IN_CSV is None:
    msg = "\n".join(str(p) for p in CANDIDATE_INPUTS)
    raise FileNotFoundError(
        "Cannot find mouse-level score input file.\n"
        "Expected one of:\n"
        f"{msg}\n\n"
        "Please run 01_calculate_and_plot_fig7B_hdmd_score.py first."
    )

OUT_DIR = RES_DIR / "7B"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. Analysis settings
# ============================================================

AGE_ORDER = ["6mo", "9mo", "12mo"]
GROUP_ORDER = ["WT", "HD"]

COMPONENT_COLS = [
    "duration_remodeling_score",
    "hub_shift_score",
    "transition_entropy",
]

METRICS_TO_TEST = [
    "age_adjusted_hdmd_abnormality_score",
    "age_adjusted_hdmd_direction_score",
    "age_adjusted_transition_network_abnormality_score",
    "age_adjusted_transition_network_direction_score",
    "duration_abnormality_score",
    "hub_shift_abnormality_score",
    "transition_entropy_abnormality_score",
]

REMOVE_OUTLIERS = True
IQR_MULTIPLIER = 1.5

DPI = int(config.get("figure", {}).get("dpi", 600))
FONT = str(config.get("figure", {}).get("font", "Arial"))


# ============================================================
# 3. Style
# ============================================================

mpl.rcParams["font.family"] = FONT
mpl.rcParams["font.sans-serif"] = [FONT]
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["axes.unicode_minus"] = False

# Use same style as your age-adjusted score draft
WT_FILL = "#B8C4D8"
WT_POINT = "#5F86B5"
HD_FILL = "#C8B8D9"
HD_POINT = "#8E63CE"


# ============================================================
# 4. Helper functions
# ============================================================

def normalize_age(x):
    s = str(x).strip().lower().replace(" ", "")

    if s in ["6m", "6mo", "6month", "6months"]:
        return "6mo"
    if s in ["9m", "9mo", "9month", "9months"]:
        return "9mo"
    if s in ["12m", "12mo", "12month", "12months"]:
        return "12mo"

    return str(x).strip()


def normalize_group(x):
    s = str(x).strip().upper()

    if s in ["WT", "CTRL", "CONTROL", "WILDTYPE", "WILD_TYPE"]:
        return "WT"
    if s in ["HD", "TG", "HET", "MUTANT", "MUT"]:
        return "HD"

    return s


def p_to_star(p):
    if pd.isna(p):
        return "nd"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def remove_outliers_iqr(values, multiplier=1.5):
    arr = pd.Series(values).dropna().astype(float)

    if len(arr) < 4:
        return arr.values

    q1 = arr.quantile(0.25)
    q3 = arr.quantile(0.75)
    iqr = q3 - q1

    if not np.isfinite(iqr) or iqr == 0:
        return arr.values

    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr

    return arr[(arr >= lower) & (arr <= upper)].values


def clean_values(values):
    vals = pd.Series(values).dropna().astype(float).values

    if REMOVE_OUTLIERS:
        vals = remove_outliers_iqr(
            vals,
            multiplier=IQR_MULTIPLIER,
        )

    return vals


def sem(values):
    vals = pd.Series(values).dropna().astype(float)

    if len(vals) <= 1:
        return np.nan

    return vals.std(ddof=1) / np.sqrt(len(vals))


def save_fig(fig, out_prefix):
    png_path = OUT_DIR / f"{out_prefix}.png"
    pdf_path = OUT_DIR / f"{out_prefix}.pdf"
    tiff_path = OUT_DIR / f"{out_prefix}.tiff"

    fig.savefig(png_path, dpi=DPI, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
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

    if out_prefix == 'age_adjusted_hdmd_abnormality_score':
        import shutil
        for ext in ["png", "pdf", "tiff"]:
            shutil.copy2(OUT_DIR / f"{out_prefix}.{ext}", OUT_DIR / f"7B.{ext}")


# ============================================================
# 5. Load mouse-level score table
# ============================================================

def load_mouse_score_table():
    df = pd.read_csv(IN_CSV)

    required_cols = [
        "age",
        "group",
        "name",
        *COMPONENT_COLS,
    ]

    missing = [c for c in required_cols if c not in df.columns]

    if missing:
        raise ValueError(
            f"Input table is missing required columns: {missing}\n"
            f"Current columns: {df.columns.tolist()}"
        )

    df["age"] = df["age"].map(normalize_age)
    df["group"] = df["group"].map(normalize_group)
    df["name"] = df["name"].astype(str)

    for col in COMPONENT_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[
        df["age"].isin(AGE_ORDER)
        & df["group"].isin(GROUP_ORDER)
    ].copy().reset_index(drop=True)

    if df.empty:
        raise ValueError("Mouse table is empty after age/group filtering.")

    print("\nLoaded mouse-level HDMD score table:")
    print(IN_CSV)
    print("Shape:", df.shape)

    print("\nAge x group summary:")
    print(
        df.groupby(["age", "group"])
        .agg(n_mice=("name", "nunique"))
        .reset_index()
    )

    return df


# ============================================================
# 6. Calculate age-adjusted scores
# ============================================================

def calculate_age_adjusted_scores(mouse_df):
    adj_df = mouse_df.copy()
    baseline_rows = []

    for age in AGE_ORDER:
        wt_sub = adj_df[
            (adj_df["age"] == age)
            & (adj_df["group"] == "WT")
        ].copy()

        if wt_sub.empty:
            raise ValueError(
                f"No WT mice found for age: {age}. "
                "Age-matched WT baseline cannot be calculated."
            )

        for col in COMPONENT_COLS:
            wt_vals = pd.to_numeric(wt_sub[col], errors="coerce").dropna()

            wt_mean = wt_vals.mean()
            wt_sd = wt_vals.std(ddof=0)

            if wt_sd == 0 or not np.isfinite(wt_sd):
                wt_sd = 1.0

            baseline_rows.append(
                {
                    "age": age,
                    "component": col,
                    "WT_baseline_mean": wt_mean,
                    "WT_baseline_sd": wt_sd,
                    "WT_n": len(wt_vals),
                }
            )

            idx = adj_df["age"] == age

            adj_df.loc[idx, f"{col}_ageWT_z"] = (
                pd.to_numeric(adj_df.loc[idx, col], errors="coerce")
                - wt_mean
            ) / wt_sd

            adj_df.loc[idx, f"{col}_ageWT_abs_z"] = (
                adj_df.loc[idx, f"{col}_ageWT_z"].abs()
            )

    baseline_df = pd.DataFrame(baseline_rows)

    z_cols = [f"{col}_ageWT_z" for col in COMPONENT_COLS]
    abs_z_cols = [f"{col}_ageWT_abs_z" for col in COMPONENT_COLS]

    adj_df["age_adjusted_hdmd_direction_score"] = (
        adj_df[z_cols].mean(axis=1)
    )

    adj_df["age_adjusted_hdmd_abnormality_score"] = (
        adj_df[abs_z_cols].mean(axis=1)
    )

    transition_component_cols = [
        "hub_shift_score",
        "transition_entropy",
    ]

    transition_z_cols = [
        f"{col}_ageWT_z"
        for col in transition_component_cols
    ]

    transition_abs_z_cols = [
        f"{col}_ageWT_abs_z"
        for col in transition_component_cols
    ]

    adj_df["age_adjusted_transition_network_direction_score"] = (
        adj_df[transition_z_cols].mean(axis=1)
    )

    adj_df["age_adjusted_transition_network_abnormality_score"] = (
        adj_df[transition_abs_z_cols].mean(axis=1)
    )

    adj_df["duration_abnormality_score"] = (
        adj_df["duration_remodeling_score_ageWT_abs_z"]
    )

    adj_df["hub_shift_abnormality_score"] = (
        adj_df["hub_shift_score_ageWT_abs_z"]
    )

    adj_df["transition_entropy_abnormality_score"] = (
        adj_df["transition_entropy_ageWT_abs_z"]
    )

    return adj_df, baseline_df


# ============================================================
# 7. Statistical summary
# ============================================================

def compute_stats(adj_df):
    stat_rows = []

    for metric in METRICS_TO_TEST:
        for age in AGE_ORDER:
            wt_raw = (
                adj_df[
                    (adj_df["age"] == age)
                    & (adj_df["group"] == "WT")
                ][metric]
                .dropna()
                .values
            )

            hd_raw = (
                adj_df[
                    (adj_df["age"] == age)
                    & (adj_df["group"] == "HD")
                ][metric]
                .dropna()
                .values
            )

            wt_vals = clean_values(wt_raw)
            hd_vals = clean_values(hd_raw)

            if len(wt_vals) > 0 and len(hd_vals) > 0:
                p = mannwhitneyu(
                    wt_vals,
                    hd_vals,
                    alternative="two-sided",
                ).pvalue
            else:
                p = np.nan

            stat_rows.append(
                {
                    "metric": metric,
                    "age": age,
                    "WT_n_raw": len(wt_raw),
                    "HD_n_raw": len(hd_raw),
                    "WT_n_after_outlier": len(wt_vals),
                    "HD_n_after_outlier": len(hd_vals),
                    "WT_mean": np.nanmean(wt_vals) if len(wt_vals) > 0 else np.nan,
                    "HD_mean": np.nanmean(hd_vals) if len(hd_vals) > 0 else np.nan,
                    "WT_sem": sem(wt_vals),
                    "HD_sem": sem(hd_vals),
                    "HD_minus_WT": (
                        np.nanmean(hd_vals) - np.nanmean(wt_vals)
                        if len(wt_vals) > 0 and len(hd_vals) > 0
                        else np.nan
                    ),
                    "p_value": p,
                    "significance": p_to_star(p),
                }
            )

    return pd.DataFrame(stat_rows)


# ============================================================
# 8. Plot helper
# ============================================================

def plot_metric_across_age(
    adj_df,
    stats_df,
    metric,
    ylabel,
    title,
    out_prefix,
    add_zero_line=False,
):
    x_base = np.arange(len(AGE_ORDER)) * 2.2
    offset = 0.35

    fig, ax = plt.subplots(figsize=(6.1, 4.4))

    data = []
    positions = []
    box_colors = []
    plot_info = []

    rng = np.random.default_rng(88)

    for i, age in enumerate(AGE_ORDER):
        for group, dx, fill, point in [
            ("WT", -offset, WT_FILL, WT_POINT),
            ("HD", offset, HD_FILL, HD_POINT),
        ]:
            vals_raw = (
                adj_df[
                    (adj_df["age"] == age)
                    & (adj_df["group"] == group)
                ][metric]
                .dropna()
                .values
            )

            vals = clean_values(vals_raw)

            pos = x_base[i] + dx

            data.append(vals)
            positions.append(pos)
            box_colors.append(fill)

            plot_info.append(
                {
                    "age": age,
                    "group": group,
                    "pos": pos,
                    "values": vals,
                    "point_color": point,
                }
            )

    bp = ax.boxplot(
        data,
        positions=positions,
        widths=0.55,
        patch_artist=True,
        showfliers=False,
    )

    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.70)
        patch.set_edgecolor("black")
        patch.set_linewidth(0.9)

    for element in ["whiskers", "caps", "medians"]:
        for line in bp[element]:
            line.set_color("black")
            line.set_linewidth(0.9)

    for info in plot_info:
        vals = info["values"]
        pos = info["pos"]

        ax.scatter(
            rng.normal(pos, 0.055, size=len(vals)),
            vals,
            s=28,
            color=info["point_color"],
            alpha=0.85,
            edgecolor="none",
            zorder=3,
        )

    if add_zero_line:
        ax.axhline(
            0,
            color="gray",
            linestyle="--",
            linewidth=0.8,
        )

    valid_arrays = [v for v in data if len(v) > 0]

    if len(valid_arrays) > 0:
        all_vals = np.concatenate(valid_arrays)
        ymin = np.nanmin(all_vals)
        ymax = np.nanmax(all_vals)
    else:
        ymin, ymax = 0, 1

    yrange = ymax - ymin if ymax > ymin else 1

    ax.set_ylim(
        ymin - 0.12 * yrange,
        ymax + 0.34 * yrange,
    )

    for i, age in enumerate(AGE_ORDER):
        row = stats_df[
            (stats_df["metric"] == metric)
            & (stats_df["age"] == age)
        ]

        if row.empty:
            continue

        star = row["significance"].iloc[0]

        x1 = x_base[i] - offset
        x2 = x_base[i] + offset

        y = ymax + (0.08 + i * 0.025) * yrange

        ax.plot(
            [x1, x1, x2, x2],
            [
                y,
                y + 0.03 * yrange,
                y + 0.03 * yrange,
                y,
            ],
            color="black",
            linewidth=0.8,
        )

        ax.text(
            (x1 + x2) / 2,
            y + 0.035 * yrange,
            star,
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_xticks(x_base)
    ax.set_xticklabels(AGE_ORDER, fontsize=11)

    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12)

    ax.scatter([], [], color=WT_POINT, label="WT")
    ax.scatter([], [], color=HD_POINT, label="HD")

    ax.legend(
        frameon=False,
        fontsize=10,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()

    save_fig(fig, out_prefix)
    plt.show()


# ============================================================
# 9. Save score definition
# ============================================================

def save_score_definition():
    score_definition = pd.DataFrame(
        {
            "score": [
                "duration_remodeling_score_ageWT_z",
                "hub_shift_score_ageWT_z",
                "transition_entropy_ageWT_z",
                "age_adjusted_hdmd_direction_score",
                "age_adjusted_hdmd_abnormality_score",
                "age_adjusted_transition_network_direction_score",
                "age_adjusted_transition_network_abnormality_score",
            ],
            "definition": [
                "(duration_remodeling_score - age-matched WT mean) / age-matched WT SD",
                "(hub_shift_score - age-matched WT mean) / age-matched WT SD",
                "(transition_entropy - age-matched WT mean) / age-matched WT SD",
                "mean of the three age-matched WT directional z scores",
                "mean absolute value of the three age-matched WT z scores",
                "mean of hub_shift and transition_entropy age-matched WT directional z scores",
                "mean absolute value of hub_shift and transition_entropy age-matched WT z scores",
            ],
            "interpretation": [
                "Higher values indicate more HD-like duration remodeling relative to same-age WT",
                "Higher values indicate stronger shift toward HD-associated hubs relative to same-age WT",
                "Higher values indicate greater transition entropy relative to same-age WT",
                "Directional HD-like behavioral organization score relative to same-age WT",
                "Magnitude of behavioral abnormality relative to same-age WT, regardless of direction",
                "Directional transition-network disorganization score relative to same-age WT",
                "Magnitude of transition-network abnormality relative to same-age WT, regardless of direction",
            ],
        }
    )

    score_definition.to_csv(
        OUT_DIR / "age_adjusted_hdmd_score_definition.csv",
        index=False,
    )

    return score_definition


# ============================================================
# 10. Main
# ============================================================

def main():
    print("============================================================")
    print("Age-adjusted HDMD abnormality score")
    print("============================================================")

    print("\nInput:")
    print(IN_CSV)

    print("\nOutput directory:")
    print(OUT_DIR)

    mouse_df = load_mouse_score_table()

    adj_df, baseline_df = calculate_age_adjusted_scores(
        mouse_df=mouse_df,
    )

    stats_df = compute_stats(
        adj_df=adj_df,
    )

    save_score_definition()

    baseline_csv = OUT_DIR / "age_matched_WT_baseline_for_components.csv"
    adj_csv = OUT_DIR / "age_adjusted_hdmd_score_mouse_level_for_pathology.csv"
    stats_csv = OUT_DIR / "d_027.csv"

    baseline_df.to_csv(baseline_csv, index=False)
    adj_df.to_csv(adj_csv, index=False)
    stats_df.to_csv(stats_csv, index=False)

    print("\nSaved tables:")
    print(baseline_csv)
    print(adj_csv)
    print(stats_csv)
    print(OUT_DIR / "age_adjusted_hdmd_score_definition.csv")

    plot_metric_across_age(
        adj_df=adj_df,
        stats_df=stats_df,
        metric="age_adjusted_hdmd_abnormality_score",
        ylabel="Age-adjusted HDMD\nabnormality score",
        title="Age-adjusted HDMD abnormality relative to WT baseline",
        out_prefix="age_adjusted_hdmd_abnormality_score",
        add_zero_line=False,
    )

    plot_metric_across_age(
        adj_df=adj_df,
        stats_df=stats_df,
        metric="age_adjusted_hdmd_direction_score",
        ylabel="Age-adjusted HDMD\ndirection score",
        title="Age-adjusted HDMD direction score",
        out_prefix="age_adjusted_hdmd_direction_score",
        add_zero_line=True,
    )

    plot_metric_across_age(
        adj_df=adj_df,
        stats_df=stats_df,
        metric="age_adjusted_transition_network_abnormality_score",
        ylabel="Age-adjusted transition-network\nabnormality score",
        title="Age-adjusted transition-network abnormality",
        out_prefix="age_adjusted_transition_network_abnormality_score",
        add_zero_line=False,
    )

    plot_metric_across_age(
        adj_df=adj_df,
        stats_df=stats_df,
        metric="duration_abnormality_score",
        ylabel="Duration abnormality score\n|age-matched WT z|",
        title="Age-adjusted duration abnormality",
        out_prefix="age_adjusted_duration_abnormality_score",
        add_zero_line=False,
    )

    plot_metric_across_age(
        adj_df=adj_df,
        stats_df=stats_df,
        metric="hub_shift_abnormality_score",
        ylabel="Hub-shift abnormality score\n|age-matched WT z|",
        title="Age-adjusted hub-shift abnormality",
        out_prefix="age_adjusted_hub_shift_abnormality_score",
        add_zero_line=False,
    )

    plot_metric_across_age(
        adj_df=adj_df,
        stats_df=stats_df,
        metric="transition_entropy_abnormality_score",
        ylabel="Transition entropy abnormality score\n|age-matched WT z|",
        title="Age-adjusted transition entropy abnormality",
        out_prefix="age_adjusted_transition_entropy_abnormality_score",
        add_zero_line=False,
    )

    print("\nDONE.")
    print("\nMain output for mapping regression:")
    print(adj_csv)


if __name__ == "__main__":
    main()
