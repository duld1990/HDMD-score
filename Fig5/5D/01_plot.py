# Manuscript panel: Fig 5D–E
# Renamed for bioRxiv figure order (Du et al., 2026)
# ============================================================
# Figure 6A/B
# Duration contribution overview + representative syllable examples
# ============================================================
#
# Figure 6A:
#   Keep the original full bubble heatmap.
#   Feature order = union of top N duration features from 6mo and 9mo.
#   x-axis = syllable mean duration features
#   y-axis = age, 6mo / 9mo
#   bubble color = HD − WT contribution
#   bubble size  = mean absolute contribution
#
# Figure 6B:
#   Only show selected representative syllables:
#   S27 / S41 / S30
#
# Data unit:
#   one mouse × one 15-min bin = one data point
#
# Required config:
#   cfg.yaml
#
# Outputs:
#   output/Fig5D_E_duration_contribution_and_examples.png
#   output/5D.pdf
#   output/Fig5D_E_duration_contribution_and_examples.tiff
#
#   output/Fig5D_full_duration_contribution_bubble_table.csv
#   output/Fig5D_full_duration_contribution_feature_order.csv
#   output/Fig6B_selected_syllable_duration_long_before_outlier.csv
#   output/Fig6B_selected_syllable_duration_long_with_outlier_flag.csv
#   output/Fig6B_selected_syllable_duration_long_after_outlier_removal.csv
#   output/Fig6B_selected_syllable_duration_stats.csv
# ============================================================

from pathlib import Path
import re

import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

from scipy.stats import mannwhitneyu, ttest_ind


# ============================================================
# 1. Load configuration
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_FILE = SCRIPT_DIR / "cfg.yaml"

with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

FEATURE_15MIN_CSV = (
    SCRIPT_DIR / config["input_files"]["feature_matrix_15min"]
).resolve()

FI_PATHS = {
    str(age): (SCRIPT_DIR / path).resolve()
    for age, path in config["input_files"]["feature_importance"].items()
}

OUT_DIR = (SCRIPT_DIR / config["output_dir"]).resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)

AGE_ORDER = [str(x) for x in config["analysis"]["age_order"]]
GROUP_ORDER = [str(x) for x in config["analysis"]["group_order"]]

# Figure 6A: full bubble heatmap
TOP_N_EACH_AGE_FOR_PANEL_A = int(
    config["analysis"].get("top_n_each_age_for_panel_A", 20)
)

# Figure 6B: only selected representative syllables
if "selected_syllables_for_panel_B" in config["analysis"]:
    SELECTED_SYLLABLES_FOR_PANEL_B = [
        int(x) for x in config["analysis"]["selected_syllables_for_panel_B"]
    ]
else:
    # Backward compatibility with earlier config
    SELECTED_SYLLABLES_FOR_PANEL_B = [
        int(x) for x in config["analysis"]["selected_syllables"]
    ]

DURATION_PREFIX = str(config["analysis"]["duration_feature_prefix"])

REMOVE_OUTLIERS = bool(config["analysis"].get("remove_outliers", True))
IQR_MULTIPLIER = float(config["analysis"].get("iqr_multiplier", 1.5))
STAT_TEST = str(config["analysis"].get("statistical_test", "mannwhitneyu")).lower()

DPI = int(config["figure"]["dpi"])
FONT = config["figure"]["font"]

FIG_W = float(config["figure"].get("figsize_width", 12.5))
FIG_H = float(config["figure"].get("figsize_height", 6.2))

PANEL_A_RATIO = float(config["figure"].get("panel_A_height_ratio", 0.75))
PANEL_B_RATIO = float(config["figure"].get("panel_B_height_ratio", 1.25))

BUBBLE_CMAP = config["figure"].get("bubble_cmap", "bwr")
BUBBLE_VMIN = float(config["figure"].get("bubble_vmin", -1.2))
BUBBLE_VMAX = float(config["figure"].get("bubble_vmax", 1.2))
BUBBLE_MIN_SIZE = float(config["figure"].get("bubble_min_size", 35))
BUBBLE_MAX_SIZE = float(config["figure"].get("bubble_max_size", 420))

WT_FILL = config["colors"]["WT_fill"]
WT_POINT = config["colors"]["WT_point"]
HD_FILL = config["colors"]["HD_fill"]
HD_POINT = config["colors"]["HD_point"]

WT_COLOR = config["colors"].get("WT_color", "#5A7FBE")
HD_COLOR = config["colors"].get("HD_color", "#7B5CB8")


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


def extract_syllable_id(feature_name):
    """
    Example:
        syllable_mean_duration_27 -> 27
    """
    pattern = rf"{re.escape(DURATION_PREFIX)}(\d+)"
    m = re.search(pattern, str(feature_name))

    if m is None:
        return np.nan

    return int(m.group(1))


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


def iqr_outlier_flag(values, multiplier=1.5):
    """
    Return boolean outlier flags for a numeric Series.
    True = outlier.
    """
    vals = pd.Series(values).astype(float)

    if vals.notna().sum() < 4:
        return pd.Series(False, index=vals.index)

    q1 = vals.quantile(0.25)
    q3 = vals.quantile(0.75)
    iqr = q3 - q1

    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr

    return (vals < lower) | (vals > upper)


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


def add_sig_bar(ax, x1, x2, y, star, h=None, fontsize=10):
    ylim = ax.get_ylim()
    yrange = ylim[1] - ylim[0]

    if h is None:
        h = 0.035 * yrange

    ax.plot(
        [x1, x1, x2, x2],
        [y, y + h, y + h, y],
        color="black",
        linewidth=0.9,
        clip_on=False,
    )

    ax.text(
        (x1 + x2) / 2,
        y + h + 0.015 * yrange,
        star,
        ha="center",
        va="bottom",
        fontsize=fontsize,
        fontweight="bold",
        clip_on=False,
    )


# ============================================================
# 4. Load feature importance tables
# ============================================================

def load_feature_importance_tables():
    rows = []

    required_cols = [
        "rank",
        "feature",
        "mean_abs_contribution",
        "HD_minus_WT_contribution",
    ]

    for age in AGE_ORDER:
        if age not in FI_PATHS:
            raise KeyError(
                f"Missing feature_importance path for age: {age}\n"
                f"Available keys: {list(FI_PATHS.keys())}"
            )

        path = FI_PATHS[age]

        if not path.exists():
            raise FileNotFoundError(
                f"Cannot find feature importance file for {age}:\n{path}"
            )

        df = pd.read_csv(path)

        missing = [c for c in required_cols if c not in df.columns]

        if missing:
            raise ValueError(
                f"{age} feature_importance.csv missing columns: {missing}\n"
                f"Current columns: {df.columns.tolist()}"
            )

        df = df[required_cols].copy()
        df["age"] = age
        df["syllable"] = df["feature"].apply(extract_syllable_id)
        df = df.dropna(subset=["syllable"]).copy()
        df["syllable"] = df["syllable"].astype(int)

        df["rank"] = pd.to_numeric(df["rank"], errors="coerce")
        df["mean_abs_contribution"] = pd.to_numeric(
            df["mean_abs_contribution"],
            errors="coerce",
        )
        df["HD_minus_WT_contribution"] = pd.to_numeric(
            df["HD_minus_WT_contribution"],
            errors="coerce",
        )

        rows.append(df)

    fi_all = pd.concat(rows, ignore_index=True)

    return fi_all


# ============================================================
# 5. Prepare Figure 6A: full bubble heatmap
# ============================================================

def prepare_panel_A_contribution(fi_all):
    """
    Figure 6A:
    Keep original full bubble heatmap logic.

    Select top N duration features from each age,
    then take the union across 6mo and 9mo.
    """
    top_features = []

    for age in AGE_ORDER:
        sub = (
            fi_all[fi_all["age"] == age]
            .sort_values("rank", ascending=True)
            .head(TOP_N_EACH_AGE_FOR_PANEL_A)
            .copy()
        )

        top_features.extend(sub["feature"].tolist())

    # Preserve order while removing duplicates
    selected_features_initial = list(dict.fromkeys(top_features))

    fi_sub = fi_all[
        fi_all["feature"].isin(selected_features_initial)
    ].copy()

    # Build full feature × age table
    full_index = pd.MultiIndex.from_product(
        [selected_features_initial, AGE_ORDER],
        names=["feature", "age"],
    )

    contribution_df = (
        fi_sub
        .set_index(["feature", "age"])
        .reindex(full_index)
        .reset_index()
    )

    contribution_df["syllable"] = contribution_df["feature"].apply(
        extract_syllable_id
    )

    contribution_df["syllable"] = contribution_df["syllable"].astype(int)

    contribution_df["missing_from_feature_importance"] = contribution_df[
        "mean_abs_contribution"
    ].isna()

    contribution_df["mean_abs_contribution"] = contribution_df[
        "mean_abs_contribution"
    ].fillna(0)

    contribution_df["HD_minus_WT_contribution"] = contribution_df[
        "HD_minus_WT_contribution"
    ].fillna(0)

    # --------------------------------------------------------
    # Build sorting table
    # Same spirit as original:
    # strongest overall contribution first,
    # with 9mo contribution as secondary if present.
    # --------------------------------------------------------
    sort_rows = []

    for feature in selected_features_initial:
        sub = contribution_df[contribution_df["feature"] == feature].copy()

        row = {
            "feature": feature,
            "syllable": int(sub["syllable"].iloc[0]),
            "max_mean_abs_contribution": sub["mean_abs_contribution"].max(),
        }

        for age in AGE_ORDER:
            age_sub = sub[sub["age"] == age]

            if len(age_sub) > 0:
                row[f"mean_abs_contribution_{age}"] = float(
                    age_sub["mean_abs_contribution"].iloc[0]
                )
                row[f"HD_minus_WT_contribution_{age}"] = float(
                    age_sub["HD_minus_WT_contribution"].iloc[0]
                )
                row[f"rank_{age}"] = age_sub["rank"].iloc[0]
            else:
                row[f"mean_abs_contribution_{age}"] = 0.0
                row[f"HD_minus_WT_contribution_{age}"] = 0.0
                row[f"rank_{age}"] = np.nan

        sort_rows.append(row)

    sort_df = pd.DataFrame(sort_rows)

    sort_cols = ["max_mean_abs_contribution"]

    if "9mo" in AGE_ORDER:
        sort_cols.append("mean_abs_contribution_9mo")

    sort_df = sort_df.sort_values(
        sort_cols,
        ascending=[False] * len(sort_cols),
    ).reset_index(drop=True)

    feature_order = sort_df["feature"].tolist()

    contribution_df["feature"] = pd.Categorical(
        contribution_df["feature"],
        categories=feature_order,
        ordered=True,
    )

    contribution_df["age"] = pd.Categorical(
        contribution_df["age"],
        categories=AGE_ORDER,
        ordered=True,
    )

    contribution_df = contribution_df.sort_values(
        ["feature", "age"]
    ).reset_index(drop=True)

    out_csv = OUT_DIR / "Fig5D_full_duration_contribution_bubble_table.csv"
    contribution_df.to_csv(out_csv, index=False)

    feature_order_csv = OUT_DIR / "Fig5D_full_duration_contribution_feature_order.csv"
    sort_df.to_csv(feature_order_csv, index=False)

    print("\nPanel A full contribution table:")
    print(contribution_df.head())

    print("\nSaved Panel A tables:")
    print(out_csv)
    print(feature_order_csv)

    return contribution_df, feature_order


# ============================================================
# 6. Load 15-min feature matrix
# ============================================================

def load_feature_matrix():
    if not FEATURE_15MIN_CSV.exists():
        raise FileNotFoundError(
            f"Cannot find 15-min feature matrix:\n{FEATURE_15MIN_CSV}"
        )

    df = pd.read_csv(FEATURE_15MIN_CSV)

    required_cols = ["age", "group", "name"]

    missing = [c for c in required_cols if c not in df.columns]

    if missing:
        raise ValueError(
            f"Feature matrix missing required columns: {missing}\n"
            f"Current columns: {df.columns.tolist()}"
        )

    if "merged_bin_idx" not in df.columns:
        if "time_bin_idx" in df.columns:
            df["merged_bin_idx"] = df["time_bin_idx"]
        else:
            df["merged_bin_idx"] = np.arange(len(df))

    df["age"] = df["age"].map(normalize_age)
    df["group"] = df["group"].map(normalize_group)
    df["name"] = df["name"].astype(str)

    df = df[
        df["age"].isin(AGE_ORDER)
        & df["group"].isin(GROUP_ORDER)
    ].copy()

    if df.empty:
        raise ValueError(
            "Feature matrix is empty after age/group filtering."
        )

    return df


# ============================================================
# 7. Prepare Figure 6B: only selected syllables
# ============================================================

def prepare_panel_B_duration_long(df_feat):
    rows = []

    for syll in SELECTED_SYLLABLES_FOR_PANEL_B:
        feature_col = f"{DURATION_PREFIX}{syll}"

        if feature_col not in df_feat.columns:
            duration_cols = [
                c for c in df_feat.columns
                if c.startswith(DURATION_PREFIX)
            ]

            raise ValueError(
                f"Cannot find duration feature column:\n{feature_col}\n\n"
                f"Available duration columns include:\n{duration_cols[:30]}"
            )

        sub = df_feat[
            ["age", "group", "name", "merged_bin_idx", feature_col]
        ].copy()

        sub = sub.rename(columns={feature_col: "mean_duration"})
        sub["syllable"] = int(syll)
        sub["feature"] = feature_col

        rows.append(sub)

    long_df = pd.concat(rows, ignore_index=True)

    long_df["mean_duration"] = pd.to_numeric(
        long_df["mean_duration"],
        errors="coerce",
    )

    long_before_csv = OUT_DIR / "Fig6B_selected_syllable_duration_long_before_outlier.csv"
    long_df.to_csv(long_before_csv, index=False)

    print("\nSaved raw long table before outlier filtering:")
    print(long_before_csv)

    # --------------------------------------------------------
    # IQR outlier flag within syllable × age × group
    # --------------------------------------------------------
    long_df["is_outlier"] = False

    if REMOVE_OUTLIERS:
        flagged_parts = []

        for _, sub in long_df.groupby(["syllable", "age", "group"], dropna=False):
            sub = sub.copy()
            sub["is_outlier"] = iqr_outlier_flag(
                sub["mean_duration"],
                multiplier=IQR_MULTIPLIER,
            ).values
            flagged_parts.append(sub)

        long_df = pd.concat(flagged_parts, ignore_index=True)

    long_flag_csv = OUT_DIR / "Fig6B_selected_syllable_duration_long_with_outlier_flag.csv"
    long_df.to_csv(long_flag_csv, index=False)

    print("\nSaved long table with outlier flag:")
    print(long_flag_csv)

    if REMOVE_OUTLIERS:
        clean_df = long_df[~long_df["is_outlier"]].copy()
    else:
        clean_df = long_df.copy()

    clean_csv = OUT_DIR / "Fig6B_selected_syllable_duration_long_after_outlier_removal.csv"
    clean_df.to_csv(clean_csv, index=False)

    print("\nSaved long table after outlier filtering:")
    print(clean_csv)

    return long_df, clean_df


# ============================================================
# 8. Statistics for Figure 6B
# ============================================================

def compute_duration_stats(clean_df):
    stats_rows = []

    for syll in SELECTED_SYLLABLES_FOR_PANEL_B:
        for age in AGE_ORDER:
            sub = clean_df[
                (clean_df["syllable"] == syll)
                & (clean_df["age"] == age)
            ].copy()

            wt_vals = (
                sub.loc[sub["group"] == "WT", "mean_duration"]
                .dropna()
                .astype(float)
                .values
            )

            hd_vals = (
                sub.loc[sub["group"] == "HD", "mean_duration"]
                .dropna()
                .astype(float)
                .values
            )

            p_value = np.nan
            test_used = STAT_TEST

            if len(wt_vals) >= 2 and len(hd_vals) >= 2:
                if STAT_TEST == "mannwhitneyu":
                    p_value = mannwhitneyu(
                        wt_vals,
                        hd_vals,
                        alternative="two-sided",
                    ).pvalue

                elif STAT_TEST in ["ttest", "t_test", "student_t"]:
                    p_value = ttest_ind(
                        wt_vals,
                        hd_vals,
                        equal_var=True,
                        nan_policy="omit",
                    ).pvalue

                elif STAT_TEST in ["welch", "welch_t"]:
                    p_value = ttest_ind(
                        wt_vals,
                        hd_vals,
                        equal_var=False,
                        nan_policy="omit",
                    ).pvalue

                else:
                    raise ValueError(
                        f"Unsupported statistical_test: {STAT_TEST}"
                    )

            stats_rows.append(
                {
                    "syllable": syll,
                    "age": age,
                    "test": test_used,
                    "WT_n": len(wt_vals),
                    "HD_n": len(hd_vals),
                    "WT_mean": np.nanmean(wt_vals) if len(wt_vals) > 0 else np.nan,
                    "HD_mean": np.nanmean(hd_vals) if len(hd_vals) > 0 else np.nan,
                    "WT_median": np.nanmedian(wt_vals) if len(wt_vals) > 0 else np.nan,
                    "HD_median": np.nanmedian(hd_vals) if len(hd_vals) > 0 else np.nan,
                    "HD_minus_WT_mean": (
                        np.nanmean(hd_vals) - np.nanmean(wt_vals)
                        if len(wt_vals) > 0 and len(hd_vals) > 0
                        else np.nan
                    ),
                    "p_value": p_value,
                    "star": p_to_star(p_value),
                }
            )

    stats_df = pd.DataFrame(stats_rows)

    stats_csv = OUT_DIR / "Fig6B_selected_syllable_duration_stats.csv"
    stats_df.to_csv(stats_csv, index=False)

    print("\nDuration stats:")
    print(stats_df)

    print("\nSaved stats:")
    print(stats_csv)

    return stats_df


# ============================================================
# 9. Plot Figure 6A
# ============================================================

def plot_panel_A(ax, contribution_df, feature_order):
    """
    Figure 6A:
    Full duration contribution bubble heatmap.

    x-axis = top duration features from 6mo/9mo union
    y-axis = age
    color = HD − WT contribution
    size = mean absolute contribution
    """
    feature_to_x = {
        feature: i
        for i, feature in enumerate(feature_order)
    }

    # Put first age on top.
    y_pos_map = {
        age: len(AGE_ORDER) - 1 - i
        for i, age in enumerate(AGE_ORDER)
    }

    plot_df = contribution_df.copy()
    plot_df["feature_str"] = plot_df["feature"].astype(str)
    plot_df["x"] = plot_df["feature_str"].map(feature_to_x)
    plot_df["y"] = plot_df["age"].astype(str).map(y_pos_map)

    max_importance = plot_df["mean_abs_contribution"].max()

    if not np.isfinite(max_importance) or max_importance <= 0:
        max_importance = 1.0

    plot_df["bubble_size"] = BUBBLE_MIN_SIZE + (
        BUBBLE_MAX_SIZE - BUBBLE_MIN_SIZE
    ) * (plot_df["mean_abs_contribution"] / max_importance)

    # Grid lines
    for x in range(len(feature_order)):
        ax.axvline(
            x,
            color="#E6E6E6",
            linewidth=0.45,
            zorder=0,
        )

    for y in y_pos_map.values():
        ax.axhline(
            y,
            color="#EFEFEF",
            linewidth=0.8,
            zorder=0,
        )

    scatter = ax.scatter(
        plot_df["x"],
        plot_df["y"],
        s=plot_df["bubble_size"],
        c=plot_df["HD_minus_WT_contribution"],
        cmap=BUBBLE_CMAP,
        vmin=BUBBLE_VMIN,
        vmax=BUBBLE_VMAX,
        edgecolor="black",
        linewidth=0.45,
        alpha=0.85,
        zorder=3,
    )

    xticklabels = [
        f"S{extract_syllable_id(feature)}"
        for feature in feature_order
    ]

    ax.set_xlim(-0.8, len(feature_order) - 0.2)
    ax.set_ylim(-0.6, len(AGE_ORDER) - 0.4)

    ax.set_xticks(range(len(feature_order)))
    ax.set_xticklabels(
        xticklabels,
        rotation=60,
        ha="right",
        fontsize=8,
    )

    ax.set_yticks([y_pos_map[age] for age in AGE_ORDER])
    ax.set_yticklabels(AGE_ORDER, fontsize=10)

    ax.set_xlabel("Syllable mean duration features", fontsize=11)
    ax.set_ylabel("Age", fontsize=11)

    ax.set_title(
        "Duration signature progression\n"
        "color = HD − WT contribution, size = importance",
        fontsize=12,
    )

    # Colorbar
    cbar = plt.colorbar(
        scatter,
        ax=ax,
        fraction=0.022,
        pad=0.012,
    )

    cbar.set_label("HD − WT contribution", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    # Bubble size legend
    legend_values = [
        max_importance * 0.25,
        max_importance * 0.50,
        max_importance * 1.00,
    ]

    legend_sizes = [
        BUBBLE_MIN_SIZE
        + (BUBBLE_MAX_SIZE - BUBBLE_MIN_SIZE) * (v / max_importance)
        for v in legend_values
    ]

    handles = [
        ax.scatter(
            [],
            [],
            s=s,
            facecolor="white",
            edgecolor="black",
            linewidth=0.6,
        )
        for s in legend_sizes
    ]

    labels = [f"{v:.2f}" for v in legend_values]

    ax.legend(
        handles,
        labels,
        title="Mean abs.\ncontribution",
        frameon=False,
        fontsize=8,
        title_fontsize=8,
        loc="upper left",
        bbox_to_anchor=(1.08, 1.02),
        borderaxespad=0,
    )

    ax.text(
        -0.06,
        1.08,
        "A",
        transform=ax.transAxes,
        fontsize=18,
        fontweight="bold",
        va="bottom",
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return ax


# ============================================================
# 10. Plot Figure 6B
# ============================================================

def plot_single_syllable_boxplot(ax, clean_df, stats_df, syllable):
    sub = clean_df[clean_df["syllable"] == syllable].copy()

    x_positions = [0, 1, 3, 4]
    labels = ["6mo\nWT", "6mo\nHD", "9mo\nWT", "9mo\nHD"]

    plot_data = []

    for age in AGE_ORDER:
        for group in GROUP_ORDER:
            vals = (
                sub.loc[
                    (sub["age"] == age) & (sub["group"] == group),
                    "mean_duration",
                ]
                .dropna()
                .astype(float)
                .values
            )
            plot_data.append(vals)

    bp = ax.boxplot(
        plot_data,
        positions=x_positions,
        widths=0.56,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="black", linewidth=1.2),
        whiskerprops=dict(color="#555555", linewidth=1.0),
        capprops=dict(color="#555555", linewidth=1.0),
        boxprops=dict(edgecolor="#555555", linewidth=1.0),
    )

    box_colors = [WT_FILL, HD_FILL, WT_FILL, HD_FILL]

    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.72)

    # Scatter dots
    rng = np.random.default_rng(1000 + int(syllable))

    point_colors = [WT_POINT, HD_POINT, WT_POINT, HD_POINT]

    for i, vals in enumerate(plot_data):
        if len(vals) == 0:
            continue

        jitter = rng.normal(
            0,
            0.055,
            size=len(vals),
        )

        ax.scatter(
            np.full(len(vals), x_positions[i]) + jitter,
            vals,
            s=16,
            color=point_colors[i],
            alpha=0.78,
            edgecolor="none",
            zorder=3,
        )

    # Separator between ages
    ax.axvline(
        2,
        color="#BFBFBF",
        linestyle="--",
        linewidth=0.8,
        alpha=0.8,
    )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, fontsize=10)

    ax.set_ylabel("Mean duration", fontsize=11)
    ax.set_title(f"Syllable {syllable}", fontsize=12)

    # Significance bars
    valid_arrays = [v for v in plot_data if len(v) > 0]

    if len(valid_arrays) > 0:
        all_values = np.concatenate(valid_arrays)
    else:
        all_values = np.array([0, 1])

    y_min = np.nanmin(all_values)
    y_max = np.nanmax(all_values)
    y_range = y_max - y_min if y_max > y_min else 1.0

    ax.set_ylim(
        y_min - 0.08 * y_range,
        y_max + 0.38 * y_range,
    )

    # 6mo comparison
    star6 = stats_df.loc[
        (stats_df["syllable"] == syllable)
        & (stats_df["age"] == AGE_ORDER[0]),
        "star",
    ]

    if len(star6) > 0:
        add_sig_bar(
            ax,
            0,
            1,
            y_max + 0.08 * y_range,
            star6.iloc[0],
        )

    # 9mo comparison
    star9 = stats_df.loc[
        (stats_df["syllable"] == syllable)
        & (stats_df["age"] == AGE_ORDER[1]),
        "star",
    ]

    if len(star9) > 0:
        add_sig_bar(
            ax,
            3,
            4,
            y_max + 0.23 * y_range,
            star9.iloc[0],
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return ax


# ============================================================
# 11. Make combined Figure 6A/B
# ============================================================

def make_figure(contribution_df, feature_order, clean_df, stats_df):
    fig = plt.figure(figsize=(FIG_W, FIG_H))

    gs = fig.add_gridspec(
        nrows=2,
        ncols=3,
        height_ratios=[PANEL_A_RATIO, PANEL_B_RATIO],
        hspace=0.72,
        wspace=0.40,
    )

    axA = fig.add_subplot(gs[0, :])

    plot_panel_A(
        ax=axA,
        contribution_df=contribution_df,
        feature_order=feature_order,
    )

    box_axes = [
        fig.add_subplot(gs[1, i])
        for i in range(3)
    ]

    for ax, syllable in zip(box_axes, SELECTED_SYLLABLES_FOR_PANEL_B):
        plot_single_syllable_boxplot(
            ax=ax,
            clean_df=clean_df,
            stats_df=stats_df,
            syllable=syllable,
        )

    box_axes[0].text(
        -0.16,
        1.08,
        "B",
        transform=box_axes[0].transAxes,
        fontsize=18,
        fontweight="bold",
        va="bottom",
    )

    plt.tight_layout()

    save_fig(
        fig,
        "Fig5D_E_duration_contribution_and_examples",
    )

    plt.show()


# ============================================================
# 12. Main
# ============================================================

def main():
    print("==============================================")
    print("Figure 6A/B")
    print("A = full duration contribution bubble heatmap")
    print("B = selected representative syllable duration boxplots")
    print("==============================================")

    print("\nInput 15-min feature matrix:")
    print(FEATURE_15MIN_CSV)

    print("\nFeature importance paths:")
    for age, path in FI_PATHS.items():
        print(age, path)

    print("\nOutput dir:")
    print(OUT_DIR)

    print("\nPanel A top N per age:")
    print(TOP_N_EACH_AGE_FOR_PANEL_A)

    print("\nPanel B selected syllables:")
    print(SELECTED_SYLLABLES_FOR_PANEL_B)

    fi_all = load_feature_importance_tables()

    print("\nLoaded feature importance:")
    print(fi_all.shape)
    print(fi_all.head())

    contribution_df, feature_order = prepare_panel_A_contribution(fi_all)

    print("\nPanel A feature order:")
    print([f"S{extract_syllable_id(f)}" for f in feature_order])

    df_feat = load_feature_matrix()

    print("\nLoaded 15-min feature matrix:")
    print(df_feat.shape)

    print("\nAge × group counts:")
    print(
        df_feat
        .groupby(["age", "group"])
        .agg(
            n_mice=("name", "nunique"),
            n_bins=("merged_bin_idx", "size"),
        )
        .reset_index()
    )

    _, duration_long_clean = prepare_panel_B_duration_long(
        df_feat=df_feat,
    )

    stats_df = compute_duration_stats(
        clean_df=duration_long_clean,
    )

    make_figure(
        contribution_df=contribution_df,
        feature_order=feature_order,
        clean_df=duration_long_clean,
        stats_df=stats_df,
    )

    print("\nDone.")


if __name__ == "__main__":
    main()