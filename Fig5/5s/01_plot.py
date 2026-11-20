# Manuscript panel: Fig 5E support
# Renamed for bioRxiv figure order (Du et al., 2026)
# ============================================================
# Figure 6C
# Staggered duration effect trajectory plot
# ============================================================
#
# Goal:
#   Show how raw HD − WT duration effects of top 9mo
#   duration features change from 6mo to 9mo.
#
# Figure:
#   x-axis = age, 6mo -> 9mo
#   y-axis = HD − WT mean duration
#   dot size = mean absolute contribution
#   dot / line color = direction of 9mo HD − WT effect
#
# Important:
#   y_plot is staggered only for visualization.
#   Raw values are saved in the output table.
#
# Inputs:
#   cfg.yaml
#
# Outputs:
#   output/support_duration_effect_duration_effect_trajectory_table.csv
#   output/support_duration_effect_duration_effect_trajectory_plot_staggered.png
#   output/support_duration_effect_duration_effect_trajectory_plot_staggered.pdf
#   output/support_duration_effect_duration_effect_trajectory_plot_staggered.tiff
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

N_SHOW = int(config["analysis"]["n_show"])
DURATION_PREFIX = str(config["analysis"]["duration_feature_prefix"])

REMOVE_OUTLIERS = bool(config["analysis"].get("remove_outliers", True))
IQR_MULTIPLIER = float(config["analysis"].get("iqr_multiplier", 1.5))
STAT_TEST = str(config["analysis"].get("statistical_test", "mannwhitneyu")).lower()

STAGGER_MIN_GAP = float(config["analysis"].get("stagger_min_gap", 0.35))

DPI = int(config["figure"]["dpi"])
FONT = config["figure"]["font"]

FIG_W = float(config["figure"]["figsize_width"])
FIG_H = float(config["figure"]["figsize_height"])

MIN_SIZE = float(config["figure"]["min_dot_size"])
MAX_SIZE = float(config["figure"]["max_dot_size"])

XLIM_MIN = float(config["figure"]["xlim_min"])
XLIM_MAX = float(config["figure"]["xlim_max"])

HD_LONGER_COLOR = config["colors"]["HD_longer"]
HD_SHORTER_COLOR = config["colors"]["HD_shorter"]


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


def remove_outliers_iqr(values, multiplier=1.5):
    arr = pd.Series(values).dropna().astype(float)

    if len(arr) < 4:
        return arr.values

    q1 = arr.quantile(0.25)
    q3 = arr.quantile(0.75)
    iqr = q3 - q1

    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr

    return arr[(arr >= lower) & (arr <= upper)].values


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

    print("\nSaved:")
    print(png_path)
    print(pdf_path)
    print(tiff_path)


# ============================================================
# 4. Load inputs
# ============================================================

def load_feature_importance(age):
    path = FI_PATHS[age]

    if not path.exists():
        raise FileNotFoundError(
            f"Cannot find feature importance file for {age}:\n{path}"
        )

    df = pd.read_csv(path)

    required_cols = [
        "rank",
        "feature",
        "mean_abs_contribution",
        "HD_minus_WT_contribution",
    ]

    missing = [c for c in required_cols if c not in df.columns]

    if missing:
        raise ValueError(
            f"{age} feature_importance.csv missing columns: {missing}\n"
            f"Current columns: {df.columns.tolist()}"
        )

    df = df[required_cols].copy()
    df["age"] = age
    df["syllable_id"] = df["feature"].apply(extract_syllable_id)

    df = df.dropna(subset=["syllable_id"]).copy()
    df["syllable_id"] = df["syllable_id"].astype(int)

    df["rank"] = pd.to_numeric(df["rank"], errors="coerce")
    df["mean_abs_contribution"] = pd.to_numeric(
        df["mean_abs_contribution"],
        errors="coerce",
    )
    df["HD_minus_WT_contribution"] = pd.to_numeric(
        df["HD_minus_WT_contribution"],
        errors="coerce",
    )

    df = df.sort_values("rank").reset_index(drop=True)

    return df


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
            f"Feature matrix missing columns: {missing}\n"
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
            "Feature matrix is empty after filtering age and group."
        )

    return df


# ============================================================
# 5. Compute raw HD − WT duration effect
# ============================================================

def compute_effect_table(fi6, fi9, df_feat):
    """
    Use top N 9mo duration features and compute raw HD−WT
    duration differences at 6mo and 9mo.
    """
    selected_features = fi9.head(N_SHOW)["feature"].tolist()
    selected_features = [
        f for f in selected_features
        if f in df_feat.columns
    ]

    if len(selected_features) == 0:
        raise ValueError(
            "No selected top 9mo duration features were found "
            "in the 15-min feature matrix."
        )

    effect_rows = []

    for feat in selected_features:
        sid = extract_syllable_id(feat)

        for age in AGE_ORDER:
            wt_raw = (
                df_feat[
                    (df_feat["age"] == age)
                    & (df_feat["group"] == "WT")
                ][feat]
                .dropna()
                .astype(float)
                .values
            )

            hd_raw = (
                df_feat[
                    (df_feat["age"] == age)
                    & (df_feat["group"] == "HD")
                ][feat]
                .dropna()
                .astype(float)
                .values
            )

            if REMOVE_OUTLIERS:
                wt_vals = remove_outliers_iqr(
                    wt_raw,
                    multiplier=IQR_MULTIPLIER,
                )

                hd_vals = remove_outliers_iqr(
                    hd_raw,
                    multiplier=IQR_MULTIPLIER,
                )

            else:
                wt_vals = wt_raw
                hd_vals = hd_raw

            wt_mean = np.nanmean(wt_vals) if len(wt_vals) > 0 else np.nan
            hd_mean = np.nanmean(hd_vals) if len(hd_vals) > 0 else np.nan

            diff = hd_mean - wt_mean

            p_value = np.nan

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

            if age == "6mo":
                tmp = fi6[fi6["feature"] == feat]
            elif age == "9mo":
                tmp = fi9[fi9["feature"] == feat]
            else:
                tmp = pd.DataFrame()

            if len(tmp) > 0:
                mean_abs_contribution = float(
                    tmp["mean_abs_contribution"].iloc[0]
                )
                model_direction = float(
                    tmp["HD_minus_WT_contribution"].iloc[0]
                )
                rank = tmp["rank"].iloc[0]
            else:
                mean_abs_contribution = 0.0
                model_direction = 0.0
                rank = np.nan

            effect_rows.append(
                {
                    "feature": feat,
                    "syllable_id": sid,
                    "age": age,
                    "WT_n": len(wt_vals),
                    "HD_n": len(hd_vals),
                    "WT_mean": wt_mean,
                    "HD_mean": hd_mean,
                    "HD_minus_WT_raw_duration": diff,
                    "p_value": p_value,
                    "significance": p_to_star(p_value),
                    "mean_abs_contribution": mean_abs_contribution,
                    "model_HD_minus_WT_contribution": model_direction,
                    "rank": rank,
                }
            )

    effect_df = pd.DataFrame(effect_rows)

    effect_csv = OUT_DIR / "support_duration_effect_duration_effect_trajectory_table.csv"
    effect_df.to_csv(effect_csv, index=False)

    print("\nEffect table:")
    print(effect_df)

    print("\nSaved effect table:")
    print(effect_csv)

    return effect_df


# ============================================================
# 6. Prepare staggered plotting dataframe
# ============================================================

def add_dot_size(effect_df):
    max_contrib = effect_df["mean_abs_contribution"].max()

    if max_contrib == 0 or not np.isfinite(max_contrib):
        max_contrib = 1.0

    effect_df = effect_df.copy()

    effect_df["dot_size"] = MIN_SIZE + MAX_SIZE * (
        effect_df["mean_abs_contribution"] / max_contrib
    )

    return effect_df, max_contrib


def get_feature_order(effect_df):
    """
    Order features by 9mo HD−WT raw duration effect.
    """
    order_df = (
        effect_df[effect_df["age"] == "9mo"]
        .assign(
            abs_effect=lambda x: x["HD_minus_WT_raw_duration"].abs()
        )
        .sort_values(
            ["HD_minus_WT_raw_duration", "abs_effect"],
            ascending=[False, False],
        )
    )

    feature_order = order_df["feature"].tolist()

    return feature_order


def apply_staggering(effect_df):
    """
    Create y_plot for visualization only.

    Raw y-values remain unchanged in HD_minus_WT_raw_duration.
    """
    plot_df = effect_df.copy()

    plot_df["y_plot"] = plot_df["HD_minus_WT_raw_duration"]

    for age in AGE_ORDER:
        sub = (
            plot_df[plot_df["age"] == age]
            .sort_values("HD_minus_WT_raw_duration", ascending=False)
            .reset_index(drop=True)
            .copy()
        )

        y_adj = []
        prev_y = None

        for y in sub["HD_minus_WT_raw_duration"]:
            if prev_y is None:
                y_new = y
            else:
                if (prev_y - y) < STAGGER_MIN_GAP:
                    y_new = prev_y - STAGGER_MIN_GAP
                else:
                    y_new = y

            y_adj.append(y_new)
            prev_y = y_new

        sub["y_plot"] = y_adj

        mapping = sub.set_index("feature")["y_plot"].to_dict()

        plot_df.loc[
            plot_df["age"] == age,
            "y_plot",
        ] = plot_df.loc[
            plot_df["age"] == age,
            "feature",
        ].map(mapping)

    age_to_x = {
        AGE_ORDER[0]: 0,
        AGE_ORDER[1]: 1,
    }

    plot_df["x"] = plot_df["age"].map(age_to_x)

    plot_csv = OUT_DIR / "support_duration_effect_duration_effect_trajectory_plot_df_staggered.csv"
    plot_df.to_csv(plot_csv, index=False)

    print("\nSaved staggered plot dataframe:")
    print(plot_csv)

    return plot_df


# ============================================================
# 7. Plot Figure 6C
# ============================================================

def plot_trajectory(plot_df, feature_order, max_contrib):
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))

    for feat in feature_order:
        sub = plot_df[
            plot_df["feature"] == feat
        ].sort_values("x").copy()

        if sub.empty:
            continue

        sid = int(extract_syllable_id(feat))

        diff_9 = sub[
            sub["age"] == AGE_ORDER[1]
        ]["HD_minus_WT_raw_duration"].iloc[0]

        line_color = (
            HD_LONGER_COLOR
            if diff_9 > 0
            else HD_SHORTER_COLOR
        )

        ax.plot(
            sub["x"].values,
            sub["y_plot"].values,
            color=line_color,
            linewidth=1.5,
            alpha=0.75,
            zorder=1,
        )

        for _, r in sub.iterrows():
            dot_color = (
                HD_LONGER_COLOR
                if r["HD_minus_WT_raw_duration"] > 0
                else HD_SHORTER_COLOR
            )

            ax.scatter(
                r["x"],
                r["y_plot"],
                s=r["dot_size"],
                color=dot_color,
                edgecolor="black",
                linewidth=0.6,
                alpha=0.82,
                zorder=3,
            )

            if r["significance"] not in ["ns", "nd"]:
                ax.text(
                    r["x"],
                    r["y_plot"],
                    r["significance"],
                    ha="center",
                    va="center",
                    fontsize=7,
                    fontweight="bold",
                    color="white",
                    zorder=4,
                )

        # Right-side label at 9mo staggered y
        y_label = sub[
            sub["age"] == AGE_ORDER[1]
        ]["y_plot"].iloc[0]

        ax.text(
            1.08,
            y_label,
            f"S{sid}",
            fontsize=8.5,
            va="center",
            ha="left",
            color=line_color,
            fontweight="bold",
        )

    # Zero line
    ax.axhline(
        0,
        color="gray",
        linestyle="--",
        linewidth=0.9,
    )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(AGE_ORDER, fontsize=11)

    ax.set_xlim(XLIM_MIN, XLIM_MAX)

    ymin = plot_df["y_plot"].min() - 0.5
    ymax = plot_df["y_plot"].max() + 0.5

    ax.set_ylim(ymin, ymax)

    ax.set_ylabel("HD − WT mean duration", fontsize=11)

    ax.set_title(
        "Age-dependent duration effect trajectories",
        fontsize=12,
    )

    ax.text(
        XLIM_MIN + 0.02,
        ymax - 0.1,
        "HD longer",
        ha="left",
        va="top",
        fontsize=9,
        color=HD_LONGER_COLOR,
        fontweight="bold",
    )

    ax.text(
        XLIM_MIN + 0.02,
        ymin + 0.1,
        "HD shorter",
        ha="left",
        va="bottom",
        fontsize=9,
        color=HD_SHORTER_COLOR,
        fontweight="bold",
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --------------------------------------------------------
    # Manual size legend
    # --------------------------------------------------------
    legend_values = [
        max_contrib * 0.25,
        max_contrib * 0.50,
        max_contrib * 1.00,
    ]

    legend_sizes = [
        MIN_SIZE + MAX_SIZE * (v / max_contrib)
        for v in legend_values
    ]

    x0 = 1.20
    y0 = 0.90

    ax.text(
        x0,
        y0 + 0.08,
        "Mean abs.\ncontribution",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        fontweight="bold",
    )

    for i, (v, s) in enumerate(zip(legend_values, legend_sizes)):
        yy = y0 - i * 0.10

        ax.scatter(
            [x0 + 0.03],
            [yy],
            s=s,
            transform=ax.transAxes,
            facecolor="white",
            edgecolor="black",
            linewidth=0.6,
            clip_on=False,
        )

        ax.text(
            x0 + 0.10,
            yy,
            f"{v:.2f}",
            transform=ax.transAxes,
            ha="left",
            va="center",
            fontsize=8,
        )

    ax.text(
        -0.13,
        1.04,
        "C",
        transform=ax.transAxes,
        fontsize=18,
        fontweight="bold",
        va="bottom",
    )

    plt.tight_layout()

    save_fig(
        fig,
        "support_duration_effect_duration_effect_trajectory_plot_staggered",
    )

    plt.show()


# ============================================================
# 8. Main
# ============================================================

def main():
    print("==============================================")
    print("Figure 6C")
    print("Age-dependent duration effect trajectories")
    print("==============================================")

    print("\nInput feature matrix:")
    print(FEATURE_15MIN_CSV)

    print("\nFeature importance paths:")
    for age, path in FI_PATHS.items():
        print(age, path)

    print("\nOutput dir:")
    print(OUT_DIR)

    fi6 = load_feature_importance("6mo")
    fi9 = load_feature_importance("9mo")
    df_feat = load_feature_matrix()

    print("\nLoaded feature importance:")
    print("6mo:", fi6.shape)
    print("9mo:", fi9.shape)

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

    effect_df = compute_effect_table(
        fi6=fi6,
        fi9=fi9,
        df_feat=df_feat,
    )

    effect_df, max_contrib = add_dot_size(effect_df)

    feature_order = get_feature_order(effect_df)

    print("\nFeature order:")
    print([f"S{extract_syllable_id(f)}" for f in feature_order])

    plot_df = apply_staggering(effect_df)

    plot_trajectory(
        plot_df=plot_df,
        feature_order=feature_order,
        max_contrib=max_contrib,
    )

    print("\nDone.")


if __name__ == "__main__":
    main()