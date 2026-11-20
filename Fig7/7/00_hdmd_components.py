# Manuscript panel: Fig 7A–B, 7F (+ S6 support)
# Renamed for bioRxiv figure order (Du et al., 2026)
# ============================================================
# Figure 8D
# HD motor dysfunction (HDMD) score
# ============================================================
#
# Data unit:
#   one mouse × one 15-min bin = one bin-level score
#
# Final main output:
#   mouse-level HDMD score for pathology correlation
#
# Score components:
#   1. Duration remodeling score
#   2. Hub shift score
#   3. Transition entropy score
#
# HDMD score =
#   mean[
#       z(Duration remodeling score),
#       z(Hub shift score),
#       z(Transition entropy)
#   ]
#
# Main figure:
#   Fig7_hdmd_score_across_age_mouse_level.png/pdf/tiff
#
# Main CSV:
#   Fig7_hdmd_score_mouse_level_for_pathology_correlation.csv
# ============================================================

from pathlib import Path
import re

import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import networkx as nx

from scipy.stats import mannwhitneyu, ttest_ind


# ============================================================
# 1. Load configuration
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_FILE = SCRIPT_DIR / "upstream_cfg.yaml"

with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)


def resolve_path(path_str):
    p = Path(path_str)
    if p.is_absolute():
        return p.resolve()
    return (SCRIPT_DIR / p).resolve()


FEATURE_15MIN_CSV = resolve_path(
    config["input_files"]["feature_matrix_15min"]
)

OUT_DIR = resolve_path(config["output_dir"])
OUT_DIR.mkdir(parents=True, exist_ok=True)

AGE_ORDER = [str(x) for x in config["analysis"]["age_order"]]
GROUP_ORDER = [str(x) for x in config["analysis"]["group_order"]]

DURATION_PREFIX = str(config["analysis"]["duration_feature_prefix"])

CLUSTER_TRANS_PREFIX = str(
    config["analysis"].get("cluster_transition_prefix", "cluster_trans_")
)

CLUSTER_TRANS_SUFFIX = str(
    config["analysis"].get("cluster_transition_suffix", "_noself")
)

HD_LONGER_SYLLABLES = [
    int(x) for x in config["analysis"]["HD_longer_syllables"]
]

HD_SHORTER_SYLLABLES = [
    int(x) for x in config["analysis"]["HD_shorter_syllables"]
]

HD_ASSOCIATED_CLUSTERS_CANDIDATE = [
    str(x) for x in config["analysis"]["HD_associated_clusters"]
]

WT_ASSOCIATED_CLUSTERS_CANDIDATE = [
    str(x) for x in config["analysis"]["WT_associated_clusters"]
]

REMOVE_OUTLIERS = bool(config["analysis"].get("remove_outliers", True))
IQR_MULTIPLIER = float(config["analysis"].get("iqr_multiplier", 1.5))
STAT_TEST = str(config["analysis"].get("statistical_test", "mannwhitneyu")).lower()

DPI = int(config["figure"]["dpi"])
FONT = str(config["figure"]["font"])

FIG_W = float(config["figure"].get("figsize_width", 6.0))
FIG_H = float(config["figure"].get("figsize_height", 4.4))

BOX_WIDTH = float(config["figure"].get("box_width", 0.55))
AGE_SPACING = float(config["figure"].get("age_spacing", 2.2))
GROUP_OFFSET = float(config["figure"].get("group_offset", 0.35))

WT_FILL = config["colors"]["WT_fill"]
WT_POINT = config["colors"]["WT_point"]
HD_FILL = config["colors"]["HD_fill"]
HD_POINT = config["colors"]["HD_point"]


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


def parse_cluster_transition_feature(feat):
    """
    Expected examples:
        cluster_trans_C3_to_Rear_noself
        cluster_trans_Rear_to_C8_noself
        cluster_trans_C9_to_C2_noself
    """
    pattern = (
        rf"{re.escape(CLUSTER_TRANS_PREFIX)}"
        rf"(.+?)_to_(.+?)"
        rf"{re.escape(CLUSTER_TRANS_SUFFIX)}"
    )

    m = re.match(pattern, str(feat))

    if m is None:
        return None, None

    return m.group(1), m.group(2)


def build_matrix_from_row(row, edge_df, clusters):
    mat = pd.DataFrame(
        0.0,
        index=clusters,
        columns=clusters,
    )

    for _, e in edge_df.iterrows():
        feat = e["feature"]
        src = e["source"]
        tgt = e["target"]

        if feat in row.index:
            val = pd.to_numeric(row[feat], errors="coerce")

            if pd.isna(val):
                val = 0.0

            mat.loc[src, tgt] = float(val)

    return mat


def build_graph_from_matrix(mat):
    G = nx.DiGraph()

    for src in mat.index:
        G.add_node(src)

    for src in mat.index:
        for tgt in mat.columns:
            w = float(mat.loc[src, tgt])

            if np.isfinite(w) and w > 0:
                G.add_edge(
                    src,
                    tgt,
                    weight=w,
                )

    return G


def transition_entropy_from_probs(probs, eps=1e-12):
    probs = np.asarray(probs, dtype=float)
    probs = probs[np.isfinite(probs)]
    probs = probs[probs > 0]

    if len(probs) == 0:
        return np.nan

    probs = probs / probs.sum()

    return -np.sum(probs * np.log2(probs + eps))


def zscore_series(s):
    s = pd.to_numeric(s, errors="coerce")

    mu = s.mean()
    sd = s.std(ddof=0)

    if sd == 0 or not np.isfinite(sd):
        return pd.Series(
            np.zeros(len(s)),
            index=s.index,
        )

    return (s - mu) / sd


def remove_outliers_iqr(values, multiplier=1.5):
    arr = pd.Series(values).dropna().astype(float)

    if len(arr) < 4:
        return arr.values

    q1 = arr.quantile(0.25)
    q3 = arr.quantile(0.75)
    iqr = q3 - q1

    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr

    return arr[
        (arr >= lower)
        & (arr <= upper)
    ].values


def clean_values(values):
    vals = pd.Series(values).dropna().astype(float).values

    if REMOVE_OUTLIERS:
        vals = remove_outliers_iqr(
            vals,
            multiplier=IQR_MULTIPLIER,
        )

    return vals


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
# 4. Load feature matrix
# ============================================================

def load_feature_matrix():
    if not FEATURE_15MIN_CSV.exists():
        raise FileNotFoundError(
            f"Cannot find feature matrix:\n{FEATURE_15MIN_CSV}"
        )

    df = pd.read_csv(FEATURE_15MIN_CSV)

    required_cols = ["age", "group", "name"]

    missing = [
        c for c in required_cols
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Feature matrix missing columns: {missing}\n"
            f"Current columns: {df.columns.tolist()}"
        )

    if "merged_bin_idx" not in df.columns:
        if "time_bin_idx" in df.columns:
            df["merged_bin_idx"] = df["time_bin_idx"]
        elif "bin_id" in df.columns:
            df["merged_bin_idx"] = df["bin_id"]
        else:
            df["merged_bin_idx"] = np.arange(len(df))

    df["age"] = df["age"].map(normalize_age)
    df["group"] = df["group"].map(normalize_group)
    df["name"] = df["name"].astype(str)

    df = df[
        df["age"].isin(AGE_ORDER)
        & df["group"].isin(GROUP_ORDER)
    ].copy().reset_index(drop=True)

    if df.empty:
        raise ValueError(
            "Feature matrix is empty after age/group filtering."
        )

    print("\nFeature matrix loaded:")
    print(FEATURE_15MIN_CSV)
    print("Shape:", df.shape)

    print("\nAge × group summary:")
    print(
        df
        .groupby(["age", "group"])
        .agg(
            n_mice=("name", "nunique"),
            n_bins=("name", "size"),
        )
        .reset_index()
    )

    return df


# ============================================================
# 5. Prepare score components
# ============================================================

def prepare_duration_features(df):
    hd_longer_features = [
        f"{DURATION_PREFIX}{s}"
        for s in HD_LONGER_SYLLABLES
    ]

    hd_shorter_features = [
        f"{DURATION_PREFIX}{s}"
        for s in HD_SHORTER_SYLLABLES
    ]

    hd_longer_features = [
        f for f in hd_longer_features
        if f in df.columns
    ]

    hd_shorter_features = [
        f for f in hd_shorter_features
        if f in df.columns
    ]

    print("\nHD-longer duration features used:")
    print(hd_longer_features)

    print("\nHD-shorter duration features used:")
    print(hd_shorter_features)

    if len(hd_longer_features) == 0:
        raise ValueError(
            "No HD-longer duration features found in feature matrix."
        )

    if len(hd_shorter_features) == 0:
        raise ValueError(
            "No HD-shorter duration features found in feature matrix."
        )

    return hd_longer_features, hd_shorter_features


def prepare_cluster_transition_features(df):
    cluster_trans_cols = [
        c for c in df.columns
        if str(c).startswith(CLUSTER_TRANS_PREFIX)
        and str(c).endswith(CLUSTER_TRANS_SUFFIX)
    ]

    if len(cluster_trans_cols) == 0:
        raise ValueError(
            f"No cluster transition columns found using prefix "
            f"{CLUSTER_TRANS_PREFIX} and suffix {CLUSTER_TRANS_SUFFIX}."
        )

    edges = []

    for col in cluster_trans_cols:
        src, tgt = parse_cluster_transition_feature(col)

        if src is not None:
            edges.append(
                (col, src, tgt)
            )

    edge_df = pd.DataFrame(
        edges,
        columns=["feature", "source", "target"],
    )

    if edge_df.empty:
        raise ValueError(
            "Could not parse cluster transition features."
        )

    clusters = sorted(
        list(
            set(edge_df["source"])
            .union(set(edge_df["target"]))
        ),
        key=lambda x: (x != "Rear", x),
    )

    hd_associated_clusters = [
        c for c in HD_ASSOCIATED_CLUSTERS_CANDIDATE
        if c in clusters
    ]

    wt_associated_clusters = [
        c for c in WT_ASSOCIATED_CLUSTERS_CANDIDATE
        if c in clusters
    ]

    print("\nDetected clusters:")
    print(clusters)

    print("\nHD-associated hub clusters used:")
    print(hd_associated_clusters)

    print("\nWT-associated hub clusters used:")
    print(wt_associated_clusters)

    if len(hd_associated_clusters) == 0:
        raise ValueError(
            "No HD-associated clusters found."
        )

    if len(wt_associated_clusters) == 0:
        raise ValueError(
            "No WT-associated clusters found."
        )

    edge_df.to_csv(
        OUT_DIR / "Fig7_cluster_transition_feature_annotation.csv",
        index=False,
    )

    return (
        cluster_trans_cols,
        edge_df,
        clusters,
        hd_associated_clusters,
        wt_associated_clusters,
    )


# ============================================================
# 6. Calculate bin-level score components
# ============================================================

def calculate_bin_level_scores(
    df,
    hd_longer_features,
    hd_shorter_features,
    edge_df,
    clusters,
    hd_associated_clusters,
    wt_associated_clusters,
):
    score_rows = []
    pagerank_rows = []

    df_z = df.copy()

    duration_features_all = (
        hd_longer_features
        + hd_shorter_features
    )

    for feat in duration_features_all:
        df_z[f"{feat}_z"] = zscore_series(
            df_z[feat]
        )

    for idx, row in df_z.iterrows():
        age = row["age"]
        group = row["group"]
        mouse = row["name"]
        bin_id = row["merged_bin_idx"]

        # ----------------------------------------------------
        # Component 1: duration remodeling score
        # ----------------------------------------------------
        hd_longer_vals = [
            row[f"{feat}_z"]
            for feat in hd_longer_features
            if f"{feat}_z" in row.index
        ]

        hd_shorter_vals = [
            row[f"{feat}_z"]
            for feat in hd_shorter_features
            if f"{feat}_z" in row.index
        ]

        duration_longer_score = np.nanmean(
            hd_longer_vals
        )

        duration_shorter_score = np.nanmean(
            hd_shorter_vals
        )

        duration_remodeling_score = (
            duration_longer_score
            - duration_shorter_score
        )

        # ----------------------------------------------------
        # Component 2: PageRank hub shift
        # Component 3: transition entropy
        # ----------------------------------------------------
        mat = build_matrix_from_row(
            row=row,
            edge_df=edge_df,
            clusters=clusters,
        )

        mat_norm = mat.copy()
        row_sums = mat_norm.sum(axis=1)

        mat_norm = (
            mat_norm
            .div(row_sums.replace(0, np.nan), axis=0)
            .fillna(0)
        )

        G = build_graph_from_matrix(mat_norm)

        try:
            pagerank = nx.pagerank(
                G,
                weight="weight",
            )
        except Exception:
            pagerank = {
                c: np.nan
                for c in clusters
            }

        for c in clusters:
            pagerank_rows.append(
                {
                    "age": age,
                    "group": group,
                    "name": mouse,
                    "bin_id": bin_id,
                    "cluster": c,
                    "pagerank": pagerank.get(c, np.nan),
                }
            )

        hd_hub_score = np.nanmean(
            [
                pagerank.get(c, np.nan)
                for c in hd_associated_clusters
            ]
        )

        wt_hub_score = np.nanmean(
            [
                pagerank.get(c, np.nan)
                for c in wt_associated_clusters
            ]
        )

        hub_shift_score = (
            hd_hub_score
            - wt_hub_score
        )

        transition_entropy = transition_entropy_from_probs(
            mat.values.flatten()
        )

        score_rows.append(
            {
                "age": age,
                "group": group,
                "name": mouse,
                "bin_id": bin_id,

                "duration_longer_score": duration_longer_score,
                "duration_shorter_score": duration_shorter_score,
                "duration_remodeling_score": duration_remodeling_score,

                "HD_hub_score": hd_hub_score,
                "WT_hub_score": wt_hub_score,
                "hub_shift_score": hub_shift_score,

                "transition_entropy": transition_entropy,
            }
        )

    score_df = pd.DataFrame(score_rows)
    pagerank_long_df = pd.DataFrame(pagerank_rows)

    return score_df, pagerank_long_df


# ============================================================
# 7. Z-score components and calculate composite score
# ============================================================

def calculate_composite_scores(score_df):
    score_df = score_df.copy()

    score_df["duration_component_z"] = zscore_series(
        score_df["duration_remodeling_score"]
    )

    score_df["hub_shift_component_z"] = zscore_series(
        score_df["hub_shift_score"]
    )

    score_df["transition_entropy_component_z"] = zscore_series(
        score_df["transition_entropy"]
    )

    score_df["hdmd_score"] = score_df[
        [
            "duration_component_z",
            "hub_shift_component_z",
            "transition_entropy_component_z",
        ]
    ].mean(axis=1)

    score_df["transition_network_score"] = score_df[
        [
            "hub_shift_component_z",
            "transition_entropy_component_z",
        ]
    ].mean(axis=1)

    score_df.to_csv(
        OUT_DIR / "Fig7_hdmd_score_bin_level.csv",
        index=False,
    )

    print("\nBin-level score:")
    print(score_df.head())

    return score_df


# ============================================================
# 8. Aggregate to mouse-level
# ============================================================

def aggregate_to_mouse_level(score_df):
    mouse_score_df = (
        score_df
        .groupby(
            ["age", "group", "name"],
            as_index=False,
        )
        .agg(
            n_bins=("bin_id", "nunique"),

            duration_remodeling_score=(
                "duration_remodeling_score",
                "mean",
            ),
            hub_shift_score=(
                "hub_shift_score",
                "mean",
            ),
            transition_entropy=(
                "transition_entropy",
                "mean",
            ),

            duration_component_z=(
                "duration_component_z",
                "mean",
            ),
            hub_shift_component_z=(
                "hub_shift_component_z",
                "mean",
            ),
            transition_entropy_component_z=(
                "transition_entropy_component_z",
                "mean",
            ),

            hdmd_score=(
                "hdmd_score",
                "mean",
            ),
            transition_network_score=(
                "transition_network_score",
                "mean",
            ),
        )
    )

    out_csv = (
        OUT_DIR
        / "Fig7_hdmd_score_mouse_level_for_pathology_correlation.csv"
    )

    mouse_score_df.to_csv(
        out_csv,
        index=False,
    )

    print("\nMouse-level score:")
    print(mouse_score_df.head())

    print("\nSaved main pathology-correlation table:")
    print(out_csv)

    print("\nAge × group summary:")
    print(
        mouse_score_df
        .groupby(["age", "group"])
        .agg(
            n_mice=("name", "nunique"),
            mean_hdmd_score=("hdmd_score", "mean"),
            sem_hdmd_score=(
                "hdmd_score",
                lambda x: pd.Series(x).sem(),
            ),
            mean_transition_network_score=(
                "transition_network_score",
                "mean",
            ),
            sem_transition_network_score=(
                "transition_network_score",
                lambda x: pd.Series(x).sem(),
            ),
        )
        .reset_index()
    )

    return mouse_score_df


# ============================================================
# 9. Statistical summary
# ============================================================

def compute_mouse_level_stats(mouse_score_df):
    metrics_to_test = [
        "hdmd_score",
        "duration_remodeling_score",
        "hub_shift_score",
        "transition_entropy",
        "transition_network_score",
    ]

    stat_rows = []

    for metric in metrics_to_test:
        for age in AGE_ORDER:
            wt_raw = (
                mouse_score_df[
                    (mouse_score_df["age"] == age)
                    & (mouse_score_df["group"] == "WT")
                ][metric]
                .dropna()
                .values
            )

            hd_raw = (
                mouse_score_df[
                    (mouse_score_df["age"] == age)
                    & (mouse_score_df["group"] == "HD")
                ][metric]
                .dropna()
                .values
            )

            wt_vals = clean_values(wt_raw)
            hd_vals = clean_values(hd_raw)

            p = np.nan

            if len(wt_vals) >= 2 and len(hd_vals) >= 2:
                if STAT_TEST == "mannwhitneyu":
                    p = mannwhitneyu(
                        wt_vals,
                        hd_vals,
                        alternative="two-sided",
                    ).pvalue

                elif STAT_TEST in ["ttest", "t_test", "student_t"]:
                    p = ttest_ind(
                        wt_vals,
                        hd_vals,
                        equal_var=True,
                        nan_policy="omit",
                    ).pvalue

                elif STAT_TEST in ["welch", "welch_t"]:
                    p = ttest_ind(
                        wt_vals,
                        hd_vals,
                        equal_var=False,
                        nan_policy="omit",
                    ).pvalue

                else:
                    raise ValueError(
                        f"Unsupported statistical_test: {STAT_TEST}"
                    )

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
                    "WT_sem": pd.Series(wt_vals).sem() if len(wt_vals) > 1 else np.nan,
                    "HD_sem": pd.Series(hd_vals).sem() if len(hd_vals) > 1 else np.nan,
                    "HD_minus_WT": (
                        np.nanmean(hd_vals) - np.nanmean(wt_vals)
                        if len(wt_vals) > 0 and len(hd_vals) > 0
                        else np.nan
                    ),
                    "p_value": p,
                    "significance": p_to_star(p),
                }
            )

    stats_df = pd.DataFrame(stat_rows)

    stats_df.to_csv(
        OUT_DIR / "Fig7_hdmd_score_mouse_level_stats.csv",
        index=False,
    )

    print("\nMouse-level stats:")
    print(stats_df)

    return stats_df


# ============================================================
# 10. Plot helper
# ============================================================

def plot_mouse_metric_across_age(
    mouse_score_df,
    stats_df,
    metric,
    ylabel,
    title,
    out_prefix,
    add_zero_line=True,
    panel_label=None,
):
    x_base = np.arange(len(AGE_ORDER)) * AGE_SPACING
    offset = GROUP_OFFSET

    fig, ax = plt.subplots(
        figsize=(FIG_W, FIG_H)
    )

    data = []
    positions = []
    box_colors = []
    point_colors = []
    plot_info = []

    rng = np.random.default_rng(88)

    for i, age in enumerate(AGE_ORDER):
        for group, dx, fill, point in [
            ("WT", -offset, WT_FILL, WT_POINT),
            ("HD", offset, HD_FILL, HD_POINT),
        ]:
            vals_raw = (
                mouse_score_df[
                    (mouse_score_df["age"] == age)
                    & (mouse_score_df["group"] == group)
                ][metric]
                .dropna()
                .values
            )

            vals = clean_values(vals_raw)

            pos = x_base[i] + dx

            data.append(vals)
            positions.append(pos)
            box_colors.append(fill)
            point_colors.append(point)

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
        widths=BOX_WIDTH,
        patch_artist=True,
        showfliers=False,
    )

    for patch, color in zip(
        bp["boxes"],
        box_colors,
    ):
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
            rng.normal(
                pos,
                0.055,
                size=len(vals),
            ),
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

    valid_arrays = [
        v for v in data
        if len(v) > 0
    ]

    if len(valid_arrays) > 0:
        all_vals = np.concatenate(valid_arrays)
        ymin = np.nanmin(all_vals)
        ymax = np.nanmax(all_vals)
    else:
        ymin, ymax = 0, 1

    yrange = ymax - ymin if ymax > ymin else 1.0

    ax.set_ylim(
        ymin - 0.12 * yrange,
        ymax + 0.32 * yrange,
    )

    for i, age in enumerate(AGE_ORDER):
        row = stats_df[
            (stats_df["metric"] == metric)
            & (stats_df["age"] == age)
        ]

        if len(row) == 0:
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
    ax.set_xticklabels(
        AGE_ORDER,
        fontsize=11,
    )

    ax.set_ylabel(
        ylabel,
        fontsize=11,
    )

    ax.set_title(
        title,
        fontsize=12,
    )

    ax.scatter(
        [],
        [],
        color=WT_POINT,
        label="WT",
    )

    ax.scatter(
        [],
        [],
        color=HD_POINT,
        label="HD",
    )

    ax.legend(
        frameon=False,
        fontsize=10,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if panel_label is not None:
        ax.text(
            -0.14,
            1.05,
            panel_label,
            transform=ax.transAxes,
            fontsize=18,
            fontweight="bold",
            va="bottom",
        )

    plt.tight_layout()

    save_fig(
        fig,
        out_prefix,
    )

    plt.show()


# ============================================================
# 11. Save score definition
# ============================================================

def save_score_definition(
    hd_longer_features,
    hd_shorter_features,
    hd_associated_clusters,
    wt_associated_clusters,
):
    score_definition = pd.DataFrame(
        {
            "component": [
                "duration_remodeling_score",
                "hub_shift_score",
                "transition_entropy",
                "hdmd_score",
                "transition_network_score",
            ],
            "definition": [
                (
                    "mean z(duration of HD-longer syllables) "
                    "- mean z(duration of HD-shorter syllables)"
                ),
                (
                    "mean PageRank of HD-associated clusters "
                    "- mean PageRank of WT-associated clusters"
                ),
                "Shannon entropy of cluster transition probabilities",
                (
                    "mean of z(duration_remodeling_score), "
                    "z(hub_shift_score), and z(transition_entropy)"
                ),
                (
                    "mean of z(hub_shift_score) "
                    "and z(transition_entropy)"
                ),
            ],
            "features_or_clusters_used": [
                (
                    f"HD-longer: {hd_longer_features}; "
                    f"HD-shorter: {hd_shorter_features}"
                ),
                (
                    f"HD-associated: {hd_associated_clusters}; "
                    f"WT-associated: {wt_associated_clusters}"
                ),
                "All nonzero cluster transition probabilities",
                "Composite of three z-scored components",
                "Composite of two z-scored transition-network components",
            ],
        }
    )

    score_definition.to_csv(
        OUT_DIR / "Fig7_hdmd_score_definition.csv",
        index=False,
    )

    print("\nScore definition:")
    print(score_definition)

    return score_definition


# ============================================================
# 12. Main
# ============================================================

def main():
    print("==============================================")
    print("Figure 8D")
    print("HD motor dysfunction (HDMD) score")
    print("==============================================")

    print("\nInput feature matrix:")
    print(FEATURE_15MIN_CSV)

    print("\nOutput directory:")
    print(OUT_DIR)

    df = load_feature_matrix()

    hd_longer_features, hd_shorter_features = prepare_duration_features(
        df=df,
    )

    (
        cluster_trans_cols,
        edge_df,
        clusters,
        hd_associated_clusters,
        wt_associated_clusters,
    ) = prepare_cluster_transition_features(
        df=df,
    )

    score_df, pagerank_long_df = calculate_bin_level_scores(
        df=df,
        hd_longer_features=hd_longer_features,
        hd_shorter_features=hd_shorter_features,
        edge_df=edge_df,
        clusters=clusters,
        hd_associated_clusters=hd_associated_clusters,
        wt_associated_clusters=wt_associated_clusters,
    )

    score_df = calculate_composite_scores(
        score_df=score_df,
    )

    pagerank_long_df.to_csv(
        OUT_DIR / "Fig7_hdmd_score_cluster_pagerank_long.csv",
        index=False,
    )

    mouse_score_df = aggregate_to_mouse_level(
        score_df=score_df,
    )

    stats_df = compute_mouse_level_stats(
        mouse_score_df=mouse_score_df,
    )

    # --------------------------------------------------------
    # Main Figure 8D
    # --------------------------------------------------------
    plot_mouse_metric_across_age(
        mouse_score_df=mouse_score_df,
        stats_df=stats_df,
        metric="hdmd_score",
        ylabel="HDMD score",
        title="Age-dependent HD motor dysfunction (HDMD) score",
        out_prefix="Fig7_hdmd_score_across_age_mouse_level",
        add_zero_line=True,
        panel_label="D",
    )

    # --------------------------------------------------------
    # Supplemental/component plots
    # --------------------------------------------------------
    plot_mouse_metric_across_age(
        mouse_score_df=mouse_score_df,
        stats_df=stats_df,
        metric="duration_remodeling_score",
        ylabel="Duration remodeling score",
        title="Syllable-specific duration remodeling across age",
        out_prefix="Fig7_component_duration_remodeling_score_across_age_mouse_level",
        add_zero_line=True,
        panel_label=None,
    )

    plot_mouse_metric_across_age(
        mouse_score_df=mouse_score_df,
        stats_df=stats_df,
        metric="hub_shift_score",
        ylabel="Hub shift score",
        title="Behavioral hub shift across age",
        out_prefix="Fig7_component_hub_shift_score_across_age_mouse_level",
        add_zero_line=True,
        panel_label=None,
    )

    plot_mouse_metric_across_age(
        mouse_score_df=mouse_score_df,
        stats_df=stats_df,
        metric="transition_entropy",
        ylabel="Transition entropy (bits)",
        title="Transition complexity across age",
        out_prefix="Fig7_component_transition_entropy_across_age_mouse_level",
        add_zero_line=False,
        panel_label=None,
    )

    plot_mouse_metric_across_age(
        mouse_score_df=mouse_score_df,
        stats_df=stats_df,
        metric="transition_network_score",
        ylabel="Transition network score",
        title="Transition-network HDMD score",
        out_prefix="Fig7_component_transition_network_score_across_age_mouse_level",
        add_zero_line=True,
        panel_label=None,
    )

    save_score_definition(
        hd_longer_features=hd_longer_features,
        hd_shorter_features=hd_shorter_features,
        hd_associated_clusters=hd_associated_clusters,
        wt_associated_clusters=wt_associated_clusters,
    )

    print("\nDONE.")
    print("Main output for pathology correlation:")
    print(
        OUT_DIR
        / "Fig7_hdmd_score_mouse_level_for_pathology_correlation.csv"
    )


if __name__ == "__main__":
    main()