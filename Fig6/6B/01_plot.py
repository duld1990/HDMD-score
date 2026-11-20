# Manuscript panel: Fig 6B–E
# Renamed for bioRxiv figure order (Du et al., 2026)
# ============================================================
# Figure 6B-E
# 12mo cluster transition network reorganization
# ============================================================
#
# Figure 6B:
#   12mo WT vs HD cluster hub network
#
# Figure 7C:
#   12mo HD − WT differential cluster transition hub network
#
# Figure 7D:
#   12mo behavioral transition entropy boxplot
#
# Figure 7E:
#   12mo top 4 node HD−WT connection properties
#
# Data unit:
#   one mouse × one 15-min bin = one data point
#
# Outputs:
#   Fig6B_12mo_WT_HD_cluster_hub_network_15min_bin.png/pdf/tiff
#   Fig6C_12mo_HD_minus_WT_difference_hub_network.png/pdf/tiff
#   Fig6D_12mo_entropy_boxplot_15min_bin_outlier_removed.png/pdf/tiff
#   Fig6E_12mo_top4_node_connection_properties_HD_minus_WT_15min_bin.png/pdf/tiff
#
# Tables:
#   cluster_transition_feature_annotation.csv
#   12mo_15min_bin_cluster_hub_entropy.csv
#   12mo_15min_bin_cluster_transition_features.csv
#   12mo_WT_15min_bin_mean_transition_matrix_outlier_removed.csv
#   12mo_HD_15min_bin_mean_transition_matrix_outlier_removed.csv
#   12mo_HD_minus_WT_15min_bin_transition_matrix_outlier_removed.csv
#   12mo_cluster_pagerank_summary_15min_bin_outlier_removed.csv
#   12mo_15min_bin_transition_entropy.csv
#   12mo_entropy_stats_15min_bin_outlier_removed.csv
#   12mo_top4_node_HD_minus_WT_connection_properties.csv
# ============================================================

from pathlib import Path
import re
import textwrap

import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import networkx as nx

from scipy.stats import mannwhitneyu
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D


# ============================================================
# 1. Load configuration
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_FILE = SCRIPT_DIR / "cfg.yaml"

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

AGE = str(config["analysis"]["age"])
GROUP_ORDER = [str(x) for x in config["analysis"]["group_order"]]

CLUSTER_TRANS_PREFIX = str(config["analysis"].get("cluster_transition_prefix", "cluster_trans_"))
CLUSTER_TRANS_SUFFIX = str(config["analysis"].get("cluster_transition_suffix", "_noself"))

REMOVE_OUTLIERS = bool(config["analysis"].get("remove_outliers", True))
IQR_MULTIPLIER = float(config["analysis"].get("iqr_multiplier", 1.5))

EDGE_QUANTILE_GROUP_NETWORK = float(
    config["analysis"].get("edge_quantile_group_network", 0.70)
)
TOP_N_DIFFERENCE_EDGES = int(
    config["analysis"].get("top_n_difference_edges", 18)
)
TOP_N_NODES = int(
    config["analysis"].get("top_n_nodes", 4)
)
TOP_K_EDGES_PER_NODE = int(
    config["analysis"].get("top_k_edges_per_node", 6)
)

DPI = int(config["figure"]["dpi"])
FONT = str(config["figure"]["font"])

NETWORK_FIGSIZE = (
    float(config["figure"]["network_fig_width"]),
    float(config["figure"]["network_fig_height"]),
)

DIFF_NETWORK_FIGSIZE = (
    float(config["figure"]["difference_network_fig_width"]),
    float(config["figure"]["difference_network_fig_height"]),
)

ENTROPY_FIGSIZE = (
    float(config["figure"]["entropy_fig_width"]),
    float(config["figure"]["entropy_fig_height"]),
)

TOP4_FIGSIZE = (
    float(config["figure"]["top4_fig_width"]),
    float(config["figure"]["top4_fig_height"]),
)

WT_FILL = config["colors"]["WT_fill"]
WT_POINT = config["colors"]["WT_point"]
HD_FILL = config["colors"]["HD_fill"]
HD_POINT = config["colors"]["HD_point"]

HD_UP_COLOR = config["colors"]["HD_increased"]
WT_UP_COLOR = config["colors"]["HD_decreased"]

NODE_LABEL_MAP = config["cluster_display"]["node_label_map"]
BEHAVIOR_NAME_MAP = config["cluster_display"]["behavior_name_map"]
CLUSTER_COLOR_MAP_CONFIG = config["cluster_display"]["cluster_color_map"]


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

def normalize_group(x):
    s = str(x).strip().upper()

    if s in ["WT", "CTRL", "CONTROL", "WILDTYPE", "WILD_TYPE"]:
        return "WT"

    if s in ["HD", "TG", "HET", "MUTANT", "MUT"]:
        return "HD"

    return s


def normalize_age(x):
    s = str(x).strip().lower().replace(" ", "")

    if s in ["6m", "6mo", "6month", "6months"]:
        return "6mo"

    if s in ["9m", "9mo", "9month", "9months"]:
        return "9mo"

    if s in ["12m", "12mo", "12month", "12months"]:
        return "12mo"

    return str(x).strip()


def parse_cluster_transition_feature(feat):
    """
    Expected format:
        cluster_trans_C3_to_Rear_noself
        cluster_trans_Rear_to_C8_noself
    """
    pattern = rf"{re.escape(CLUSTER_TRANS_PREFIX)}(.+?)_to_(.+?){re.escape(CLUSTER_TRANS_SUFFIX)}"
    m = re.match(pattern, str(feat))

    if m is None:
        return None, None

    return m.group(1), m.group(2)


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


def clean_values(values):
    vals = pd.Series(values).dropna().astype(float).values

    if REMOVE_OUTLIERS:
        vals = remove_outliers_iqr(
            vals,
            multiplier=IQR_MULTIPLIER,
        )

    return vals


def transition_entropy_from_probs(probs, eps=1e-12):
    probs = np.asarray(probs, dtype=float)
    probs = probs[np.isfinite(probs)]
    probs = probs[probs > 0]

    if len(probs) == 0:
        return np.nan

    probs = probs / probs.sum()

    return -np.sum(probs * np.log2(probs + eps))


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
                G.add_edge(src, tgt, weight=w)

    return G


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


def add_sig_bar(ax, x1, x2, y, star, h):
    ax.plot(
        [x1, x1, x2, x2],
        [y, y + h, y + h, y],
        color="black",
        linewidth=1.0,
        clip_on=False,
    )

    ax.text(
        (x1 + x2) / 2,
        y + h * 1.15,
        star,
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold",
        clip_on=False,
    )
def scale_legend_width(values, min_val, max_val, min_w=1.0, max_w=6.0):
    """
    Scale legend line widths using the same min/max range as plotted edges.
    """
    vals = np.asarray(values, dtype=float)

    if len(vals) == 0:
        return np.array([])

    if not np.isfinite(min_val) or not np.isfinite(max_val):
        return np.full(len(vals), (min_w + max_w) / 2)

    if np.isclose(min_val, max_val):
        return np.full(len(vals), (min_w + max_w) / 2)

    vals = np.clip(vals, min_val, max_val)

    return min_w + (vals - min_val) / (max_val - min_val) * (max_w - min_w)


def make_linewidth_legend_handles(
    legend_values,
    legend_widths,
    color="black",
    percent_digits=2,
):
    """
    Make numeric line-width legend handles.
    Values are displayed as percentages.
    """
    handles = []

    for val, lw in zip(legend_values, legend_widths):
        handles.append(
            Line2D(
                [0],
                [0],
                color=color,
                lw=lw,
                label=f"{val * 100:.{percent_digits}f}%",
            )
        )

    return handles

# ============================================================
# 4. Load and prepare data
# ============================================================

def load_feature_matrix():
    if not FEATURE_15MIN_CSV.exists():
        raise FileNotFoundError(
            f"Cannot find feature matrix:\n{FEATURE_15MIN_CSV}"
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
        elif "bin_id" in df.columns:
            df["merged_bin_idx"] = df["bin_id"]
        else:
            df["merged_bin_idx"] = np.arange(len(df))

    df["age"] = df["age"].map(normalize_age)
    df["group"] = df["group"].map(normalize_group)
    df["name"] = df["name"].astype(str)

    df = df[
        df["group"].isin(GROUP_ORDER)
    ].copy()

    df_age = df[
        df["age"] == AGE
    ].copy().reset_index(drop=True)

    if df_age.empty:
        raise ValueError(
            f"No data found for age = {AGE}."
        )

    print("\nLoaded feature matrix:")
    print(FEATURE_15MIN_CSV)
    print("Full WT/HD shape:", df.shape)
    print(f"{AGE} shape:", df_age.shape)

    print(f"\n{AGE} group summary:")
    print(
        df_age
        .groupby("group")
        .agg(
            n_mice=("name", "nunique"),
            n_bins=("merged_bin_idx", "size"),
        )
        .reset_index()
    )

    return df_age


def parse_transition_features(df_age):
    cluster_trans_cols = [
        c for c in df_age.columns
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
            edges.append((col, src, tgt))

    edge_df = pd.DataFrame(
        edges,
        columns=["feature", "source", "target"],
    )

    if edge_df.empty:
        raise ValueError(
            "Could not parse any cluster transition features."
        )

    clusters = sorted(
        list(set(edge_df["source"]).union(set(edge_df["target"]))),
        key=lambda x: (x != "Rear", x),
    )

    cluster_color_map = {
        c: CLUSTER_COLOR_MAP_CONFIG.get(c, "#CCCCCC")
        for c in clusters
    }

    edge_df.to_csv(
        OUT_DIR / "cluster_transition_feature_annotation.csv",
        index=False,
    )

    print("\nNumber of cluster transition features:", len(cluster_trans_cols))
    print("\nDetected clusters:")
    print(clusters)

    print("\nCluster colors:")
    for c in clusters:
        print(c, cluster_color_map[c])

    return cluster_trans_cols, edge_df, clusters, cluster_color_map


# ============================================================
# 5. Compute bin-level PageRank, entropy, and edge tables
# ============================================================

def compute_bin_level_metrics(df_age, edge_df, clusters, cluster_trans_cols):
    bin_metric_rows = []

    for idx, row in df_age.iterrows():
        mouse = row["name"]
        group = row["group"]
        bin_id = row["merged_bin_idx"]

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
            pagerank = {c: np.nan for c in clusters}

        overall_entropy = transition_entropy_from_probs(
            mat.values.flatten()
        )

        for c in clusters:
            out_strength = mat.loc[c, :].sum()
            in_strength = mat.loc[:, c].sum()
            total_strength = out_strength + in_strength
            outgoing_entropy = transition_entropy_from_probs(
                mat.loc[c, :].values
            )

            bin_metric_rows.append(
                {
                    "age": AGE,
                    "name": mouse,
                    "group": group,
                    "bin_id": bin_id,
                    "cluster": c,
                    "pagerank": pagerank.get(c, np.nan),
                    "out_strength": out_strength,
                    "in_strength": in_strength,
                    "total_strength": total_strength,
                    "outgoing_entropy": outgoing_entropy,
                    "overall_transition_entropy": overall_entropy,
                }
            )

    bin_hub_df = pd.DataFrame(bin_metric_rows)

    bin_hub_df.to_csv(
        OUT_DIR / f"{AGE}_15min_bin_cluster_hub_entropy.csv",
        index=False,
    )

    bin_edge_df = df_age[
        ["name", "group", "merged_bin_idx"] + cluster_trans_cols
    ].copy()

    bin_edge_df.to_csv(
        OUT_DIR / f"{AGE}_15min_bin_cluster_transition_features.csv",
        index=False,
    )

    print("\nBin-level hub metrics:")
    print(bin_hub_df.shape)
    print(bin_hub_df.head())

    print("\nBin-level edge table:")
    print(bin_edge_df.shape)

    return bin_hub_df, bin_edge_df


def robust_group_mean_edges_bin(bin_edge_df, group_name, cluster_trans_cols):
    mean_vals = {}

    sub = bin_edge_df[
        bin_edge_df["group"] == group_name
    ].copy()

    for col in cluster_trans_cols:
        vals = pd.to_numeric(
            sub[col],
            errors="coerce",
        ).dropna().values

        vals_clean = clean_values(vals)

        mean_vals[col] = (
            np.nanmean(vals_clean)
            if len(vals_clean) > 0
            else 0.0
        )

    return pd.Series(mean_vals)


def compute_group_matrices(bin_edge_df, edge_df, clusters, cluster_trans_cols):
    wt_edge_mean = robust_group_mean_edges_bin(
        bin_edge_df=bin_edge_df,
        group_name="WT",
        cluster_trans_cols=cluster_trans_cols,
    )

    hd_edge_mean = robust_group_mean_edges_bin(
        bin_edge_df=bin_edge_df,
        group_name="HD",
        cluster_trans_cols=cluster_trans_cols,
    )

    wt_mat = build_matrix_from_row(
        wt_edge_mean,
        edge_df,
        clusters,
    )

    hd_mat = build_matrix_from_row(
        hd_edge_mean,
        edge_df,
        clusters,
    )

    diff_mat = hd_mat - wt_mat

    wt_mat.to_csv(
        OUT_DIR / f"{AGE}_WT_15min_bin_mean_transition_matrix_outlier_removed.csv"
    )

    hd_mat.to_csv(
        OUT_DIR / f"{AGE}_HD_15min_bin_mean_transition_matrix_outlier_removed.csv"
    )

    diff_mat.to_csv(
        OUT_DIR / f"{AGE}_HD_minus_WT_15min_bin_transition_matrix_outlier_removed.csv"
    )

    return wt_mat, hd_mat, diff_mat


def compute_pagerank_summary(bin_hub_df, clusters):
    pagerank_summary_rows = []

    for c in clusters:
        wt_vals = bin_hub_df[
            (bin_hub_df["group"] == "WT")
            & (bin_hub_df["cluster"] == c)
        ]["pagerank"].dropna().values

        hd_vals = bin_hub_df[
            (bin_hub_df["group"] == "HD")
            & (bin_hub_df["cluster"] == c)
        ]["pagerank"].dropna().values

        wt_clean = clean_values(wt_vals)
        hd_clean = clean_values(hd_vals)

        if len(wt_clean) > 0 and len(hd_clean) > 0:
            p = mannwhitneyu(
                wt_clean,
                hd_clean,
                alternative="two-sided",
            ).pvalue
        else:
            p = np.nan

        pagerank_summary_rows.append(
            {
                "age": AGE,
                "cluster": c,
                "WT_mean": np.nanmean(wt_clean) if len(wt_clean) > 0 else np.nan,
                "HD_mean": np.nanmean(hd_clean) if len(hd_clean) > 0 else np.nan,
                "WT_sem": pd.Series(wt_clean).sem() if len(wt_clean) > 1 else np.nan,
                "HD_sem": pd.Series(hd_clean).sem() if len(hd_clean) > 1 else np.nan,
                "WT_n_bins_after_outlier": len(wt_clean),
                "HD_n_bins_after_outlier": len(hd_clean),
                "p_value": p,
                "significance": p_to_star(p),
            }
        )

    pagerank_summary_df = pd.DataFrame(pagerank_summary_rows)

    pagerank_summary_df["diff_HD_minus_WT"] = (
        pagerank_summary_df["HD_mean"]
        - pagerank_summary_df["WT_mean"]
    )

    pagerank_summary_df["abs_diff"] = (
        pagerank_summary_df["diff_HD_minus_WT"].abs()
    )

    pagerank_summary_df.to_csv(
        OUT_DIR / f"{AGE}_cluster_pagerank_summary_15min_bin_outlier_removed.csv",
        index=False,
    )

    print("\nPageRank summary:")
    print(pagerank_summary_df)

    return pagerank_summary_df


# ============================================================
# 6. Fixed layout for network plots
# ============================================================

def get_circular_pos(clusters):
    G_layout = nx.DiGraph()

    for c in clusters:
        G_layout.add_node(c)

    return nx.circular_layout(G_layout)


# ============================================================
# 7. Figure 6B: WT vs HD cluster hub network
# ============================================================

def plot_group_network(
    ax,
    mat,
    pagerank_summary_df,
    clusters,
    cluster_color_map,
    pos,
    pagerank_col,
    group_label,
    group_color,
    edge_quantile=0.70,
):
    G = nx.DiGraph()

    for c in clusters:
        G.add_node(c)

    weights = []

    for src in mat.index:
        for tgt in mat.columns:
            w = float(mat.loc[src, tgt])

            if np.isfinite(w) and w > 0:
                weights.append(w)

    threshold = (
        np.quantile(weights, edge_quantile)
        if len(weights) > 0
        else 0
    )

    for src in mat.index:
        for tgt in mat.columns:
            w = float(mat.loc[src, tgt])

            if np.isfinite(w) and w > threshold:
                G.add_edge(
                    src,
                    tgt,
                    weight=w,
                )

    pr_map = (
        pagerank_summary_df
        .set_index("cluster")[pagerank_col]
        .reindex(clusters)
        .fillna(0)
    )

    pr_vals = pr_map.values

    if pr_vals.max() > pr_vals.min():
        node_sizes = 900 + 3500 * (
            pr_vals - pr_vals.min()
        ) / (
            pr_vals.max() - pr_vals.min()
        )
    else:
        node_sizes = np.repeat(1600, len(pr_vals))

    node_colors = [
        cluster_color_map[c]
        for c in clusters
    ]

    nx.draw_networkx_nodes(
        G,
        pos,
        node_size=node_sizes,
        node_color=node_colors,
        edgecolors="black",
        linewidths=1.0,
        ax=ax,
    )

    if G.number_of_edges() > 0:
        eweights = np.array(
            [G[u][v]["weight"] for u, v in G.edges()]
        )

        if eweights.max() > eweights.min():
            ewidths = 1.0 + 5.0 * (
                eweights - eweights.min()
            ) / (
                eweights.max() - eweights.min()
            )
        else:
            ewidths = np.repeat(2.0, len(eweights))

        ecolors = [
            cluster_color_map[u]
            for u, v in G.edges()
        ]

        nx.draw_networkx_edges(
            G,
            pos,
            width=ewidths,
            edge_color=ecolors,
            alpha=0.65,
            arrowstyle="->",
            arrowsize=14,
            connectionstyle="arc3,rad=0.16",
            node_size=node_sizes,
            min_source_margin=10,
            min_target_margin=12,
            ax=ax,
        )

    labels = {
        c: NODE_LABEL_MAP.get(c, c)
        for c in clusters
    }

    nx.draw_networkx_labels(
        G,
        pos,
        labels=labels,
        font_size=10,
        font_weight="bold",
        ax=ax,
    )

    ax.set_title(
        group_label,
        fontsize=16,
        fontweight="bold",
        color=group_color,
        pad=8,
    )

    ax.axis("off")


def plot_fig6B_group_networks(
    wt_mat,
    hd_mat,
    pagerank_summary_df,
    clusters,
    cluster_color_map,
    pos,
):
    fig, axes = plt.subplots(
        1,
        2,
        figsize=NETWORK_FIGSIZE,
    )

    plot_group_network(
        ax=axes[0],
        mat=wt_mat,
        pagerank_summary_df=pagerank_summary_df,
        clusters=clusters,
        cluster_color_map=cluster_color_map,
        pos=pos,
        pagerank_col="WT_mean",
        group_label="WT",
        group_color=WT_POINT,
        edge_quantile=EDGE_QUANTILE_GROUP_NETWORK,
    )

    plot_group_network(
        ax=axes[1],
        mat=hd_mat,
        pagerank_summary_df=pagerank_summary_df,
        clusters=clusters,
        cluster_color_map=cluster_color_map,
        pos=pos,
        pagerank_col="HD_mean",
        group_label="HD",
        group_color=HD_POINT,
        edge_quantile=EDGE_QUANTILE_GROUP_NETWORK,
    )

    # ========================================================
    # Fig7B line-width legend
    # ========================================================
    # In Fig7B:
    #   edge width = mean cluster transition probability
    # for WT and HD group networks.
    # ========================================================

    group_edge_weights = []

    for mat in [wt_mat, hd_mat]:
        weights = []

        for src in mat.index:
            for tgt in mat.columns:
                w = float(mat.loc[src, tgt])
                if np.isfinite(w) and w > 0:
                    weights.append(w)

        if len(weights) > 0:
            threshold = np.quantile(weights, EDGE_QUANTILE_GROUP_NETWORK)

            for w in weights:
                if w > threshold:
                    group_edge_weights.append(w)

    if len(group_edge_weights) > 0:
        edge_min = np.nanmin(group_edge_weights)
        edge_max = np.nanmax(group_edge_weights)
    else:
        edge_min = 0.005
        edge_max = 0.020

    # You can change these values according to your real data range.
    # 0.005, 0.010, 0.020 = 0.5%, 1.0%, 2.0%
    transition_prob_legend_values = [0.005, 0.010, 0.020]

    transition_prob_legend_widths = scale_legend_width(
        values=transition_prob_legend_values,
        min_val=edge_min,
        max_val=edge_max,
        min_w=1.0,
        max_w=6.0,
    )

    transition_prob_handles = make_linewidth_legend_handles(
        legend_values=transition_prob_legend_values,
        legend_widths=transition_prob_legend_widths,
        color="black",
        percent_digits=1,
    )

    fig.legend(
        handles=transition_prob_handles,
        frameon=False,
        fontsize=10,
        loc="center right",
        bbox_to_anchor=(1.02, 0.50),
        title="Edge width:\nmean transition\nprobability",
        title_fontsize=10,
        handlelength=2.8,
        handletextpad=0.8,
    )

    fig.suptitle(
        f"{AGE} cluster hub network",
        fontsize=14,
        y=1.02,
    )

    fig.text(
        0.02,
        0.97,
        "B",
        fontsize=18,
        fontweight="bold",
        va="top",
    )

    plt.tight_layout(rect=[0, 0, 0.88, 1])

    save_fig(
        fig,
        f"Fig6B_{AGE}_WT_HD_cluster_hub_network_15min_bin",
    )

    plt.show()


# ============================================================
# 8. Figure 7C: HD-WT difference hub network
# ============================================================

def plot_fig7C_difference_hub_network(
    diff_mat,
    pagerank_summary_df,
    clusters,
    pos,
):
    pr_diff = (
        pagerank_summary_df
        .set_index("cluster")["diff_HD_minus_WT"]
        .reindex(clusters)
        .fillna(0)
    )

    edge_rows = []

    for src in diff_mat.index:
        for tgt in diff_mat.columns:
            val = float(diff_mat.loc[src, tgt])

            if np.isfinite(val) and src != tgt:
                edge_rows.append(
                    {
                        "source": src,
                        "target": tgt,
                        "diff": val,
                        "abs_diff": abs(val),
                    }
                )

    diff_edge_df = (
        pd.DataFrame(edge_rows)
        .sort_values("abs_diff", ascending=False)
    )

    plot_edges = diff_edge_df.head(TOP_N_DIFFERENCE_EDGES).copy()

    plot_edges.to_csv(
        OUT_DIR / f"Fig6C_{AGE}_HD_minus_WT_difference_hub_network_top_edges.csv",
        index=False,
    )

    G = nx.DiGraph()

    for c in clusters:
        G.add_node(c)

    for _, r in plot_edges.iterrows():
        G.add_edge(
            r["source"],
            r["target"],
            diff=r["diff"],
            weight=r["abs_diff"],
        )

    fig, ax = plt.subplots(figsize=DIFF_NETWORK_FIGSIZE)

    pr_abs = pr_diff.abs().values

    if pr_abs.max() > pr_abs.min():
        node_sizes = 1000 + 4500 * (
            pr_abs - pr_abs.min()
        ) / (
            pr_abs.max() - pr_abs.min()
        )
    else:
        node_sizes = np.repeat(1800, len(pr_abs))

    node_colors = [
        HD_UP_COLOR if pr_diff.loc[c] > 0 else WT_UP_COLOR
        for c in clusters
    ]

    nx.draw_networkx_nodes(
        G,
        pos,
        node_size=node_sizes,
        node_color=node_colors,
        edgecolors="black",
        linewidths=1.1,
        alpha=0.90,
        ax=ax,
    )

    edge_weights = np.array([])

    if G.number_of_edges() > 0:
        edge_weights = np.array(
            [G[u][v]["weight"] for u, v in G.edges()]
        )

        if edge_weights.max() > edge_weights.min():
            edge_widths = 1.0 + 5.5 * (
                edge_weights - edge_weights.min()
            ) / (
                edge_weights.max() - edge_weights.min()
            )
        else:
            edge_widths = np.repeat(2.5, len(edge_weights))

        edge_colors = [
            HD_UP_COLOR if G[u][v]["diff"] > 0 else WT_UP_COLOR
            for u, v in G.edges()
        ]

        nx.draw_networkx_edges(
            G,
            pos,
            width=edge_widths,
            edge_color=edge_colors,
            alpha=0.80,
            arrowstyle="->",
            arrowsize=14,
            connectionstyle="arc3,rad=0.18",
            node_size=node_sizes,
            min_source_margin=10,
            min_target_margin=14,
            ax=ax,
        )

    labels = {
        c: NODE_LABEL_MAP.get(c, c)
        for c in clusters
    }

    nx.draw_networkx_labels(
        G,
        pos,
        labels=labels,
        font_size=14,
        font_weight="bold",
        ax=ax,
    )

    ax.set_title(
        f"{AGE} HD − WT cluster transition hub network",
        fontsize=14,
    )

    ax.axis("off")

    # ========================================================
    # Fig7C legends
    # ========================================================

    direction_handles = [
        Line2D(
            [0],
            [0],
            color=HD_UP_COLOR,
            lw=3,
            label="HD increased",
        ),
        Line2D(
            [0],
            [0],
            color=WT_UP_COLOR,
            lw=3,
            label="HD decreased",
        ),
    ]

    legend_direction = ax.legend(
        handles=direction_handles,
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(1.02, 0.18),
        fontsize=9,
        title="Direction",
        title_fontsize=9,
    )

    ax.add_artist(legend_direction)

    # In Fig7C:
    #   edge width = |HD-WT| transition probability difference
    if len(edge_weights) > 0:
        diff_min = np.nanmin(edge_weights)
        diff_max = np.nanmax(edge_weights)
    else:
        diff_min = 0.0025
        diff_max = 0.0100

    # You can change these values according to your real data range.
    # 0.0025, 0.0050, 0.0100 = 0.25%, 0.50%, 1.00%
    abs_diff_legend_values = [0.0025, 0.0050, 0.0100]

    abs_diff_legend_widths = scale_legend_width(
        values=abs_diff_legend_values,
        min_val=diff_min,
        max_val=diff_max,
        min_w=1.0,
        max_w=6.5,
    )

    abs_diff_handles = make_linewidth_legend_handles(
        legend_values=abs_diff_legend_values,
        legend_widths=abs_diff_legend_widths,
        color="black",
        percent_digits=2,
    )

    ax.legend(
        handles=abs_diff_handles,
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(1.05, -0.02),
        fontsize=9,
        title="Edge width:\n|HD-WT| transition\nprobability difference",
        title_fontsize=9,
        handlelength=2.8,
        handletextpad=0.8,
    )

    ax.text(
        -0.10,
        1.02,
        "C",
        transform=ax.transAxes,
        fontsize=18,
        fontweight="bold",
        va="bottom",
    )

    plt.tight_layout()

    save_fig(
        fig,
        f"Fig6C_{AGE}_HD_minus_WT_difference_hub_network",
    )

    plt.show()

    return plot_edges

# ============================================================
# 9. Figure 7D: entropy boxplot
# ============================================================

def plot_fig7D_entropy(bin_hub_df):
    entropy_bin_df = (
        bin_hub_df[
            ["name", "group", "bin_id", "overall_transition_entropy"]
        ]
        .drop_duplicates()
        .copy()
    )

    entropy_bin_df.to_csv(
        OUT_DIR / f"{AGE}_15min_bin_transition_entropy.csv",
        index=False,
    )

    wt_entropy_raw = (
        entropy_bin_df[
            entropy_bin_df["group"] == "WT"
        ]["overall_transition_entropy"]
        .dropna()
        .values
    )

    hd_entropy_raw = (
        entropy_bin_df[
            entropy_bin_df["group"] == "HD"
        ]["overall_transition_entropy"]
        .dropna()
        .values
    )

    wt_entropy = clean_values(wt_entropy_raw)
    hd_entropy = clean_values(hd_entropy_raw)

    if len(wt_entropy) > 0 and len(hd_entropy) > 0:
        p_entropy = mannwhitneyu(
            wt_entropy,
            hd_entropy,
            alternative="two-sided",
        ).pvalue
    else:
        p_entropy = np.nan

    entropy_stats = pd.DataFrame(
        {
            "group": ["WT", "HD"],
            "n_raw_bins": [
                len(wt_entropy_raw),
                len(hd_entropy_raw),
            ],
            "n_after_outlier_bins": [
                len(wt_entropy),
                len(hd_entropy),
            ],
            "mean_entropy": [
                np.nanmean(wt_entropy) if len(wt_entropy) > 0 else np.nan,
                np.nanmean(hd_entropy) if len(hd_entropy) > 0 else np.nan,
            ],
            "sem_entropy": [
                pd.Series(wt_entropy).sem() if len(wt_entropy) > 1 else np.nan,
                pd.Series(hd_entropy).sem() if len(hd_entropy) > 1 else np.nan,
            ],
            "p_value": [
                p_entropy,
                p_entropy,
            ],
            "significance": [
                p_to_star(p_entropy),
                p_to_star(p_entropy),
            ],
        }
    )

    entropy_stats.to_csv(
        OUT_DIR / f"{AGE}_entropy_stats_15min_bin_outlier_removed.csv",
        index=False,
    )

    print("\nEntropy stats:")
    print(entropy_stats)

    fig, ax = plt.subplots(figsize=ENTROPY_FIGSIZE)

    bp = ax.boxplot(
        [wt_entropy, hd_entropy],
        labels=["WT", "HD"],
        widths=0.5,
        patch_artist=True,
        showfliers=False,
    )

    for patch, color in zip(
        bp["boxes"],
        [WT_FILL, HD_FILL],
    ):
        patch.set_facecolor(color)
        patch.set_alpha(0.70)
        patch.set_edgecolor("black")
        patch.set_linewidth(1.0)

    for element in ["whiskers", "caps", "medians"]:
        for line in bp[element]:
            line.set_color("black")
            line.set_linewidth(1.0)

    rng = np.random.default_rng(88)

    ax.scatter(
        rng.normal(1, 0.04, len(wt_entropy)),
        wt_entropy,
        s=28,
        color=WT_POINT,
        alpha=0.85,
        edgecolor="none",
    )

    ax.scatter(
        rng.normal(2, 0.04, len(hd_entropy)),
        hd_entropy,
        s=28,
        color=HD_POINT,
        alpha=0.85,
        edgecolor="none",
    )

    valid_vals = np.concatenate(
        [
            wt_entropy,
            hd_entropy,
        ]
    )

    if len(valid_vals) > 0:
        ymax = np.nanmax(valid_vals)
        ymin = np.nanmin(valid_vals)
    else:
        ymax, ymin = 1, 0

    yrange = ymax - ymin if ymax > ymin else 1

    ax.set_ylim(
        ymin - 0.08 * yrange,
        ymax + 0.22 * yrange,
    )

    add_sig_bar(
        ax,
        1,
        2,
        ymax + 0.05 * yrange,
        p_to_star(p_entropy),
        h=0.03 * yrange,
    )

    ax.set_ylabel("Transition entropy (bits)", fontsize=11)

    ax.set_title(
        f"{AGE} behavioral transition complexity",
        fontsize=12,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.text(
        -0.22,
        1.05,
        "D",
        transform=ax.transAxes,
        fontsize=18,
        fontweight="bold",
        va="bottom",
    )

    plt.tight_layout()

    save_fig(
        fig,
        f"Fig6D_{AGE}_entropy_boxplot_15min_bin_outlier_removed",
    )

    plt.show()

    return entropy_bin_df, entropy_stats


# ============================================================
# 10. Figure 7E: top 4 node connection properties, 12mo only
# ============================================================

def robust_mean_connections_for_node_bin(
    bin_edge_df,
    group_name,
    focus_node,
    edge_df,
):
    sub = bin_edge_df[
        bin_edge_df["group"] == group_name
    ].copy()

    related = edge_df[
        (edge_df["source"] == focus_node)
        | (edge_df["target"] == focus_node)
    ].copy()

    records = []

    for _, r in related.iterrows():
        feat = r["feature"]

        vals = pd.to_numeric(
            sub[feat],
            errors="coerce",
        ).dropna().values

        vals_clean = clean_values(vals)

        mean_val = (
            np.nanmean(vals_clean)
            if len(vals_clean) > 0
            else 0.0
        )

        records.append(
            {
                "source": r["source"],
                "target": r["target"],
                "feature": feat,
                "mean_value": mean_val,
            }
        )

    return pd.DataFrame(records)


def get_hd_minus_wt_connections_for_node(
    bin_edge_df,
    focus_node,
    edge_df,
    top_k=6,
):
    wt_conn = robust_mean_connections_for_node_bin(
        bin_edge_df=bin_edge_df,
        group_name="WT",
        focus_node=focus_node,
        edge_df=edge_df,
    )

    hd_conn = robust_mean_connections_for_node_bin(
        bin_edge_df=bin_edge_df,
        group_name="HD",
        focus_node=focus_node,
        edge_df=edge_df,
    )

    merged = wt_conn.merge(
        hd_conn,
        on=["source", "target", "feature"],
        suffixes=("_WT", "_HD"),
    )

    merged["diff_HD_minus_WT"] = (
        merged["mean_value_HD"]
        - merged["mean_value_WT"]
    )

    merged["abs_diff"] = (
        merged["diff_HD_minus_WT"].abs()
    )

    merged = (
        merged
        .sort_values("abs_diff", ascending=False)
        .head(top_k)
        .copy()
    )

    return merged


def draw_ego_panel_hd_minus_wt(
    ax,
    focus_node,
    bin_edge_df,
    edge_df,
    cluster_color_map,
    top_k=6,
    fixed_node_order=None,
):
    conn_df = get_hd_minus_wt_connections_for_node(
        bin_edge_df=bin_edge_df,
        focus_node=focus_node,
        edge_df=edge_df,
        top_k=top_k,
    )

    G = nx.DiGraph()

    nodes_in_panel = set([focus_node])

    for _, r in conn_df.iterrows():
        nodes_in_panel.add(r["source"])
        nodes_in_panel.add(r["target"])

    if fixed_node_order is not None:
        nodes_in_panel = (
            [n for n in fixed_node_order if n in nodes_in_panel]
            + [n for n in nodes_in_panel if n not in fixed_node_order]
        )
    else:
        nodes_in_panel = list(nodes_in_panel)

    for n in nodes_in_panel:
        G.add_node(n)

    for _, r in conn_df.iterrows():
        G.add_edge(
            r["source"],
            r["target"],
            weight=r["abs_diff"],
            signed_diff=r["diff_HD_minus_WT"],
        )

    pos_local = {
        focus_node: np.array([0.0, 0.0])
    }

    other_nodes = [
        n for n in nodes_in_panel
        if n != focus_node
    ]

    if len(other_nodes) > 0:
        angles = np.linspace(
            0,
            2 * np.pi,
            len(other_nodes),
            endpoint=False,
        )

        angles = angles + np.pi / 8
        radius = 1.0

        for ang, n in zip(angles, other_nodes):
            pos_local[n] = np.array(
                [
                    radius * np.cos(ang),
                    radius * np.sin(ang),
                ]
            )

    node_sizes = []
    node_colors = []

    for n in G.nodes():
        if n == focus_node:
            node_sizes.append(560)
        else:
            node_sizes.append(165)

        node_colors.append(
            cluster_color_map.get(n, "#CCCCCC")
        )

    nx.draw_networkx_nodes(
        G,
        pos_local,
        node_size=node_sizes,
        node_color=node_colors,
        edgecolors="black",
        linewidths=0.9,
        ax=ax,
    )

    if G.number_of_edges() > 0:
        eweights = np.array(
            [G[u][v]["weight"] for u, v in G.edges()]
        )

        signed_diffs = np.array(
            [G[u][v]["signed_diff"] for u, v in G.edges()]
        )

        if eweights.max() > eweights.min():
            ewidths = 1.0 + 6.0 * (
                eweights - eweights.min()
            ) / (
                eweights.max() - eweights.min()
            )
        else:
            ewidths = np.repeat(3.0, len(eweights))

        ecolors = []

        for d in signed_diffs:
            if d > 0:
                ecolors.append(HD_POINT)
            elif d < 0:
                ecolors.append(WT_POINT)
            else:
                ecolors.append("#BDBDBD")

        nx.draw_networkx_edges(
            G,
            pos_local,
            width=ewidths,
            edge_color=ecolors,
            alpha=0.72,
            arrowstyle="-|>",
            arrowsize=16,
            connectionstyle="arc3,rad=0.12",
            ax=ax,
        )

    nx.draw_networkx_labels(
        G,
        pos_local,
        labels={
            n: NODE_LABEL_MAP.get(n, n)
            for n in G.nodes()
        },
        font_size=8,
        font_weight="bold",
        ax=ax,
    )

    rect = Rectangle(
        (0, 1.02),
        1,
        0.16,
        transform=ax.transAxes,
        facecolor=cluster_color_map.get(focus_node, "#CCCCCC"),
        edgecolor="black",
        linewidth=1.0,
        clip_on=False,
    )

    ax.add_patch(rect)

    title_text = textwrap.fill(
        BEHAVIOR_NAME_MAP.get(focus_node, focus_node),
        width=18,
    )

    ax.text(
        0.5,
        1.10,
        title_text,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
        color="black",
    )

    ax.set_xticks([])
    ax.set_yticks([])

    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.35, 1.35)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)
        spine.set_color("black")


def plot_fig7E_top4_node_connection_properties(
    bin_edge_df,
    edge_df,
    pagerank_summary_df,
    cluster_color_map,
):
    top4_nodes = (
        pagerank_summary_df
        .sort_values("abs_diff", ascending=False)
        .head(TOP_N_NODES)["cluster"]
        .tolist()
    )

    print(f"\nTop {TOP_N_NODES} nodes ranked by |HD-WT PageRank difference|:")
    print(top4_nodes)

    fig, axes = plt.subplots(
        1,
        TOP_N_NODES,
        figsize=TOP4_FIGSIZE,
    )

    if TOP_N_NODES == 1:
        axes = [axes]

    fixed_node_order = [
        "C0", "C1", "C2", "C3", "C4",
        "C5", "C7", "C8", "Rear",
    ]

    for j, node in enumerate(top4_nodes):
        draw_ego_panel_hd_minus_wt(
            ax=axes[j],
            focus_node=node,
            bin_edge_df=bin_edge_df,
            edge_df=edge_df,
            cluster_color_map=cluster_color_map,
            top_k=TOP_K_EDGES_PER_NODE,
            fixed_node_order=fixed_node_order,
        )

    fig.text(
        0.030,
        0.50,
        "HD-WT",
        fontsize=15,
        fontweight="bold",
        color=HD_POINT,
        rotation=90,
        va="center",
        ha="center",
    )

    fig.suptitle(
        f"Connection properties of top {TOP_N_NODES} nodes ({AGE})\n"
        f"15-min bins, HD-WT comparison ranked by |ΔPageRank|",
        fontsize=14,
        y=1.04,
    )

    # ========================================================
    # Fig7E legends
    # ========================================================

    direction_elements = [
        Line2D(
            [0],
            [0],
            color=HD_POINT,
            lw=3,
            label="HD > WT",
        ),
        Line2D(
            [0],
            [0],
            color=WT_POINT,
            lw=3,
            label="WT > HD",
        ),
    ]

    legend_direction = fig.legend(
        handles=direction_elements,
        loc="lower center",
        bbox_to_anchor=(0.40, -0.03),
        ncol=2,
        frameon=False,
        fontsize=10,
        title="Direction",
        title_fontsize=10,
    )

    # Collect actual edge weights used in all ego panels
    all_ego_abs_diff = []

    for node in top4_nodes:
        conn_df = get_hd_minus_wt_connections_for_node(
            bin_edge_df=bin_edge_df,
            focus_node=node,
            edge_df=edge_df,
            top_k=TOP_K_EDGES_PER_NODE,
        )

        if len(conn_df) > 0:
            all_ego_abs_diff.extend(
                conn_df["abs_diff"].dropna().astype(float).tolist()
            )

    if len(all_ego_abs_diff) > 0:
        ego_min = np.nanmin(all_ego_abs_diff)
        ego_max = np.nanmax(all_ego_abs_diff)
    else:
        ego_min = 0.0025
        ego_max = 0.0100

    # You can change these values according to your real data range.
    # 0.0025, 0.0050, 0.0100 = 0.25%, 0.50%, 1.00%
    ego_abs_diff_legend_values = [0.0025, 0.0050, 0.0100]

    ego_abs_diff_legend_widths = scale_legend_width(
        values=ego_abs_diff_legend_values,
        min_val=ego_min,
        max_val=ego_max,
        min_w=1.0,
        max_w=7.0,
    )

    ego_width_handles = make_linewidth_legend_handles(
        legend_values=ego_abs_diff_legend_values,
        legend_widths=ego_abs_diff_legend_widths,
        color="black",
        percent_digits=2,
    )

    fig.legend(
        handles=ego_width_handles,
        loc="lower center",
        bbox_to_anchor=(0.73, -0.03),
        ncol=3,
        frameon=False,
        fontsize=10,
        title="Edge width: |HD-WT| connection difference",
        title_fontsize=10,
        handlelength=2.8,
        handletextpad=0.8,
    )

    fig.text(
        0.01,
        0.98,
        "E",
        fontsize=18,
        fontweight="bold",
        va="top",
    )

    plt.tight_layout(
        rect=[0.055, 0.08, 1, 0.90]
    )

    save_fig(
        fig,
        f"Fig6E_{AGE}_top4_node_connection_properties_HD_minus_WT_15min_bin",
    )

    plt.show()

    all_diff_records = []

    for node in top4_nodes:
        tmp = get_hd_minus_wt_connections_for_node(
            bin_edge_df=bin_edge_df,
            focus_node=node,
            edge_df=edge_df,
            top_k=100,
        )

        tmp.insert(0, "age", AGE)
        tmp.insert(1, "focus_node", node)

        tmp["focus_node_display"] = tmp["focus_node"].map(
            lambda x: BEHAVIOR_NAME_MAP.get(x, x)
        )

        tmp["source_display"] = tmp["source"].map(
            lambda x: BEHAVIOR_NAME_MAP.get(x, x)
        )

        tmp["target_display"] = tmp["target"].map(
            lambda x: BEHAVIOR_NAME_MAP.get(x, x)
        )

        all_diff_records.append(tmp)

    top4_edge_diff_df = pd.concat(
        all_diff_records,
        ignore_index=True,
    )

    top4_edge_diff_df.to_csv(
        OUT_DIR / f"{AGE}_top4_node_HD_minus_WT_connection_properties.csv",
        index=False,
    )

    print(f"\nTop HD-WT connection differences for {AGE}:")
    print(top4_edge_diff_df.head(30))

    return top4_edge_diff_df


# ============================================================
# 11. Main
# ============================================================

def main():
    print("==============================================")
    print("Figure 6B-E")
    print("12mo cluster transition network reorganization")
    print("==============================================")

    print("\nInput feature matrix:")
    print(FEATURE_15MIN_CSV)

    print("\nOutput directory:")
    print(OUT_DIR)

    print("\nAge:")
    print(AGE)

    df_age = load_feature_matrix()

    cluster_trans_cols, edge_df, clusters, cluster_color_map = parse_transition_features(
        df_age=df_age,
    )

    bin_hub_df, bin_edge_df = compute_bin_level_metrics(
        df_age=df_age,
        edge_df=edge_df,
        clusters=clusters,
        cluster_trans_cols=cluster_trans_cols,
    )

    wt_mat, hd_mat, diff_mat = compute_group_matrices(
        bin_edge_df=bin_edge_df,
        edge_df=edge_df,
        clusters=clusters,
        cluster_trans_cols=cluster_trans_cols,
    )

    pagerank_summary_df = compute_pagerank_summary(
        bin_hub_df=bin_hub_df,
        clusters=clusters,
    )

    pos = get_circular_pos(clusters)

    plot_fig6B_group_networks(
        wt_mat=wt_mat,
        hd_mat=hd_mat,
        pagerank_summary_df=pagerank_summary_df,
        clusters=clusters,
        cluster_color_map=cluster_color_map,
        pos=pos,
    )

    plot_fig7C_difference_hub_network(
        diff_mat=diff_mat,
        pagerank_summary_df=pagerank_summary_df,
        clusters=clusters,
        pos=pos,
    )

    plot_fig7D_entropy(
        bin_hub_df=bin_hub_df,
    )

    plot_fig7E_top4_node_connection_properties(
        bin_edge_df=bin_edge_df,
        edge_df=edge_df,
        pagerank_summary_df=pagerank_summary_df,
        cluster_color_map=cluster_color_map,
    )

    print("\nDone.")
    print("All outputs saved to:")
    print(OUT_DIR)


if __name__ == "__main__":
    main()