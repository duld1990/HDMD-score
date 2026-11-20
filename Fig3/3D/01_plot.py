# Manuscript panel: Fig 3D
# Renamed for bioRxiv figure order (Du et al., 2026)
# ============================================================
# Figure 3D
# Differential intra-cluster transition circular graphs
# ============================================================
#
# This script generates Figure 3D:
# C3 / C4 / C5 / C8 HD-WT differential transition graphs.
#
# Main logic:
#   1. Read 12mo_transition_bouts.csv
#   2. For each target cluster, compute mouse-level transition probability:
#        P(to_syllable | from_syllable)
#   3. Remove IQR outliers within edge x genotype group
#   4. Perform WT vs HD t-test for each edge
#   5. Keep significant edges, p < alpha
#   6. Draw HD - WT differential circular graphs
#
# Edge color:
#   HD upregulated   = blue
#   HD downregulated = purple
#
# Edge width:
#   proportional to |HD mean transition probability - WT mean transition probability|
#
# Inputs:
#   ../../../data/tr_12mo.csv
#
# Required columns:
#   name
#   group
#   from_syllable
#   to_syllable
#   from_start_frame
#   from_end_frame
#   to_start_frame
#   to_end_frame
#
# Outputs:
#   output/Fig3D_C3_C4_C5_C8_differential_circular_graphs.png
#   output/3D.pdf
#   output/Fig3D_C3_C4_C5_C8_differential_circular_graphs.tiff
#
#   output/Fig3D_C3_mouse_edge_prob_with_outlier_flag.csv
#   output/Fig3D_C3_mouse_edge_prob_after_outlier_removal.csv
#   output/Fig3D_C3_edge_level_ttest.csv
#   output/Fig3D_C3_significant_edges_p_lt_0.05.csv
#   ...
#
#   output/Fig3D_C3_C4_C5_C8_all_mouse_edge_prob_with_outlier_flag.csv
#   output/Fig3D_C3_C4_C5_C8_all_mouse_edge_prob_after_outlier_removal.csv
#   output/Fig3D_C3_C4_C5_C8_all_edge_level_ttest.csv
#   output/Fig3D_C3_C4_C5_C8_all_significant_edges_p_lt_0.05.csv
# ============================================================

from pathlib import Path

import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import networkx as nx

from scipy.stats import ttest_ind
from matplotlib.lines import Line2D


# ============================================================
# 1. Load configuration
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_FILE = SCRIPT_DIR / "cfg.yaml"

with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

TRANSITION_BOUTS_CSV = (
    SCRIPT_DIR / config["input_files"]["transition_bouts"]
).resolve()

OUT_DIR = (SCRIPT_DIR / config["output_dir"]).resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)

AGE_LABEL = config["analysis"]["age"]

TARGET_CLUSTERS = [
    int(x) for x in config["analysis"]["target_clusters"]
]

ALPHA = float(config["analysis"]["alpha"])
REMOVE_OUTLIERS = bool(config["analysis"]["remove_outliers"])
IQR_MULTIPLIER = float(config["analysis"]["iqr_multiplier"])

MIN_ABS_DIFF_TO_DRAW = float(
    config["analysis"]["min_abs_diff_to_draw"]
)

MAX_EDGES_PER_PANEL = config["analysis"]["max_edges_per_panel"]
if MAX_EDGES_PER_PANEL is not None:
    MAX_EDGES_PER_PANEL = int(MAX_EDGES_PER_PANEL)

EXCLUDE_MICE = config["analysis"]["exclude_mice"]
if EXCLUDE_MICE is None:
    EXCLUDE_MICE = []

DPI = int(config["figure"]["dpi"])
FONT = config["figure"]["font"]

NODE_SIZE = int(config["figure"]["node_size"])
LABEL_SIZE = int(config["figure"]["label_size"])
TITLE_SIZE = int(config["figure"]["title_size"])

EDGE_BASE_WIDTH = float(config["figure"]["edge_base_width"])
EDGE_SCALE = float(config["figure"]["edge_scale"])
ARROW_SIZE = int(config["figure"]["arrow_size"])
ARROW_MARGIN_EXTRA = float(config["figure"]["arrow_margin_extra"])

CIRCLE_LIMIT = float(config["figure"]["circle_limit"])
LAYOUT_SCALE = float(config["figure"]["layout_scale"])

HD_UP_COLOR = config["colors"]["HD_up"]
HD_DOWN_COLOR = config["colors"]["HD_down"]

NODE_FILL_COLOR = config["colors"]["node_fill"]
NODE_EDGE_COLOR = config["colors"]["node_edge"]
NODE_LABEL_COLOR = config["colors"]["node_label"]


# ============================================================
# 2. Matplotlib style
# ============================================================

mpl.rcParams["font.family"] = FONT
mpl.rcParams["font.sans-serif"] = [FONT]
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["axes.unicode_minus"] = False


# ============================================================
# 3. Cluster / community definition
# ============================================================

CLUSTER_SYLLABLES = {
    3: [4, 5, 9, 18, 31, 34],
    4: [6, 7, 11, 12, 19, 22, 26, 28, 39],
    5: [0, 1, 2, 10, 15, 17, 25, 29],
    8: [3, 13, 14, 16, 21, 24, 36, 45],
}

CLUSTER_LABELS = {
    3: "C3",
    4: "C4",
    5: "C5",
    8: "C8",
}

CLUSTER_NAMES = {
    3: "Slow rotation",
    4: "Grooming",
    5: "Segmented locomotion",
    8: "Low activity",
}


# ============================================================
# 4. Helper functions
# ============================================================

def normalize_group(x):
    """Normalize genotype labels to WT or HD."""
    s = str(x).strip().upper()

    if s in ["WT", "CTRL", "CONTROL", "WILDTYPE", "WILD_TYPE"]:
        return "WT"

    if s in ["HD", "TG", "HET", "MUTANT", "MUT"]:
        return "HD"

    return s


def mark_iqr_outliers(df_sub, value_col="probability", multiplier=1.5):
    """Mark IQR outliers within one edge x genotype group."""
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


def load_transition_bouts(csv_path):
    """Load and clean transition bouts table."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Transition bouts file not found:\n{csv_path}\n\n"
            "Please check cfg.yaml."
        )

    tb = pd.read_csv(csv_path)

    required_cols = [
        "name",
        "group",
        "from_syllable",
        "to_syllable",
        "from_start_frame",
        "from_end_frame",
        "to_start_frame",
        "to_end_frame",
    ]

    missing = [c for c in required_cols if c not in tb.columns]

    if missing:
        raise ValueError(
            f"Missing required columns in transition bouts table: {missing}\n"
            f"Current columns: {tb.columns.tolist()}"
        )

    tb["name"] = tb["name"].astype(str)
    tb["group"] = tb["group"].map(normalize_group)

    tb["from_syllable"] = pd.to_numeric(
        tb["from_syllable"],
        errors="coerce",
    )

    tb["to_syllable"] = pd.to_numeric(
        tb["to_syllable"],
        errors="coerce",
    )

    tb = tb.dropna(
        subset=["from_syllable", "to_syllable"]
    ).copy()

    tb["from_syllable"] = tb["from_syllable"].astype(int)
    tb["to_syllable"] = tb["to_syllable"].astype(int)

    tb = tb[tb["group"].isin(["WT", "HD"])].copy()

    if len(EXCLUDE_MICE) > 0:
        tb = tb[~tb["name"].isin(EXCLUDE_MICE)].copy()

    if tb.empty:
        raise ValueError("Transition bouts table is empty after filtering.")

    return tb


def build_mouse_level_edge_probability(
    tb_cluster,
    node_order,
    all_mice_df,
):
    """
    For each mouse, compute row-normalized transition probability:

        P(to_syllable | from_syllable)

    Mice without transitions in this cluster are kept and assigned zero
    probabilities.
    """
    node_index = {s: i for i, s in enumerate(node_order)}
    rows = []

    for _, mouse_row in all_mice_df.iterrows():
        mouse = mouse_row["name"]
        group = mouse_row["group"]

        sub = tb_cluster[tb_cluster["name"] == mouse].copy()

        count_mat = np.zeros(
            (len(node_order), len(node_order)),
            dtype=float,
        )

        for _, row in sub.iterrows():
            source = int(row["from_syllable"])
            target = int(row["to_syllable"])

            if (
                source in node_index
                and target in node_index
                and source != target
            ):
                count_mat[node_index[source], node_index[target]] += 1

        row_sum = count_mat.sum(axis=1, keepdims=True)

        prob_mat = np.divide(
            count_mat,
            row_sum,
            out=np.zeros_like(count_mat),
            where=row_sum > 0,
        )

        for i, source in enumerate(node_order):
            for j, target in enumerate(node_order):
                if source == target:
                    continue

                rows.append(
                    {
                        "name": mouse,
                        "group": group,
                        "from_node": int(source),
                        "to_node": int(target),
                        "probability": float(prob_mat[i, j]),
                    }
                )

    return pd.DataFrame(rows)


def test_edges(mouse_edge_prob_df, cluster_id):
    """
    Edge-level WT vs HD test after optional IQR outlier removal.
    """
    work = mouse_edge_prob_df.copy()

    if REMOVE_OUTLIERS:
        work_flagged = (
            work
            .groupby(
                ["from_node", "to_node", "group"],
                group_keys=False,
            )
            .apply(
                lambda x: mark_iqr_outliers(
                    x,
                    value_col="probability",
                    multiplier=IQR_MULTIPLIER,
                )
            )
            .reset_index(drop=True)
        )

        stat_df = (
            work_flagged[~work_flagged["is_outlier"]]
            .copy()
            .reset_index(drop=True)
        )

    else:
        work_flagged = work.copy()
        work_flagged["is_outlier"] = False
        work_flagged["outlier_low"] = np.nan
        work_flagged["outlier_high"] = np.nan
        stat_df = work.copy()

    rows = []

    for (source, target), sub in stat_df.groupby(["from_node", "to_node"]):
        wt_vals = (
            sub.loc[sub["group"] == "WT", "probability"]
            .astype(float)
            .values
        )

        hd_vals = (
            sub.loc[sub["group"] == "HD", "probability"]
            .astype(float)
            .values
        )

        wt_mean = np.mean(wt_vals) if len(wt_vals) > 0 else np.nan
        hd_mean = np.mean(hd_vals) if len(hd_vals) > 0 else np.nan

        if pd.notna(wt_mean) and pd.notna(hd_mean):
            diff = hd_mean - wt_mean
        else:
            diff = np.nan

        if len(wt_vals) >= 2 and len(hd_vals) >= 2:
            res = ttest_ind(
                hd_vals,
                wt_vals,
                equal_var=False,
                nan_policy="omit",
            )
            t_stat = res.statistic
            p_value = res.pvalue
        else:
            t_stat = np.nan
            p_value = np.nan

        if pd.notna(diff) and diff > 0:
            direction = "HD upregulated"
        elif pd.notna(diff) and diff < 0:
            direction = "HD downregulated"
        else:
            direction = "No difference"

        rows.append(
            {
                "cluster": cluster_id,
                "cluster_label": CLUSTER_LABELS[cluster_id],
                "cluster_name": CLUSTER_NAMES[cluster_id],
                "from_node": int(source),
                "to_node": int(target),
                "WT_n": len(wt_vals),
                "HD_n": len(hd_vals),
                "WT_mean_prob": wt_mean,
                "HD_mean_prob": hd_mean,
                "HD_minus_WT": diff,
                "abs_diff": abs(diff) if pd.notna(diff) else np.nan,
                "t_stat": t_stat,
                "p_value": p_value,
                "direction": direction,
            }
        )

    edge_stat_df = pd.DataFrame(rows)

    return work_flagged, stat_df, edge_stat_df


def draw_difference_circular_graph(
    ax,
    edge_stat_sig_df,
    title="",
    node_size=NODE_SIZE,
    label_size=LABEL_SIZE,
    title_size=TITLE_SIZE,
    up_color=HD_UP_COLOR,
    down_color=HD_DOWN_COLOR,
):
    """
    Draw HD-WT differential circular graph.

    Only connected syllables are plotted.
    Isolated syllables are removed.
    """
    if edge_stat_sig_df is None or len(edge_stat_sig_df) == 0:
        ax.text(
            0.5,
            0.5,
            "No significant edges",
            ha="center",
            va="center",
            fontsize=12,
        )

        ax.set_title(title, fontsize=title_size)
        ax.set_aspect("equal", adjustable="box")
        ax.set_box_aspect(1)
        ax.set_xlim(-CIRCLE_LIMIT, CIRCLE_LIMIT)
        ax.set_ylim(-CIRCLE_LIMIT, CIRCLE_LIMIT)
        ax.axis("off")
        return

    df_plot = edge_stat_sig_df.copy()

    if MAX_EDGES_PER_PANEL is not None:
        df_plot = (
            df_plot
            .sort_values("abs_diff", ascending=False)
            .head(MAX_EDGES_PER_PANEL)
            .copy()
        )

    connected_nodes = sorted(
        set(df_plot["from_node"].astype(int).tolist())
        | set(df_plot["to_node"].astype(int).tolist())
    )

    if len(connected_nodes) == 0:
        ax.text(
            0.5,
            0.5,
            "No connected nodes",
            ha="center",
            va="center",
            fontsize=12,
        )

        ax.set_title(title, fontsize=title_size)
        ax.set_aspect("equal", adjustable="box")
        ax.set_box_aspect(1)
        ax.set_xlim(-CIRCLE_LIMIT, CIRCLE_LIMIT)
        ax.set_ylim(-CIRCLE_LIMIT, CIRCLE_LIMIT)
        ax.axis("off")
        return

    graph = nx.DiGraph()
    graph.add_nodes_from(connected_nodes)

    pos = nx.circular_layout(
        graph,
        scale=LAYOUT_SCALE,
    )

    ax.set_title(
        title,
        fontsize=title_size,
        pad=10,
    )

    nx.draw_networkx_nodes(
        graph,
        pos,
        nodelist=connected_nodes,
        node_color=NODE_FILL_COLOR,
        node_size=node_size,
        edgecolors=NODE_EDGE_COLOR,
        linewidths=1.5,
        ax=ax,
    )

    nx.draw_networkx_labels(
        graph,
        pos,
        labels={node: str(node) for node in connected_nodes},
        font_size=label_size,
        font_color=NODE_LABEL_COLOR,
        font_weight="bold",
        ax=ax,
    )

    edges_up = df_plot[df_plot["HD_minus_WT"] > 0].copy()
    edges_down = df_plot[df_plot["HD_minus_WT"] < 0].copy()

    node_radius_pts = np.sqrt(node_size) / 2.0
    arrow_margin = node_radius_pts + ARROW_MARGIN_EXTRA

    if len(edges_down) > 0:
        edges_down = (
            edges_down
            .sort_values("abs_diff", ascending=False)
            .reset_index(drop=True)
        )

        edgelist_down = list(
            zip(
                edges_down["from_node"].astype(int),
                edges_down["to_node"].astype(int),
            )
        )

        widths_down = (
            EDGE_BASE_WIDTH
            + EDGE_SCALE * edges_down["abs_diff"].astype(float).values
        ).tolist()

        nx.draw_networkx_edges(
            graph,
            pos,
            edgelist=edgelist_down,
            edge_color=down_color,
            width=widths_down,
            arrows=True,
            arrowsize=ARROW_SIZE,
            arrowstyle="-|>",
            alpha=0.95,
            connectionstyle="arc3,rad=0.15",
            min_source_margin=arrow_margin,
            min_target_margin=arrow_margin,
            ax=ax,
        )

    if len(edges_up) > 0:
        edges_up = (
            edges_up
            .sort_values("abs_diff", ascending=False)
            .reset_index(drop=True)
        )

        edgelist_up = list(
            zip(
                edges_up["from_node"].astype(int),
                edges_up["to_node"].astype(int),
            )
        )

        widths_up = (
            EDGE_BASE_WIDTH
            + EDGE_SCALE * edges_up["abs_diff"].astype(float).values
        ).tolist()

        nx.draw_networkx_edges(
            graph,
            pos,
            edgelist=edgelist_up,
            edge_color=up_color,
            width=widths_up,
            arrows=True,
            arrowsize=ARROW_SIZE,
            arrowstyle="-|>",
            alpha=0.95,
            connectionstyle="arc3,rad=-0.15",
            min_source_margin=arrow_margin,
            min_target_margin=arrow_margin,
            ax=ax,
        )

    ax.set_aspect("equal", adjustable="box")
    ax.set_box_aspect(1)

    ax.set_xlim(-CIRCLE_LIMIT, CIRCLE_LIMIT)
    ax.set_ylim(-CIRCLE_LIMIT, CIRCLE_LIMIT)

    ax.axis("off")


def make_edge_width_legend_handles(sig_all_df):
    """
    Create legend handles for edge width.

    Edge width represents:
        abs_diff = |HD mean transition probability - WT mean transition probability|

    The actual plotted width is:
        EDGE_BASE_WIDTH + EDGE_SCALE * abs_diff
    """
    if sig_all_df is None or len(sig_all_df) == 0:
        width_values = np.array(
            [
                MIN_ABS_DIFF_TO_DRAW,
                MIN_ABS_DIFF_TO_DRAW * 2,
                MIN_ABS_DIFF_TO_DRAW * 3,
            ],
            dtype=float,
        )
    else:
        vals = (
            sig_all_df["abs_diff"]
            .dropna()
            .astype(float)
            .values
        )

        if len(vals) == 0:
            width_values = np.array(
                [
                    MIN_ABS_DIFF_TO_DRAW,
                    MIN_ABS_DIFF_TO_DRAW * 2,
                    MIN_ABS_DIFF_TO_DRAW * 3,
                ],
                dtype=float,
            )
        else:
            width_values = np.nanquantile(
                vals,
                [0.25, 0.50, 0.75],
            )

            width_values = np.unique(
                np.round(width_values, 3)
            )

            if len(width_values) == 1:
                v = float(width_values[0])
                width_values = np.array(
                    [
                        max(v * 0.5, MIN_ABS_DIFF_TO_DRAW),
                        v,
                        v * 1.5,
                    ],
                    dtype=float,
                )

    handles = []

    for v in width_values:
        line_width = EDGE_BASE_WIDTH + EDGE_SCALE * float(v)

        handles.append(
            Line2D(
                [0],
                [0],
                color="black",
                lw=line_width,
                label=f"|HD-WT| = {v:.3f}",
            )
        )

    return handles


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

    print("\nSaved Figure 3D:")
    print(png_path)
    print(pdf_path)
    print(tiff_path)


# ============================================================
# 5. Main analysis
# ============================================================

def main():
    print("==============================================")
    print("Figure 3D: differential transition graphs")
    print("==============================================")
    print(f"Input file: {TRANSITION_BOUTS_CSV}")
    print(f"Output dir: {OUT_DIR}")

    tb = load_transition_bouts(TRANSITION_BOUTS_CSV)

    print("\nLoaded transition bouts:")
    print(tb.shape)

    all_mice_df = (
        tb[["name", "group"]]
        .drop_duplicates()
        .sort_values(["group", "name"])
        .reset_index(drop=True)
    )

    mouse_counts = (
        all_mice_df
        .groupby("group")
        .size()
        .reset_index(name="n_mice")
    )

    print("\nMouse counts:")
    print(mouse_counts)

    n_wt = int(
        mouse_counts.loc[
            mouse_counts["group"] == "WT",
            "n_mice",
        ].iloc[0]
    )

    n_hd = int(
        mouse_counts.loc[
            mouse_counts["group"] == "HD",
            "n_mice",
        ].iloc[0]
    )

    all_mouse_prob_flagged = []
    all_mouse_prob_after_outlier = []
    all_edge_stats = []
    cluster_sig_edges = {}

    for cluster_id in TARGET_CLUSTERS:
        if cluster_id not in CLUSTER_SYLLABLES:
            raise ValueError(
                f"Cluster {cluster_id} is not defined in CLUSTER_SYLLABLES."
            )

        nodes = CLUSTER_SYLLABLES[cluster_id]

        tb_cluster = tb[
            tb["from_syllable"].isin(nodes)
            & tb["to_syllable"].isin(nodes)
            & (tb["from_syllable"] != tb["to_syllable"])
        ].copy()

        print("\n" + "=" * 80)
        print(
            f"{CLUSTER_LABELS[cluster_id]} | "
            f"{CLUSTER_NAMES[cluster_id]}"
        )
        print("Syllables:", nodes)
        print("Transitions:", tb_cluster.shape[0])

        mouse_prob_df = build_mouse_level_edge_probability(
            tb_cluster=tb_cluster,
            node_order=nodes,
            all_mice_df=all_mice_df,
        )

        prob_flagged_df, prob_after_df, edge_stat_df = test_edges(
            mouse_edge_prob_df=mouse_prob_df,
            cluster_id=cluster_id,
        )

        sig_df = edge_stat_df[
            (edge_stat_df["p_value"] < ALPHA)
            & (edge_stat_df["abs_diff"] >= MIN_ABS_DIFF_TO_DRAW)
        ].copy()

        sig_df = (
            sig_df
            .sort_values("abs_diff", ascending=False)
            .reset_index(drop=True)
        )

        cluster_sig_edges[cluster_id] = sig_df

        all_mouse_prob_flagged.append(prob_flagged_df)
        all_mouse_prob_after_outlier.append(prob_after_df)
        all_edge_stats.append(edge_stat_df)

        cluster_label = CLUSTER_LABELS[cluster_id]

        prob_flagged_csv = (
            OUT_DIR
            / f"Fig3D_{cluster_label}_mouse_edge_prob_with_outlier_flag.csv"
        )

        prob_after_csv = (
            OUT_DIR
            / f"Fig3D_{cluster_label}_mouse_edge_prob_after_outlier_removal.csv"
        )

        edge_stat_csv = (
            OUT_DIR
            / f"Fig3D_{cluster_label}_edge_level_ttest.csv"
        )

        sig_csv = (
            OUT_DIR
            / f"Fig3D_{cluster_label}_significant_edges_p_lt_0.05.csv"
        )

        prob_flagged_df.to_csv(prob_flagged_csv, index=False)
        prob_after_df.to_csv(prob_after_csv, index=False)
        edge_stat_df.to_csv(edge_stat_csv, index=False)
        sig_df.to_csv(sig_csv, index=False)

        print("Significant edges:", len(sig_df))
        print(sig_df)

    mouse_prob_flagged_all_df = pd.concat(
        all_mouse_prob_flagged,
        ignore_index=True,
    )

    mouse_prob_after_all_df = pd.concat(
        all_mouse_prob_after_outlier,
        ignore_index=True,
    )

    edge_stats_all_df = pd.concat(
        all_edge_stats,
        ignore_index=True,
    )

    sig_all_df = edge_stats_all_df[
        (edge_stats_all_df["p_value"] < ALPHA)
        & (edge_stats_all_df["abs_diff"] >= MIN_ABS_DIFF_TO_DRAW)
    ].copy()

    mouse_prob_flagged_all_csv = (
        OUT_DIR
        / "Fig3D_C3_C4_C5_C8_all_mouse_edge_prob_with_outlier_flag.csv"
    )

    mouse_prob_after_all_csv = (
        OUT_DIR
        / "Fig3D_C3_C4_C5_C8_all_mouse_edge_prob_after_outlier_removal.csv"
    )

    edge_stats_all_csv = (
        OUT_DIR
        / "Fig3D_C3_C4_C5_C8_all_edge_level_ttest.csv"
    )

    sig_all_csv = (
        OUT_DIR
        / "Fig3D_C3_C4_C5_C8_all_significant_edges_p_lt_0.05.csv"
    )

    mouse_prob_flagged_all_df.to_csv(
        mouse_prob_flagged_all_csv,
        index=False,
    )

    mouse_prob_after_all_df.to_csv(
        mouse_prob_after_all_csv,
        index=False,
    )

    edge_stats_all_df.to_csv(
        edge_stats_all_csv,
        index=False,
    )

    sig_all_df.to_csv(
        sig_all_csv,
        index=False,
    )

    print("\nSaved combined tables:")
    print(mouse_prob_flagged_all_csv)
    print(mouse_prob_after_all_csv)
    print(edge_stats_all_csv)
    print(sig_all_csv)

    # --------------------------------------------------------
    # Plot combined 1 x 4 graph
    # --------------------------------------------------------
    fig, axes = plt.subplots(
        1,
        len(TARGET_CLUSTERS),
        figsize=(19.5, 4.8),
        subplot_kw={"aspect": "equal"},
    )

    axes = np.array(axes).flatten()

    for ax, cluster_id in zip(axes, TARGET_CLUSTERS):
        sig_df = cluster_sig_edges[cluster_id]

        title = (
            f"{CLUSTER_LABELS[cluster_id]} HD - WT\n"
            f"{CLUSTER_NAMES[cluster_id]}\n"
        )

        draw_difference_circular_graph(
            ax=ax,
            edge_stat_sig_df=sig_df,
            title=title,
        )

    # --------------------------------------------------------
    # Legends
    # --------------------------------------------------------
    direction_legend_handles = [
        Line2D(
            [0],
            [0],
            color=HD_UP_COLOR,
            lw=3,
            label="HD upregulated",
        ),
        Line2D(
            [0],
            [0],
            color=HD_DOWN_COLOR,
            lw=3,
            label="HD downregulated",
        ),
    ]

    width_legend_handles = make_edge_width_legend_handles(
        sig_all_df=sig_all_df,
    )

    direction_legend = fig.legend(
        handles=direction_legend_handles,
        title="Direction",
        frameon=False,
        fontsize=11,
        title_fontsize=12,
        loc="center right",
        bbox_to_anchor=(1.02, 0.63),
    )

    width_legend = fig.legend(
        handles=width_legend_handles,
        title="Edge width\n|HD-WT transition probability|",
        frameon=False,
        fontsize=10,
        title_fontsize=11,
        loc="center right",
        bbox_to_anchor=(1.04, 0.34),
        handlelength=2.8,
    )

    fig.add_artist(direction_legend)
    fig.add_artist(width_legend)

    fig.suptitle(
        f"{AGE_LABEL} differential intra-cluster transition graphs\n"
        f"C3, C4, C5, C8 | WT n={n_wt}, HD n={n_hd} | "
        f"outliers removed before t-test",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    plt.tight_layout(rect=[0, 0, 0.78, 0.94])

    save_figure(
        fig=fig,
        out_dir=OUT_DIR,
        prefix="Fig3D_C3_C4_C5_C8_differential_circular_graphs",
        dpi=DPI,
    )

    plt.show()

    print("\nDone.")


if __name__ == "__main__":
    main()