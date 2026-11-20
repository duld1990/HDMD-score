# Manuscript panel: Fig 4C
# Renamed for bioRxiv figure order (Du et al., 2026)
# ============================================================
# Figure 4C
# Age-dependent cluster-level HD-WT differential transition graph
# ============================================================
#
# This script generates Figure 4C:
# 6mo / 9mo / 12mo cluster-level HD-WT differential transition graphs.
#
# Main logic:
#   1. Read transition_bouts.csv for 6mo, 9mo, and 12mo
#   2. Map each syllable to behavioral cluster
#   3. Compute mouse-level cluster transition probability:
#        P(to_cluster | from_cluster)
#   4. Remove IQR outliers before statistics
#   5. Perform edge-wise WT vs HD t-test
#   6. Keep significant HD-WT differential edges
#   7. For each source cluster, keep top K edges by abs(HD-WT)
#   8. Plot circular transition graphs across age
#
# Edge color:
#   HD upregulated   = HD purple
#   HD downregulated = WT blue
#
# Edge rank:
#   1st-ranked = largest significant |HD-WT| edge from each source cluster
#   2nd-ranked = second-largest significant |HD-WT| edge from each source cluster
#
# Edge width:
#   Edge width represents absolute HD-WT transition probability difference.
#
# Inputs:
#   ../../../data/tr_6mo.csv
#   ../../../data/tr_9mo.csv
#   ../../../data/tr_12mo.csv
#
# Outputs:
#   output/Fig4C_age_dependent_cluster_transition_graph.png
#   output/4C.pdf
#   output/Fig4C_age_dependent_cluster_transition_graph.tiff
#
#   output/Fig4C_6mo_mouse_level_cluster_transition_probability.csv
#   output/Fig4C_6mo_cluster_edge_probability_with_outlier_flag.csv
#   output/Fig4C_6mo_cluster_edge_probability_after_outlier_removal.csv
#   output/Fig4C_6mo_cluster_edge_HD_vs_WT_ttest.csv
#   output/Fig4C_6mo_cluster_HD_minus_WT_significant_edges.csv
#   ...
# ============================================================

from pathlib import Path

import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

from matplotlib.patches import FancyArrowPatch, Circle
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb
from scipy.stats import ttest_ind


# ============================================================
# 1. Load configuration
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_FILE = SCRIPT_DIR / "cfg.yaml"

with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

OUT_DIR = (SCRIPT_DIR / config["output_dir"]).resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)

AGE_ORDER = [str(x) for x in config["analysis"]["age_order"]]

AGE_TO_TRANSITION_CSV = {
    age: (SCRIPT_DIR / config["input_files"]["transition_bouts"][age]).resolve()
    for age in AGE_ORDER
}

REMOVE_SELF_TRANSITIONS = bool(config["analysis"]["remove_self_transitions"])

P_THRESH = float(config["analysis"]["p_thresh"])
TOPK_DIFF_PER_NODE = int(config["analysis"]["topk_diff_per_node"])
MIN_ABS_DIFF = float(config["analysis"]["min_abs_diff"])

REMOVE_OUTLIERS_FOR_DIFF = bool(config["analysis"]["remove_outliers_for_diff"])
IQR_MULTIPLIER = float(config["analysis"]["iqr_multiplier"])

DPI = int(config["figure"]["dpi"])
FONT = config["figure"]["font"]

NODE_RADIUS = float(config["figure"]["node_radius"])
NODE_LABEL_SIZE = int(config["figure"]["node_label_size"])

EDGE_MIN_WIDTH = float(config["figure"]["edge_min_width"])
EDGE_MAX_WIDTH = float(config["figure"]["edge_max_width"])
ARROW_SIZE = int(config["figure"]["arrow_size"])
ARROW_SHRINK = float(config["figure"]["arrow_shrink"])

CIRCLE_RADIUS = float(config["figure"]["circle_radius"])
AX_LIMIT = float(config["figure"]["ax_limit"])

WT_COLOR = config["colors"]["WT"]
HD_COLOR = config["colors"]["HD"]

NODE_FILL_COLOR = config["colors"]["node_fill"]
NODE_EDGE_COLOR = config["colors"]["node_edge"]
NODE_TEXT_COLOR = config["colors"]["node_text"]

LIGHTEN_AMOUNT = float(config["colors"]["lighten_amount"])


# ============================================================
# 2. Matplotlib style
# ============================================================

mpl.rcParams["font.family"] = FONT
mpl.rcParams["font.sans-serif"] = [FONT]
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["axes.unicode_minus"] = False


# ============================================================
# 3. Cluster / syllable mapping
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

# This is the same visual cluster order used in your original figure.
CLUSTER_ORDER = [0, 1, 5, 2, 7, 3, 4, 8, -1]

# Node labels displayed inside the graph.
# Rear is displayed as 9 in your original graph.
CLUSTER_LABEL_MAP = {
    0: "0",
    1: "1",
    5: "5",
    2: "2",
    7: "7",
    3: "3",
    4: "4",
    8: "8",
    -1: "9",
}

CLUSTER_NAME_MAP = {
    0: "C0",
    1: "C1",
    5: "C5",
    2: "C2",
    7: "C7",
    3: "C3",
    4: "C4",
    8: "C8",
    -1: "Rear",
}


def build_syllable_to_cluster_map():
    """Build syllable-to-cluster dictionary."""
    syllable_to_cluster = {}

    for _, row in COMMUNITY_TABLE.iterrows():
        cluster = int(row["community_final"])

        for syllable in row["syllables"]:
            syllable_to_cluster[int(syllable)] = cluster

    return syllable_to_cluster


SYLLABLE_TO_CLUSTER = build_syllable_to_cluster_map()


# ============================================================
# 4. Color helper
# ============================================================

def lighten_color(color, amount=0.50):
    """Lighten a matplotlib-compatible color."""
    rgb = np.array(to_rgb(color))
    white = np.array([1.0, 1.0, 1.0])
    return tuple(rgb + (white - rgb) * amount)


# Difference panel colors:
# HD upregulated = HD purple
# HD downregulated = WT blue
DIFF_UP_1 = HD_COLOR
DIFF_UP_2 = lighten_color(HD_COLOR, LIGHTEN_AMOUNT)

DIFF_DOWN_1 = WT_COLOR
DIFF_DOWN_2 = lighten_color(WT_COLOR, LIGHTEN_AMOUNT)


# ============================================================
# 5. Helper functions
# ============================================================

def normalize_group(x):
    """Normalize group labels to WT / HD."""
    s = str(x).strip().upper()

    if s in ["WT", "CTRL", "CONTROL", "WILDTYPE", "WILD_TYPE"]:
        return "WT"

    if s in ["HD", "TG", "HET", "MUTANT", "MUT"]:
        return "HD"

    return s


def mark_iqr_outliers(df_sub, value_col="prob", multiplier=1.5):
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


def circular_positions(node_order, radius=1.0, start_angle_deg=90):
    """Generate circular node positions."""
    pos = {}
    n_nodes = len(node_order)

    angles = np.linspace(0, 2 * np.pi, n_nodes, endpoint=False)
    angles = angles + np.deg2rad(start_angle_deg)

    for node, angle in zip(node_order, angles):
        pos[node] = (
            radius * np.cos(angle),
            radius * np.sin(angle),
        )

    return pos


def scale_width(values, min_w=0.9, max_w=3.2):
    """Scale edge widths by absolute difference values."""
    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        return np.array([])

    vmin = np.nanmin(values)
    vmax = np.nanmax(values)

    if not np.isfinite(vmin) or not np.isfinite(vmax):
        return np.full(len(values), (min_w + max_w) / 2)

    if np.isclose(vmin, vmax):
        return np.full(len(values), (min_w + max_w) / 2)

    return min_w + (values - vmin) / (vmax - vmin) * (max_w - min_w)


def scale_legend_width(values, min_val, max_val, min_w=0.9, max_w=3.2):
    """
    Scale legend line widths using the same min/max range as the real plotted edges.

    This makes the numeric line-width legend visually match the actual graph.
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


def load_transition_bouts(age_label, csv_path):
    """
    Load transition bouts and map syllables to clusters.
    """
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Cannot find {age_label} transition file:\n{csv_path}\n\n"
            "Please check cfg.yaml."
        )

    tb = pd.read_csv(csv_path)

    required_cols = [
        "name",
        "group",
        "from_syllable",
        "to_syllable",
    ]

    missing = [c for c in required_cols if c not in tb.columns]

    if len(missing) > 0:
        raise ValueError(
            f"{age_label}: missing required columns: {missing}\n"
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

    tb = tb.dropna(subset=["from_syllable", "to_syllable"]).copy()

    tb["from_syllable"] = tb["from_syllable"].astype(int)
    tb["to_syllable"] = tb["to_syllable"].astype(int)

    tb = tb[tb["group"].isin(["WT", "HD"])].copy()

    tb["from_cluster"] = tb["from_syllable"].map(SYLLABLE_TO_CLUSTER)
    tb["to_cluster"] = tb["to_syllable"].map(SYLLABLE_TO_CLUSTER)

    tb = tb.dropna(subset=["from_cluster", "to_cluster"]).copy()

    tb["from_cluster"] = tb["from_cluster"].astype(int)
    tb["to_cluster"] = tb["to_cluster"].astype(int)

    tb = tb[
        tb["from_cluster"].isin(CLUSTER_ORDER)
        & tb["to_cluster"].isin(CLUSTER_ORDER)
    ].copy()

    if REMOVE_SELF_TRANSITIONS:
        tb = tb[tb["from_cluster"] != tb["to_cluster"]].copy()

    if tb.empty:
        raise ValueError(
            f"{age_label}: transition table is empty after filtering."
        )

    return tb


def build_mouse_level_cluster_transition_probability(tb):
    """
    Build mouse-level cluster transition probability:

        P(to_cluster | from_cluster)

    Output columns:
        name, group, from_cluster, to_cluster, prob
    """
    all_mice = (
        tb[["name", "group"]]
        .drop_duplicates()
        .sort_values(["group", "name"])
        .reset_index(drop=True)
    )

    all_edges = []

    for from_cluster in CLUSTER_ORDER:
        for to_cluster in CLUSTER_ORDER:
            if REMOVE_SELF_TRANSITIONS and from_cluster == to_cluster:
                continue

            all_edges.append(
                {
                    "from_cluster": from_cluster,
                    "to_cluster": to_cluster,
                }
            )

    all_edges_df = pd.DataFrame(all_edges)

    rows = []

    for _, mouse_row in all_mice.iterrows():
        mouse = mouse_row["name"]
        group = mouse_row["group"]

        sub = tb[tb["name"] == mouse].copy()

        edge_count = (
            sub
            .groupby(["from_cluster", "to_cluster"])
            .size()
            .reset_index(name="n_edge")
        )

        from_total = (
            sub
            .groupby("from_cluster")
            .size()
            .reset_index(name="n_from_total")
        )

        tmp = all_edges_df.copy()
        tmp["name"] = mouse
        tmp["group"] = group

        tmp = tmp.merge(
            edge_count,
            on=["from_cluster", "to_cluster"],
            how="left",
        )

        tmp = tmp.merge(
            from_total,
            on="from_cluster",
            how="left",
        )

        tmp["n_edge"] = tmp["n_edge"].fillna(0)
        tmp["n_from_total"] = tmp["n_from_total"].fillna(0)

        tmp["prob"] = np.where(
            tmp["n_from_total"] > 0,
            tmp["n_edge"] / tmp["n_from_total"],
            0.0,
        )

        rows.append(tmp)

    transition_mouse_df = pd.concat(rows, ignore_index=True)

    return transition_mouse_df


def compute_difference_stats(transition_mouse_df, age_label):
    """
    Edge-wise WT vs HD test on mouse-level probabilities.
    """
    df = transition_mouse_df.copy()

    if REMOVE_OUTLIERS_FOR_DIFF:
        flagged = (
            df
            .groupby(
                ["from_cluster", "to_cluster", "group"],
                group_keys=False,
            )
            .apply(
                lambda x: mark_iqr_outliers(
                    x,
                    value_col="prob",
                    multiplier=IQR_MULTIPLIER,
                )
            )
            .reset_index(drop=True)
        )

        stat_df = (
            flagged[~flagged["is_outlier"]]
            .copy()
            .reset_index(drop=True)
        )

    else:
        flagged = df.copy()
        flagged["is_outlier"] = False
        flagged["outlier_low"] = np.nan
        flagged["outlier_high"] = np.nan
        stat_df = df.copy()

    rows = []

    for (from_cluster, to_cluster), sub in stat_df.groupby(
        ["from_cluster", "to_cluster"]
    ):
        wt_vals = (
            sub.loc[sub["group"] == "WT", "prob"]
            .astype(float)
            .values
        )

        hd_vals = (
            sub.loc[sub["group"] == "HD", "prob"]
            .astype(float)
            .values
        )

        wt_vals = wt_vals[np.isfinite(wt_vals)]
        hd_vals = hd_vals[np.isfinite(hd_vals)]

        if len(wt_vals) == 0 or len(hd_vals) == 0:
            continue

        wt_mean = np.mean(wt_vals)
        hd_mean = np.mean(hd_vals)

        diff = hd_mean - wt_mean

        if len(wt_vals) >= 2 and len(hd_vals) >= 2:
            t_stat, p_value = ttest_ind(
                hd_vals,
                wt_vals,
                equal_var=False,
                nan_policy="omit",
            )
        else:
            t_stat, p_value = np.nan, np.nan

        rows.append(
            {
                "age": age_label,
                "from_cluster": from_cluster,
                "to_cluster": to_cluster,
                "from_cluster_label": CLUSTER_NAME_MAP.get(
                    from_cluster,
                    str(from_cluster),
                ),
                "to_cluster_label": CLUSTER_NAME_MAP.get(
                    to_cluster,
                    str(to_cluster),
                ),
                "WT_n": len(wt_vals),
                "HD_n": len(hd_vals),
                "WT_mean_prob": wt_mean,
                "HD_mean_prob": hd_mean,
                "HD_minus_WT": diff,
                "abs_diff": abs(diff),
                "t_stat": t_stat,
                "p_value": p_value,
                "significant": pd.notna(p_value) and (p_value < P_THRESH),
                "direction": (
                    "HD upregulated"
                    if diff > 0
                    else "HD downregulated"
                ),
            }
        )

    edge_stats_df = pd.DataFrame(rows)

    return flagged, stat_df, edge_stats_df


def extract_difference_edges(edge_stats_df):
    """
    Keep significant differential edges.

    For each source cluster, keep top K edges by abs(HD-WT).

    Rank meaning:
        rank = 1 means the largest significant |HD-WT| edge from that source cluster.
        rank = 2 means the second-largest significant |HD-WT| edge from that source cluster.
    """
    if edge_stats_df is None or len(edge_stats_df) == 0:
        return []

    sig = edge_stats_df[
        (edge_stats_df["significant"])
        & (edge_stats_df["abs_diff"] >= MIN_ABS_DIFF)
    ].copy()

    if len(sig) == 0:
        return []

    edges = []

    for from_cluster, sub in sig.groupby("from_cluster"):
        sub = (
            sub
            .sort_values("abs_diff", ascending=False)
            .head(TOPK_DIFF_PER_NODE)
        )

        for rank, (_, row) in enumerate(sub.iterrows(), start=1):
            edges.append(
                {
                    "from": int(row["from_cluster"]),
                    "to": int(row["to_cluster"]),
                    "weight": float(row["abs_diff"]),
                    "rank": int(rank),
                    "direction": row["direction"],
                    "raw_diff": float(row["HD_minus_WT"]),
                    "p_value": float(row["p_value"]),
                }
            )

    return edges


def draw_node_circles(ax, pos, node_order, node_radius=NODE_RADIUS):
    """Draw circular cluster nodes."""
    for node in node_order:
        x, y = pos[node]

        circle = Circle(
            (x, y),
            radius=node_radius,
            facecolor=NODE_FILL_COLOR,
            edgecolor=NODE_EDGE_COLOR,
            linewidth=1.5,
            zorder=5,
        )

        ax.add_patch(circle)

        ax.text(
            x,
            y,
            CLUSTER_LABEL_MAP.get(node, str(node)),
            ha="center",
            va="center",
            fontsize=NODE_LABEL_SIZE,
            color=NODE_TEXT_COLOR,
            fontweight="bold",
            zorder=6,
        )


def draw_difference_edges(ax, pos, edge_list):
    """Draw directed differential transition edges."""
    if len(edge_list) == 0:
        return

    weights = [edge["weight"] for edge in edge_list]

    widths = scale_width(
        weights,
        min_w=EDGE_MIN_WIDTH,
        max_w=EDGE_MAX_WIDTH,
    )

    pair_counter = {}

    for edge, linewidth in zip(edge_list, widths):
        source = edge["from"]
        target = edge["to"]
        rank = edge["rank"]
        direction = edge["direction"]

        x1, y1 = pos[source]
        x2, y2 = pos[target]

        if rank == 1:
            rad_mag = 0.18
        else:
            rad_mag = 0.36

        pair_key = tuple(sorted([str(source), str(target)]))
        pair_counter[pair_key] = pair_counter.get(pair_key, 0) + 1

        if pair_counter[pair_key] > 1:
            rad_mag += 0.12 * (pair_counter[pair_key] - 1)

        sign = 1 if str(source) < str(target) else -1
        rad = sign * rad_mag

        if direction == "HD upregulated":
            color = DIFF_UP_1 if rank == 1 else DIFF_UP_2
        else:
            color = DIFF_DOWN_1 if rank == 1 else DIFF_DOWN_2

        alpha = 0.95 if rank == 1 else 0.55

        arrow = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=ARROW_SIZE,
            linewidth=linewidth,
            color=color,
            alpha=alpha,
            shrinkA=ARROW_SHRINK,
            shrinkB=ARROW_SHRINK,
            connectionstyle=f"arc3,rad={rad}",
            zorder=2,
            capstyle="round",
            joinstyle="round",
        )

        ax.add_patch(arrow)


def setup_axis(ax, title):
    """Set common circular graph axis style."""
    ax.set_title(
        title,
        fontsize=15,
        fontweight="bold",
        pad=14,
    )

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-AX_LIMIT, AX_LIMIT)
    ax.set_ylim(-AX_LIMIT, AX_LIMIT)
    ax.axis("off")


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

    print("\nSaved Figure 4C:")
    print(png_path)
    print(pdf_path)
    print(tiff_path)


# ============================================================
# 6. Main analysis
# ============================================================

def main():
    print("==============================================")
    print("Figure 4C: age-dependent cluster transition graph")
    print("==============================================")
    print(f"Output dir: {OUT_DIR}")

    age_results = {}

    for age_label in AGE_ORDER:
        csv_path = AGE_TO_TRANSITION_CSV[age_label]

        print("\n" + "=" * 80)
        print(age_label)
        print(csv_path)

        tb_age = load_transition_bouts(
            age_label=age_label,
            csv_path=csv_path,
        )

        print("\nLoaded transition bouts:")
        print(tb_age.shape)

        mouse_counts = (
            tb_age[["group", "name"]]
            .drop_duplicates()
            .groupby("group")
            .size()
            .reset_index(name="n_mice")
        )

        print("\nMouse counts:")
        print(mouse_counts)

        transition_mouse_df = build_mouse_level_cluster_transition_probability(
            tb_age
        )

        flagged_df, stat_df, edge_stats_df = compute_difference_stats(
            transition_mouse_df=transition_mouse_df,
            age_label=age_label,
        )

        diff_edges = extract_difference_edges(edge_stats_df)

        print("\nSignificant differential edges:")
        print(pd.DataFrame(diff_edges))

        age_results[age_label] = {
            "tb_age": tb_age,
            "transition_mouse_df": transition_mouse_df,
            "flagged_df": flagged_df,
            "stat_df": stat_df,
            "edge_stats_df": edge_stats_df,
            "diff_edges": diff_edges,
            "mouse_counts": mouse_counts,
        }

        # Save intermediate tables
        transition_mouse_csv = (
            OUT_DIR
            / f"Fig4C_{age_label}_mouse_level_cluster_transition_probability.csv"
        )

        flagged_csv = (
            OUT_DIR
            / f"Fig4C_{age_label}_cluster_edge_probability_with_outlier_flag.csv"
        )

        stat_csv = (
            OUT_DIR
            / f"Fig4C_{age_label}_cluster_edge_probability_after_outlier_removal.csv"
        )

        edge_stats_csv = (
            OUT_DIR
            / f"Fig4C_{age_label}_cluster_edge_HD_vs_WT_ttest.csv"
        )

        sig_csv = (
            OUT_DIR
            / f"Fig4C_{age_label}_cluster_HD_minus_WT_significant_edges.csv"
        )

        transition_mouse_df.to_csv(transition_mouse_csv, index=False)
        flagged_df.to_csv(flagged_csv, index=False)
        stat_df.to_csv(stat_csv, index=False)
        edge_stats_df.to_csv(edge_stats_csv, index=False)
        pd.DataFrame(diff_edges).to_csv(sig_csv, index=False)

        print("\nSaved tables:")
        print(transition_mouse_csv)
        print(flagged_csv)
        print(stat_csv)
        print(edge_stats_csv)
        print(sig_csv)

    # --------------------------------------------------------
    # Save combined edge stats across ages
    # --------------------------------------------------------
    all_edge_stats = pd.concat(
        [
            age_results[age]["edge_stats_df"]
            for age in AGE_ORDER
        ],
        ignore_index=True,
    )

    all_edge_stats_csv = (
        OUT_DIR / "Fig4C_all_age_cluster_edge_HD_vs_WT_ttest.csv"
    )

    all_edge_stats.to_csv(all_edge_stats_csv, index=False)

    print("\nSaved combined edge stats:")
    print(all_edge_stats_csv)

    # --------------------------------------------------------
    # Plot 1 x 3 age progression graph
    # --------------------------------------------------------
    pos = circular_positions(
        CLUSTER_ORDER,
        radius=CIRCLE_RADIUS,
        start_angle_deg=90,
    )

    fig, axes = plt.subplots(
        1,
        len(AGE_ORDER),
        figsize=(5.3 * len(AGE_ORDER), 5.4),
    )

    if len(AGE_ORDER) == 1:
        axes = [axes]

    for ax, age_label in zip(axes, AGE_ORDER):
        result = age_results[age_label]

        diff_edges = result["diff_edges"]
        mouse_counts = result["mouse_counts"]

        if "WT" in mouse_counts["group"].values:
            n_wt = int(
                mouse_counts.loc[
                    mouse_counts["group"] == "WT",
                    "n_mice",
                ].iloc[0]
            )
        else:
            n_wt = 0

        if "HD" in mouse_counts["group"].values:
            n_hd = int(
                mouse_counts.loc[
                    mouse_counts["group"] == "HD",
                    "n_mice",
                ].iloc[0]
            )
        else:
            n_hd = 0

        title = f"{age_label} HD - WT"

        setup_axis(ax, title)

        draw_difference_edges(
            ax=ax,
            pos=pos,
            edge_list=diff_edges,
        )

        draw_node_circles(
            ax=ax,
            pos=pos,
            node_order=CLUSTER_ORDER,
            node_radius=NODE_RADIUS,
        )

        ax.text(
            0.5,
            -0.08,
            f"WT n={n_wt}, HD n={n_hd}",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=10,
        )

    # ========================================================
    # Legends
    # ========================================================

    # --------------------------------------------------------
    # Direction + rank legend
    # --------------------------------------------------------
    # 1st-ranked:
    #   The largest significant |HD-WT| edge from each source cluster.
    #
    # 2nd-ranked:
    #   The second-largest significant |HD-WT| edge from each source cluster.
    # --------------------------------------------------------

    rank_direction_handles = [
        Line2D(
            [0],
            [0],
            color=DIFF_UP_1,
            lw=3.2,
            label="HD upregulated, 1st-ranked",
        ),
        Line2D(
            [0],
            [0],
            color=DIFF_UP_2,
            lw=3.2,
            label="HD upregulated, 2nd-ranked",
        ),
        Line2D(
            [0],
            [0],
            color=DIFF_DOWN_1,
            lw=3.2,
            label="HD downregulated, 1st-ranked",
        ),
        Line2D(
            [0],
            [0],
            color=DIFF_DOWN_2,
            lw=3.2,
            label="HD downregulated, 2nd-ranked",
        ),
    ]

    legend_rank_direction = fig.legend(
        handles=rank_direction_handles,
        frameon=False,
        fontsize=10,
        loc="center right",
        bbox_to_anchor=(1.06, 0.70),
        title="Direction and rank",
        title_fontsize=10,
        handlelength=2.6,
        handletextpad=0.7,
    )

    # --------------------------------------------------------
    # Numeric line-width legend
    # --------------------------------------------------------
    # In this figure:
    #   line width = absolute HD-WT transition probability difference
    #
    # These values are shown as percentages.
    #
    # You can modify these numbers if your actual range is different:
    #   [0.0025, 0.0050, 0.0100] = 0.25%, 0.50%, 1.00%
    # --------------------------------------------------------

    all_abs_diff_weights = []

    for age_label in AGE_ORDER:
        diff_edges = age_results[age_label]["diff_edges"]

        for edge in diff_edges:
            all_abs_diff_weights.append(float(edge["weight"]))

    if len(all_abs_diff_weights) > 0:
        abs_diff_min_for_legend = np.nanmin(all_abs_diff_weights)
        abs_diff_max_for_legend = np.nanmax(all_abs_diff_weights)
    else:
        abs_diff_min_for_legend = 0.0025
        abs_diff_max_for_legend = 0.0100

    abs_diff_legend_values = [0.0025, 0.0050, 0.0100]

    abs_diff_legend_lws = scale_legend_width(
        values=abs_diff_legend_values,
        min_val=abs_diff_min_for_legend,
        max_val=abs_diff_max_for_legend,
        min_w=EDGE_MIN_WIDTH,
        max_w=EDGE_MAX_WIDTH,
    )

    line_width_handles = [
        Line2D(
            [0],
            [0],
            color="black",
            lw=abs_diff_legend_lws[0],
            label=f"{abs_diff_legend_values[0] * 100:.2f}%",
        ),
        Line2D(
            [0],
            [0],
            color="black",
            lw=abs_diff_legend_lws[1],
            label=f"{abs_diff_legend_values[1] * 100:.2f}%",
        ),
        Line2D(
            [0],
            [0],
            color="black",
            lw=abs_diff_legend_lws[2],
            label=f"{abs_diff_legend_values[2] * 100:.2f}%",
        ),
    ]

    fig.legend(
        handles=line_width_handles,
        frameon=False,
        fontsize=10,
        loc="center right",
        bbox_to_anchor=(1.06, 0.38),
        title="|HD-WT| transition\nprobability difference",
        title_fontsize=10,
        handlelength=2.8,
        handletextpad=0.8,
    )

    # --------------------------------------------------------
    # Text explanation for 1st / 2nd
    # --------------------------------------------------------
    fig.text(
        0.875,
        0.20,
        "1st: largest |HD-WT| edge\n"
        "2nd: second-largest |HD-WT| edge\n"
        "within each source cluster",
        ha="left",
        va="top",
        fontsize=9,
        color=NODE_TEXT_COLOR,
    )

    fig.suptitle(
        "Age-dependent HD-WT difference in cluster-level transition structure",
        fontsize=16,
        fontweight="bold",
        y=1.02,
    )

    # Leave more space on the right for legends
    plt.tight_layout(rect=[0, 0, 0.82, 0.96])

    save_figure(
        fig=fig,
        out_dir=OUT_DIR,
        prefix="Fig4C_age_dependent_cluster_transition_graph",
        dpi=DPI,
    )

    plt.show()

    print("\nDone.")


if __name__ == "__main__":
    main()