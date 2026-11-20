# Manuscript panel: Fig 1E
# Renamed for bioRxiv figure order (Du et al., 2026)
# ============================================================
# Figure 1L: 12mo syllable transition circular network
# ============================================================
#
# This script generates Figure 1L:
# WT / HD / HD-WT syllable transition circular networks.
#
# Input:
#   data/processed/12mo_transition_bouts.csv
#
# Required columns:
#   name
#   group
#   from_syllable
#   to_syllable
#
# Output:
#   output/Fig1E_syllable_transition_network.png
#   output/1E.pdf
#   output/Fig1E_syllable_transition_network.tiff
#   output/Fig1E_edge_statistics.csv
#   output/Fig1E_WT_top_transitions.csv
#   output/Fig1E_HD_top_transitions.csv
#   output/Fig1E_HD_minus_WT_significant_transitions.csv
# ============================================================

from pathlib import Path
from itertools import product

import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import ttest_ind
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath


# ============================================================
# 1. Load configuration
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_FILE = SCRIPT_DIR / "cfg.yaml"

with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

INPUT_FILE = (SCRIPT_DIR / config["input_file"]).resolve()
OUT_DIR = (SCRIPT_DIR / config["output_dir"]).resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)

SYLLABLES_TO_USE = list(range(int(config["syllables_to_use"])))

TOP_N_WT = int(config["top_n_wt"])
TOP_N_HD = int(config["top_n_hd"])
TOP_N_DIFF = int(config["top_n_diff"])
P_CUTOFF = float(config["p_cutoff"])

DPI = int(config["figure"]["dpi"])
FONT = config["figure"]["font"]

NETWORK_CONFIG = config["network"]
NODE_RADIUS = float(NETWORK_CONFIG["node_radius"])
MIN_EDGE_WIDTH = float(NETWORK_CONFIG["min_edge_width"])
MAX_EDGE_WIDTH = float(NETWORK_CONFIG["max_edge_width"])
INSIDE_STRENGTH = float(NETWORK_CONFIG["inside_strength"])
BASE_CURVE_OFFSET = float(NETWORK_CONFIG["base_curve_offset"])
PAIR_SPREAD_STEP = float(NETWORK_CONFIG["pair_spread_step"])
RANK_SPREAD_STEP = float(NETWORK_CONFIG["rank_spread_step"])
TARGET_STOP_MULTIPLIER = float(NETWORK_CONFIG["target_stop_multiplier"])

COLORS = config["colors"]

WT_COLOR_1 = COLORS["WT_primary"]
WT_COLOR_2 = COLORS["WT_secondary"]
HD_COLOR_1 = COLORS["HD_primary"]
HD_COLOR_2 = COLORS["HD_secondary"]

DIFF_UP_COLOR = COLORS["HD_increased"]
DIFF_DOWN_COLOR = COLORS["HD_decreased"]

NODE_FILL_COLOR = COLORS["node_fill"]
NODE_EDGE_COLOR = COLORS["node_edge"]
TEXT_COLOR = COLORS["text"]


# ============================================================
# 2. Matplotlib style
# ============================================================

plt.rcParams["font.family"] = FONT
plt.rcParams["font.sans-serif"] = [FONT]
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["axes.unicode_minus"] = False


# ============================================================
# 3. Helper functions
# ============================================================

def p_to_star(p):
    """Convert p-value into significance stars."""
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def load_transition_data(csv_path):
    """Load transition bout table and validate required columns."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Input file not found:\n{csv_path}\n\n"
            "Please put 12mo_transition_bouts.csv under data/processed/"
        )

    df = pd.read_csv(csv_path)

    required_cols = ["name", "group", "from_syllable", "to_syllable"]
    missing_cols = [c for c in required_cols if c not in df.columns]

    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    df["group"] = df["group"].astype(str).str.upper()
    df["name"] = df["name"].astype(str)

    df["from_syllable"] = pd.to_numeric(df["from_syllable"], errors="coerce")
    df["to_syllable"] = pd.to_numeric(df["to_syllable"], errors="coerce")

    df = df.dropna(subset=["from_syllable", "to_syllable"]).copy()
    df["from_syllable"] = df["from_syllable"].astype(int)
    df["to_syllable"] = df["to_syllable"].astype(int)

    df = df[df["group"].isin(["WT", "HD"])].copy()

    return df


def build_mouse_level_transition_prob(df, syllables_to_use):
    """
    For each mouse, transition probability is calculated as:

        edge_count / total_transitions

    Self-transitions are excluded.
    Missing edges are filled with 0.
    """

    df_use = df[
        df["from_syllable"].isin(syllables_to_use)
        & df["to_syllable"].isin(syllables_to_use)
    ].copy()

    df_use = df_use[df_use["from_syllable"] != df_use["to_syllable"]].copy()

    total_df = (
        df_use.groupby(["name", "group"])
        .size()
        .reset_index(name="total_transitions")
    )

    edge_count_df = (
        df_use.groupby(["name", "group", "from_syllable", "to_syllable"])
        .size()
        .reset_index(name="edge_count")
    )

    all_edges = pd.DataFrame(
        list(product(syllables_to_use, syllables_to_use)),
        columns=["from_syllable", "to_syllable"],
    )
    all_edges = all_edges[
        all_edges["from_syllable"] != all_edges["to_syllable"]
    ].copy()

    all_mice = total_df[["name", "group"]].drop_duplicates().copy()
    all_mice["key"] = 1
    all_edges["key"] = 1

    full_df = all_mice.merge(all_edges, on="key").drop(columns="key")

    mouse_edge_df = (
        full_df.merge(
            edge_count_df,
            on=["name", "group", "from_syllable", "to_syllable"],
            how="left",
        )
        .merge(
            total_df,
            on=["name", "group"],
            how="left",
        )
    )

    mouse_edge_df["edge_count"] = mouse_edge_df["edge_count"].fillna(0)

    mouse_edge_df["prob"] = np.where(
        mouse_edge_df["total_transitions"] > 0,
        mouse_edge_df["edge_count"] / mouse_edge_df["total_transitions"],
        0,
    )

    return mouse_edge_df


def edge_statistics(mouse_edge_df):
    """
    Edge-wise WT vs HD comparison using mouse-level transition probabilities.

    Welch's t-test is used for each transition edge.
    """

    rows = []

    for (fr, to), sub in mouse_edge_df.groupby(["from_syllable", "to_syllable"]):
        wt_vals = sub.loc[sub["group"] == "WT", "prob"].values
        hd_vals = sub.loc[sub["group"] == "HD", "prob"].values

        wt_mean = np.mean(wt_vals) if len(wt_vals) > 0 else np.nan
        hd_mean = np.mean(hd_vals) if len(hd_vals) > 0 else np.nan
        diff = hd_mean - wt_mean

        if len(wt_vals) > 1 and len(hd_vals) > 1:
            t_res = ttest_ind(
                hd_vals,
                wt_vals,
                equal_var=False,
                nan_policy="omit",
            )
            p_value = t_res.pvalue
        else:
            p_value = np.nan

        rows.append(
            {
                "from_syllable": fr,
                "to_syllable": to,
                "WT_mean_prob": wt_mean,
                "HD_mean_prob": hd_mean,
                "HD_minus_WT": diff,
                "abs_HD_minus_WT": abs(diff),
                "p_value": p_value,
                "star": p_to_star(p_value),
            }
        )

    return pd.DataFrame(rows)


def add_rank_labels(edges_df):
    """
    Split displayed top transitions into two rank groups.

    Example:
    top 30 transitions:
        rank 1-15  = top-ranked transitions
        rank 16-30 = next-ranked transitions
    """

    edges_df = edges_df.copy()
    edges_df["display_rank"] = np.arange(1, len(edges_df) + 1)

    half_cut = int(np.ceil(len(edges_df) / 2))
    edges_df["rank_group"] = np.where(
        edges_df["display_rank"] <= half_cut,
        "top",
        "next",
    )

    return edges_df


def choose_significant_diff_edges(stats_df, p_cutoff=0.05, top_n=20):
    """Select significant HD-WT transition differences."""
    sub = stats_df[stats_df["p_value"] < p_cutoff].copy()

    if len(sub) == 0:
        return sub

    sub["abs_diff"] = sub["HD_minus_WT"].abs()
    sub = sub.sort_values("abs_diff", ascending=False).head(top_n).copy()
    sub["display_rank"] = np.arange(1, len(sub) + 1)

    return sub


def get_circle_positions(nodes, radius=1.0, start_angle_deg=90):
    """Arrange syllable nodes on a fixed circle."""
    n = len(nodes)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    angles = angles + np.deg2rad(start_angle_deg)

    pos = {}
    for node, ang in zip(nodes, angles):
        x = radius * np.cos(ang)
        y = radius * np.sin(ang)
        pos[node] = (x, y, ang)

    return pos


def scale_edge_width(values, min_w=0.9, max_w=4.2):
    """Scale edge width according to transition strength."""
    vals = np.array(values, dtype=float)

    if len(vals) == 0:
        return np.array([])

    vmin = np.nanmin(vals)
    vmax = np.nanmax(vals)

    if np.isclose(vmin, vmax):
        return np.full(len(vals), (min_w + max_w) / 2)

    return min_w + (vals - vmin) / (vmax - vmin) * (max_w - min_w)


def scale_legend_width(values, min_val, max_val, min_w=0.9, max_w=4.2):
    """
    Scale legend line widths using the same min/max range as the real plotted edges.

    This makes the numeric legend visually match the actual graph scaling.
    """
    vals = np.array(values, dtype=float)

    if np.isclose(min_val, max_val):
        return np.full(len(vals), (min_w + max_w) / 2)

    vals = np.clip(vals, min_val, max_val)

    return min_w + (vals - min_val) / (max_val - min_val) * (max_w - min_w)


def draw_node(ax, x, y, label, radius=0.085):
    """Draw one syllable node."""
    circ = Circle(
        (x, y),
        radius=radius,
        facecolor=NODE_FILL_COLOR,
        edgecolor=NODE_EDGE_COLOR,
        linewidth=1.6,
        zorder=5,
    )
    ax.add_patch(circ)

    ax.text(
        x,
        y,
        str(label),
        ha="center",
        va="center",
        fontsize=9,
        color=TEXT_COLOR,
        fontweight="bold",
        zorder=6,
    )


def unit_vector(x1, y1, x2, y2):
    """Return unit vector from point 1 to point 2."""
    dx = x2 - x1
    dy = y2 - y1
    dist = np.sqrt(dx**2 + dy**2)

    if dist == 0:
        return 0.0, 0.0, 0.0

    return dx / dist, dy / dist, dist


def point_from_center_toward(cx, cy, tx, ty, r):
    """Move from node center toward target point by radius r."""
    ux, uy, dist = unit_vector(cx, cy, tx, ty)

    if dist == 0:
        return cx, cy

    return cx + ux * r, cy + uy * r


def build_pair_multiplicity_table(edges_df):
    """
    Count displayed edges for each unordered pair.

    This helps separate reciprocal or locally overlapping edges.
    """

    edges_df = edges_df.copy()

    pair_keys = []
    for _, row in edges_df.iterrows():
        fr = int(row["from_syllable"])
        to = int(row["to_syllable"])
        pair_keys.append(tuple(sorted((fr, to))))

    edges_df["pair_key"] = pair_keys

    pair_counter = {}
    occurrence_idx = []

    for pair_key in edges_df["pair_key"]:
        pair_counter[pair_key] = pair_counter.get(pair_key, 0) + 1
        occurrence_idx.append(pair_counter[pair_key])

    edges_df["pair_occurrence_idx"] = occurrence_idx

    pair_sizes = edges_df["pair_key"].value_counts().to_dict()
    edges_df["pair_total_count"] = edges_df["pair_key"].map(pair_sizes)

    return edges_df


def get_curve_sign_and_offset(fr, to, idx, row=None):
    """
    Separate reciprocal and crowded edges.

    A-to-B and B-to-A are assigned opposite curvature signs.
    """

    fr = int(fr)
    to = int(to)

    curve_sign = 1 if fr < to else -1
    curve_offset = BASE_CURVE_OFFSET

    if row is not None:
        occurrence = int(row.get("pair_occurrence_idx", 1))
        total = int(row.get("pair_total_count", 1))
        display_rank = int(row.get("display_rank", idx + 1))

        if total > 1:
            center = (total + 1) / 2
            curve_offset += PAIR_SPREAD_STEP * abs(occurrence - center)

            if occurrence % 2 == 0:
                curve_sign *= -1

        curve_offset += RANK_SPREAD_STEP * ((display_rank - 1) % 5)

    circular_dist = abs(fr - to)
    circular_dist = min(circular_dist, len(SYLLABLES_TO_USE) - circular_dist)

    if circular_dist <= 3:
        curve_offset += 0.07
    elif circular_dist <= 6:
        curve_offset += 0.035

    return curve_sign, curve_offset


def build_inside_control_point(
    p1,
    p2,
    curve_sign=1,
    curve_offset=0.16,
    inside_strength=0.38,
):
    """Build a quadratic Bezier control point inside the circle."""
    x1, y1 = p1
    x2, y2 = p2

    mx = (x1 + x2) / 2
    my = (y1 + y2) / 2

    bx = mx * (1 - inside_strength)
    by = my * (1 - inside_strength)

    dx = x2 - x1
    dy = y2 - y1
    dist = np.sqrt(dx**2 + dy**2)

    if dist == 0:
        return bx, by

    nx = -dy / dist
    ny = dx / dist

    cx = bx + curve_sign * nx * curve_offset
    cy = by + curve_sign * ny * curve_offset

    r_ctrl = np.sqrt(cx**2 + cy**2)
    max_r = 0.78

    if r_ctrl > max_r:
        cx = cx / r_ctrl * max_r
        cy = cy / r_ctrl * max_r

    return cx, cy


def draw_directed_edge_inside_circle(
    ax,
    p1,
    p2,
    color,
    width,
    alpha=0.9,
    node_radius=0.085,
    inside_strength=0.38,
    curve_sign=1,
    curve_offset=0.16,
    zorder=2,
):
    """Draw one directed edge inside the syllable circle."""
    x1, y1 = p1
    x2, y2 = p2

    cx, cy = build_inside_control_point(
        p1=(x1, y1),
        p2=(x2, y2),
        curve_sign=curve_sign,
        curve_offset=curve_offset,
        inside_strength=inside_strength,
    )

    sx, sy = point_from_center_toward(
        x1,
        y1,
        cx,
        cy,
        node_radius * 1.03,
    )

    target_stop_radius = node_radius * TARGET_STOP_MULTIPLIER + 0.012 * width

    ex, ey = point_from_center_toward(
        x2,
        y2,
        cx,
        cy,
        target_stop_radius,
    )

    path = MplPath(
        [(sx, sy), (cx, cy), (ex, ey)],
        [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3],
    )

    patch = FancyArrowPatch(
        path=path,
        arrowstyle="-|>",
        mutation_scale=7.2 + width * 1.0,
        linewidth=width,
        color=color,
        alpha=alpha,
        zorder=zorder,
        capstyle="round",
        joinstyle="round",
    )

    ax.add_patch(patch)


def draw_circular_panel(
    ax,
    edges_df,
    panel_title,
    all_nodes,
    color_main="#4C72B0",
    color_light="#AFC2E8",
    node_radius=0.085,
    show_all_nodes=True,
    diff_mode=False,
):
    """Draw one circular transition network panel."""
    ax.set_aspect("equal")
    ax.axis("off")

    edges_df = edges_df.copy()

    if len(edges_df) > 0:
        used_nodes = sorted(
            set(edges_df["from_syllable"].tolist())
            | set(edges_df["to_syllable"].tolist())
        )
        edges_df = build_pair_multiplicity_table(edges_df)
    else:
        used_nodes = []

    nodes_to_draw = list(all_nodes) if show_all_nodes else used_nodes
    pos = get_circle_positions(nodes_to_draw, radius=1.0, start_angle_deg=90)

    if len(edges_df) > 0:
        if diff_mode:
            weight_vals = edges_df["HD_minus_WT"].abs().values
        else:
            weight_vals = edges_df["mean_prob"].values

        widths = scale_edge_width(
            weight_vals,
            min_w=MIN_EDGE_WIDTH,
            max_w=MAX_EDGE_WIDTH,
        )

        for idx, (_, row) in enumerate(edges_df.iterrows()):
            fr = int(row["from_syllable"])
            to = int(row["to_syllable"])

            if fr not in pos or to not in pos:
                continue

            x1, y1, _ = pos[fr]
            x2, y2, _ = pos[to]

            width = widths[idx]

            if diff_mode:
                diff_val = row["HD_minus_WT"]
                edge_color = DIFF_UP_COLOR if diff_val > 0 else DIFF_DOWN_COLOR
                alpha = 0.88
                zorder = 2
            else:
                rank_group = row.get("rank_group", "top")

                if rank_group == "top":
                    edge_color = color_main
                    alpha = 0.90
                    zorder = 3
                else:
                    edge_color = color_light
                    alpha = 0.78
                    zorder = 2

            curve_sign, curve_offset = get_curve_sign_and_offset(
                fr,
                to,
                idx,
                row=row,
            )

            draw_directed_edge_inside_circle(
                ax=ax,
                p1=(x1, y1),
                p2=(x2, y2),
                color=edge_color,
                width=width,
                alpha=alpha,
                node_radius=node_radius,
                inside_strength=INSIDE_STRENGTH,
                curve_sign=curve_sign,
                curve_offset=curve_offset,
                zorder=zorder,
            )

    for node in nodes_to_draw:
        x, y, _ = pos[node]
        draw_node(ax, x, y, node, radius=node_radius)

    ax.set_xlim(-1.30, 1.30)
    ax.set_ylim(-1.30, 1.30)
    ax.set_title(panel_title, fontsize=14, pad=12)


def save_figure(fig, out_dir, prefix, dpi=600):
    """Save figure as PNG, PDF, and TIFF."""
    out_png = out_dir / f"{prefix}.png"
    out_pdf = out_dir / f"{prefix}.pdf"
    out_tiff = out_dir / f"{prefix}.tiff"

    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(
        out_tiff,
        dpi=dpi,
        bbox_inches="tight",
        format="tiff",
        pil_kwargs={"compression": "tiff_lzw"},
    )

    print("\nSaved figures:")
    print(out_png)
    print(out_pdf)
    print(out_tiff)


# ============================================================
# 4. Main analysis
# ============================================================

def main():
    print("==============================================")
    print("Figure 1L: 12mo syllable transition network")
    print("==============================================")
    print(f"Input file: {INPUT_FILE}")
    print(f"Output dir: {OUT_DIR}")

    # ----------------------------
    # Load and filter data
    # ----------------------------
    df = load_transition_data(INPUT_FILE)

    df = df[
        df["from_syllable"].isin(SYLLABLES_TO_USE)
        & df["to_syllable"].isin(SYLLABLES_TO_USE)
    ].copy()

    print("\nRaw transition rows after filtering:", len(df))
    print("Groups:", df["group"].value_counts().to_dict())

    # ----------------------------
    # Build mouse-level table
    # ----------------------------
    mouse_edge_df = build_mouse_level_transition_prob(
        df,
        SYLLABLES_TO_USE,
    )

    n_wt = mouse_edge_df.loc[mouse_edge_df["group"] == "WT", "name"].nunique()
    n_hd = mouse_edge_df.loc[mouse_edge_df["group"] == "HD", "name"].nunique()

    print("WT mice:", n_wt)
    print("HD mice:", n_hd)

    # ----------------------------
    # Statistics
    # ----------------------------
    stats_df = edge_statistics(mouse_edge_df)

    edge_stats_csv = OUT_DIR / "Fig1E_edge_statistics.csv"
    stats_df.to_csv(edge_stats_csv, index=False)

    # WT top edges
    wt_edges = (
        stats_df[["from_syllable", "to_syllable", "WT_mean_prob"]]
        .rename(columns={"WT_mean_prob": "mean_prob"})
        .sort_values("mean_prob", ascending=False)
        .head(TOP_N_WT)
        .copy()
    )
    wt_edges = add_rank_labels(wt_edges)

    # HD top edges
    hd_edges = (
        stats_df[["from_syllable", "to_syllable", "HD_mean_prob"]]
        .rename(columns={"HD_mean_prob": "mean_prob"})
        .sort_values("mean_prob", ascending=False)
        .head(TOP_N_HD)
        .copy()
    )
    hd_edges = add_rank_labels(hd_edges)

    # Significant HD-WT difference edges
    diff_edges = choose_significant_diff_edges(
        stats_df=stats_df,
        p_cutoff=P_CUTOFF,
        top_n=TOP_N_DIFF,
    ).copy()

    print("WT top edges:", len(wt_edges))
    print("HD top edges:", len(hd_edges))
    print("Significant diff edges plotted:", len(diff_edges))

    wt_edges_csv = OUT_DIR / "Fig1E_WT_top_transitions.csv"
    hd_edges_csv = OUT_DIR / "Fig1E_HD_top_transitions.csv"
    diff_edges_csv = OUT_DIR / "Fig1E_HD_minus_WT_significant_transitions.csv"

    wt_edges.to_csv(wt_edges_csv, index=False)
    hd_edges.to_csv(hd_edges_csv, index=False)
    diff_edges.to_csv(diff_edges_csv, index=False)

    # ========================================================
    # Numeric values for line-width legends
    # ========================================================
    #
    # Legend 1:
    #   WT / HD panel line width = mean transition probability
    #
    # Legend 2:
    #   HD - WT panel line width = absolute HD-WT difference
    #
    # You can change these values according to your real data range.
    # The labels will be shown as percentages.
    # ========================================================

    mean_prob_legend_values = [0.005, 0.010, 0.020]
    abs_diff_legend_values = [0.0025, 0.005, 0.010]

    mean_prob_values_for_scaling = pd.concat(
        [
            wt_edges["mean_prob"],
            hd_edges["mean_prob"],
        ],
        ignore_index=True,
    ).dropna().values

    if len(mean_prob_values_for_scaling) > 0:
        mean_prob_min = np.nanmin(mean_prob_values_for_scaling)
        mean_prob_max = np.nanmax(mean_prob_values_for_scaling)
    else:
        mean_prob_min = min(mean_prob_legend_values)
        mean_prob_max = max(mean_prob_legend_values)

    if len(diff_edges) > 0:
        abs_diff_values_for_scaling = diff_edges["HD_minus_WT"].abs().dropna().values
        abs_diff_min = np.nanmin(abs_diff_values_for_scaling)
        abs_diff_max = np.nanmax(abs_diff_values_for_scaling)
    else:
        abs_diff_min = min(abs_diff_legend_values)
        abs_diff_max = max(abs_diff_legend_values)

    mean_prob_legend_lws = scale_legend_width(
        values=mean_prob_legend_values,
        min_val=mean_prob_min,
        max_val=mean_prob_max,
        min_w=MIN_EDGE_WIDTH,
        max_w=MAX_EDGE_WIDTH,
    )

    abs_diff_legend_lws = scale_legend_width(
        values=abs_diff_legend_values,
        min_val=abs_diff_min,
        max_val=abs_diff_max,
        min_w=MIN_EDGE_WIDTH,
        max_w=MAX_EDGE_WIDTH,
    )

    # ----------------------------
    # Plot
    # ----------------------------
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(16.8, 5.5),
    )

    ax_wt, ax_hd, ax_diff = axes

    fig.subplots_adjust(
        left=0.04,
        right=0.82,
        top=0.84,
        bottom=0.10,
        wspace=0.16,
    )

    draw_circular_panel(
        ax=ax_wt,
        edges_df=wt_edges,
        panel_title="WT",
        all_nodes=SYLLABLES_TO_USE,
        color_main=WT_COLOR_1,
        color_light=WT_COLOR_2,
        node_radius=NODE_RADIUS,
        show_all_nodes=True,
        diff_mode=False,
    )

    draw_circular_panel(
        ax=ax_hd,
        edges_df=hd_edges,
        panel_title="HD",
        all_nodes=SYLLABLES_TO_USE,
        color_main=HD_COLOR_1,
        color_light=HD_COLOR_2,
        node_radius=NODE_RADIUS,
        show_all_nodes=True,
        diff_mode=False,
    )

    draw_circular_panel(
        ax=ax_diff,
        edges_df=diff_edges,
        panel_title="HD - WT",
        all_nodes=SYLLABLES_TO_USE,
        node_radius=NODE_RADIUS,
        show_all_nodes=True,
        diff_mode=True,
    )

    # ========================================================
    # Legends
    # ========================================================

    # --------------------------------------------------------
    # Color legend for WT / HD top-ranked and next-ranked edges
    # --------------------------------------------------------
    handles_main = [
        Line2D(
            [0],
            [0],
            color=WT_COLOR_1,
            lw=2.8,
            label="WT top-ranked transitions (1-15)",
        ),
        Line2D(
            [0],
            [0],
            color=WT_COLOR_2,
            lw=2.2,
            label="WT next-ranked transitions (16-30)",
        ),
        Line2D(
            [0],
            [0],
            color=HD_COLOR_1,
            lw=2.8,
            label="HD top-ranked transitions (1-15)",
        ),
        Line2D(
            [0],
            [0],
            color=HD_COLOR_2,
            lw=2.2,
            label="HD next-ranked transitions (16-30)",
        ),
    ]

    fig.legend(
        handles=handles_main,
        loc="upper center",
        bbox_to_anchor=(0.38, 0.98),
        ncol=2,
        frameon=False,
        fontsize=10,
        handlelength=2.2,
        columnspacing=1.5,
        handletextpad=0.6,
    )

    # --------------------------------------------------------
    # Direction legend for HD-WT difference panel
    # --------------------------------------------------------
    handles_diff = [
        Line2D(
            [0],
            [0],
            color=DIFF_UP_COLOR,
            lw=2.8,
            label="HD-enriched transitions",
        ),
        Line2D(
            [0],
            [0],
            color=DIFF_DOWN_COLOR,
            lw=2.8,
            label="WT-enriched transitions",
        ),
    ]

    legend_diff = ax_diff.legend(
        handles=handles_diff,
        loc="upper left",
        bbox_to_anchor=(1.03, 0.98),
        frameon=False,
        fontsize=10,
        handlelength=2.4,
        borderaxespad=0.0,
        title="Direction",
        title_fontsize=10,
    )

    ax_diff.add_artist(legend_diff)

    # --------------------------------------------------------
    # Line width legend 1:
    # WT / HD panels = mean transition probability
    # --------------------------------------------------------
    handles_mean_prob_width = [
        Line2D(
            [0],
            [0],
            color="black",
            lw=mean_prob_legend_lws[0],
            label=f"{mean_prob_legend_values[0] * 100:.1f}%",
        ),
        Line2D(
            [0],
            [0],
            color="black",
            lw=mean_prob_legend_lws[1],
            label=f"{mean_prob_legend_values[1] * 100:.1f}%",
        ),
        Line2D(
            [0],
            [0],
            color="black",
            lw=mean_prob_legend_lws[2],
            label=f"{mean_prob_legend_values[2] * 100:.1f}%",
        ),
    ]

    legend_mean_prob = ax_diff.legend(
        handles=handles_mean_prob_width,
        loc="upper left",
        bbox_to_anchor=(1.03, 0.70),
        frameon=False,
        fontsize=10,
        handlelength=2.8,
        borderaxespad=0.0,
        title="Mean transition\nprobability",
        title_fontsize=10,
    )

    ax_diff.add_artist(legend_mean_prob)

    # --------------------------------------------------------
    # Line width legend 2:
    # HD - WT panel = absolute group difference
    # --------------------------------------------------------
    handles_abs_diff_width = [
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

    ax_diff.legend(
        handles=handles_abs_diff_width,
        loc="upper left",
        bbox_to_anchor=(1.03, 0.42),
        frameon=False,
        fontsize=10,
        handlelength=2.8,
        borderaxespad=0.0,
        title="Absolute HD-WT\ndifference",
        title_fontsize=10,
    )

    fig.suptitle(
        "12mo WT vs HD syllable transition networks",
        fontsize=16,
        y=1.03,
    )

    # ----------------------------
    # Save
    # ----------------------------
    save_figure(
        fig=fig,
        out_dir=OUT_DIR,
        prefix="Fig1E_syllable_transition_network",
        dpi=DPI,
    )

    plt.show()

    print("\nSaved tables:")
    print(edge_stats_csv)
    print(wt_edges_csv)
    print(hd_edges_csv)
    print(diff_edges_csv)


if __name__ == "__main__":
    main()