# Manuscript panel: Fig 4B
# Renamed for bioRxiv figure order (Du et al., 2026)
# ============================================================
# Figure 4B
# Age-dependent cluster occurrence donut plot
# ============================================================
#
# This script generates Figure 4B:
# Donut plots of cluster-level behavioral occurrence across
# 6mo / 9mo / 12mo in WT and HD mice.
#
# Main logic:
#   1. Read mouse-level cluster occurrence table
#   2. Detect cluster occurrence columns
#   3. Convert to long-format table
#   4. Normalize cluster occurrence within each mouse to 100%
#   5. Compute group mean occurrence percentage
#   6. Plot six donut charts:
#        6mo WT, 6mo HD, 9mo WT, 9mo HD, 12mo WT, 12mo HD
#
# Input:
#   ../../../data/cl_occ.csv
#
# Required columns:
#   age
#   group
#   name
#
# Expected cluster columns can be:
#   cluster_occurrence_C0 / cluster_occurrence_0
#   cluster_occurrence_C1 / cluster_occurrence_1
#   cluster_occurrence_C5 / cluster_occurrence_5
#   cluster_occurrence_C2 / cluster_occurrence_2
#   cluster_occurrence_C7 / cluster_occurrence_7
#   cluster_occurrence_C3 / cluster_occurrence_3
#   cluster_occurrence_C4 / cluster_occurrence_4
#   cluster_occurrence_C8 / cluster_occurrence_8
#   cluster_occurrence_Rear / cluster_occurrence_C9 / cluster_occurrence_-1
#
# Outputs:
#   output/Fig4B_age_dependent_cluster_donut.png
#   output/4B.pdf
#   output/Fig4B_age_dependent_cluster_donut.tiff
#   output/Fig4B_mouse_level_cluster_occurrence_long_for_donut.csv
#   output/Fig4B_group_mean_cluster_occurrence_for_donut.csv
# ============================================================

from pathlib import Path

import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

from matplotlib.patches import Patch


# ============================================================
# 1. Load configuration
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_FILE = SCRIPT_DIR / "cfg.yaml"

with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

MOUSE_CLUSTER_CSV = (
    SCRIPT_DIR / config["input_files"]["mouse_cluster_occurrence"]
).resolve()

OUT_DIR = (SCRIPT_DIR / config["output_dir"]).resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)

AGE_ORDER = [str(x) for x in config["analysis"]["age_order"]]
GROUP_ORDER = [str(x) for x in config["analysis"]["group_order"]]
SHOW_PCT_THRESHOLD = float(config["analysis"]["show_pct_threshold"])

DPI = int(config["figure"]["dpi"])
FONT = config["figure"]["font"]

OUTER_RADIUS = float(config["figure"]["outer_radius"])
RING_WIDTH = float(config["figure"]["ring_width"])
PCT_DISTANCE = float(config["figure"]["pct_distance"])

CLUSTER_COLORS = config["colors"]


# ============================================================
# 2. Matplotlib style
# ============================================================

mpl.rcParams["font.family"] = FONT
mpl.rcParams["font.sans-serif"] = [FONT]
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["axes.unicode_minus"] = False


# ============================================================
# 3. Cluster definition
# ============================================================

CLUSTER_ORDER_NUMERIC = [0, 1, 5, 2, 7, 3, 4, 8, -1]

CLUSTER_SHORT_LABEL_MAP = {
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

CLUSTER_DISPLAY_NAME_MAP = {
    "C0": "Head turning",
    "C1": "Body turning",
    "C5": "Fragmented locomotion",
    "C2": "Turning locomotion",
    "C7": "Fast rotation",
    "C3": "Slow rotation",
    "C4": "Grooming",
    "C8": "Low activity",
    "Rear": "Upright activity",
}

CLUSTER_ORDER = [
    CLUSTER_SHORT_LABEL_MAP[x] for x in CLUSTER_ORDER_NUMERIC
]


# ============================================================
# 4. Helper functions
# ============================================================

def normalize_age(x):
    """Normalize age labels to 6mo / 9mo / 12mo."""
    s = str(x).strip().lower().replace(" ", "")

    if s in ["6m", "6mo", "6month", "6months"]:
        return "6mo"

    if s in ["9m", "9mo", "9month", "9months"]:
        return "9mo"

    if s in ["12m", "12mo", "12month", "12months"]:
        return "12mo"

    return str(x).strip()


def normalize_group(x):
    """Normalize genotype labels to WT / HD."""
    s = str(x).strip().upper()

    if s in ["WT", "CTRL", "CONTROL", "WILDTYPE", "WILD_TYPE"]:
        return "WT"

    if s in ["HD", "TG", "HET", "MUTANT", "MUT"]:
        return "HD"

    return s


def load_mouse_cluster_table(csv_path):
    """Load mouse-level cluster occurrence table."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Input file not found:\n{csv_path}\n\n"
            "Please check cfg.yaml."
        )

    df = pd.read_csv(csv_path)

    required_cols = ["age", "group", "name"]
    missing = [c for c in required_cols if c not in df.columns]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}\n"
            f"Current columns: {df.columns.tolist()}"
        )

    df["age"] = df["age"].map(normalize_age)
    df["group"] = df["group"].map(normalize_group)
    df["name"] = df["name"].astype(str)

    df = df[df["age"].isin(AGE_ORDER)].copy()
    df = df[df["group"].isin(GROUP_ORDER)].copy()

    if df.empty:
        raise ValueError(
            "Input table is empty after filtering age and group."
        )

    return df


def detect_cluster_columns(df):
    """
    Detect cluster occurrence columns.

    The old table may still use 'usage' in the column names.
    We interpret these values as cluster occurrence for the figure.
    """
    cluster_col_candidates = {
        "C0": ["cluster_occurrence_C0", "cluster_occurrence_0",
               "cluster_occurrence_C0", "cluster_occurrence_0"],
        "C1": ["cluster_occurrence_C1", "cluster_occurrence_1",
               "cluster_occurrence_C1", "cluster_occurrence_1"],
        "C5": ["cluster_occurrence_C5", "cluster_occurrence_5",
               "cluster_occurrence_C5", "cluster_occurrence_5"],
        "C2": ["cluster_occurrence_C2", "cluster_occurrence_2",
               "cluster_occurrence_C2", "cluster_occurrence_2"],
        "C7": ["cluster_occurrence_C7", "cluster_occurrence_7",
               "cluster_occurrence_C7", "cluster_occurrence_7"],
        "C3": ["cluster_occurrence_C3", "cluster_occurrence_3",
               "cluster_occurrence_C3", "cluster_occurrence_3"],
        "C4": ["cluster_occurrence_C4", "cluster_occurrence_4",
               "cluster_occurrence_C4", "cluster_occurrence_4"],
        "C8": ["cluster_occurrence_C8", "cluster_occurrence_8",
               "cluster_occurrence_C8", "cluster_occurrence_8"],
        "Rear": ["cluster_occurrence_Rear", "cluster_occurrence_C9", "cluster_occurrence_-1",
                 "cluster_occurrence_Rear", "cluster_occurrence_C9",
                 "cluster_occurrence_-1"],
    }

    cluster_col_map = {}

    for cluster, candidates in cluster_col_candidates.items():
        found = None

        for col in candidates:
            if col in df.columns:
                found = col
                break

        if found is None:
            raise ValueError(
                f"Cannot find cluster occurrence column for {cluster}.\n"
                f"Tried: {candidates}\n"
                f"Available columns: {df.columns.tolist()}"
            )

        cluster_col_map[cluster] = found

    return cluster_col_map


def build_long_table(df, cluster_col_map):
    """
    Convert wide mouse-level table into long-format table.

    Output column is named 'occurrence', even if original columns
    are named cluster_occurrence_*.
    """
    long_rows = []

    for _, row in df.iterrows():
        for cluster in CLUSTER_ORDER:
            long_rows.append(
                {
                    "age": row["age"],
                    "group": row["group"],
                    "name": row["name"],
                    "cluster": cluster,
                    "cluster_name": CLUSTER_DISPLAY_NAME_MAP[cluster],
                    "occurrence": row[cluster_col_map[cluster]],
                }
            )

    long_df = pd.DataFrame(long_rows)

    long_df["occurrence"] = pd.to_numeric(
        long_df["occurrence"],
        errors="coerce",
    ).fillna(0)

    # Normalize within each mouse so donut sums to 100%.
    long_df["mouse_total_occurrence"] = (
        long_df
        .groupby(["age", "group", "name"])["occurrence"]
        .transform("sum")
    )

    # Avoid division by zero.
    long_df["occurrence_pct"] = np.where(
        long_df["mouse_total_occurrence"] > 0,
        100.0
        * long_df["occurrence"]
        / long_df["mouse_total_occurrence"],
        0.0,
    )

    return long_df


def summarize_group_mean(long_df):
    """Compute group mean cluster occurrence percentage."""
    summary_df = (
        long_df
        .groupby(["age", "group", "cluster"], as_index=False)
        .agg(
            mean_occurrence_pct=("occurrence_pct", "mean"),
            sd_occurrence_pct=("occurrence_pct", "std"),
            n_mice=("occurrence_pct", "count"),
        )
    )

    summary_df["sem_occurrence_pct"] = (
        summary_df["sd_occurrence_pct"]
        / np.sqrt(summary_df["n_mice"])
    )

    full_index = pd.MultiIndex.from_product(
        [AGE_ORDER, GROUP_ORDER, CLUSTER_ORDER],
        names=["age", "group", "cluster"],
    )

    summary_df = (
        summary_df
        .set_index(["age", "group", "cluster"])
        .reindex(full_index)
        .reset_index()
    )

    summary_df["mean_occurrence_pct"] = (
        summary_df["mean_occurrence_pct"].fillna(0)
    )

    summary_df["sd_occurrence_pct"] = (
        summary_df["sd_occurrence_pct"].fillna(0)
    )

    summary_df["sem_occurrence_pct"] = (
        summary_df["sem_occurrence_pct"].fillna(0)
    )

    summary_df["n_mice"] = (
        summary_df["n_mice"]
        .fillna(0)
        .astype(int)
    )

    return summary_df


def autopct_threshold(pct):
    """Show percentage label only when above threshold."""
    if pct < SHOW_PCT_THRESHOLD:
        return ""

    return f"{pct:.1f}%"


def plot_donut(summary_df, long_df):
    """Plot six age x genotype donut charts."""
    panel_order = []

    for age in AGE_ORDER:
        for group in GROUP_ORDER:
            panel_order.append((age, group))

    group_n = (
        long_df[["age", "group", "name"]]
        .drop_duplicates()
        .groupby(["age", "group"])
        .size()
        .to_dict()
    )

    n_panels = len(panel_order)

    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(4.7 * n_panels, 6.5),
    )

    if n_panels == 1:
        axes = [axes]

    fig.suptitle(
        "Cluster occurrence distribution across age",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )

    inner_radius = OUTER_RADIUS - RING_WIDTH

    for ax, (age, group) in zip(axes, panel_order):
        sub = summary_df[
            (summary_df["age"] == age)
            & (summary_df["group"] == group)
        ].copy()

        sub = (
            sub
            .set_index("cluster")
            .loc[CLUSTER_ORDER]
            .reset_index()
        )

        sizes = sub["mean_occurrence_pct"].astype(float).values
        colors = [CLUSTER_COLORS[c] for c in sub["cluster"]]

        n = group_n.get((age, group), 0)

        wedges, texts, autotexts = ax.pie(
            sizes,
            colors=colors,
            startangle=90,
            counterclock=False,
            radius=OUTER_RADIUS,
            wedgeprops=dict(
                width=RING_WIDTH,
                edgecolor="white",
                linewidth=1.2,
            ),
            autopct=autopct_threshold,
            pctdistance=PCT_DISTANCE,
            textprops=dict(
                color="black",
                fontsize=10,
                fontweight="normal",
            ),
        )

        centre_circle = plt.Circle(
            (0, 0),
            inner_radius,
            fc="white",
        )

        ax.add_artist(centre_circle)

        ax.text(
            0,
            0.08,
            group,
            ha="center",
            va="center",
            fontsize=14,
            fontweight="bold",
        )

        ax.text(
            0,
            -0.13,
            f"n={n}",
            ha="center",
            va="center",
            fontsize=9,
            fontweight="normal",
        )

        ax.set_title(
            age,
            fontsize=14,
            fontweight="bold",
            pad=10,
        )

        ax.set_aspect("equal")
        ax.axis("off")

        # Fine-tune percentage label sizes.
        for autotext, size in zip(autotexts, sizes):
            if size < SHOW_PCT_THRESHOLD:
                autotext.set_text("")
            elif size < 8:
                autotext.set_fontsize(8.2)
            elif size < 15:
                autotext.set_fontsize(9.2)
            else:
                autotext.set_fontsize(10)

    legend_handles = [
        Patch(
            facecolor=CLUSTER_COLORS[cluster],
            edgecolor="none",
            label=CLUSTER_DISPLAY_NAME_MAP[cluster],
        )
        for cluster in CLUSTER_ORDER
    ]

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=5,
        frameon=False,
        fontsize=14,
    )

    plt.tight_layout(rect=[0, 0.08, 1, 0.93])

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

    print("\nSaved Figure 4B:")
    print(png_path)
    print(pdf_path)
    print(tiff_path)


# ============================================================
# 5. Main
# ============================================================

def main():
    print("==============================================")
    print("Figure 4B: age-dependent cluster occurrence donut")
    print("==============================================")
    print(f"Input file: {MOUSE_CLUSTER_CSV}")
    print(f"Output dir: {OUT_DIR}")

    df = load_mouse_cluster_table(MOUSE_CLUSTER_CSV)

    print("\nLoaded table:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    cluster_col_map = detect_cluster_columns(df)

    print("\nDetected cluster columns:")
    for cluster, col in cluster_col_map.items():
        print(f"{cluster}: {col}")

    long_df = build_long_table(
        df=df,
        cluster_col_map=cluster_col_map,
    )

    long_csv = (
        OUT_DIR / "Fig4B_mouse_level_cluster_occurrence_long_for_donut.csv"
    )

    long_df.to_csv(long_csv, index=False)

    print("\nMouse counts:")
    mouse_counts = (
        long_df[["age", "group", "name"]]
        .drop_duplicates()
        .groupby(["age", "group"])
        .size()
        .reset_index(name="n_mice")
    )

    print(mouse_counts)

    summary_df = summarize_group_mean(long_df)

    summary_csv = (
        OUT_DIR / "Fig4B_group_mean_cluster_occurrence_for_donut.csv"
    )

    summary_df.to_csv(summary_csv, index=False)

    print("\nSaved tables:")
    print(long_csv)
    print(summary_csv)

    print("\nSummary preview:")
    print(summary_df.head(12))

    fig, axes = plot_donut(
        summary_df=summary_df,
        long_df=long_df,
    )

    save_figure(
        fig=fig,
        out_dir=OUT_DIR,
        prefix="Fig4B_age_dependent_cluster_donut",
        dpi=DPI,
    )

    plt.show()

    print("\nDone.")


if __name__ == "__main__":
    main()