# Manuscript panel: Fig 5A (+ Table 1)
# Renamed for bioRxiv figure order (Du et al., 2026)
# ============================================================
# Figure 5D + Table 1
# 15-min best feature block:
#   1) Select best feature block per age
#   2) Plot confusion matrices
#   3) Build NC-like summary table
#   4) Plot summary table figure
#
# No retraining in this script.
# It only reads saved performance summary CSVs.
# ============================================================

from pathlib import Path

import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl


# ============================================================
# 1. Load configuration
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_FILE = SCRIPT_DIR / "cfg.yaml"

with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

RECHECK_PERF_CSV = (
    SCRIPT_DIR / config["input_files"]["recheck_performance"]
).resolve()

ORIGINAL_PERF_CSV = (
    SCRIPT_DIR / config["input_files"]["original_performance"]
).resolve()

OUT_DIR = (SCRIPT_DIR / config["output_dir"]).resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)

AGE_ORDER = [str(x) for x in config["analysis"]["age_order"]]
TARGET_WINDOW = int(config["analysis"]["target_window_minutes"])
BEST_METRIC = str(config["analysis"]["best_metric"])

DPI = int(config["figure"]["dpi"])
FONT = config["figure"]["font"]

CONFUSION_FIG_W = float(config["figure"]["confusion_figsize_width"])
CONFUSION_FIG_H = float(config["figure"]["confusion_figsize_height"])

TABLE_FIG_W = float(config["figure"]["table_figsize_width"])
TABLE_FIG_H = float(config["figure"]["table_figsize_height"])

CMAP = config["figure"]["cmap"]
VMIN = float(config["figure"]["vmin"])
VMAX = float(config["figure"]["vmax"])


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

def load_performance_table():
    """
    Automatically choose performance CSV.

    Priority:
        1. Recheck 15-min performance table
        2. Original temporal-resolution all-performance table
    """
    if RECHECK_PERF_CSV.exists():
        perf_csv = RECHECK_PERF_CSV
        source = "recheck"
        print("Using recheck performance table:")
        print(perf_csv)

    elif ORIGINAL_PERF_CSV.exists():
        perf_csv = ORIGINAL_PERF_CSV
        source = "original"
        print("Using original temporal-resolution performance table:")
        print(perf_csv)

    else:
        raise FileNotFoundError(
            "Cannot find either performance CSV:\n"
            f"1) {RECHECK_PERF_CSV}\n"
            f"2) {ORIGINAL_PERF_CSV}\n\n"
            "Please run either the 15-min recheck script or the temporal-bin "
            "resolution comparison script first."
        )

    perf_df = pd.read_csv(perf_csv)

    print("\nLoaded performance table:")
    print("Source:", source)
    print("Shape:", perf_df.shape)
    print("Columns:")
    print(perf_df.columns.tolist())

    return perf_df, perf_csv, source


def clean_and_filter_15min(perf_df):
    """
    Basic checks and filter to 15-min rows.
    """
    required_cols = [
        "age",
        "feature_block",
        "AUC_oriented",
        "accuracy",
        "precision_HD",
        "recall_HD",
        "F1_HD",
    ]

    missing = [c for c in required_cols if c not in perf_df.columns]

    if len(missing) > 0:
        raise ValueError(
            f"Performance table missing required columns: {missing}\n"
            f"Available columns:\n{perf_df.columns.tolist()}"
        )

    perf_df = perf_df.copy()

    if "window_minutes" in perf_df.columns:
        perf_df["window_minutes"] = pd.to_numeric(
            perf_df["window_minutes"],
            errors="coerce",
        )

        perf_15 = perf_df[
            perf_df["window_minutes"] == TARGET_WINDOW
        ].copy()

    else:
        perf_15 = perf_df.copy()
        perf_15["window_minutes"] = TARGET_WINDOW

    if len(perf_15) == 0:
        raise ValueError(
            f"No {TARGET_WINDOW}-min rows found in performance table."
        )

    perf_15["age"] = perf_15["age"].astype(str)
    perf_15 = perf_15[perf_15["age"].isin(AGE_ORDER)].copy()

    if len(perf_15) == 0:
        raise ValueError(
            "No rows remained after filtering age_order."
        )

    numeric_cols = [
        "AUC_oriented",
        "accuracy",
        "balanced_accuracy",
        "precision_HD",
        "recall_HD",
        "F1_HD",
        "TN_WT_pred_WT",
        "FP_WT_pred_HD",
        "FN_HD_pred_WT",
        "TP_HD_pred_HD",
        "TN",
        "FP",
        "FN",
        "TP",
        "WT_n_bins",
        "HD_n_bins",
        "WT_n_mice",
        "HD_n_mice",
        "n_features",
        "n_bins",
        "n_mice",
    ]

    for col in numeric_cols:
        if col in perf_15.columns:
            perf_15[col] = pd.to_numeric(perf_15[col], errors="coerce")

    return perf_15


def select_best_feature_block(perf_15):
    """
    Select best feature block per age.

    Default ranking:
        AUC_oriented
        balanced_accuracy
        F1_HD
    """
    best_rows = []

    for age in AGE_ORDER:
        sub = perf_15[perf_15["age"] == age].copy()

        if len(sub) == 0:
            print(f"Warning: no rows for {age}")
            continue

        sort_cols = [BEST_METRIC]
        ascending = [False]

        if "balanced_accuracy" in sub.columns:
            sort_cols.append("balanced_accuracy")
            ascending.append(False)

        sort_cols.append("F1_HD")
        ascending.append(False)

        sub = sub.sort_values(sort_cols, ascending=ascending)

        best_rows.append(sub.iloc[0])

    best_df = pd.DataFrame(best_rows).reset_index(drop=True)

    best_df["age"] = pd.Categorical(
        best_df["age"].astype(str),
        categories=AGE_ORDER,
        ordered=True,
    )

    best_df = best_df.sort_values("age").reset_index(drop=True)

    return best_df


def get_first_existing_value(row, candidate_cols, default=np.nan):
    """
    Get the first non-NA value from candidate columns.
    """
    for col in candidate_cols:
        if col in row.index:
            value = row[col]

            if pd.notna(value):
                return value

    return default


def build_confusion_matrix_from_row(row):
    """
    Row convention:
        True WT, Pred WT = TN
        True WT, Pred HD = FP
        True HD, Pred WT = FN
        True HD, Pred HD = TP
    """
    tn = get_first_existing_value(row, ["TN_WT_pred_WT", "TN"])
    fp = get_first_existing_value(row, ["FP_WT_pred_HD", "FP"])
    fn = get_first_existing_value(row, ["FN_HD_pred_WT", "FN"])
    tp = get_first_existing_value(row, ["TP_HD_pred_HD", "TP"])

    if np.any(pd.isna([tn, fp, fn, tp])):
        raise ValueError(
            "Cannot find confusion matrix columns for this row.\n"
            "Expected one of:\n"
            "  TN_WT_pred_WT / FP_WT_pred_HD / FN_HD_pred_WT / TP_HD_pred_HD\n"
            "or\n"
            "  TN / FP / FN / TP\n\n"
            f"Available columns:\n{row.index.tolist()}"
        )

    cm_counts = np.array(
        [
            [int(tn), int(fp)],
            [int(fn), int(tp)],
        ],
        dtype=int,
    )

    row_sums = cm_counts.sum(axis=1, keepdims=True).astype(float)

    cm_rate = np.divide(
        cm_counts,
        row_sums,
        out=np.zeros_like(cm_counts, dtype=float),
        where=row_sums != 0,
    )

    return cm_counts, cm_rate


def build_plot_data_dict(best_df):
    """
    Convert selected best rows into plotting dictionary.
    """
    plot_data_dict = {}

    for _, row in best_df.iterrows():
        age = str(row["age"])

        cm_counts, cm_rate = build_confusion_matrix_from_row(row)

        plot_data_dict[age] = {
            "feature_block": str(row["feature_block"]),
            "cm_counts": cm_counts,
            "cm_rate": cm_rate,
            "AUC_oriented": float(row["AUC_oriented"]),
            "accuracy": float(row["accuracy"]),
            "precision_HD": float(row["precision_HD"]),
            "recall_HD": float(row["recall_HD"]),
            "F1_HD": float(row["F1_HD"]),
        }

    return plot_data_dict


def plot_confusion_matrices(plot_data_dict):
    """
    Plot Figure 5D confusion matrices.
    """
    fig, axes = plt.subplots(
        1,
        len(AGE_ORDER),
        figsize=(CONFUSION_FIG_W, CONFUSION_FIG_H),
        sharex=False,
        sharey=False,
    )

    if len(AGE_ORDER) == 1:
        axes = [axes]

    image_for_colorbar = None

    for ax, age in zip(axes, AGE_ORDER):
        if age not in plot_data_dict:
            ax.axis("off")
            continue

        data = plot_data_dict[age]
        cm_rate = data["cm_rate"]
        cm_counts = data["cm_counts"]

        image_for_colorbar = ax.imshow(
            cm_rate,
            cmap=CMAP,
            vmin=VMIN,
            vmax=VMAX,
            aspect="equal",
        )

        for i in range(2):
            for j in range(2):
                rate_val = cm_rate[i, j]
                count_val = cm_counts[i, j]

                text_color = "white" if rate_val > 0.55 else "black"

                ax.text(
                    j,
                    i,
                    f"{rate_val:.2f}\n({count_val})",
                    ha="center",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                    color=text_color,
                )

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        ax.set_xticklabels(["WT", "HD"], fontsize=10)
        ax.set_yticklabels(["WT", "HD"], fontsize=10)

        ax.set_xlabel("Predicted label", fontsize=10)

        if ax == axes[0]:
            ax.set_ylabel("True label", fontsize=10)

        ax.set_title(
            f"{age}\n{data['feature_block']}\n"
            f"AUC={data['AUC_oriented']:.2f}, Acc={data['accuracy']:.2f}",
            fontsize=10,
        )

        ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)

        ax.grid(
            which="minor",
            color="white",
            linestyle="-",
            linewidth=1.5,
        )

        ax.tick_params(
            which="minor",
            bottom=False,
            left=False,
        )

    fig.suptitle(
        "15-min bin WT vs HD classification: best feature block per age",
        fontsize=13,
        y=1.05,
    )

    plt.tight_layout(rect=[0, 0, 0.86, 1])

    cbar_ax = fig.add_axes([0.89, 0.24, 0.018, 0.56])
    colorbar = fig.colorbar(image_for_colorbar, cax=cbar_ax)

    colorbar.set_label("Classification rate", fontsize=10)
    colorbar.ax.tick_params(labelsize=9)

    cm_png = OUT_DIR / "5A_011.png"
    cm_pdf = OUT_DIR / "5A.pdf"
    cm_tiff = OUT_DIR / "Fig5A_15min_best_feature_block_confusion_matrices.tiff"

    fig.savefig(cm_png, dpi=DPI, bbox_inches="tight")
    fig.savefig(cm_pdf, bbox_inches="tight")
    fig.savefig(
        cm_tiff,
        dpi=DPI,
        bbox_inches="tight",
        format="tiff",
        pil_kwargs={"compression": "tiff_lzw"},
    )

    plt.show()

    print("\nSaved Figure 5D confusion matrices:")
    print(cm_png)
    print(cm_pdf)
    print(cm_tiff)


def build_table1_dataframe(plot_data_dict):
    """
    Build Table 1 summary dataframe.
    """
    table_df = pd.DataFrame(
        {
            "Metric": [
                "Feature block",
                "Accuracy",
                "Precision",
                "Recall",
                "F1-score",
                "AUC",
            ]
        }
    )

    for age in AGE_ORDER:
        if age not in plot_data_dict:
            table_df[age] = ["", "", "", "", "", ""]
            continue

        data = plot_data_dict[age]

        table_df[age] = [
            data["feature_block"],
            f"{data['accuracy'] * 100:.1f}",
            f"{data['precision_HD'] * 100:.1f}",
            f"{data['recall_HD'] * 100:.1f}",
            f"{data['F1_HD'] * 100:.1f}",
            f"{data['AUC_oriented'] * 100:.1f}",
        ]

    return table_df


def plot_table1(table_df):
    """
    Plot NC-like Table 1 figure.
    """
    fig, ax = plt.subplots(figsize=(TABLE_FIG_W, TABLE_FIG_H))
    ax.axis("off")

    table = ax.table(
        cellText=table_df.values,
        colLabels=table_df.columns,
        cellLoc="center",
        colLoc="center",
        loc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1.25, 1.60)

    n_rows = len(table_df)
    n_cols = len(table_df.columns)

    # Bold max value per metric row, excluding feature block.
    bold_cells = set()

    for row_idx, metric_name in enumerate(table_df["Metric"]):
        if metric_name == "Feature block":
            continue

        values = []

        for age in AGE_ORDER:
            try:
                values.append(float(table_df.loc[row_idx, age]))
            except Exception:
                values.append(np.nan)

        values = np.array(values, dtype=float)

        if np.all(np.isnan(values)):
            continue

        max_idx = np.nanargmax(values)

        # +1 because matplotlib table row 0 is header.
        # +1 because column 0 is Metric.
        bold_cells.add((row_idx + 1, max_idx + 1))

    for (row, col), cell in table.get_celld().items():
        cell.set_facecolor("white")
        cell.set_edgecolor("black")
        cell.set_linewidth(0.5)

        # NC-like horizontal lines only.
        cell.visible_edges = "horizontal"

        if row == 0:
            cell.set_text_props(weight="bold")
            cell.visible_edges = "BT"
            cell.set_linewidth(0.9)

        if col == 0 and row > 0:
            cell.set_text_props(weight="bold", ha="left")

        if (row, col) in bold_cells:
            cell.set_text_props(weight="bold")

    # Feature block row style.
    for col in range(n_cols):
        table[(1, col)].set_text_props(fontstyle="italic")
        table[(1, col)].set_facecolor("#F5F5F5")

    # Bottom line.
    for col in range(n_cols):
        table[(n_rows, col)].visible_edges = "B"
        table[(n_rows, col)].set_linewidth(0.9)

    ax.set_title(
        "15-min bin HD prediction performance (%)",
        fontsize=13,
        pad=12,
    )

    plt.tight_layout()

    table_png = OUT_DIR / "d_024.png"
    table_pdf = OUT_DIR / "T1.pdf"
    table_tiff = OUT_DIR / "Table1_15min_best_feature_block_summary.tiff"

    fig.savefig(table_png, dpi=DPI, bbox_inches="tight")
    fig.savefig(table_pdf, bbox_inches="tight")
    fig.savefig(
        table_tiff,
        dpi=DPI,
        bbox_inches="tight",
        format="tiff",
        pil_kwargs={"compression": "tiff_lzw"},
    )

    plt.show()

    print("\nSaved Table 1 figure:")
    print(table_png)
    print(table_pdf)
    print(table_tiff)


# ============================================================
# 4. Main
# ============================================================

def main():
    print("==============================================")
    print("Figure 5D + Table 1")
    print("15-min best feature block final plotting")
    print("No retraining in this script")
    print("==============================================")

    print("\nOutput dir:")
    print(OUT_DIR)

    perf_df, perf_csv, source = load_performance_table()
    perf_15 = clean_and_filter_15min(perf_df)

    candidate_csv = OUT_DIR / "5A_013.csv"
    perf_15.to_csv(candidate_csv, index=False)

    print("\n15-min candidate models:")
    preview_cols = [
        "window_minutes",
        "age",
        "feature_block",
        "n_features",
        "AUC_oriented",
        "accuracy",
        "balanced_accuracy",
        "precision_HD",
        "recall_HD",
        "F1_HD",
        "WT_n_bins",
        "HD_n_bins",
        "WT_n_mice",
        "HD_n_mice",
    ]

    preview_cols = [c for c in preview_cols if c in perf_15.columns]

    print(
        perf_15[preview_cols]
        .sort_values(["age", "AUC_oriented"], ascending=[True, False])
    )

    print("\nSaved candidate model table:")
    print(candidate_csv)

    best_df = select_best_feature_block(perf_15)

    best_csv = OUT_DIR / "5A_012.csv"
    best_df.to_csv(best_csv, index=False)

    print("\nBest 15-min feature block per age:")
    best_preview_cols = [
        "age",
        "feature_block",
        "n_features",
        "AUC_oriented",
        "accuracy",
        "balanced_accuracy",
        "precision_HD",
        "recall_HD",
        "F1_HD",
        "WT_n_bins",
        "HD_n_bins",
        "WT_n_mice",
        "HD_n_mice",
    ]

    best_preview_cols = [c for c in best_preview_cols if c in best_df.columns]

    print(best_df[best_preview_cols])

    print("\nSaved selected best table:")
    print(best_csv)

    plot_data_dict = build_plot_data_dict(best_df)

    print("\nConfusion matrices used for Figure 5D:")

    for age, data in plot_data_dict.items():
        print("\n", age, data["feature_block"])
        print(data["cm_counts"])

    plot_confusion_matrices(plot_data_dict)

    table_df = build_table1_dataframe(plot_data_dict)

    table_csv = OUT_DIR / "d_023.csv"
    table_df.to_csv(table_csv, index=False)

    print("\nTable 1 dataframe:")
    print(table_df)

    print("\nSaved Table 1 CSV:")
    print(table_csv)

    plot_table1(table_df)

    print("\nDone.")


if __name__ == "__main__":
    main()