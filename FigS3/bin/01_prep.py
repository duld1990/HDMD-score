# Manuscript panel: Fig S3 support
# Renamed for bioRxiv figure order (Du et al., 2026)
# ============================================================
# Figure 5A
# Temporal-bin resolution comparison
# 5 min / 10 min / 15 min / 20 min
# ============================================================
#
# This script prepares Figure 5A:
#   1. Read discovery_12bin_unified_feature_matrix.csv
#   2. Merge original 5-min bins into 10/15/20-min bins
#   3. Train bin-level ElasticNet logistic regression models
#   4. Use GroupKFold by mouse
#   5. Evaluate each feature block across age and temporal bin size
#   6. Select the best feature block for each age x window
#   7. Save performance tables and prediction tables
#
# Input:
#   ../../../data/feat_12bin.csv
#
# Outputs:
#   output/feat_5min.csv
#   output/feat_10min.csv
#   output/feat_15min.csv
#   output/feat_20min.csv
#
#   output/perf_blocks.csv
#   output/pred_blocks.csv
#   output/best_block.csv
#   output/best_model.csv
# ============================================================

from pathlib import Path

import yaml
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.feature_selection import VarianceThreshold


# ============================================================
# 1. Load configuration
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_FILE = SCRIPT_DIR / "cfg.yaml"

with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

FEATURE_CSV = (
    SCRIPT_DIR / config["input_files"]["discovery_feature_matrix"]
).resolve()

OUT_DIR = (SCRIPT_DIR / config["output_dir"]).resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)

AGE_ORDER = [str(x) for x in config["analysis"]["age_order"]]
WINDOW_MINUTES_LIST = [int(x) for x in config["analysis"]["window_minutes_list"]]

BEST_METRIC = str(config["analysis"]["best_metric"])
RANDOM_STATE = int(config["analysis"]["random_state"])
N_SPLITS_MAX = int(config["analysis"]["n_splits_max"])

LR_CONFIG = config["analysis"]["logistic_regression"]

FEATURE_BLOCKS = config["feature_blocks"]


# ============================================================
# 2. Metadata columns
# ============================================================

META_COLS = {
    "dataset",
    "age",
    "group",
    "name",
    "time_bin_idx",
    "time_bin",
    "merged_bin_idx",
    "merged_bin",
    "window_minutes",
    "y_HD",
}


# ============================================================
# 3. Helper functions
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


def load_feature_matrix(csv_path):
    """Load and clean 5-min discovery feature matrix."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Cannot find input feature matrix:\n{csv_path}\n\n"
            "Please check cfg.yaml."
        )

    df = pd.read_csv(csv_path)

    required_cols = ["age", "group", "name", "time_bin_idx"]
    missing = [c for c in required_cols if c not in df.columns]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}\n"
            f"Current columns: {df.columns.tolist()}"
        )

    if "dataset" not in df.columns:
        df["dataset"] = "discovery"

    df["age"] = df["age"].map(normalize_age)
    df["group"] = df["group"].map(normalize_group)
    df["name"] = df["name"].astype(str)

    df = df[df["group"].isin(["WT", "HD"])].copy()
    df = df[df["age"].isin(AGE_ORDER)].copy()

    df["y_HD"] = (df["group"] == "HD").astype(int)

    if df.empty:
        raise ValueError(
            "Feature matrix is empty after filtering age and group."
        )

    return df


def get_feature_cols(df, block_name):
    """
    Get usable numeric feature columns for one feature block.
    Constant columns are removed.
    """
    prefixes = FEATURE_BLOCKS[block_name]

    candidate_cols = []

    for col in df.columns:
        if col in META_COLS:
            continue

        if any(str(col).startswith(prefix) for prefix in prefixes):
            candidate_cols.append(col)

    keep_cols = []

    for col in candidate_cols:
        vals = pd.to_numeric(df[col], errors="coerce")

        if vals.notna().sum() == 0:
            continue

        if vals.nunique(dropna=True) <= 1:
            continue

        keep_cols.append(col)

    return keep_cols


def build_merged_bin_feature_matrix(df_5min, window_minutes):
    """
    Merge original 5-min bins into longer temporal windows.

    5 min  -> 1 original bin
    10 min -> merge every 2 bins
    15 min -> merge every 3 bins
    20 min -> merge every 4 bins

    For normalized features, use weighted average across bins.
    If total_duration_frames_bin exists, use it as weight.
    Count-like columns are summed.
    """
    if window_minutes % 5 != 0:
        raise ValueError("window_minutes must be divisible by 5.")

    bins_per_window = window_minutes // 5

    work = df_5min.copy()

    work["time_bin_idx"] = pd.to_numeric(
        work["time_bin_idx"],
        errors="coerce",
    ).astype(int)

    work["merged_bin_idx"] = (
        ((work["time_bin_idx"] - 1) // bins_per_window) + 1
    )

    work["merged_bin"] = work["merged_bin_idx"]
    work["window_minutes"] = int(window_minutes)

    if "total_duration_frames_bin" in work.columns:
        weight_col = "total_duration_frames_bin"
    else:
        weight_col = None

    numeric_cols = []

    for col in work.columns:
        if col in META_COLS:
            continue

        vals = pd.to_numeric(work[col], errors="coerce")

        if vals.notna().sum() > 0:
            numeric_cols.append(col)

    group_cols = [
        "dataset",
        "age",
        "group",
        "name",
        "merged_bin_idx",
    ]

    rows = []

    for keys, sub in work.groupby(group_cols):
        dataset, age, group, name, merged_bin_idx = keys

        row = {
            "dataset": dataset,
            "age": age,
            "group": group,
            "name": name,
            "merged_bin_idx": int(merged_bin_idx),
            "merged_bin": int(merged_bin_idx),
            "window_minutes": int(window_minutes),
            "y_HD": int(str(group).upper() == "HD"),
        }

        if weight_col is not None:
            weights = pd.to_numeric(
                sub[weight_col],
                errors="coerce",
            ).fillna(0).values

            if np.nansum(weights) <= 0:
                weights = np.ones(len(sub))
        else:
            weights = np.ones(len(sub))

        for col in numeric_cols:
            vals = (
                pd.to_numeric(sub[col], errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .fillna(0)
                .values
            )

            if (
                col.startswith("n_")
                or col.endswith("_count")
                or col.endswith("_counts")
            ):
                row[col] = np.nansum(vals)
            else:
                row[col] = np.average(vals, weights=weights)

        rows.append(row)

    merged_df = pd.DataFrame(rows)

    return merged_df


def evaluate_block_at_resolution(df_res, age, block_name):
    """
    Evaluate one feature block at one temporal resolution and one age.
    """
    df_age = (
        df_res[df_res["age"] == age]
        .copy()
        .reset_index(drop=True)
    )

    if df_age.empty:
        return None, None

    feature_cols = get_feature_cols(df_age, block_name)

    if len(feature_cols) == 0:
        return None, None

    X = df_age[feature_cols].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    y = df_age["y_HD"].astype(int).values
    groups = df_age["name"].astype(str).values

    n_mice = df_age["name"].nunique()
    n_splits = min(N_SPLITS_MAX, n_mice)

    if n_splits < 2:
        return None, None

    cv = GroupKFold(n_splits=n_splits)

    model = Pipeline(
        [
            ("var", VarianceThreshold(threshold=0.0)),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    penalty=LR_CONFIG["penalty"],
                    solver=LR_CONFIG["solver"],
                    l1_ratio=float(LR_CONFIG["l1_ratio"]),
                    C=float(LR_CONFIG["C"]),
                    max_iter=int(LR_CONFIG["max_iter"]),
                    class_weight=LR_CONFIG["class_weight"],
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    try:
        prob_raw = cross_val_predict(
            model,
            X,
            y,
            groups=groups,
            cv=cv,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]
    except Exception as e:
        print(f"    ERROR during model fitting: {e}")
        return None, None

    try:
        auc_raw = roc_auc_score(y, prob_raw)
    except Exception:
        auc_raw = np.nan

    if pd.notna(auc_raw) and auc_raw < 0.5:
        score = 1 - prob_raw
        auc_oriented = roc_auc_score(y, score)
        score_direction_reversed = True
    else:
        score = prob_raw
        auc_oriented = auc_raw
        score_direction_reversed = False

    y_pred = (score >= 0.5).astype(int)

    cm = confusion_matrix(y, y_pred, labels=[0, 1])

    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        tn, fp, fn, tp = np.nan, np.nan, np.nan, np.nan

    summary = {
        "window_minutes": int(df_res["window_minutes"].iloc[0]),
        "age": age,
        "feature_block": block_name,
        "n_features": len(feature_cols),
        "n_bins": len(df_age),
        "n_mice": n_mice,
        "WT_n_bins": int((y == 0).sum()),
        "HD_n_bins": int((y == 1).sum()),
        "WT_n_mice": df_age.loc[
            df_age["group"] == "WT",
            "name",
        ].nunique(),
        "HD_n_mice": df_age.loc[
            df_age["group"] == "HD",
            "name",
        ].nunique(),
        "AUC_oriented": auc_oriented,
        "AUC_raw": auc_raw,
        "score_direction_reversed": score_direction_reversed,
        "accuracy": accuracy_score(y, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y, y_pred),
        "precision_HD": precision_score(y, y_pred, zero_division=0),
        "recall_HD": recall_score(y, y_pred, zero_division=0),
        "F1_HD": f1_score(y, y_pred, zero_division=0),
        "TN_WT_pred_WT": tn,
        "FP_WT_pred_HD": fp,
        "FN_HD_pred_WT": fn,
        "TP_HD_pred_HD": tp,
    }

    pred_cols = [
        col
        for col in [
            "dataset",
            "age",
            "group",
            "name",
            "merged_bin_idx",
            "merged_bin",
            "window_minutes",
            "y_HD",
        ]
        if col in df_age.columns
    ]

    pred_df = df_age[pred_cols].copy()
    pred_df["feature_block"] = block_name
    pred_df["prob_HD_raw"] = prob_raw
    pred_df["score_HD_oriented"] = score
    pred_df["pred_HD"] = y_pred
    pred_df["pred_group"] = np.where(y_pred == 1, "HD", "WT")
    pred_df["correct"] = pred_df["pred_HD"] == pred_df["y_HD"]

    return summary, pred_df


def select_best_feature_block(resolution_summary_df):
    """
    Select best feature block for each age x temporal window.
    """
    best_rows = []

    for window_minutes in WINDOW_MINUTES_LIST:
        for age in AGE_ORDER:
            sub = resolution_summary_df[
                (resolution_summary_df["window_minutes"] == window_minutes)
                & (resolution_summary_df["age"] == age)
            ].copy()

            if sub.empty:
                continue

            sub = sub.sort_values(
                [BEST_METRIC, "balanced_accuracy", "F1_HD"],
                ascending=[False, False, False],
            )

            best_rows.append(sub.iloc[0])

    best_df = pd.DataFrame(best_rows).reset_index(drop=True)

    return best_df


def make_percent_summary_table(best_df):
    """
    Make manuscript-ready summary table.
    """
    table_cols = [
        "window_minutes",
        "age",
        "feature_block",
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

    existing_cols = [col for col in table_cols if col in best_df.columns]

    table_df = best_df[existing_cols].copy()

    metric_cols = [
        "AUC_oriented",
        "accuracy",
        "balanced_accuracy",
        "precision_HD",
        "recall_HD",
        "F1_HD",
    ]

    for col in metric_cols:
        if col in table_df.columns:
            table_df[col] = table_df[col] * 100

    return table_df


# ============================================================
# 4. Main
# ============================================================

def main():
    print("==============================================")
    print("Figure 5A: temporal-bin resolution comparison")
    print("==============================================")
    print(f"Input file: {FEATURE_CSV}")
    print(f"Output dir: {OUT_DIR}")

    df_5min = load_feature_matrix(FEATURE_CSV)

    print("\nLoaded 5-min feature matrix:")
    print(df_5min.shape)

    print("\nAge x group counts:")
    print(
        df_5min
        .groupby(["age", "group"])
        .agg(
            n_mice=("name", "nunique"),
            n_bins=("time_bin_idx", "size"),
        )
        .reset_index()
    )

    # --------------------------------------------------------
    # Build all temporal resolutions
    # --------------------------------------------------------
    merged_by_window = {}

    for window_minutes in WINDOW_MINUTES_LIST:
        print("\n" + "=" * 80)
        print(f"Building {window_minutes}-min bins")

        merged_df = build_merged_bin_feature_matrix(
            df_5min=df_5min,
            window_minutes=window_minutes,
        )

        merged_by_window[window_minutes] = merged_df

        out_csv = (
            OUT_DIR
            / f"discovery_feature_matrix_{window_minutes}min_bins.csv"
        )

        merged_df.to_csv(out_csv, index=False)

        print("Shape:", merged_df.shape)
        print(
            merged_df
            .groupby(["age", "group"])
            .agg(
                n_mice=("name", "nunique"),
                n_bins=("merged_bin_idx", "size"),
            )
            .reset_index()
        )
        print("Saved:", out_csv)

    # --------------------------------------------------------
    # Evaluate all feature blocks
    # --------------------------------------------------------
    all_summary = []
    all_predictions = []

    for window_minutes, df_res in merged_by_window.items():
        print("\n" + "#" * 90)
        print(f"Window = {window_minutes} min")

        for age in AGE_ORDER:
            print("\n" + "=" * 80)
            print("Age:", age)

            for block_name in FEATURE_BLOCKS.keys():
                print("  Training:", block_name)

                summary, pred_df = evaluate_block_at_resolution(
                    df_res=df_res,
                    age=age,
                    block_name=block_name,
                )

                if summary is None:
                    print("    skipped")
                    continue

                all_summary.append(summary)
                all_predictions.append(pred_df)

                print(
                    f"    AUC={summary['AUC_oriented']:.3f}, "
                    f"Acc={summary['accuracy']:.3f}, "
                    f"BalAcc={summary['balanced_accuracy']:.3f}, "
                    f"F1={summary['F1_HD']:.3f}, "
                    f"Recall={summary['recall_HD']:.3f}"
                )

    if len(all_summary) == 0:
        raise RuntimeError("No models were successfully evaluated.")

    resolution_summary_df = pd.DataFrame(all_summary)

    if len(all_predictions) > 0:
        resolution_pred_df = pd.concat(all_predictions, ignore_index=True)
    else:
        resolution_pred_df = pd.DataFrame()

    summary_csv = (
        OUT_DIR
        / "perf_blocks.csv"
    )

    pred_csv = (
        OUT_DIR
        / "pred_blocks.csv"
    )

    resolution_summary_df.to_csv(summary_csv, index=False)
    resolution_pred_df.to_csv(pred_csv, index=False)

    print("\nSaved all-model performance:")
    print(summary_csv)
    print(pred_csv)

    print("\nPerformance preview:")
    print(
        resolution_summary_df
        .sort_values(
            ["age", "window_minutes", "AUC_oriented"],
            ascending=[True, True, False],
        )
        .head(30)
    )

    # --------------------------------------------------------
    # Select best feature block for each age x window
    # --------------------------------------------------------
    best_resolution_df = select_best_feature_block(
        resolution_summary_df=resolution_summary_df
    )

    best_csv = (
        OUT_DIR
        / "best_block.csv"
    )

    best_resolution_df.to_csv(best_csv, index=False)

    print("\nBest feature block per age x window:")
    print(best_resolution_df)
    print("Saved:")
    print(best_csv)

    # --------------------------------------------------------
    # Manuscript-ready percent table
    # --------------------------------------------------------
    temporal_summary_table = make_percent_summary_table(best_resolution_df)

    temporal_summary_csv = (
        OUT_DIR
        / "best_model.csv"
    )

    temporal_summary_table.to_csv(temporal_summary_csv, index=False)

    print("\nTemporal resolution summary table percent:")
    print(temporal_summary_table)
    print("Saved:")
    print(temporal_summary_csv)

    print("\nDone.")


if __name__ == "__main__":
    main()