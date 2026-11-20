# Manuscript panel: Fig 7A–B, 7F (+ S6 support)
# Renamed for bioRxiv figure order (Du et al., 2026)
#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
06_plot_msn_score_regression.py

GitHub-ready script for Figure 8D add-on.

Purpose
-------
Regress mouse age-adjusted HDMD abnormality score against
MSN pathology measurement.

Regression direction
--------------------
x = MSN pathology measurement
y = mouse age-adjusted HDMD abnormality score

Default inputs
--------------
1. Mouse score:
   output/adj/
   age_adjusted_hdmd_score_mouse_level_for_pathology.csv

2. MSN pathology:
   data/MSN.xlsx
   or
   output/MSN.xlsx
   or
   MSN.xlsx

Outputs
-------
output/msn/

Usage
-----
Run from Figure7_hdmd_score folder:

    python 06_plot_msn_score_regression.py

or specify files manually:

    python 06_plot_msn_score_regression.py \
        --mouse-score output/adj/adj_mouse_level_for_pathology.csv \
        --msn data/MSN.xlsx

Notes
-----
If the MSN table contains mouse IDs, the script will perform mouse-level
regression.

If the MSN table does not contain mouse IDs, the script will automatically
fall back to age × group mean-level regression.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Optional, Tuple, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.stats import linregress


# ============================================================
# Constants
# ============================================================

MOUSE_SCORE_COL = "age_adjusted_hdmd_abnormality_score"
MSN_VALUE_COL = "MSN"

AGE_ORDER = ["6mo", "9mo", "12mo"]
GROUP_ORDER = ["WT", "HD"]

WT_COLOR = "#5A7FBE"
HD_COLOR = "#7B5CB8"

DEFAULT_DPI = 600
DEFAULT_FONT = "DejaVu Sans"


# ============================================================
# Path helpers
# ============================================================

def find_figure_dir() -> Path:
    """
    Allow this script to run either from:
        Figure7_hdmd_score/
    or:
        Figure7_hdmd_score/scripts/
    """
    here = Path(__file__).resolve().parent

    if (here / "output").exists() or (here / "cfg.yaml").exists():
        return here

    if (here.parent / "output").exists() or (here.parent / "cfg.yaml").exists():
        return here.parent

    return here


def resolve_path(path_like: Optional[str], base_dir: Path) -> Optional[Path]:
    if path_like is None:
        return None

    p = Path(path_like)

    if p.is_absolute():
        return p

    return (base_dir / p).resolve()


def find_first_existing(candidates) -> Optional[Path]:
    for p in candidates:
        if p is not None and p.exists():
            return p.resolve()

    return None


# ============================================================
# Basic normalization
# ============================================================

def clean_colname(x) -> str:
    s = str(x).strip().lower()
    s = s.replace("\xa0", " ")
    s = re.sub(r"[^a-zA-Z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s)
    s = s.strip("_")
    return s


def normalize_age(x) -> str:
    s = str(x).strip().lower()
    s = s.replace(" ", "")
    s = s.replace("_", "")
    s = s.replace("-", "")

    if s in ["6m", "6mo", "6month", "6months"]:
        return "6mo"

    if s in ["9m", "9mo", "9month", "9months"]:
        return "9mo"

    if s in ["12m", "12mo", "12month", "12months"]:
        return "12mo"

    return str(x).strip()


def normalize_group(x) -> str:
    s = str(x).strip().upper()

    if s in ["WT", "CTRL", "CONTROL", "WILDTYPE", "WILD_TYPE"]:
        return "WT"

    if s in ["HD", "TG", "HET", "MUT", "MUTANT"]:
        return "HD"

    return s


def sem(values) -> float:
    vals = pd.Series(values).dropna().astype(float)

    if len(vals) <= 1:
        return np.nan

    return vals.std(ddof=1) / np.sqrt(len(vals))


def format_p(p: float) -> str:
    if pd.isna(p):
        return "p = nd"

    if p < 0.001:
        return "p < 0.001"

    return f"p = {p:.3f}"


def set_plot_style(font: str = DEFAULT_FONT):
    mpl.rcParams["font.family"] = font
    mpl.rcParams["font.sans-serif"] = [font]
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42
    mpl.rcParams["axes.unicode_minus"] = False


# ============================================================
# IO
# ============================================================

def read_csv_auto(path: Path) -> pd.DataFrame:
    encodings = ["utf-8-sig", "utf-8", "gbk", "latin1"]
    last_error = None

    for enc in encodings:
        try:
            return pd.read_csv(
                path,
                encoding=enc,
                sep=None,
                engine="python",
            )
        except Exception as e:
            last_error = e

    raise RuntimeError(
        f"Failed to read CSV file:\n{path}\n\n"
        f"Last error:\n{last_error}"
    )


def read_table_with_header(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()

    if suffix in [".xlsx", ".xls"]:
        return pd.read_excel(path, sheet_name=0)

    if suffix == ".csv":
        return read_csv_auto(path)

    raise ValueError(f"Unsupported file type: {path.suffix}")


def read_table_raw(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()

    if suffix in [".xlsx", ".xls"]:
        return pd.read_excel(path, sheet_name=0, header=None)

    if suffix == ".csv":
        return pd.read_csv(path, header=None, sep=None, engine="python")

    raise ValueError(f"Unsupported file type: {path.suffix}")


# ============================================================
# Mouse score
# ============================================================

def normalize_mouse_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    rename_map = {}

    for col in df.columns:
        c = clean_colname(col)

        if c in ["mouse", "mouse_id", "mouseid", "animal", "animal_id", "name"]:
            rename_map[col] = "name"

        elif c in ["age", "mouse_age"]:
            rename_map[col] = "age"

        elif c in ["group", "genotype", "condition"]:
            rename_map[col] = "group"

    df = df.rename(columns=rename_map)

    return df


def load_mouse_score(mouse_score_path: Path) -> pd.DataFrame:
    if not mouse_score_path.exists():
        raise FileNotFoundError(
            f"Cannot find mouse score file:\n{mouse_score_path}"
        )

    df = read_csv_auto(mouse_score_path)
    df = normalize_mouse_columns(df)

    required = ["age", "group", "name", MOUSE_SCORE_COL]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(
            "Mouse score table is missing required columns:\n"
            f"{missing}\n\n"
            "Current columns:\n"
            f"{df.columns.tolist()}"
        )

    df["age"] = df["age"].map(normalize_age)
    df["group"] = df["group"].map(normalize_group)
    df["name"] = df["name"].astype(str)

    df[MOUSE_SCORE_COL] = pd.to_numeric(
        df[MOUSE_SCORE_COL],
        errors="coerce",
    )

    df = df[
        df["age"].isin(AGE_ORDER)
        & df["group"].isin(GROUP_ORDER)
    ].copy()

    df = df.dropna(subset=[MOUSE_SCORE_COL]).reset_index(drop=True)

    if df.empty:
        raise ValueError("Mouse score table is empty after filtering.")

    return df


# ============================================================
# MSN parser
# ============================================================

def normalize_msn_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    rename_map = {}

    for col in df.columns:
        c = clean_colname(col)

        if c in ["mouse", "mouse_id", "mouseid", "animal", "animal_id", "name"]:
            rename_map[col] = "name"

        elif c in ["age", "mouse_age"]:
            rename_map[col] = "age"

        elif c in ["group", "genotype", "condition"]:
            rename_map[col] = "group"

        elif c in [
            "msn",
            "msn_density",
            "msn_count",
            "msn_number",
            "msn_fraction",
            "msn_area_fraction",
            "area_fraction",
            "density",
            "count",
            "number",
            "value",
        ]:
            rename_map[col] = MSN_VALUE_COL

    df = df.rename(columns=rename_map)

    return df


def try_parse_msn_long(path: Path) -> Optional[pd.DataFrame]:
    """
    Try to parse a normal long-format table.

    Required:
        age, group, MSN

    Optional:
        name
    """
    try:
        df = read_table_with_header(path)
    except Exception:
        return None

    df = normalize_msn_columns(df)

    required = ["age", "group", MSN_VALUE_COL]

    if not all(c in df.columns for c in required):
        return None

    keep_cols = ["age", "group", MSN_VALUE_COL]

    if "name" in df.columns:
        keep_cols.insert(0, "name")

    df = df[keep_cols].copy()

    df["age"] = df["age"].map(normalize_age)
    df["group"] = df["group"].map(normalize_group)
    df[MSN_VALUE_COL] = pd.to_numeric(
        df[MSN_VALUE_COL],
        errors="coerce",
    )

    if "name" in df.columns:
        df["name"] = df["name"].astype(str)

    df = df[
        df["age"].isin(AGE_ORDER)
        & df["group"].isin(GROUP_ORDER)
    ].copy()

    df = df.dropna(subset=[MSN_VALUE_COL]).reset_index(drop=True)

    if df.empty:
        return None

    df["MSN_sample_id"] = np.arange(1, len(df) + 1)

    return df


def count_valid_ages(row: pd.Series) -> int:
    return sum(
        normalize_age(x) in AGE_ORDER
        for x in row
        if pd.notna(x)
    )


def count_valid_groups(row: pd.Series) -> int:
    return sum(
        normalize_group(x) in GROUP_ORDER
        for x in row
        if pd.notna(x)
    )


def detect_wide_header_rows(raw: pd.DataFrame) -> Tuple[int, int, int]:
    """
    Detect wide-format MSN layout.

    This version supports both:

    Format A:
        row 1: 6mo, blank, 9mo, blank, 12mo, blank
        row 2: WT, HD, WT, HD, WT, HD
        row 3+: values

    Format B, your current MSN.xlsx:
        row 1: blank, blank, 9 mo, blank, 12 mo, blank, blank
        row 2: 6mo, blank, blank, blank, blank, blank, blank
        row 3: blank, WT, HD, WT, HD, WT, HD
        row 4+: values

    Returns:
        age_row: not used directly by parser, kept for compatibility
        group_row: detected WT/HD row
        data_start_row: first numeric data row
    """
    max_scan = min(12, raw.shape[0])

    best_group_row = None
    best_group_count = 0

    for r in range(max_scan):
        n_group = count_valid_groups(raw.iloc[r, :])

        if n_group > best_group_count:
            best_group_count = n_group
            best_group_row = r

    if best_group_row is None or best_group_count < 2:
        raise ValueError(
            "Cannot detect MSN group row.\n"
            "Expected a row containing WT/HD labels."
        )

    group_row = best_group_row
    data_start_row = group_row + 1

    # age labels may be distributed across multiple rows above group_row
    age_rows = []

    for r in range(group_row):
        n_age = count_valid_ages(raw.iloc[r, :])
        if n_age > 0:
            age_rows.append(r)

    if len(age_rows) == 0:
        raise ValueError(
            "Cannot detect MSN age labels above WT/HD row.\n"
            "Expected labels such as 6mo, 9mo, 12mo."
        )

    # kept only for compatibility
    age_row = age_rows[0]

    return age_row, group_row, data_start_row


def parse_msn_wide(path: Path) -> pd.DataFrame:
    """
    Parse wide-format MSN table.

    This parser is designed for your MSN.xlsx layout:

        row 1:      9 mo        12 mo
        row 2: 6mo
        row 3:      WT HD WT HD WT HD
        row 4+:     numeric MSN values

    It detects the WT/HD row, then groups columns into WT/HD pairs.
    The age labels are assigned to column pairs from left to right:
        pair 1 -> 6mo
        pair 2 -> 9mo
        pair 3 -> 12mo
    """
    raw = read_table_raw(path)

    print("\nRaw MSN table shape:")
    print(raw.shape)

    print("\nRaw MSN preview:")
    print(raw.head(10))

    _, group_row, data_start_row = detect_wide_header_rows(raw)

    # --------------------------------------------------------
    # Detect group columns
    # --------------------------------------------------------
    group_cols = []

    for col_idx in range(raw.shape[1]):
        group_cell = raw.iloc[group_row, col_idx]

        if pd.isna(group_cell):
            continue

        group = normalize_group(group_cell)

        if group in GROUP_ORDER:
            group_cols.append(col_idx)

    if len(group_cols) < 2:
        raise ValueError(
            "Could not find enough WT/HD columns in MSN file."
        )

    # --------------------------------------------------------
    # Detect age labels above group row
    # --------------------------------------------------------
    age_labels = []

    for r in range(group_row):
        for c in range(raw.shape[1]):
            val = raw.iloc[r, c]

            if pd.isna(val):
                continue

            age = normalize_age(val)

            if age in AGE_ORDER:
                age_labels.append(
                    {
                        "age": age,
                        "row": r,
                        "col": c,
                    }
                )

    # sort by approximate left-to-right position
    age_labels = sorted(
        age_labels,
        key=lambda d: (d["col"], d["row"]),
    )

    # remove duplicated age labels if any
    seen = set()
    unique_age_labels = []

    for item in age_labels:
        if item["age"] not in seen:
            unique_age_labels.append(item)
            seen.add(item["age"])

    age_labels = unique_age_labels

    if len(age_labels) == 0:
        raise ValueError(
            "Could not find age labels in MSN file.\n"
            "Expected labels such as 6mo, 9mo, 12mo."
        )

    print("\nDetected MSN age labels:")
    for item in age_labels:
        print(item)

    print("\nDetected MSN group columns:")
    print(group_cols)

    # --------------------------------------------------------
    # Assign age to WT/HD column pairs
    # --------------------------------------------------------
    rows = []

    n_pairs = int(np.ceil(len(group_cols) / 2))

    if len(age_labels) >= n_pairs:
        pair_ages = [
            item["age"]
            for item in age_labels[:n_pairs]
        ]
    else:
        # fallback: use AGE_ORDER when labels are incomplete
        pair_ages = AGE_ORDER[:n_pairs]

    print("\nMSN column-pair age assignment:")
    for pair_idx, age in enumerate(pair_ages):
        pair_cols = group_cols[pair_idx * 2: pair_idx * 2 + 2]
        print(f"pair {pair_idx + 1}: age={age}, columns={pair_cols}")

    for pair_idx in range(n_pairs):
        age = pair_ages[pair_idx]

        pair_cols = group_cols[pair_idx * 2: pair_idx * 2 + 2]

        for col_idx in pair_cols:
            group = normalize_group(raw.iloc[group_row, col_idx])

            if group not in GROUP_ORDER:
                continue

            values = pd.to_numeric(
                raw.iloc[data_start_row:, col_idx],
                errors="coerce",
            ).dropna()

            for i, val in enumerate(values, start=1):
                rows.append(
                    {
                        "age": age,
                        "group": group,
                        "MSN_sample_id": f"{age}_{group}_{i}",
                        MSN_VALUE_COL: float(val),
                    }
                )

    msn_df = pd.DataFrame(rows)

    if msn_df.empty:
        raise ValueError(
            "Failed to parse MSN wide-format table.\n"
            "No numeric MSN values were found."
        )

    msn_df = msn_df[
        msn_df["age"].isin(AGE_ORDER)
        & msn_df["group"].isin(GROUP_ORDER)
    ].copy().reset_index(drop=True)

    print("\nParsed MSN long table:")
    print(msn_df.head(20))

    print("\nMSN summary:")
    print(
        msn_df
        .groupby(["age", "group"])
        .agg(
            MSN_n=(MSN_VALUE_COL, "size"),
            MSN_mean=(MSN_VALUE_COL, "mean"),
            MSN_sem=(MSN_VALUE_COL, sem),
        )
        .reset_index()
    )

    return msn_df




def load_msn_table(msn_path: Path) -> pd.DataFrame:
    if not msn_path.exists():
        raise FileNotFoundError(
            f"Cannot find MSN file:\n{msn_path}"
        )

    long_df = try_parse_msn_long(msn_path)

    if long_df is not None:
        print("MSN format detected: long table")
        return long_df

    print("MSN format detected: wide table")

    return parse_msn_wide(msn_path)


# ============================================================
# Summary tables
# ============================================================

def summarize_mouse_score(mouse_df: pd.DataFrame) -> pd.DataFrame:
    return (
        mouse_df
        .groupby(["age", "group"], as_index=False)
        .agg(
            mouse_n=("name", "nunique"),
            mouse_score_mean=(MOUSE_SCORE_COL, "mean"),
            mouse_score_sem=(MOUSE_SCORE_COL, sem),
        )
    )


def summarize_msn(msn_df: pd.DataFrame) -> pd.DataFrame:
    return (
        msn_df
        .groupby(["age", "group"], as_index=False)
        .agg(
            MSN_n=(MSN_VALUE_COL, "size"),
            MSN_mean=(MSN_VALUE_COL, "mean"),
            MSN_sem=(MSN_VALUE_COL, sem),
        )
    )


# ============================================================
# Regression preparation
# ============================================================

def make_mouse_level_table(
    mouse_df: pd.DataFrame,
    msn_df: pd.DataFrame,
) -> Optional[pd.DataFrame]:
    """
    If MSN table contains mouse IDs, perform mouse-level merge.
    """
    if "name" not in msn_df.columns:
        return None

    msn_mouse = (
        msn_df
        .groupby(["name", "age", "group"], as_index=False)
        .agg(
            MSN=("MSN", "mean"),
            MSN_sem=("MSN", sem),
            MSN_n=("MSN", "size"),
        )
    )

    merged = mouse_df.merge(
        msn_mouse,
        on=["name", "age", "group"],
        how="inner",
    )

    if len(merged) < 3:
        return None

    merged = merged.rename(
        columns={
            MOUSE_SCORE_COL: "mouse_score",
        }
    )

    return merged


def make_age_group_mean_table(
    mouse_df: pd.DataFrame,
    msn_df: pd.DataFrame,
) -> pd.DataFrame:
    mouse_summary = summarize_mouse_score(mouse_df)
    msn_summary = summarize_msn(msn_df)

    merged = mouse_summary.merge(
        msn_summary,
        on=["age", "group"],
        how="inner",
    )

    age_rank = {
        "6mo": 1,
        "9mo": 2,
        "12mo": 3,
    }

    group_rank = {
        "WT": 1,
        "HD": 2,
    }

    merged["age_rank"] = merged["age"].map(age_rank)
    merged["group_rank"] = merged["group"].map(group_rank)

    merged = (
        merged
        .sort_values(["age_rank", "group_rank"])
        .drop(columns=["age_rank", "group_rank"])
        .reset_index(drop=True)
    )

    if len(merged) < 3:
        raise ValueError(
            "Not enough age × group points for regression. "
            "Need at least 3 merged points."
        )

    return merged


def prepare_regression_table(
    mouse_df: pd.DataFrame,
    msn_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, str]:
    mouse_level = make_mouse_level_table(mouse_df, msn_df)

    if mouse_level is not None:
        return mouse_level, "mouse_level"

    age_group = make_age_group_mean_table(mouse_df, msn_df)

    return age_group, "age_group_mean"


# ============================================================
# Regression
# ============================================================

def run_regression(x, y):
    x = pd.Series(x).astype(float)
    y = pd.Series(y).astype(float)

    valid = x.notna() & y.notna()

    x = x[valid]
    y = y[valid]

    if len(x) < 3:
        raise ValueError("Need at least 3 valid points for regression.")

    if x.nunique() < 2:
        raise ValueError("Regression x values have fewer than 2 unique values.")

    return linregress(x.values, y.values)


def get_xy_columns(mode: str) -> Tuple[str, str]:
    """
    Regression axes.

    x = MSN pathology measurement
    y = mouse behavioral score
    """
    if mode == "mouse_level":
        x_col = "MSN"
        y_col = "mouse_score"
    else:
        x_col = "MSN_mean"
        y_col = "mouse_score_mean"

    return x_col, y_col


def get_error_columns(mode: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Error bars.

    xerr = MSN SEM
    yerr = mouse score SEM
    """
    if mode == "mouse_level":
        xerr_col = "MSN_sem"
        yerr_col = None
    else:
        xerr_col = "MSN_sem"
        yerr_col = "mouse_score_sem"

    return xerr_col, yerr_col


def run_all_regressions(
    reg_df: pd.DataFrame,
    mode: str,
) -> Dict[str, Optional[object]]:
    x_col, y_col = get_xy_columns(mode)

    regs = {
        "all": run_regression(reg_df[x_col], reg_df[y_col]),
        "HD": None,
        "WT": None,
    }

    for group in ["HD", "WT"]:
        sub = reg_df[reg_df["group"] == group].copy()

        if len(sub) >= 3 and sub[x_col].nunique() >= 2:
            regs[group] = run_regression(
                sub[x_col],
                sub[y_col],
            )

    return regs


# ============================================================
# Saving
# ============================================================

def save_figure(fig, out_dir: Path, name: str, dpi: int):
    out_dir.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        out_dir / f"{name}.png",
        dpi=dpi,
        bbox_inches="tight",
    )

    fig.savefig(
        out_dir / f"{name}.pdf",
        bbox_inches="tight",
    )

    fig.savefig(
        out_dir / f"{name}.tiff",
        dpi=dpi,
        bbox_inches="tight",
        format="tiff",
        pil_kwargs={"compression": "tiff_lzw"},
    )


def save_regression_results(
    reg_df: pd.DataFrame,
    regs: Dict[str, Optional[object]],
    mode: str,
    out_dir: Path,
):
    out_txt = out_dir / "MSN_score_regression_results.txt"

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("============================================================\n")
        f.write("Age-adjusted HDMD score vs MSN pathology\n")
        f.write("============================================================\n\n")

        f.write(f"Regression mode: {mode}\n\n")

        f.write("Regression direction:\n")
        f.write("  x = MSN pathology measurement\n")
        f.write("  y = mouse age-adjusted HDMD abnormality score\n\n")

        if mode == "mouse_level":
            f.write("Model:\n")
            f.write("  mouse age-adjusted score ~ MSN\n\n")
        else:
            f.write("Model:\n")
            f.write(
                "  age-group mean mouse age-adjusted score "
                "~ age-group mean MSN\n\n"
            )
            f.write("Note:\n")
            f.write(
                "MSN input did not contain mouse IDs, so regression was "
                "performed using age × group means.\n\n"
            )

        for key, reg in regs.items():
            f.write("------------------------------------------------------------\n")
            f.write(f"Regression: {key}\n")

            if reg is None:
                f.write("Not enough points.\n\n")
                continue

            f.write(f"slope = {reg.slope:.6f}\n")
            f.write(f"intercept = {reg.intercept:.6f}\n")
            f.write(f"r = {reg.rvalue:.6f}\n")
            f.write(f"R^2 = {reg.rvalue ** 2:.6f}\n")
            f.write(f"p = {reg.pvalue:.6g}\n")
            f.write(f"stderr = {reg.stderr:.6f}\n\n")

        f.write("Regression table:\n")
        f.write(reg_df.to_string(index=False))

    print(f"Saved regression results: {out_txt}")


# ============================================================
# Plotting
# ============================================================

def plot_msn_bar(
    msn_summary: pd.DataFrame,
    out_dir: Path,
    dpi: int,
):
    x = np.arange(len(AGE_ORDER))
    width = 0.28

    fig, ax = plt.subplots(figsize=(4.2, 3.6))

    for group, offset, color in [
        ("WT", -width / 2, WT_COLOR),
        ("HD", width / 2, HD_COLOR),
    ]:
        sub = (
            msn_summary[msn_summary["group"] == group]
            .set_index("age")
            .reindex(AGE_ORDER)
            .reset_index()
        )

        ax.bar(
            x + offset,
            sub["MSN_mean"],
            width=width,
            color=color,
            edgecolor="black",
            linewidth=0.6,
            label=group,
            zorder=2,
        )

        ax.errorbar(
            x + offset,
            sub["MSN_mean"],
            yerr=sub["MSN_sem"],
            fmt="none",
            color="black",
            capsize=3,
            linewidth=0.8,
            zorder=3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(AGE_ORDER)

    ax.set_xlabel("Age")
    ax.set_ylabel("MSN")
    ax.set_title("MSN pathology measurement")

    ax.legend(frameon=False)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    save_figure(
        fig,
        out_dir,
        "MSN_by_age_group",
        dpi,
    )

    plt.show()


def plot_regression(
    reg_df: pd.DataFrame,
    reg,
    mode: str,
    out_dir: Path,
    dpi: int,
    name: str,
    group_filter: Optional[str] = None,
):
    x_col, y_col = get_xy_columns(mode)
    xerr_col, yerr_col = get_error_columns(mode)

    if group_filter is not None:
        plot_df = reg_df[reg_df["group"] == group_filter].copy()
    else:
        plot_df = reg_df.copy()

    fig, ax = plt.subplots(figsize=(4.4, 4.0))

    for group, color in [
        ("WT", WT_COLOR),
        ("HD", HD_COLOR),
    ]:
        sub = plot_df[plot_df["group"] == group].copy()

        if sub.empty:
            continue

        xerr = sub[xerr_col] if xerr_col is not None and xerr_col in sub.columns else None
        yerr = sub[yerr_col] if yerr_col is not None and yerr_col in sub.columns else None

        ax.errorbar(
            sub[x_col],
            sub[y_col],
            xerr=xerr,
            yerr=yerr,
            fmt="o",
            markersize=7,
            color=color,
            ecolor=color,
            capsize=3,
            linewidth=1.0,
            label=group,
            zorder=3,
        )

        for _, row in sub.iterrows():
            if mode == "mouse_level":
                label = str(row["name"])
            else:
                label = f"{row['age']} {row['group']}"

            ax.annotate(
                label,
                (row[x_col], row[y_col]),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8,
            )

    x_min = plot_df[x_col].min()
    x_max = plot_df[x_col].max()

    x_pad = (x_max - x_min) * 0.12

    if x_pad == 0 or not np.isfinite(x_pad):
        x_pad = 0.05

    x_line = np.linspace(
        x_min - x_pad,
        x_max + x_pad,
        100,
    )

    y_line = reg.intercept + reg.slope * x_line

    ax.plot(
        x_line,
        y_line,
        color="black",
        linewidth=1.4,
        zorder=2,
    )

    ax.text(
        0.05,
        0.95,
        (
            f"$R^2$ = {reg.rvalue ** 2:.3f}\n"
            f"{format_p(reg.pvalue)}\n"
            f"n = {len(plot_df)}"
        ),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
    )

    ax.set_xlabel("MSN")
    ax.set_ylabel("Age-adjusted HDMD\nabnormality score")
    ax.set_title("Behavioral score vs MSN pathology")

    #x.invert_xaxis()

    if group_filter is None:
        ax.legend(frameon=False, loc="best")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    save_figure(fig, out_dir, name, dpi)

    plt.show()


# ============================================================
# Main
# ============================================================

def parse_args():
    fig_dir = find_figure_dir()

    repo_root = Path(__file__).resolve().parents[2]
    default_mouse_score = repo_root / "data" / "HDMD_uhdrs" / "adj_hdmd_score_ml_path.csv"
    default_msn = repo_root / "data" / "HDMD_pathology" / "MSN.xlsx"

    parser = argparse.ArgumentParser(
        description=(
            "Regress mouse age-adjusted behavioral score "
            "against MSN pathology measurement."
        )
    )

    parser.add_argument(
        "--mouse-score",
        type=str,
        default=str(default_mouse_score),
        help="Mouse age-adjusted score CSV.",
    )

    parser.add_argument(
        "--msn",
        type=str,
        default=str(default_msn) if default_msn is not None else None,
        help="MSN pathology file, xlsx or csv.",
    )

    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(repo_root / "figures" / "FigS6" / "msn"),
        help="Output directory.",
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=DEFAULT_DPI,
        help="Figure DPI.",
    )

    parser.add_argument(
        "--font",
        type=str,
        default=DEFAULT_FONT,
        help="Matplotlib font.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    fig_dir = find_figure_dir()

    mouse_score_path = resolve_path(args.mouse_score, fig_dir)
    msn_path = resolve_path(args.msn, fig_dir)
    out_dir = resolve_path(args.out_dir, fig_dir)

    if msn_path is None:
        raise FileNotFoundError(
            "Cannot find MSN file. Please provide it with:\n"
            "    --msn data/MSN.xlsx"
        )

    out_dir.mkdir(parents=True, exist_ok=True)

    set_plot_style(args.font)

    print("============================================================")
    print("Behavioral score vs MSN pathology regression")
    print("============================================================")
    print("Regression direction:")
    print("  x = MSN")
    print("  y = age-adjusted HDMD abnormality score")

    print("\nMouse score input:")
    print(mouse_score_path)

    print("\nMSN input:")
    print(msn_path)

    print("\nOutput directory:")
    print(out_dir)

    mouse_df = load_mouse_score(mouse_score_path)
    msn_df = load_msn_table(msn_path)

    print("\nLoaded mouse score table:")
    print(mouse_df[["name", "age", "group", MOUSE_SCORE_COL]].head())
    print(f"Mouse rows: {len(mouse_df)}")

    print("\nLoaded MSN table:")
    print(msn_df.head())
    print(f"MSN rows: {len(msn_df)}")

    mouse_summary = summarize_mouse_score(mouse_df)
    msn_summary = summarize_msn(msn_df)

    reg_df, mode = prepare_regression_table(
        mouse_df=mouse_df,
        msn_df=msn_df,
    )

    regs = run_all_regressions(
        reg_df=reg_df,
        mode=mode,
    )

    mouse_df.to_csv(
        out_dir / "mouse_score_input_cleaned.csv",
        index=False,
    )

    msn_df.to_csv(
        out_dir / "MSN_long.csv",
        index=False,
    )

    mouse_summary.to_csv(
        out_dir / "d_037.csv",
        index=False,
    )

    msn_summary.to_csv(
        out_dir / "MSN_age_group_summary.csv",
        index=False,
    )

    reg_df.to_csv(
        out_dir / "MSN_score_regression_table.csv",
        index=False,
    )

    save_regression_results(
        reg_df=reg_df,
        regs=regs,
        mode=mode,
        out_dir=out_dir,
    )

    plot_msn_bar(
        msn_summary=msn_summary,
        out_dir=out_dir,
        dpi=args.dpi,
    )

    plot_regression(
        reg_df=reg_df,
        reg=regs["all"],
        mode=mode,
        out_dir=out_dir,
        dpi=args.dpi,
        name="score_vs_MSN_all",
        group_filter=None,
    )

    if regs["HD"] is not None:
        plot_regression(
            reg_df=reg_df,
            reg=regs["HD"],
            mode=mode,
            out_dir=out_dir,
            dpi=args.dpi,
            name="score_vs_MSN_HD_only",
            group_filter="HD",
        )

    if regs["WT"] is not None:
        plot_regression(
            reg_df=reg_df,
            reg=regs["WT"],
            mode=mode,
            out_dir=out_dir,
            dpi=args.dpi,
            name="score_vs_MSN_WT_only",
            group_filter="WT",
        )

    print("\nDONE.")

    print("\nRegression mode:")
    print(mode)

    print("\nKey result:")
    print(
        "All points: "
        f"R^2 = {regs['all'].rvalue ** 2:.3f}, "
        f"{format_p(regs['all'].pvalue)}"
    )

    if regs["HD"] is not None:
        print(
            "HD only: "
            f"R^2 = {regs['HD'].rvalue ** 2:.3f}, "
            f"{format_p(regs['HD'].pvalue)}"
        )

    if regs["WT"] is not None:
        print(
            "WT only: "
            f"R^2 = {regs['WT'].rvalue ** 2:.3f}, "
            f"{format_p(regs['WT'].pvalue)}"
        )

    print("\nMain outputs:")
    print(out_dir / "msn_all.png")
    print(out_dir / "msn_all.pdf")
    print(out_dir / "score_vs_MSN_HD_only.png")
    print(out_dir / "score_vs_MSN_HD_only.pdf")
    print(out_dir / "MSN_score_regression_results.txt")


if __name__ == "__main__":
    main()