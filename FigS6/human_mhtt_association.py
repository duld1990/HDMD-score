# Manuscript panel: Fig 7A–B, 7F (+ S6 support)
# Renamed for bioRxiv figure order (Du et al., 2026)
# ============================================================
# Figure 8D add-on
# 04_plot_mouse_human_mHTT_mapping_regression.py
# ============================================================
#
# Purpose
# -------
# Use human CSF mHTT score, column = mhtt_csf2,
# to map human molecular disease burden to mouse
# age-adjusted HDMD abnormality score.
#
# Put this script in:
#   G:\mouse_behavior_analysis\figures\Figure8\Figure7_hdmd_score
#
# Run AFTER:
#   02_calculate_age_adjusted_hdmd_score.py
#
# Mouse input:
#   output/adj/
#       age_adjusted_hdmd_score_mouse_level_for_pathology.csv
#
# Human input:
#   output/hd_csf_dataset_20200624.csv
#
# Human table required columns:
#   sample_day
#   group
#   tfc
#   mhtt_csf2
#
# Human stage definition:
#   Premanifest:
#       group == premanifest
#
#   Early manifest:
#       group == manifest and TFC >= 7
#
#   Moderate/advanced manifest:
#       group == manifest and TFC <= 6
#
# Models:
#   1. Mouse regression:
#        age_adjusted_hdmd_abnormality_score
#        ~ mouse disease progression index
#
#   2. Human molecular regression:
#        mHTT CSF score, mhtt_csf2
#        ~ human disease progression index
#
#   3. Exploratory direct stage-level mapping:
#        mouse stage mean abnormality score
#        ~ human stage mean mHTT CSF score
#
# Outputs:
#   output/mhtt/
#       adj_vs_prog.png/pdf/tiff
#       human_mHTT_CSF_vs_progression.png/pdf/tiff
#       mhtt_ov.png/pdf/tiff
#       mhtt_map.png/pdf/tiff
#       mhtt_3p.png/pdf/tiff
#       regression_results_mHTT.txt
#       mouse_progression_summary.csv
#       d_033.csv
#       mhtt_sum.csv
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

from scipy.stats import linregress


# ============================================================
# 1. Paths and config
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
CONFIG_FILE = SCRIPT_DIR / "cfg.yaml"

try:
    import yaml

    if CONFIG_FILE.exists():
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
    else:
        config = {}
except Exception:
    config = {}

RAW_OUT_DIR = SCRIPT_DIR / str(config.get("output_dir", "output"))
RAW_OUT_DIR = RAW_OUT_DIR.resolve()

MOUSE_CSV = REPO_ROOT / "data" / "HDMD_uhdrs" / "adj_hdmd_score_ml_path.csv"
HUMAN_CSV_CANDIDATES = [REPO_ROOT / "data" / "HDMD_uhdrs" / "hd_csf_dataset_20200624.csv"]

HUMAN_CSV = None

for candidate in HUMAN_CSV_CANDIDATES:
    if candidate.exists():
        HUMAN_CSV = candidate.resolve()
        break

if HUMAN_CSV is None:
    candidate_text = "\n".join(str(p) for p in HUMAN_CSV_CANDIDATES)
    raise FileNotFoundError(
        "Cannot find human clinical CSV table.\n\n"
        "The script checked these paths:\n"
        f"{candidate_text}\n\n"
        "Please put your CSV file here:\n"
        f"{RAW_OUT_DIR / 'hd_csf_dataset_20200624.csv'}"
    )

OUT_DIR = REPO_ROOT / "figures" / "FigS6" / "mhtt"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. Analysis parameters
# ============================================================

MOUSE_SCORE_COL = "age_adjusted_hdmd_abnormality_score"

# Human CSF mHTT column
HUMAN_MHTT_COL = "mhtt_csf2"

# 是否对 mHTT 做 log10 转换
# False = 直接使用原始 mhtt_csf2
# True  = 使用 log10(mhtt_csf2)
USE_LOG10_MHTT = False

AGE_ORDER = ["6mo", "9mo", "12mo"]

MOUSE_STAGE_MAP = {
    "6mo": 1,
    "9mo": 2,
    "12mo": 3,
}

HUMAN_STAGE_MAP = {
    "Premanifest": 1,
    "Early manifest": 2,
    "Moderate/advanced manifest": 3,
}

HUMAN_STAGE_LABELS = {
    1: "Premanifest",
    2: "Early\nmanifest",
    3: "Moderate/\nadvanced",
}

SHARED_STAGE_LABELS = {
    1: "6mo /\nPremanifest",
    2: "9mo /\nEarly manifest",
    3: "12mo /\nModerate-advanced",
}

DPI = int(config.get("figure", {}).get("dpi", 600))
FONT = str(config.get("figure", {}).get("font", "DejaVu Sans"))


# ============================================================
# 3. Style
# ============================================================

mpl.rcParams["font.family"] = FONT
mpl.rcParams["font.sans-serif"] = [FONT]
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["axes.unicode_minus"] = False

MOUSE_COLOR = "#8E63CE"
HUMAN_COLOR = "#2E8B57"


# ============================================================
# 4. Helper functions
# ============================================================

def read_csv_auto(path):
    """
    Robust CSV reader.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Cannot find input file:\n{path}"
        )

    encodings_to_try = [
        "utf-8-sig",
        "utf-8",
        "gbk",
        "latin1",
    ]

    last_error = None

    for enc in encodings_to_try:
        try:
            df = pd.read_csv(
                path,
                encoding=enc,
                sep=None,
                engine="python",
            )
            return df
        except Exception as e:
            last_error = e

    raise RuntimeError(
        f"Failed to read CSV file:\n{path}\n\n"
        f"Last error:\n{last_error}"
    )


def normalize_column_names(df):
    """
    Normalize common column name variants.
    """
    df = df.copy()

    df.columns = [
        str(c).strip()
        for c in df.columns
    ]

    rename_map = {}

    for col in df.columns:
        c = str(col).strip().lower()

        if c in [
            "sample_day",
            "sample day",
            "sampleday",
            "day",
            "visit_day",
            "visit day",
        ]:
            rename_map[col] = "sample_day"

        elif c in [
            "group",
            "diagnosis",
            "diagnostic_group",
            "diagnostic group",
        ]:
            rename_map[col] = "group"

        elif c in [
            "tfc",
            "total functional capacity",
            "total_functional_capacity",
        ]:
            rename_map[col] = "tfc"

        elif c in [
            "mhtt_csf2",
            "mhtt csf2",
            "mhtt-csf2",
            "csf2",
            "csf_mhtt",
            "csf mhtt",
            "mhtt",
            "mutant huntingtin",
            "mutant_htt",
            "mhtt_csf",
        ]:
            rename_map[col] = "mhtt_csf2"

        elif c in [
            "age",
            "mouse_age",
            "mouse age",
        ]:
            rename_map[col] = "age"

        elif c in [
            "name",
            "mouse",
            "mouse_id",
            "mouse id",
            "animal",
            "animal_id",
        ]:
            rename_map[col] = "name"

    df = df.rename(columns=rename_map)

    return df


def normalize_age(x):
    s = str(x).strip().lower().replace(" ", "")

    if s in ["6m", "6mo", "6month", "6months"]:
        return "6mo"

    if s in ["9m", "9mo", "9month", "9months"]:
        return "9mo"

    if s in ["12m", "12mo", "12month", "12months"]:
        return "12mo"

    return str(x).strip()


def normalize_mouse_group(x):
    s = str(x).strip().upper()

    if s in ["WT", "CTRL", "CONTROL", "WILDTYPE", "WILD_TYPE"]:
        return "WT"

    if s in ["HD", "TG", "HET", "MUTANT", "MUT"]:
        return "HD"

    return s


def normalize_human_group_value(x):
    s = str(x).strip().lower()

    if s in [
        "premanifest",
        "pre-manifest",
        "pre manifest",
        "prehd",
        "pre-hd",
        "pre hd",
    ]:
        return "premanifest"

    if s in [
        "manifest",
        "hd",
        "symptomatic",
        "manifest hd",
    ]:
        return "manifest"

    return s


def sem(values):
    vals = pd.Series(values).dropna().astype(float)

    if len(vals) <= 1:
        return np.nan

    return vals.std(ddof=1) / np.sqrt(len(vals))


def minmax_normalize(x):
    x = pd.Series(x).astype(float)

    xmin = x.min()
    xmax = x.max()

    if not np.isfinite(xmin) or not np.isfinite(xmax) or xmax == xmin:
        return pd.Series(np.zeros(len(x)), index=x.index)

    return (x - xmin) / (xmax - xmin)


def format_p(p):
    if pd.isna(p):
        return "p = nd"
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.3f}"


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


def assign_human_stage(row):
    group = normalize_human_group_value(row["group"])
    tfc = row["tfc"]

    if group == "premanifest":
        return "Premanifest"

    if group == "manifest":
        if pd.notna(tfc) and tfc >= 7:
            return "Early manifest"

        if pd.notna(tfc) and tfc <= 6:
            return "Moderate/advanced manifest"

    return np.nan


# ============================================================
# 5. Load mouse data
# ============================================================

def load_mouse_data():
    if not MOUSE_CSV.exists():
        raise FileNotFoundError(
            "Cannot find mouse age-adjusted score table.\n\n"
            "Expected file:\n"
            f"{MOUSE_CSV}\n\n"
            "Please run 02_calculate_age_adjusted_hdmd_score.py first."
        )

    mouse_df = read_csv_auto(MOUSE_CSV)
    mouse_df = normalize_column_names(mouse_df)

    required_cols = [
        "age",
        "group",
        "name",
        MOUSE_SCORE_COL,
    ]

    missing = [
        c for c in required_cols
        if c not in mouse_df.columns
    ]

    if missing:
        raise ValueError(
            f"Mouse table missing columns: {missing}\n"
            f"Current columns: {mouse_df.columns.tolist()}"
        )

    mouse_df["age"] = mouse_df["age"].map(normalize_age)
    mouse_df["group"] = mouse_df["group"].map(normalize_mouse_group)
    mouse_df["name"] = mouse_df["name"].astype(str)

    mouse_df[MOUSE_SCORE_COL] = pd.to_numeric(
        mouse_df[MOUSE_SCORE_COL],
        errors="coerce",
    )

    mouse_df = mouse_df[
        mouse_df["age"].isin(AGE_ORDER)
        & mouse_df["group"].isin(["WT", "HD"])
    ].copy().reset_index(drop=True)

    if mouse_df.empty:
        raise ValueError(
            "Mouse table is empty after age/group filtering."
        )

    print("\nLoaded mouse age-adjusted score table:")
    print(MOUSE_CSV)
    print("Shape:", mouse_df.shape)

    print("\nMouse age x group summary:")
    print(
        mouse_df
        .groupby(["age", "group"])
        .agg(
            n_mice=("name", "nunique"),
            mean_score=(MOUSE_SCORE_COL, "mean"),
        )
        .reset_index()
    )

    return mouse_df


# ============================================================
# 6. Load human mHTT data
# ============================================================

def load_human_mhtt_data():
    human_df = read_csv_auto(HUMAN_CSV)
    human_df = normalize_column_names(human_df)

    print("\nLoaded human mHTT table:")
    print(HUMAN_CSV)
    print("Original shape:", human_df.shape)

    print("\nHuman table columns:")
    print(human_df.columns.tolist())

    required_cols = [
        "sample_day",
        "group",
        "tfc",
        HUMAN_MHTT_COL,
    ]

    missing = [
        c for c in required_cols
        if c not in human_df.columns
    ]

    if missing:
        raise ValueError(
            f"Human table missing columns: {missing}\n"
            f"Current columns: {human_df.columns.tolist()}\n\n"
            "This script requires columns:\n"
            f"sample_day, group, tfc, {HUMAN_MHTT_COL}"
        )

    human_df["sample_day"] = pd.to_numeric(
        human_df["sample_day"],
        errors="coerce",
    )

    human_df["tfc"] = pd.to_numeric(
        human_df["tfc"],
        errors="coerce",
    )

    human_df[HUMAN_MHTT_COL] = pd.to_numeric(
        human_df[HUMAN_MHTT_COL],
        errors="coerce",
    )

    human_df["group"] = (
        human_df["group"]
        .astype(str)
        .map(normalize_human_group_value)
    )

    print("\nHuman group values after normalization:")
    print(human_df["group"].value_counts(dropna=False))

    human_baseline = human_df[
        human_df["sample_day"] == 0
    ].copy().reset_index(drop=True)

    if human_baseline.empty:
        raise ValueError(
            "No baseline human rows found where sample_day == 0.\n"
            "Please check sample_day column."
        )

    human_baseline["human_stage"] = human_baseline.apply(
        assign_human_stage,
        axis=1,
    )

    human_analysis = human_baseline.dropna(
        subset=["human_stage", HUMAN_MHTT_COL]
    ).copy().reset_index(drop=True)

    if human_analysis.empty:
        raise ValueError(
            "Human mHTT analysis table is empty after baseline/stage filtering.\n\n"
            "Please check:\n"
            "1. sample_day should contain 0 for baseline rows\n"
            "2. group should contain premanifest or manifest\n"
            "3. tfc should be numeric\n"
            f"4. {HUMAN_MHTT_COL} should be numeric"
        )

    if USE_LOG10_MHTT:
        if (human_analysis[HUMAN_MHTT_COL] <= 0).any():
            raise ValueError(
                "USE_LOG10_MHTT=True, but mhtt_csf2 contains zero or negative values.\n"
                "Please either use raw mhtt_csf2 or filter non-positive values first."
            )

        human_analysis["human_mhtt_score"] = np.log10(
            human_analysis[HUMAN_MHTT_COL]
        )

        score_label = "log10(CSF mHTT)"
    else:
        human_analysis["human_mhtt_score"] = human_analysis[HUMAN_MHTT_COL]
        score_label = "CSF mHTT score"

    human_analysis["progression_index"] = (
        human_analysis["human_stage"]
        .map(HUMAN_STAGE_MAP)
        .astype(int)
    )

    print("\nBaseline mHTT analysis shape:", human_analysis.shape)

    print("\nHuman mHTT stage summary:")
    print(
        human_analysis
        .groupby("human_stage")
        .agg(
            n=("human_mhtt_score", "size"),
            mean_mhtt=("human_mhtt_score", "mean"),
            sem_mhtt=("human_mhtt_score", sem),
            mean_tfc=("tfc", "mean"),
        )
        .reset_index()
    )

    return human_df, human_analysis, score_label


# ============================================================
# 7. Prepare regression data
# ============================================================

def prepare_regression_data(mouse_df, human_analysis):
    mouse_hd = mouse_df[
        mouse_df["group"] == "HD"
    ].copy().reset_index(drop=True)

    mouse_hd["progression_index"] = (
        mouse_hd["age"]
        .map(MOUSE_STAGE_MAP)
        .astype(int)
    )

    mouse_hd = mouse_hd.dropna(
        subset=["progression_index", MOUSE_SCORE_COL]
    ).copy().reset_index(drop=True)

    if mouse_hd.empty:
        raise ValueError(
            "No HD mouse rows found for regression."
        )

    mouse_summary = (
        mouse_hd
        .groupby("progression_index", as_index=False)
        .agg(
            mouse_age=("age", "first"),
            mouse_score_mean=(MOUSE_SCORE_COL, "mean"),
            mouse_score_sem=(MOUSE_SCORE_COL, sem),
            mouse_n=(MOUSE_SCORE_COL, "size"),
        )
        .sort_values("progression_index")
        .reset_index(drop=True)
    )

    human_summary = (
        human_analysis
        .groupby("progression_index", as_index=False)
        .agg(
            human_stage=("human_stage", "first"),
            human_mhtt_mean=("human_mhtt_score", "mean"),
            human_mhtt_sem=("human_mhtt_score", sem),
            human_n=("human_mhtt_score", "size"),
        )
        .sort_values("progression_index")
        .reset_index(drop=True)
    )

    combined_summary = (
        mouse_summary
        .merge(
            human_summary,
            on="progression_index",
            how="inner",
        )
        .sort_values("progression_index")
        .reset_index(drop=True)
    )

    if len(combined_summary) < 3:
        print("\nWARNING:")
        print(
            "Combined mouse-human mHTT summary has fewer than 3 stages. "
            "Direct stage-level mapping may be unstable."
        )

    combined_summary["mouse_score_norm"] = minmax_normalize(
        combined_summary["mouse_score_mean"]
    )

    combined_summary["human_mhtt_norm"] = minmax_normalize(
        combined_summary["human_mhtt_mean"]
    )

    return (
        mouse_hd,
        mouse_summary,
        human_summary,
        combined_summary,
    )


# ============================================================
# 8. Regressions
# ============================================================

def run_regressions(mouse_hd, human_analysis, combined_summary):
    mouse_reg = linregress(
        mouse_hd["progression_index"].astype(float).values,
        mouse_hd[MOUSE_SCORE_COL].astype(float).values,
    )

    human_mhtt_reg = linregress(
        human_analysis["progression_index"].astype(float).values,
        human_analysis["human_mhtt_score"].astype(float).values,
    )

    direct_stage_reg = linregress(
        combined_summary["human_mhtt_mean"].astype(float).values,
        combined_summary["mouse_score_mean"].astype(float).values,
    )

    mouse_norm_reg = linregress(
        combined_summary["progression_index"].astype(float).values,
        combined_summary["mouse_score_norm"].astype(float).values,
    )

    human_mhtt_norm_reg = linregress(
        combined_summary["progression_index"].astype(float).values,
        combined_summary["human_mhtt_norm"].astype(float).values,
    )

    return {
        "mouse_reg": mouse_reg,
        "human_mhtt_reg": human_mhtt_reg,
        "direct_stage_reg": direct_stage_reg,
        "mouse_norm_reg": mouse_norm_reg,
        "human_mhtt_norm_reg": human_mhtt_norm_reg,
    }


# ============================================================
# 9. Save tables and results
# ============================================================

def save_tables_and_results(
    mouse_hd,
    human_analysis,
    mouse_summary,
    human_summary,
    combined_summary,
    regs,
    score_label,
):
    mouse_hd.to_csv(
        OUT_DIR / "mhtt_scores.csv",
        index=False,
    )

    human_analysis.to_csv(
        OUT_DIR / "mhtt_base.csv",
        index=False,
    )

    mouse_summary.to_csv(
        OUT_DIR / "mouse_progression_summary.csv",
        index=False,
    )

    human_summary.to_csv(
        OUT_DIR / "d_033.csv",
        index=False,
    )

    combined_summary.to_csv(
        OUT_DIR / "mhtt_sum.csv",
        index=False,
    )

    mouse_reg = regs["mouse_reg"]
    human_mhtt_reg = regs["human_mhtt_reg"]
    direct_stage_reg = regs["direct_stage_reg"]
    mouse_norm_reg = regs["mouse_norm_reg"]
    human_mhtt_norm_reg = regs["human_mhtt_norm_reg"]

    out_txt = OUT_DIR / "regression_results_mHTT.txt"

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("============================================================\n")
        f.write("Mouse-human CSF mHTT progression mapping regression results\n")
        f.write("============================================================\n\n")

        f.write("Mouse regression\n")
        f.write("Model:\n")
        f.write(
            "  age_adjusted_hdmd_abnormality_score "
            "~ mouse progression index\n"
        )
        f.write("Progression index:\n")
        f.write("  1 = 6mo\n")
        f.write("  2 = 9mo\n")
        f.write("  3 = 12mo\n")
        f.write(f"n mice = {len(mouse_hd)}\n")
        f.write(f"slope = {mouse_reg.slope:.6f}\n")
        f.write(f"intercept = {mouse_reg.intercept:.6f}\n")
        f.write(f"r = {mouse_reg.rvalue:.6f}\n")
        f.write(f"R^2 = {mouse_reg.rvalue ** 2:.6f}\n")
        f.write(f"p = {mouse_reg.pvalue:.6g}\n")
        f.write(f"stderr = {mouse_reg.stderr:.6f}\n\n")

        f.write("Human molecular regression\n")
        f.write("Model:\n")
        f.write(f"  {score_label} ~ human progression index\n")
        f.write("Progression index:\n")
        f.write("  1 = Premanifest\n")
        f.write("  2 = Early manifest\n")
        f.write("  3 = Moderate/advanced manifest\n")
        f.write(f"n humans = {len(human_analysis)}\n")
        f.write(f"slope = {human_mhtt_reg.slope:.6f}\n")
        f.write(f"intercept = {human_mhtt_reg.intercept:.6f}\n")
        f.write(f"r = {human_mhtt_reg.rvalue:.6f}\n")
        f.write(f"R^2 = {human_mhtt_reg.rvalue ** 2:.6f}\n")
        f.write(f"p = {human_mhtt_reg.pvalue:.6g}\n")
        f.write(f"stderr = {human_mhtt_reg.stderr:.6f}\n\n")

        f.write("Exploratory direct stage-level mapping\n")
        f.write("Model:\n")
        f.write(
            "  mouse stage mean age-adjusted abnormality score "
            f"~ human stage mean {score_label}\n"
        )
        f.write("Note:\n")
        f.write(
            "  This model has only three stage-level points and should be "
            "interpreted as exploratory mapping.\n"
        )
        f.write(f"n stage-level points = {len(combined_summary)}\n")
        f.write(f"slope = {direct_stage_reg.slope:.6f}\n")
        f.write(f"intercept = {direct_stage_reg.intercept:.6f}\n")
        f.write(f"r = {direct_stage_reg.rvalue:.6f}\n")
        f.write(f"R^2 = {direct_stage_reg.rvalue ** 2:.6f}\n")
        f.write(f"p = {direct_stage_reg.pvalue:.6g}\n")
        f.write(f"stderr = {direct_stage_reg.stderr:.6f}\n\n")

        f.write("Normalized overlay regressions on stage means\n")
        f.write(f"Mouse normalized R^2 = {mouse_norm_reg.rvalue ** 2:.6f}\n")
        f.write(f"Mouse normalized p = {mouse_norm_reg.pvalue:.6g}\n")
        f.write(
            f"Human {score_label} normalized R^2 = "
            f"{human_mhtt_norm_reg.rvalue ** 2:.6f}\n"
        )
        f.write(
            f"Human {score_label} normalized p = "
            f"{human_mhtt_norm_reg.pvalue:.6g}\n"
        )

    print("\nSaved tables and regression results:")
    print(OUT_DIR)
    print(out_txt)


# ============================================================
# 10. Plot functions
# ============================================================

def plot_mouse_progression(ax, mouse_hd, mouse_summary, mouse_reg):
    rng = np.random.default_rng(101)

    x = mouse_hd["progression_index"].astype(float).values
    y = mouse_hd[MOUSE_SCORE_COL].astype(float).values

    x_jitter = x + rng.normal(
        0,
        0.035,
        size=len(mouse_hd),
    )

    ax.scatter(
        x_jitter,
        y,
        s=28,
        alpha=0.65,
        color=MOUSE_COLOR,
        edgecolor="none",
        zorder=2,
    )

    ax.errorbar(
        mouse_summary["progression_index"],
        mouse_summary["mouse_score_mean"],
        yerr=mouse_summary["mouse_score_sem"],
        fmt="o",
        markersize=7,
        color=MOUSE_COLOR,
        ecolor=MOUSE_COLOR,
        capsize=3,
        linewidth=1.2,
        zorder=4,
    )

    x_line = np.linspace(0.85, 3.15, 100)
    y_line = mouse_reg.intercept + mouse_reg.slope * x_line

    ax.plot(
        x_line,
        y_line,
        color="black",
        linewidth=1.4,
        zorder=3,
    )

    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["6mo", "9mo", "12mo"])

    ax.set_xlabel("Mouse disease progression age")
    ax.set_ylabel("Age-adjusted HDMD\nabnormality score")
    ax.set_title("Mouse behavioral abnormality")

    ax.text(
        0.05,
        0.95,
        (
            f"$R^2$ = {mouse_reg.rvalue ** 2:.3f}\n"
            f"{format_p(mouse_reg.pvalue)}\n"
            f"n = {len(mouse_hd)} mice"
        ),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_human_mhtt_progression(
    ax,
    human_analysis,
    human_summary,
    human_mhtt_reg,
    score_label,
):
    rng = np.random.default_rng(102)

    x = human_analysis["progression_index"].astype(float).values
    y = human_analysis["human_mhtt_score"].astype(float).values

    x_jitter = x + rng.normal(
        0,
        0.035,
        size=len(human_analysis),
    )

    ax.scatter(
        x_jitter,
        y,
        s=28,
        alpha=0.65,
        color=HUMAN_COLOR,
        edgecolor="none",
        zorder=2,
    )

    ax.errorbar(
        human_summary["progression_index"],
        human_summary["human_mhtt_mean"],
        yerr=human_summary["human_mhtt_sem"],
        fmt="o",
        markersize=7,
        color=HUMAN_COLOR,
        ecolor=HUMAN_COLOR,
        capsize=3,
        linewidth=1.2,
        zorder=4,
    )

    x_line = np.linspace(0.85, 3.15, 100)
    y_line = human_mhtt_reg.intercept + human_mhtt_reg.slope * x_line

    ax.plot(
        x_line,
        y_line,
        color="black",
        linewidth=1.4,
        zorder=3,
    )

    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(
        [
            HUMAN_STAGE_LABELS[1],
            HUMAN_STAGE_LABELS[2],
            HUMAN_STAGE_LABELS[3],
        ]
    )

    ax.set_xlabel("Human disease progression stage")
    ax.set_ylabel(score_label)
    ax.set_title("Human CSF mHTT burden")

    ax.text(
        0.05,
        0.95,
        (
            f"$R^2$ = {human_mhtt_reg.rvalue ** 2:.3f}\n"
            f"{format_p(human_mhtt_reg.pvalue)}\n"
            f"n = {len(human_analysis)} humans"
        ),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_normalized_overlay(ax, combined_summary, regs, score_label):
    mouse_norm_reg = regs["mouse_norm_reg"]
    human_mhtt_norm_reg = regs["human_mhtt_norm_reg"]

    ax.plot(
        combined_summary["progression_index"],
        combined_summary["mouse_score_norm"],
        marker="o",
        markersize=6,
        linewidth=1.7,
        color=MOUSE_COLOR,
        label="Mouse abnormality score",
    )

    ax.plot(
        combined_summary["progression_index"],
        combined_summary["human_mhtt_norm"],
        marker="o",
        markersize=6,
        linewidth=1.7,
        color=HUMAN_COLOR,
        label=score_label,
    )

    x_line = np.linspace(1, 3, 100)

    ax.plot(
        x_line,
        mouse_norm_reg.intercept + mouse_norm_reg.slope * x_line,
        linestyle="--",
        linewidth=1.0,
        color=MOUSE_COLOR,
        alpha=0.9,
    )

    ax.plot(
        x_line,
        human_mhtt_norm_reg.intercept + human_mhtt_norm_reg.slope * x_line,
        linestyle="--",
        linewidth=1.0,
        color=HUMAN_COLOR,
        alpha=0.9,
    )

    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(
        [
            SHARED_STAGE_LABELS[1],
            SHARED_STAGE_LABELS[2],
            SHARED_STAGE_LABELS[3],
        ],
        fontsize=9,
    )

    ax.set_xlabel("Shared disease progression axis")
    ax.set_ylabel("Normalized score")
    ax.set_title("Mouse-human mHTT progression mapping")

    ax.legend(frameon=False, fontsize=9, loc="best")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_direct_stage_mapping(
    ax,
    combined_summary,
    direct_stage_reg,
    score_label,
):
    ax.errorbar(
        combined_summary["human_mhtt_mean"],
        combined_summary["mouse_score_mean"],
        xerr=combined_summary["human_mhtt_sem"],
        yerr=combined_summary["mouse_score_sem"],
        fmt="o",
        markersize=7,
        color=MOUSE_COLOR,
        ecolor=MOUSE_COLOR,
        capsize=3,
        linewidth=1.2,
        zorder=3,
    )

    x_min = combined_summary["human_mhtt_mean"].min()
    x_max = combined_summary["human_mhtt_mean"].max()

    x_line = np.linspace(
        x_min * 0.9,
        x_max * 1.05,
        100,
    )

    y_line = (
        direct_stage_reg.intercept
        + direct_stage_reg.slope * x_line
    )

    ax.plot(
        x_line,
        y_line,
        color="black",
        linewidth=1.4,
        zorder=2,
    )

    labels = {
        1: "6mo / Premanifest",
        2: "9mo / Early manifest",
        3: "12mo / Moderate-advanced",
    }

    for _, row in combined_summary.iterrows():
        stage_idx = int(row["progression_index"])

        ax.annotate(
            labels[stage_idx],
            (
                row["human_mhtt_mean"],
                row["mouse_score_mean"],
            ),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
        )

    ax.set_xlabel(f"Human stage mean {score_label}")
    ax.set_ylabel("Mouse age-adjusted HDMD\nabnormality score")
    ax.set_title("Stage-level mouse-human mHTT mapping")

    ax.text(
        0.05,
        0.95,
        (
            f"$R^2$ = {direct_stage_reg.rvalue ** 2:.3f}\n"
            f"{format_p(direct_stage_reg.pvalue)}\n"
            f"stage-level n = {len(combined_summary)}"
        ),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ============================================================
# 11. Make figures
# ============================================================

def make_all_figures(
    mouse_hd,
    human_analysis,
    mouse_summary,
    human_summary,
    combined_summary,
    regs,
    score_label,
):
    mouse_reg = regs["mouse_reg"]
    human_mhtt_reg = regs["human_mhtt_reg"]
    direct_stage_reg = regs["direct_stage_reg"]

    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    plot_mouse_progression(
        ax=ax,
        mouse_hd=mouse_hd,
        mouse_summary=mouse_summary,
        mouse_reg=mouse_reg,
    )
    fig.tight_layout()
    save_fig(fig, "mouse_age_adjusted_abnormality_vs_progression")
    plt.show()

    fig, ax = plt.subplots(figsize=(4.9, 4.0))
    plot_human_mhtt_progression(
        ax=ax,
        human_analysis=human_analysis,
        human_summary=human_summary,
        human_mhtt_reg=human_mhtt_reg,
        score_label=score_label,
    )
    fig.tight_layout()
    save_fig(fig, "human_mHTT_CSF_vs_progression")
    plt.show()

    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    plot_normalized_overlay(
        ax=ax,
        combined_summary=combined_summary,
        regs=regs,
        score_label=score_label,
    )
    fig.tight_layout()
    save_fig(fig, "normalized_mouse_human_mHTT_progression_overlay")
    plt.show()

    fig, ax = plt.subplots(figsize=(4.9, 4.1))
    plot_direct_stage_mapping(
        ax=ax,
        combined_summary=combined_summary,
        direct_stage_reg=direct_stage_reg,
        score_label=score_label,
    )
    fig.tight_layout()
    save_fig(fig, "direct_stage_level_mouse_human_mHTT_mapping")
    plt.show()

    fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(13.8, 4.0))

    plot_mouse_progression(
        ax=axes[0],
        mouse_hd=mouse_hd,
        mouse_summary=mouse_summary,
        mouse_reg=mouse_reg,
    )

    plot_human_mhtt_progression(
        ax=axes[1],
        human_analysis=human_analysis,
        human_summary=human_summary,
        human_mhtt_reg=human_mhtt_reg,
        score_label=score_label,
    )

    plot_direct_stage_mapping(
        ax=axes[2],
        combined_summary=combined_summary,
        direct_stage_reg=direct_stage_reg,
        score_label=score_label,
    )

    for label, ax in zip(["A", "B", "C"], axes):
        ax.text(
            -0.18,
            1.08,
            label,
            transform=ax.transAxes,
            fontsize=16,
            fontweight="bold",
            va="top",
        )

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "main_mouse_human_mHTT_mapping_3panel")
    plt.show()


# ============================================================
# 12. Main
# ============================================================

def main():
    print("============================================================")
    print("Mouse-human CSF mHTT mapping regression")
    print("Age-adjusted HDMD abnormality score")
    print("============================================================")

    print("\nMouse input:")
    print(MOUSE_CSV)

    print("\nHuman input:")
    print(HUMAN_CSV)

    print("\nOutput directory:")
    print(OUT_DIR)

    mouse_df = load_mouse_data()

    human_df, human_analysis, score_label = load_human_mhtt_data()

    (
        mouse_hd,
        mouse_summary,
        human_summary,
        combined_summary,
    ) = prepare_regression_data(
        mouse_df=mouse_df,
        human_analysis=human_analysis,
    )

    regs = run_regressions(
        mouse_hd=mouse_hd,
        human_analysis=human_analysis,
        combined_summary=combined_summary,
    )

    save_tables_and_results(
        mouse_hd=mouse_hd,
        human_analysis=human_analysis,
        mouse_summary=mouse_summary,
        human_summary=human_summary,
        combined_summary=combined_summary,
        regs=regs,
        score_label=score_label,
    )

    make_all_figures(
        mouse_hd=mouse_hd,
        human_analysis=human_analysis,
        mouse_summary=mouse_summary,
        human_summary=human_summary,
        combined_summary=combined_summary,
        regs=regs,
        score_label=score_label,
    )

    mouse_reg = regs["mouse_reg"]
    human_mhtt_reg = regs["human_mhtt_reg"]
    direct_stage_reg = regs["direct_stage_reg"]

    print("\nDONE.")

    print("\nKey results:")

    print(
        "Mouse regression: "
        f"R^2 = {mouse_reg.rvalue ** 2:.3f}, "
        f"{format_p(mouse_reg.pvalue)}"
    )

    print(
        f"Human {score_label} regression: "
        f"R^2 = {human_mhtt_reg.rvalue ** 2:.3f}, "
        f"{format_p(human_mhtt_reg.pvalue)}"
    )

    print(
        "Direct stage-level mHTT mapping: "
        f"R^2 = {direct_stage_reg.rvalue ** 2:.3f}, "
        f"{format_p(direct_stage_reg.pvalue)}"
    )

    print("\nMain outputs:")
    print(OUT_DIR / "mhtt_3p.png")
    print(OUT_DIR / "mhtt_3p.pdf")
    print(OUT_DIR / "regression_results_mHTT.txt")


if __name__ == "__main__":
    main()