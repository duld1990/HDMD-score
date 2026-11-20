# Manuscript panel: Fig 7A–B, 7F (+ S6 support)
# Renamed for bioRxiv figure order (Du et al., 2026)
# ============================================================
# Figure 8D add-on
# 03_plot_mouse_human_mapping_regression.py
# ============================================================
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
#   tms2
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
#   2. Human regression:
#        UHDRS-TMS
#        ~ human disease progression index
#
#   3. Exploratory direct stage-level mapping:
#        mouse stage mean abnormality score
#        ~ human stage mean UHDRS-TMS
#
# Outputs:
#   output/tms/
#       adj_vs_prog.png/pdf/tiff
#       human_TMS_vs_progression.png/pdf/tiff
#       tms_ov.png/pdf/tiff
#       tms_map.png/pdf/tiff
#       tms_3p.png/pdf/tiff
#       regression_results.txt
#       mouse_progression_summary.csv
#       human_progression_summary.csv
#       tms_sum.csv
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
REPO_ROOT = SCRIPT_DIR.parents[2]
DATA_DIR = REPO_ROOT / "data" / "HDMD_uhdrs"
RES_DIR = REPO_ROOT / "figures" / "Fig7" / "7" / "res"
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

MOUSE_CSV = RES_DIR / "7B" / "age_adjusted_hdmd_score_mouse_level_for_pathology.csv"
if not MOUSE_CSV.exists():
    MOUSE_CSV = DATA_DIR / "adj_hdmd_score_ml_path.csv"

# ============================================================
# Human clinical CSV table
# ============================================================
# Put your converted CSV file here:
#
#   Figure7_hdmd_score/output/hd_csf_dataset_20200624.csv
#
# The script also checks a few fallback locations.
# ============================================================

HUMAN_CSV_CANDIDATES = [DATA_DIR / "hd_csf_dataset_20200624.csv"]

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

OUT_DIR = RES_DIR / "7F"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. Analysis parameters
# ============================================================

MOUSE_SCORE_COL = "age_adjusted_hdmd_abnormality_score"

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
FONT = str(config.get("figure", {}).get("font", "Arial"))


# ============================================================
# 3. Style
# ============================================================

mpl.rcParams["font.family"] = FONT
mpl.rcParams["font.sans-serif"] = [FONT]
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["axes.unicode_minus"] = False

MOUSE_COLOR = "#8E63CE"
HUMAN_COLOR = "#D95F02"


# ============================================================
# 4. Helper functions
# ============================================================

def read_csv_auto(path):
    """
    Read CSV robustly.
    Handles common encodings and separators.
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
    Strip spaces and normalize common column name variants.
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
            "tms2",
            "tms",
            "total motor score",
            "total_motor_score",
            "uhdrs-tms",
            "uhdrs_tms",
            "uhdrs total motor score",
        ]:
            rename_map[col] = "tms2"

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
    """
    Keep human group in lower-case clinical labels.
    """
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


    if out_prefix == 'direct_stage_level_mouse_human_mapping':
        import shutil
        for ext in ["png", "pdf", "tiff"]:
            shutil.copy2(OUT_DIR / f"{out_prefix}.{ext}", OUT_DIR / f"7F.{ext}")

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
# 6. Load human data
# ============================================================

def load_human_data():
    human_df = read_csv_auto(HUMAN_CSV)
    human_df = normalize_column_names(human_df)

    print("\nLoaded human clinical table:")
    print(HUMAN_CSV)
    print("Original shape:", human_df.shape)
    print("\nHuman table columns:")
    print(human_df.columns.tolist())

    required_cols = [
        "sample_day",
        "group",
        "tfc",
        "tms2",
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
            "sample_day, group, tfc, tms2"
        )

    human_df["sample_day"] = pd.to_numeric(
        human_df["sample_day"],
        errors="coerce",
    )

    human_df["tfc"] = pd.to_numeric(
        human_df["tfc"],
        errors="coerce",
    )

    human_df["tms2"] = pd.to_numeric(
        human_df["tms2"],
        errors="coerce",
    )

    human_df["group"] = (
        human_df["group"]
        .astype(str)
        .map(normalize_human_group_value)
    )

    print("\nHuman group values after normalization:")
    print(human_df["group"].value_counts(dropna=False))

    # baseline only
    human_baseline = human_df[
        human_df["sample_day"] == 0
    ].copy().reset_index(drop=True)

    if human_baseline.empty:
        raise ValueError(
            "No baseline human rows found where sample_day == 0.\n"
            "Please check the sample_day column."
        )

    human_baseline["human_stage"] = human_baseline.apply(
        assign_human_stage,
        axis=1,
    )

    human_analysis = human_baseline.dropna(
        subset=["human_stage", "tms2"]
    ).copy().reset_index(drop=True)

    if human_analysis.empty:
        raise ValueError(
            "Human analysis table is empty after baseline/stage filtering.\n\n"
            "Please check:\n"
            "1. sample_day should contain 0 for baseline rows\n"
            "2. group should contain premanifest or manifest\n"
            "3. tfc should be numeric\n"
            "4. tms2 should be numeric"
        )

    human_analysis["progression_index"] = (
        human_analysis["human_stage"]
        .map(HUMAN_STAGE_MAP)
        .astype(int)
    )

    print("\nBaseline analysis shape:", human_analysis.shape)

    print("\nHuman stage summary:")
    print(
        human_analysis
        .groupby("human_stage")
        .agg(
            n=("tms2", "size"),
            mean_tms=("tms2", "mean"),
            sem_tms=("tms2", sem),
            mean_tfc=("tfc", "mean"),
        )
        .reset_index()
    )

    return human_df, human_analysis


# ============================================================
# 7. Prepare regression data
# ============================================================

def prepare_regression_data(mouse_df, human_analysis):
    # --------------------------------------------------------
    # Mouse:
    # Use HD mice only for disease progression regression.
    # --------------------------------------------------------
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

    # --------------------------------------------------------
    # Human:
    # Use baseline human TMS by progression stage.
    # --------------------------------------------------------
    human_summary = (
        human_analysis
        .groupby("progression_index", as_index=False)
        .agg(
            human_stage=("human_stage", "first"),
            human_tms_mean=("tms2", "mean"),
            human_tms_sem=("tms2", sem),
            human_n=("tms2", "size"),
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
            "Combined mouse-human summary has fewer than 3 stages. "
            "Direct stage-level mapping may be unstable."
        )

    combined_summary["mouse_score_norm"] = minmax_normalize(
        combined_summary["mouse_score_mean"]
    )

    combined_summary["human_tms_norm"] = minmax_normalize(
        combined_summary["human_tms_mean"]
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

    human_reg = linregress(
        human_analysis["progression_index"].astype(float).values,
        human_analysis["tms2"].astype(float).values,
    )

    direct_stage_reg = linregress(
        combined_summary["human_tms_mean"].astype(float).values,
        combined_summary["mouse_score_mean"].astype(float).values,
    )

    mouse_norm_reg = linregress(
        combined_summary["progression_index"].astype(float).values,
        combined_summary["mouse_score_norm"].astype(float).values,
    )

    human_norm_reg = linregress(
        combined_summary["progression_index"].astype(float).values,
        combined_summary["human_tms_norm"].astype(float).values,
    )

    return {
        "mouse_reg": mouse_reg,
        "human_reg": human_reg,
        "direct_stage_reg": direct_stage_reg,
        "mouse_norm_reg": mouse_norm_reg,
        "human_norm_reg": human_norm_reg,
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
):
    mouse_hd.to_csv(
        OUT_DIR / "tms_scores.csv",
        index=False,
    )

    human_analysis.to_csv(
        OUT_DIR / "tms_base.csv",
        index=False,
    )

    mouse_summary.to_csv(
        OUT_DIR / "mouse_progression_summary.csv",
        index=False,
    )

    human_summary.to_csv(
        OUT_DIR / "human_progression_summary.csv",
        index=False,
    )

    combined_summary.to_csv(
        OUT_DIR / "tms_sum.csv",
        index=False,
    )

    mouse_reg = regs["mouse_reg"]
    human_reg = regs["human_reg"]
    direct_stage_reg = regs["direct_stage_reg"]
    mouse_norm_reg = regs["mouse_norm_reg"]
    human_norm_reg = regs["human_norm_reg"]

    out_txt = OUT_DIR / "regression_results.txt"

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("============================================================\n")
        f.write("Mouse-human progression mapping regression results\n")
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

        f.write("Human regression\n")
        f.write("Model:\n")
        f.write("  UHDRS-TMS ~ human progression index\n")
        f.write("Progression index:\n")
        f.write("  1 = Premanifest\n")
        f.write("  2 = Early manifest\n")
        f.write("  3 = Moderate/advanced manifest\n")
        f.write(f"n humans = {len(human_analysis)}\n")
        f.write(f"slope = {human_reg.slope:.6f}\n")
        f.write(f"intercept = {human_reg.intercept:.6f}\n")
        f.write(f"r = {human_reg.rvalue:.6f}\n")
        f.write(f"R^2 = {human_reg.rvalue ** 2:.6f}\n")
        f.write(f"p = {human_reg.pvalue:.6g}\n")
        f.write(f"stderr = {human_reg.stderr:.6f}\n\n")

        f.write("Exploratory direct stage-level mapping\n")
        f.write("Model:\n")
        f.write(
            "  mouse stage mean age-adjusted abnormality score "
            "~ human stage mean UHDRS-TMS\n"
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
        f.write(f"Human normalized R^2 = {human_norm_reg.rvalue ** 2:.6f}\n")
        f.write(f"Human normalized p = {human_norm_reg.pvalue:.6g}\n")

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


def plot_human_progression(ax, human_analysis, human_summary, human_reg):
    rng = np.random.default_rng(102)

    x = human_analysis["progression_index"].astype(float).values
    y = human_analysis["tms2"].astype(float).values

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
        human_summary["human_tms_mean"],
        yerr=human_summary["human_tms_sem"],
        fmt="o",
        markersize=7,
        color=HUMAN_COLOR,
        ecolor=HUMAN_COLOR,
        capsize=3,
        linewidth=1.2,
        zorder=4,
    )

    x_line = np.linspace(0.85, 3.15, 100)
    y_line = human_reg.intercept + human_reg.slope * x_line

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
    ax.set_ylabel("Human motor severity\nscore (UHDRS-TMS)")
    ax.set_title("Human motor severity")

    ax.text(
        0.05,
        0.95,
        (
            f"$R^2$ = {human_reg.rvalue ** 2:.3f}\n"
            f"{format_p(human_reg.pvalue)}\n"
            f"n = {len(human_analysis)} humans"
        ),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_normalized_overlay(ax, combined_summary, regs):
    mouse_norm_reg = regs["mouse_norm_reg"]
    human_norm_reg = regs["human_norm_reg"]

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
        combined_summary["human_tms_norm"],
        marker="o",
        markersize=6,
        linewidth=1.7,
        color=HUMAN_COLOR,
        label="Human UHDRS-TMS",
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
        human_norm_reg.intercept + human_norm_reg.slope * x_line,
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
    ax.set_ylabel("Normalized severity score")
    ax.set_title("Mouse-human progression mapping")

    ax.legend(frameon=False, fontsize=9, loc="best")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_direct_stage_mapping(ax, combined_summary, direct_stage_reg):
    ax.errorbar(
        combined_summary["human_tms_mean"],
        combined_summary["mouse_score_mean"],
        xerr=combined_summary["human_tms_sem"],
        yerr=combined_summary["mouse_score_sem"],
        fmt="o",
        markersize=7,
        color=MOUSE_COLOR,
        ecolor=MOUSE_COLOR,
        capsize=3,
        linewidth=1.2,
        zorder=3,
    )

    x_min = combined_summary["human_tms_mean"].min()
    x_max = combined_summary["human_tms_mean"].max()

    x_line = np.linspace(x_min * 0.9, x_max * 1.05, 100)
    y_line = direct_stage_reg.intercept + direct_stage_reg.slope * x_line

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
                row["human_tms_mean"],
                row["mouse_score_mean"],
            ),
            xytext={1: (5, 5), 2: (-5, 15), 3: (-5, -28)}[stage_idx],
            textcoords="offset points",
            ha="right" if stage_idx == 3 else "left",
            fontsize=8,
        )

    ax.set_xlabel("Human motor severity score\n(UHDRS-TMS)")
    ax.set_ylabel("Mouse age-adjusted HDMD\nabnormality score")
    ax.set_title("Stage-level cross-species mapping")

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
):
    mouse_reg = regs["mouse_reg"]
    human_reg = regs["human_reg"]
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
    plot_human_progression(
        ax=ax,
        human_analysis=human_analysis,
        human_summary=human_summary,
        human_reg=human_reg,
    )
    fig.tight_layout()
    save_fig(fig, "human_TMS_vs_progression")
    plt.show()

    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    plot_normalized_overlay(
        ax=ax,
        combined_summary=combined_summary,
        regs=regs,
    )
    fig.tight_layout()
    save_fig(fig, "normalized_mouse_human_progression_overlay")
    plt.show()

    fig, ax = plt.subplots(figsize=(4.9, 4.1))
    plot_direct_stage_mapping(
        ax=ax,
        combined_summary=combined_summary,
        direct_stage_reg=direct_stage_reg,
    )
    fig.tight_layout()
    save_fig(fig, "direct_stage_level_mouse_human_mapping")
    plt.show()

    fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(13.8, 4.0))

    plot_mouse_progression(
        ax=axes[0],
        mouse_hd=mouse_hd,
        mouse_summary=mouse_summary,
        mouse_reg=mouse_reg,
    )

    plot_human_progression(
        ax=axes[1],
        human_analysis=human_analysis,
        human_summary=human_summary,
        human_reg=human_reg,
    )

    plot_direct_stage_mapping(
        ax=axes[2],
        combined_summary=combined_summary,
        direct_stage_reg=direct_stage_reg,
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
    save_fig(fig, "main_cross_species_mapping_3panel")
    plt.show()


# ============================================================
# 12. Main
# ============================================================

def main():
    print("============================================================")
    print("Mouse-human mapping regression")
    print("Age-adjusted HDMD abnormality score")
    print("============================================================")

    print("\nMouse input:")
    print(MOUSE_CSV)

    print("\nHuman input:")
    print(HUMAN_CSV)

    print("\nOutput directory:")
    print(OUT_DIR)

    mouse_df = load_mouse_data()
    human_df, human_analysis = load_human_data()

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
    )

    make_all_figures(
        mouse_hd=mouse_hd,
        human_analysis=human_analysis,
        mouse_summary=mouse_summary,
        human_summary=human_summary,
        combined_summary=combined_summary,
        regs=regs,
    )

    mouse_reg = regs["mouse_reg"]
    human_reg = regs["human_reg"]
    direct_stage_reg = regs["direct_stage_reg"]

    print("\nDONE.")

    print("\nKey results:")
    print(
        "Mouse regression: "
        f"R^2 = {mouse_reg.rvalue ** 2:.3f}, "
        f"{format_p(mouse_reg.pvalue)}"
    )

    print(
        "Human regression: "
        f"R^2 = {human_reg.rvalue ** 2:.3f}, "
        f"{format_p(human_reg.pvalue)}"
    )

    print(
        "Direct stage-level mapping: "
        f"R^2 = {direct_stage_reg.rvalue ** 2:.3f}, "
        f"{format_p(direct_stage_reg.pvalue)}"
    )

    print("\nMain outputs:")
    print(OUT_DIR / "tms_3p.png")
    print(OUT_DIR / "tms_3p.pdf")
    print(OUT_DIR / "regression_results.txt")


if __name__ == "__main__":
    main()