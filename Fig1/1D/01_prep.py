# Manuscript panel: Fig 1D
# Renamed for bioRxiv figure order (Du et al., 2026)
# ============================================================
# Figure 1K - Step 1
# Prepare 12mo mouse-level syllable occurrence and frequency tables
# ============================================================

from pathlib import Path

import yaml
import numpy as np
import pandas as pd


# ============================================================
# 1. Load configuration
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_FILE = SCRIPT_DIR / "cfg.yaml"

with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

DISCOVERY_FEATURE_CSV = (
    SCRIPT_DIR / config["input_files"]["discovery_feature_matrix"]
).resolve()

OUT_DIR = (SCRIPT_DIR / config["output_dir"]).resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Keep compatible with your old config.
# If config has prepared_files: occurrence, use it.
# If not, use the old prepared_files: usage path.
prepared_files = config["prepared_files"]

if "occurrence" in prepared_files:
    OCCURRENCE_OUT_CSV = (SCRIPT_DIR / prepared_files["occurrence"]).resolve()
else:
    OCCURRENCE_OUT_CSV = (SCRIPT_DIR / prepared_files.get("occurrence", prepared_files.get("usage"))).resolve()

FREQUENCY_OUT_CSV = (SCRIPT_DIR / prepared_files["frequency"]).resolve()

AGE_TO_USE = config["analysis"]["age"]
N_SYLLABLES = int(config["analysis"]["syllables_to_use"])


# ============================================================
# 2. Helper functions
# ============================================================

def normalize_age(x):
    """Normalize age labels to 6mo, 9mo, or 12mo."""
    s = str(x).strip().lower().replace(" ", "")

    if s in ["12m", "12mo", "12month", "12months"]:
        return "12mo"
    if s in ["9m", "9mo", "9month", "9months"]:
        return "9mo"
    if s in ["6m", "6mo", "6month", "6months"]:
        return "6mo"

    return s


def normalize_group(x):
    """Normalize genotype labels to WT or HD."""
    s = str(x).strip().upper()

    if s in ["WT", "CTRL", "CONTROL", "WILDTYPE", "WILD_TYPE"]:
        return "WT"
    if s in ["HD", "TG", "HET", "MUTANT"]:
        return "HD"

    return s


def main():
    print("==============================================")
    print("Figure 1K - Step 1: prepare occurrence/frequency")
    print("==============================================")
    print(f"Input file: {DISCOVERY_FEATURE_CSV}")
    print(f"Output dir: {OUT_DIR}")

    if not DISCOVERY_FEATURE_CSV.exists():
        raise FileNotFoundError(
            f"Input file not found:\n{DISCOVERY_FEATURE_CSV}\n\n"
            "Please put discovery_12bin_unified_feature_matrix.csv "
            "under data/processed/."
        )

    df = pd.read_csv(DISCOVERY_FEATURE_CSV)

    required_cols = ["age", "group", "name"]
    missing = [c for c in required_cols if c not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["age"] = df["age"].map(normalize_age)
    df["group"] = df["group"].map(normalize_group)
    df["name"] = df["name"].astype(str)

    # --------------------------------------------------------
    # Keep target age WT/HD only
    # --------------------------------------------------------
    df_age = df[
        (df["age"] == AGE_TO_USE)
        & (df["group"].isin(["WT", "HD"]))
    ].copy()

    print(f"\n{AGE_TO_USE} discovery shape:", df_age.shape)

    group_summary = (
        df_age.groupby("group")
        .agg(
            n_mice=("name", "nunique"),
            n_bins=("name", "size"),
        )
        .reset_index()
    )

    print("\nGroup summary:")
    print(group_summary)

    if df_age.empty:
        raise ValueError(f"No {AGE_TO_USE} WT/HD discovery data found.")

    # --------------------------------------------------------
    # Identify occurrence / frequency columns
    # --------------------------------------------------------
    # Important:
    # The raw feature columns are still named syllable_occurrence_*.
    # Here we interpret them as syllable occurrence for the figure.
    occurrence_cols = [
        c for c in df_age.columns
        if c.startswith("syllable_occurrence_")
    ]

    freq_cols = [
        c for c in df_age.columns
        if c.startswith("syllable_bout_freq_")
    ]

    print("\nNumber of occurrence columns:", len(occurrence_cols))
    print("Number of frequency columns:", len(freq_cols))

    if len(occurrence_cols) == 0:
        raise ValueError("No syllable_occurrence_* columns found.")

    if len(freq_cols) == 0:
        raise ValueError("No syllable_bout_freq_* columns found.")

    for col in occurrence_cols + freq_cols:
        df_age[col] = pd.to_numeric(df_age[col], errors="coerce")

    df_age[occurrence_cols + freq_cols] = (
        df_age[occurrence_cols + freq_cols]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )

    # --------------------------------------------------------
    # Collapse temporal bins to mouse-level mean
    # --------------------------------------------------------
    mouse_occurrence = (
        df_age[["name", "group"] + occurrence_cols]
        .groupby(["name", "group"], as_index=False)
        .mean()
    )

    mouse_frequency = (
        df_age[["name", "group"] + freq_cols]
        .groupby(["name", "group"], as_index=False)
        .mean()
    )

    # --------------------------------------------------------
    # Convert wide to long
    # --------------------------------------------------------
    occurrence_long = mouse_occurrence.melt(
        id_vars=["name", "group"],
        value_vars=occurrence_cols,
        var_name="feature",
        value_name="occurrence",
    )

    occurrence_long["syllable"] = (
        occurrence_long["feature"]
        .str.replace("syllable_occurrence_", "", regex=False)
        .astype(int)
    )

    occurrence_df = occurrence_long[
        ["name", "group", "syllable", "occurrence"]
    ].copy()

    frequency_long = mouse_frequency.melt(
        id_vars=["name", "group"],
        value_vars=freq_cols,
        var_name="feature",
        value_name="frequency",
    )

    frequency_long["syllable"] = (
        frequency_long["feature"]
        .str.replace("syllable_bout_freq_", "", regex=False)
        .astype(int)
    )

    frequency_df = frequency_long[
        ["name", "group", "syllable", "frequency"]
    ].copy()

    # --------------------------------------------------------
    # Keep first N syllables
    # --------------------------------------------------------
    plot_syllables = sorted(
        occurrence_df["syllable"].unique().tolist()
    )[:N_SYLLABLES]

    occurrence_df = occurrence_df[
        occurrence_df["syllable"].isin(plot_syllables)
    ].copy()

    frequency_df = frequency_df[
        frequency_df["syllable"].isin(plot_syllables)
    ].copy()

    print("\nSyllables used:")
    print(plot_syllables)

    print("\nPrepared occurrence table:")
    print(occurrence_df.head())

    print("\nPrepared frequency table:")
    print(frequency_df.head())

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------
    occurrence_df.to_csv(OCCURRENCE_OUT_CSV, index=False)
    frequency_df.to_csv(FREQUENCY_OUT_CSV, index=False)

    print("\nSaved prepared files:")
    print(OCCURRENCE_OUT_CSV)
    print(FREQUENCY_OUT_CSV)


if __name__ == "__main__":
    main()