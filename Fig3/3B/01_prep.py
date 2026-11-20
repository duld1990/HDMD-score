# Manuscript panel: Fig 3B
# Renamed for bioRxiv figure order (Du et al., 2026)
# ============================================================
# Figure 3B - Step 1
# Prepare UMAP dataframe from Keypoint-MoSeq latent_state
# ============================================================
#
# This script reads Keypoint-MoSeq results.h5 and generates
# a VAME-like UMAP embedding from frame-level latent_state.
#
# Input:
#   results.h5
#
# Main analysis:
#   1. Read frame-level syllable labels and latent_state from results.h5
#   2. Map each syllable to final behavioral community/cluster
#   3. Keep target clusters C3/C4/C5/C8
#   4. Downsample WT and HD to balanced maximum points
#   5. Standardize latent_state
#   6. Optional PCA
#   7. UMAP embedding
#   8. Save UMAP dataframe for Figure 3B contour plotting
#
# Outputs:
#   output/Fig3B_all_frame_metadata_from_results_h5.csv
#   output/3B_010.csv
#   output/Fig3B_C3_C4_C5_C8_UMAP_community_overlap.png/pdf/tiff
#   output/Fig3B_C3_C4_C5_C8_UMAP_community_overlap_per_cluster.png/pdf/tiff
# ============================================================

from pathlib import Path

import yaml
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

try:
    import umap.umap_ as umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False
    print("umap-learn is not installed. PCA fallback will be used.")
    print("To install UMAP: pip install umap-learn")


# ============================================================
# 1. Load configuration
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_FILE = SCRIPT_DIR / "cfg.yaml"

with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

MODEL_DIR = (SCRIPT_DIR / config["input_files"]["model_dir"]).resolve()
RESULTS_H5 = (SCRIPT_DIR / config["input_files"]["results_h5"]).resolve()

OUT_DIR = (SCRIPT_DIR / config["output_dir"]).resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_CLUSTERS = [int(x) for x in config["analysis"]["target_clusters"]]
MAX_POINTS_PER_GROUP = config["analysis"]["max_points_per_group"]
RANDOM_SEED = int(config["analysis"]["random_seed"])

N_NEIGHBORS = int(config["analysis"]["n_neighbors"])
MIN_DIST = float(config["analysis"]["min_dist"])
N_PCA = int(config["analysis"]["n_pca"])

DPI = int(config["figure"]["dpi"])
FONT = config["figure"]["font"]

POINT_SIZE = float(config["figure"]["point_size"])
POINT_ALPHA = float(config["figure"]["point_alpha"])

WT_COLOR = config["colors"]["WT"]
HD_COLOR = config["colors"]["HD"]


# ============================================================
# 2. Matplotlib style
# ============================================================

mpl.rcParams["font.family"] = FONT
mpl.rcParams["font.sans-serif"] = [FONT]
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["axes.unicode_minus"] = False


# ============================================================
# 3. Community / cluster definition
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
        "community_name": [
            "Rearing",
            "Head turning",
            "Body turning",
            "Turning locomotion",
            "Slow rotation",
            "Grooming",
            "Segmented locomotion",
            "Fast rotation",
            "Low activity",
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


def build_cluster_maps():
    """Build syllable-to-cluster and cluster label maps."""
    syllable_to_cluster = {}
    cluster_name_map = {}
    cluster_label_map = {}

    for _, row in COMMUNITY_TABLE.iterrows():
        cluster = int(row["community_final"])

        cluster_name_map[cluster] = row["community_name"]
        cluster_label_map[cluster] = row["community_label"]

        for syllable in row["syllables"]:
            syllable_to_cluster[int(syllable)] = cluster

    return syllable_to_cluster, cluster_name_map, cluster_label_map


SYLLABLE_TO_CLUSTER, CLUSTER_NAME_MAP, CLUSTER_LABEL_MAP = build_cluster_maps()


# ============================================================
# 4. Helper functions
# ============================================================

def decode_name(x):
    """Decode bytes to string if needed."""
    if isinstance(x, bytes):
        return x.decode("utf-8")
    return str(x)


def inspect_h5(h5_path, max_items=120):
    """Print a preview of H5 structure."""
    print("\nH5 structure preview:")

    counter = {"n": 0}

    def visitor(name, obj):
        if counter["n"] >= max_items:
            return

        if isinstance(obj, h5py.Dataset):
            print(
                f"DATASET: {name} | shape={obj.shape} | dtype={obj.dtype}"
            )
        elif isinstance(obj, h5py.Group):
            print(f"GROUP:   {name}")

        counter["n"] += 1

    with h5py.File(h5_path, "r") as f:
        f.visititems(visitor)


def load_results_h5(h5_path):
    """
    Read Keypoint-MoSeq results.h5.

    Expected structure:
        /recording_name/syllable
        /recording_name/latent_state
        /recording_name/centroid
        /recording_name/heading
    """
    results = {}

    with h5py.File(h5_path, "r") as f:
        for rec_name in f.keys():
            obj = f[rec_name]

            if not isinstance(obj, h5py.Group):
                continue

            rec_dict = {}

            for key in obj.keys():
                subobj = obj[key]

                if isinstance(subobj, h5py.Dataset):
                    rec_dict[decode_name(key)] = subobj[()]

            if len(rec_dict) > 0:
                results[decode_name(rec_name)] = rec_dict

    return results


def infer_group_from_name(name):
    """Infer WT/HD group from recording name."""
    s = str(name).upper()

    if "WT" in s:
        return "WT"

    if "HD" in s:
        return "HD"

    return "Unknown"


def find_latent_key(rec_dict):
    """Find frame-level latent vector key."""
    preferred_keys = [
        "latent_state",
        "latent",
        "z",
        "embedding",
    ]

    for key in preferred_keys:
        if key in rec_dict:
            arr = np.asarray(rec_dict[key])

            if arr.ndim == 2 and arr.shape[1] >= 2:
                return key

    return None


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

    print("\nSaved figure:")
    print(png_path)
    print(pdf_path)
    print(tiff_path)


# ============================================================
# 5. Build frame-level latent dataframe
# ============================================================

def build_frame_level_latent_table(results):
    """Build frame-level metadata and latent matrix."""
    metadata_rows = []
    latent_rows = []
    skipped = []

    for rec_name, rec_dict in results.items():
        if "syllable" not in rec_dict:
            skipped.append((rec_name, "no syllable"))
            continue

        latent_key = find_latent_key(rec_dict)

        if latent_key is None:
            skipped.append((rec_name, "no latent_state-like array"))
            continue

        syllables = np.asarray(rec_dict["syllable"]).astype(int)
        latent = np.asarray(rec_dict[latent_key]).astype(float)

        n_frames = min(len(syllables), latent.shape[0])
        syllables = syllables[:n_frames]
        latent = latent[:n_frames]

        group = infer_group_from_name(rec_name)

        if group not in ["WT", "HD"]:
            skipped.append((rec_name, "unknown group"))
            continue

        for frame_idx in range(n_frames):
            syllable = int(syllables[frame_idx])

            if syllable not in SYLLABLE_TO_CLUSTER:
                continue

            community = int(SYLLABLE_TO_CLUSTER[syllable])

            metadata_rows.append(
                {
                    "name": rec_name,
                    "group": group,
                    "frame_index": frame_idx,
                    "syllable": syllable,
                    "community": community,
                    "cluster_label": CLUSTER_LABEL_MAP.get(
                        community,
                        f"C{community}",
                    ),
                    "cluster_name": CLUSTER_NAME_MAP.get(
                        community,
                        f"Cluster {community}",
                    ),
                    "latent_key": latent_key,
                }
            )

            latent_rows.append(latent[frame_idx])

    frame_df = pd.DataFrame(metadata_rows)

    if len(frame_df) == 0:
        print("\nSkipped examples:")
        print(skipped[:20])
        raise ValueError(
            "No frame-level latent rows were created. "
            "Most likely group names do not contain WT/HD, "
            "or latent_state is missing."
        )

    X_all = np.vstack(latent_rows)

    return frame_df, X_all, skipped


# ============================================================
# 6. Downsample and embed
# ============================================================

def select_target_clusters(frame_df, X_all):
    """Keep frames belonging to target clusters."""
    target_mask = frame_df["community"].isin(TARGET_CLUSTERS).values

    target_df = frame_df.loc[target_mask].copy().reset_index(drop=True)
    X_target = X_all[target_mask]

    if len(target_df) == 0:
        raise ValueError("No frames belong to target clusters.")

    return target_df, X_target


def balanced_downsample(target_df, X_target):
    """Downsample WT and HD to a balanced maximum number of points."""
    rng = np.random.default_rng(RANDOM_SEED)

    keep_indices = []

    for group in ["WT", "HD"]:
        idx = np.where(target_df["group"].values == group)[0]

        if MAX_POINTS_PER_GROUP is not None:
            max_n = int(MAX_POINTS_PER_GROUP)

            if len(idx) > max_n:
                idx = rng.choice(idx, size=max_n, replace=False)

        keep_indices.extend(idx.tolist())

    keep_indices = np.array(keep_indices)

    plot_df = target_df.iloc[keep_indices].copy().reset_index(drop=True)
    X_plot = X_target[keep_indices]

    return plot_df, X_plot


def compute_embedding(X_plot):
    """Compute UMAP embedding from latent_state."""
    X_plot = np.nan_to_num(
        X_plot,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    X_scaled = StandardScaler().fit_transform(X_plot)

    n_pca_use = min(
        N_PCA,
        X_scaled.shape[0] - 1,
        X_scaled.shape[1],
    )

    if n_pca_use >= 2 and X_scaled.shape[1] > n_pca_use:
        pca = PCA(
            n_components=n_pca_use,
            random_state=RANDOM_SEED,
        )

        X_embed_input = pca.fit_transform(X_scaled)

        print("\nPCA before UMAP:", X_embed_input.shape)
        print(
            "Explained variance ratio sum:",
            np.sum(pca.explained_variance_ratio_),
        )

    else:
        X_embed_input = X_scaled
        print(
            "\nPCA skipped; using scaled latent_state directly:",
            X_embed_input.shape,
        )

    if HAS_UMAP:
        reducer = umap.UMAP(
            n_neighbors=N_NEIGHBORS,
            min_dist=MIN_DIST,
            n_components=2,
            metric="euclidean",
            random_state=RANDOM_SEED,
        )

        embedding = reducer.fit_transform(X_embed_input)
        method_name = "UMAP"

    else:
        reducer = PCA(
            n_components=2,
            random_state=RANDOM_SEED,
        )

        embedding = reducer.fit_transform(X_embed_input)
        method_name = "PCA"

    return embedding, method_name


# ============================================================
# 7. Quick preview plots
# ============================================================

def plot_combined_overlap(plot_df, method_name):
    """Plot combined WT/HD overlap."""
    fig, ax = plt.subplots(figsize=(4.4, 4.5))

    wt_df = plot_df[plot_df["group"] == "WT"].copy()
    hd_df = plot_df[plot_df["group"] == "HD"].copy()

    ax.scatter(
        wt_df["UMAP1"],
        wt_df["UMAP2"],
        s=POINT_SIZE,
        c=WT_COLOR,
        alpha=POINT_ALPHA,
        linewidths=0,
        label="WT",
        rasterized=True,
    )

    ax.scatter(
        hd_df["UMAP1"],
        hd_df["UMAP2"],
        s=POINT_SIZE,
        c=HD_COLOR,
        alpha=POINT_ALPHA,
        linewidths=0,
        label="HD",
        rasterized=True,
    )

    ax.set_xlabel("UMAP Dim 1", fontsize=12)
    ax.set_ylabel("UMAP Dim 2", fontsize=12)

    ax.set_title(
        "Community overlap\nC3/C4/C5/C8",
        fontsize=13,
        pad=8,
    )

    ax.set_xticks([])
    ax.set_yticks([])

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)

    ax.legend(
        frameon=False,
        loc="lower right",
        fontsize=10,
        markerscale=4,
        handletextpad=0.3,
        borderpad=0.2,
        labelspacing=0.25,
    )

    ax.set_aspect("equal", adjustable="box")

    plt.tight_layout()

    save_figure(
        fig=fig,
        out_dir=OUT_DIR,
        prefix=f"Fig3B_C3_C4_C5_C8_{method_name}_community_overlap",
        dpi=DPI,
    )

    plt.show()


def plot_per_cluster_overlap(plot_df, method_name):
    """Plot WT/HD overlap separately for each target cluster."""
    fig, axes = plt.subplots(
        1,
        len(TARGET_CLUSTERS),
        figsize=(3.2 * len(TARGET_CLUSTERS), 3.2),
        sharex=True,
        sharey=True,
    )

    if len(TARGET_CLUSTERS) == 1:
        axes = [axes]

    for ax, community in zip(axes, TARGET_CLUSTERS):
        sub = plot_df[plot_df["community"] == community].copy()

        wt_sub = sub[sub["group"] == "WT"]
        hd_sub = sub[sub["group"] == "HD"]

        ax.scatter(
            wt_sub["UMAP1"],
            wt_sub["UMAP2"],
            s=POINT_SIZE,
            c=WT_COLOR,
            alpha=POINT_ALPHA,
            linewidths=0,
            label="WT",
            rasterized=True,
        )

        ax.scatter(
            hd_sub["UMAP1"],
            hd_sub["UMAP2"],
            s=POINT_SIZE,
            c=HD_COLOR,
            alpha=POINT_ALPHA,
            linewidths=0,
            label="HD",
            rasterized=True,
        )

        ax.set_title(
            f"C{community}\n{CLUSTER_NAME_MAP[community]}",
            fontsize=10,
        )

        ax.set_xticks([])
        ax.set_yticks([])

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.set_aspect("equal", adjustable="box")

    axes[0].set_ylabel("UMAP Dim 2", fontsize=11)

    for ax in axes:
        ax.set_xlabel("UMAP Dim 1", fontsize=11)

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        frameon=False,
        loc="center right",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=10,
        markerscale=4,
    )

    plt.tight_layout(rect=[0, 0, 0.95, 1])

    save_figure(
        fig=fig,
        out_dir=OUT_DIR,
        prefix=f"Fig3B_C3_C4_C5_C8_{method_name}_community_overlap_per_cluster",
        dpi=DPI,
    )

    plt.show()


# ============================================================
# 8. Main
# ============================================================

def main():
    print("==============================================")
    print("Figure 3B - Step 1: prepare UMAP from latent_state")
    print("==============================================")
    print(f"MODEL_DIR: {MODEL_DIR}")
    print(f"RESULTS_H5: {RESULTS_H5}")
    print(f"OUT_DIR: {OUT_DIR}")

    if not RESULTS_H5.exists():
        raise FileNotFoundError(
            f"Raw results.h5 is required to refit the embedding and is not included in this deposit: {RESULTS_H5}. "
            "To redraw the supplied embedding, run 02_plot.py. Raw refitting requires the original H5 from the authors."
        )

    inspect_h5(RESULTS_H5)

    results = load_results_h5(RESULTS_H5)

    print("\nLoaded recordings:", len(results))

    if len(results) == 0:
        raise ValueError(
            "No recordings were loaded from results.h5. "
            "Please check the H5 structure printed above."
        )

    first_key = list(results.keys())[0]

    print("\nFirst recording:", first_key)
    print("Keys:", list(results[first_key].keys()))

    for key, value in results[first_key].items():
        if hasattr(value, "shape"):
            print(key, value.shape, value.dtype)
        else:
            print(key, type(value))

    frame_df, X_all, skipped = build_frame_level_latent_table(results)

    print("\nFrame-level latent table:")
    print(frame_df.shape)

    print("\nLatent matrix:")
    print(X_all.shape)

    print("\nGroup counts:")
    print(frame_df["group"].value_counts())

    print("\nCommunity counts:")
    print(
        frame_df.groupby(["community", "cluster_name"])
        .size()
        .reset_index(name="n_frames")
    )

    print("\nLatent keys used:")
    print(frame_df["latent_key"].value_counts())

    if len(skipped) > 0:
        print("\nSkipped recordings:")
        for item in skipped[:20]:
            print(item)

    frame_meta_csv = OUT_DIR / "Fig3B_all_frame_metadata_from_results_h5.csv"
    frame_df.to_csv(frame_meta_csv, index=False)

    print("\nSaved frame metadata:")
    print(frame_meta_csv)

    target_df, X_target = select_target_clusters(frame_df, X_all)

    print("\nTarget cluster frame table:")
    print(target_df.shape)

    print("\nTarget group counts:")
    print(target_df["group"].value_counts())

    print("\nTarget community counts:")
    print(
        target_df.groupby(["community", "cluster_name", "group"])
        .size()
        .reset_index(name="n_frames")
    )

    plot_df, X_plot = balanced_downsample(
        target_df=target_df,
        X_target=X_target,
    )

    print("\nAfter downsampling:")
    print(plot_df.shape)

    print("\nDownsampled group counts:")
    print(plot_df["group"].value_counts())

    print("\nDownsampled community counts:")
    print(
        plot_df.groupby(["community", "cluster_name", "group"])
        .size()
        .reset_index(name="n_points")
    )

    embedding, method_name = compute_embedding(X_plot)

    plot_df["UMAP1"] = embedding[:, 0]
    plot_df["UMAP2"] = embedding[:, 1]

    plot_csv = OUT_DIR / "3B_010.csv"
    plot_df.to_csv(plot_csv, index=False)

    print("\nSaved UMAP plot dataframe:")
    print(plot_csv)

    plot_combined_overlap(
        plot_df=plot_df,
        method_name=method_name,
    )

    plot_per_cluster_overlap(
        plot_df=plot_df,
        method_name=method_name,
    )

    print("\nDone.")


if __name__ == "__main__":
    main()