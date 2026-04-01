"""
comparative.py — Cross-Species miRNA Conservation Analysis
===========================================================
Compares human (hsa) mature miRNA sequences against all other species in miRBase.
A match is defined by EXACT sequence identity — the biologically standard criterion
for miRNA conservation across species.

Output
------
- mirna_conservation.csv   : one row per human miRNA with species conservation info
- mirna_presence_matrix.csv: binary presence/absence matrix (human miRNAs × species)
- conservation_summary.png : visualisation of the most conserved human miRNAs
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

# Known species prefix → full name mapping (most common miRBase organisms)
SPECIES_NAMES: dict[str, str] = {
    "hsa": "Homo sapiens",
    "mmu": "Mus musculus",
    "rno": "Rattus norvegicus",
    "cel": "Caenorhabditis elegans",
    "dme": "Drosophila melanogaster",
    "dre": "Danio rerio",
    "gga": "Gallus gallus",
    "bta": "Bos taurus",
    "ssc": "Sus scrofa",
    "ptr": "Pan troglodytes",
    "mml": "Macaca mulatta",
    "osa": "Oryza sativa",
    "ath": "Arabidopsis thaliana",
    "xtr": "Xenopus tropicalis",
    "oar": "Ovis aries",
    "eca": "Equus caballus",
    "cfa": "Canis lupus familiaris",
    "fru": "Takifugu rubripes",
    "aga": "Anopheles gambiae",
    "cin": "Ciona intestinalis",
}


# ──────────────────────────────────────────────────────────────────────────────
# Helper utilities
# ──────────────────────────────────────────────────────────────────────────────


def _extract_species_prefix(sequence_id: str) -> str:
    """Return the species prefix (e.g. 'hsa' from 'hsa-miR-21-5p')."""
    return sequence_id.split("-")[0]


def _species_label(prefix: str) -> str:
    """Return a human-readable label for a species prefix."""
    return SPECIES_NAMES.get(prefix, prefix)


# ──────────────────────────────────────────────────────────────────────────────
# Core comparison function
# ──────────────────────────────────────────────────────────────────────────────


def build_conservation_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each human miRNA, find every other species that carries an identical
    mature sequence.

    Parameters
    ----------
    df : pd.DataFrame
        Full parsed + feature-enriched DataFrame from analysis.py.
        Must contain columns: ['sequence_id', 'sequence'].

    Returns
    -------
    pd.DataFrame
        One row per human miRNA with columns:
          sequence_id     – human miRNA identifier (e.g. hsa-miR-21-5p)
          sequence        – nucleotide sequence
          length          – sequence length (nt)
          num_species     – number of other species sharing this exact sequence
          conserved_in    – comma-separated list of species prefixes
          conserved_in_full – comma-separated full species names
          conserved_ids   – comma-separated matching miRNA IDs in other species
          is_human_specific – True if found only in humans
    """
    # ── Tag every sequence with its species prefix ────────────────────────────
    df = df.copy()
    df["species"] = df["sequence_id"].apply(_extract_species_prefix)

    human_df = df[df["species"] == "hsa"].copy()
    other_df = df[df["species"] != "hsa"].copy()

    if human_df.empty:
        raise ValueError(
            "No human (hsa) sequences found. "
            "Check that the FASTA file contains miRBase human entries."
        )

    print(f"[comparative] Human sequences   : {len(human_df):,}")
    print(f"[comparative] Other-species seqs: {len(other_df):,}")
    print(
        f"[comparative] Other species count: "
        f"{other_df['species'].nunique():,}"
    )

    # ── Build a lookup: sequence → list of matching non-human records ─────────
    # Group by exact sequence; collect all non-human IDs and species prefixes
    seq_lookup = (
        other_df.groupby("sequence", sort=False)
        .agg(
            _matching_ids=("sequence_id", list),
            _matching_species=("species", list),
        )
        .reset_index()
    )

    # ── Merge human sequences with lookup ─────────────────────────────────────
    result = human_df[["sequence_id", "sequence", "length"]].merge(
        seq_lookup, on="sequence", how="left"
    )

    # ── Post-process list columns ─────────────────────────────────────────────
    def _unique_sorted(lst) -> list:
        if not isinstance(lst, list):
            return []
        return sorted(set(lst))

    result["_matching_species"] = result["_matching_species"].apply(_unique_sorted)
    result["_matching_ids"] = result["_matching_ids"].apply(
        lambda x: sorted(set(x)) if isinstance(x, list) else []
    )

    # ── Derived columns ───────────────────────────────────────────────────────
    result["num_species"] = result["_matching_species"].apply(len)
    result["conserved_in"] = result["_matching_species"].apply(
        lambda sp: ", ".join(sp) if sp else ""
    )
    result["conserved_in_full"] = result["_matching_species"].apply(
        lambda sp: ", ".join(_species_label(s) for s in sp) if sp else ""
    )
    result["conserved_ids"] = result["_matching_ids"].apply(
        lambda ids: ", ".join(ids) if ids else ""
    )
    result["is_human_specific"] = result["num_species"] == 0

    # ── Drop internal working columns ─────────────────────────────────────────
    result = result.drop(columns=["_matching_species", "_matching_ids"])
    result = result.sort_values("num_species", ascending=False).reset_index(drop=True)

    n_conserved = (result["num_species"] > 0).sum()
    n_specific = result["is_human_specific"].sum()
    print(
        f"[comparative] Conserved in ≥1 other species: {n_conserved:,} "
        f"/ {len(result):,} human miRNAs"
    )
    print(f"[comparative] Human-specific miRNAs        : {n_specific:,}")

    return result


# ──────────────────────────────────────────────────────────────────────────────
# Presence / absence matrix
# ──────────────────────────────────────────────────────────────────────────────


def build_presence_matrix(df: pd.DataFrame, min_species: int = 1) -> pd.DataFrame:
    """
    Build a binary presence/absence matrix:
      rows    = human miRNA IDs (filtered to those conserved in ≥ min_species)
      columns = non-human species prefixes
      values  = 1 (present) / 0 (absent)

    Parameters
    ----------
    df : pd.DataFrame
        Output of ``build_conservation_table``.
    min_species : int
        Only include human miRNAs conserved in at least this many species.

    Returns
    -------
    pd.DataFrame
        Binary matrix.
    """
    df_filtered = df[df["num_species"] >= min_species].copy()

    if df_filtered.empty:
        warnings.warn("No conserved miRNAs meet the threshold for the presence matrix.")
        return pd.DataFrame()

    # Explode conserved_in (comma-separated species) into rows
    exploded = df_filtered[["sequence_id", "conserved_in"]].copy()
    exploded = exploded[exploded["conserved_in"] != ""]
    exploded["species_list"] = exploded["conserved_in"].str.split(", ")
    exploded = exploded.explode("species_list")

    # Pivot to wide binary matrix
    matrix = (
        exploded.assign(present=1)
        .pivot_table(
            index="sequence_id",
            columns="species_list",
            values="present",
            aggfunc="max",
            fill_value=0,
        )
        .rename_axis(None, axis=1)
        .rename_axis("human_mirna_id", axis=0)
    )

    return matrix


# ──────────────────────────────────────────────────────────────────────────────
# Summary printing
# ──────────────────────────────────────────────────────────────────────────────


def summarise_conservation(df: pd.DataFrame) -> None:
    """Print a concise conservation summary to stdout."""
    separator = "─" * 60
    print(f"\n{separator}")
    print("  Cross-Species miRNA Conservation Summary")
    print(separator)
    print(f"  Total human miRNAs analysed  : {len(df):,}")
    print(f"  Conserved in ≥1 other species: {(df['num_species'] > 0).sum():,}")
    print(f"  Human-specific               : {df['is_human_specific'].sum():,}")
    print(f"  Max species sharing a sequence: {df['num_species'].max()}")
    print(f"  Mean species per miRNA       : {df['num_species'].mean():.1f}")
    print(separator)

    # Top 10 most conserved
    top = df[df["num_species"] > 0].head(10)
    print("\n  Top 10 most conserved human miRNAs:")
    for _, row in top.iterrows():
        species_preview = row["conserved_in"][:60] + ("…" if len(row["conserved_in"]) > 60 else "")
        print(f"    {row['sequence_id']:<30} {row['num_species']:>4} species  |  {species_preview}")
    print(separator + "\n")


# ──────────────────────────────────────────────────────────────────────────────
# Visualisation
# ──────────────────────────────────────────────────────────────────────────────


def plot_conservation_overview(df: pd.DataFrame, output_dir: str | Path) -> Path:
    """
    Save a figure with two panels:
      (a) Distribution of conservation breadth (how many species share each human miRNA)
      (b) Top 20 most conserved human miRNAs (bar chart)

    Parameters
    ----------
    df : pd.DataFrame
        Output of ``build_conservation_table``.
    output_dir : str or Path

    Returns
    -------
    Path to the saved figure.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "conservation_overview.png"

    sns.set_theme(style="whitegrid", font_scale=1.05)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # ── Panel A: distribution of conservation breadth ────────────────────────
    ax = axes[0]
    counts = df["num_species"].value_counts().sort_index()

    ax.bar(counts.index, counts.values, color="#4C9BE8", edgecolor="white",
           linewidth=0.6, alpha=0.88)
    ax.set_xlabel("Number of Other Species Sharing Identical Sequence", fontsize=11)
    ax.set_ylabel("Number of Human miRNAs", fontsize=11)
    ax.set_title("Conservation Breadth\nof Human miRNAs", fontsize=13, fontweight="bold")
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    # Annotate human-specific bar
    if 0 in counts.index:
        ax.bar([0], [counts[0]], color="#E07B54", edgecolor="white",
               linewidth=0.6, alpha=0.88, label="Human-specific")
        ax.legend(frameon=True)

    # ── Panel B: top 20 most conserved human miRNAs ──────────────────────────
    ax2 = axes[1]
    top20 = df[df["num_species"] > 0].head(20).copy()
    # Shorten ID for display
    top20["label"] = top20["sequence_id"].str.replace("hsa-", "", regex=False)

    colors = plt.cm.YlOrRd(np.linspace(0.35, 0.9, len(top20)))[::-1]
    bars = ax2.barh(top20["label"][::-1], top20["num_species"][::-1],
                    color=colors[::-1], edgecolor="white", linewidth=0.5)

    ax2.set_xlabel("Number of Species with Identical Sequence", fontsize=11)
    ax2.set_title("Top 20 Most Conserved\nHuman miRNAs", fontsize=13, fontweight="bold")
    ax2.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    # Annotate bars
    for bar, val in zip(bars, top20["num_species"][::-1]):
        ax2.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height() / 2,
                 str(val), va="center", fontsize=8.5)

    plt.tight_layout(pad=2.0)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved → {out_path}")
    return out_path


def plot_species_heatmap(matrix: pd.DataFrame, output_dir: str | Path,
                         top_n: int = 40) -> Path:
    """
    Save a presence/absence heatmap for the top N most conserved human miRNAs
    vs. the top species (by number of conserved human miRNAs).

    Parameters
    ----------
    matrix : pd.DataFrame
        Output of ``build_presence_matrix``.
    output_dir : str or Path
    top_n : int
        Show only the top N human miRNAs (by total conserved species count).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "conservation_heatmap.png"

    if matrix.empty:
        print("[plot] Skipping heatmap — no data.")
        return out_path

    # Select top_n rows (most conserved human miRNAs)
    row_sums = matrix.sum(axis=1).sort_values(ascending=False)
    top_rows = row_sums.head(top_n).index
    sub = matrix.loc[top_rows]

    # Select top 30 columns (species with most conserved miRNAs)
    col_sums = sub.sum(axis=0).sort_values(ascending=False)
    top_cols = col_sums.head(30).index
    sub = sub[top_cols]

    # Replace prefix codes with full names where available
    sub.columns = [_species_label(c) for c in sub.columns]
    sub.index = [i.replace("hsa-", "") for i in sub.index]

    fig_h = max(8, len(sub) * 0.28)
    fig_w = max(10, len(sub.columns) * 0.38)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    sns.heatmap(
        sub,
        ax=ax,
        cmap=sns.color_palette(["#f0f4f8", "#4C9BE8"], as_cmap=True),
        linewidths=0.3,
        linecolor="#dddddd",
        cbar_kws={"shrink": 0.4, "label": "Sequence present"},
        xticklabels=True,
        yticklabels=True,
    )
    ax.set_title(
        f"Conservation Heatmap — Top {top_n} Human miRNAs × Top Species",
        fontsize=13, fontweight="bold", pad=14,
    )
    ax.set_xlabel("")
    ax.set_ylabel("Human miRNA", fontsize=10)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=7.5)
    plt.tight_layout()

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved → {out_path}")
    return out_path


# ──────────────────────────────────────────────────────────────────────────────
# Save outputs
# ──────────────────────────────────────────────────────────────────────────────


def save_conservation_results(
    conservation_df: pd.DataFrame,
    matrix: pd.DataFrame,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """
    Save conservation table and presence/absence matrix as CSV files.

    Returns
    -------
    (path_to_conservation_csv, path_to_matrix_csv)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cons_path = output_dir / "mirna_conservation.csv"
    conservation_df.to_csv(cons_path, index=False)
    print(f"[save] Conservation table → {cons_path}  ({len(conservation_df):,} rows)")

    matrix_path = output_dir / "mirna_presence_matrix.csv"
    if not matrix.empty:
        matrix.to_csv(matrix_path)
        print(f"[save] Presence matrix    → {matrix_path}  ({matrix.shape[0]} miRNAs × {matrix.shape[1]} species)")
    else:
        print("[save] Presence matrix skipped (no conserved sequences found).")

    return cons_path, matrix_path
