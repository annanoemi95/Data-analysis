"""
miRNA Sequence Data Analysis Pipeline
======================================
This module provides a modular pipeline for analysing mature microRNA sequences
from miRBase-formatted FASTA files.

"""

import re
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

# Expected biological length range for mature miRNA sequences (nt)
MIRNA_MIN_LEN = 18
MIRNA_MAX_LEN = 25

# Nucleotides of interest (RNA uses U instead of T)
NUCLEOTIDES = ["A", "U", "C", "G"]

# Visual style
PALETTE = {"A": "#4C9BE8", "U": "#E07B54", "C": "#6BCB77", "G": "#FFD166"}
FIG_DPI = 150

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
plt.rcParams.update({"figure.dpi": FIG_DPI, "savefig.bbox": "tight"})


# ──────────────────────────────────────────────────────────────────────────────
# 1. FASTA Parsing
# ──────────────────────────────────────────────────────────────────────────────


def parse_fasta(filepath: str | Path) -> pd.DataFrame:
    """
    Parse a FASTA file and return a DataFrame with sequence IDs and sequences.

    Parameters
    ----------
    filepath : str or Path
        Path to the FASTA file.

    Returns
    -------
    pd.DataFrame
        Columns: ['sequence_id', 'description', 'sequence']

    Raises
    ------
    FileNotFoundError
        If the FASTA file does not exist.
    ValueError
        If no valid FASTA records are found.
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"FASTA file not found: {filepath}")

    records = []
    current_id = None
    current_desc = ""
    current_seq_parts: list[str] = []

    with filepath.open("r") as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()

            if not line:
                # Skip blank lines
                continue

            if line.startswith(">"):
                # Save the previous record before starting a new one
                if current_id is not None:
                    records.append(
                        {
                            "sequence_id": current_id,
                            "description": current_desc,
                            "sequence": "".join(current_seq_parts).upper(),
                        }
                    )

                # Parse the header: first token is the ID, rest is description
                header_tokens = line[1:].split(maxsplit=1)
                current_id = header_tokens[0] if header_tokens else f"unnamed_{line_num}"
                current_desc = header_tokens[1] if len(header_tokens) > 1 else ""
                current_seq_parts = []

            else:
                # Accumulate sequence lines
                if current_id is None:
                    warnings.warn(
                        f"Line {line_num}: sequence data found before any header – skipping.",
                        stacklevel=2,
                    )
                    continue
                current_seq_parts.append(line)

    # Don't forget the last record
    if current_id is not None:
        records.append(
            {
                "sequence_id": current_id,
                "description": current_desc,
                "sequence": "".join(current_seq_parts).upper(),
            }
        )

    if not records:
        raise ValueError(f"No valid FASTA records found in: {filepath}")

    df = pd.DataFrame(records)
    print(f"[parse_fasta] Loaded {len(df):,} records from '{filepath.name}'.")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# 2. Data Processing
# ──────────────────────────────────────────────────────────────────────────────


def compute_sequence_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Enrich the DataFrame with sequence-derived features.

    Added columns
    -------------
    length          : int    sequence length in nucleotides
    A, U, C, G      : int    raw nucleotide counts
    pct_A … pct_G   : float  nucleotide percentages (0-100)
    gc_content      : float  GC content percentage
    is_valid_length : bool   True if length is within typical miRNA range
    anomaly_flag    : bool   True if the sequence is outside the expected range
    invalid_chars   : str    any non-AUCG characters detected

    Parameters
    ----------
    df : pd.DataFrame
        Output of ``parse_fasta``.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with additional feature columns.
    """
    df = df.copy()

    # ── Basic length ──────────────────────────────────────────────────────────
    df["length"] = df["sequence"].str.len()

    # ── Handle empty / malformed sequences ───────────────────────────────────
    empty_mask = df["length"] == 0
    if empty_mask.any():
        warnings.warn(
            f"{empty_mask.sum()} empty sequence(s) detected – they will be retained "
            "but excluded from nucleotide calculations.",
            stacklevel=2,
        )

    # ── Detect unexpected characters ─────────────────────────────────────────
    valid_bases = set("AUCGT")  # include T; some FASTA files use DNA alphabet
    df["invalid_chars"] = df["sequence"].apply(
        lambda seq: "".join(sorted({c for c in seq if c not in valid_bases})) or ""
    )
    bad_chars = df[df["invalid_chars"] != ""]
    if not bad_chars.empty:
        warnings.warn(
            f"{len(bad_chars)} sequence(s) contain unexpected characters: "
            + ", ".join(bad_chars["invalid_chars"].unique()),
            stacklevel=2,
        )

    # ── Nucleotide counts ─────────────────────────────────────────────────────
    for nuc in NUCLEOTIDES:
        df[nuc] = df["sequence"].str.count(nuc)

    # ── Nucleotide percentages (safe division) ────────────────────────────────
    total_counted = df[NUCLEOTIDES].sum(axis=1)
    for nuc in NUCLEOTIDES:
        df[f"pct_{nuc}"] = np.where(
            total_counted > 0, df[nuc] / total_counted * 100, np.nan
        )

    # ── GC content ────────────────────────────────────────────────────────────
    df["gc_content"] = np.where(
        total_counted > 0,
        (df["G"] + df["C"]) / total_counted * 100,
        np.nan,
    )

    # ── Biological validity flags ─────────────────────────────────────────────
    df["is_valid_length"] = df["length"].between(MIRNA_MIN_LEN, MIRNA_MAX_LEN)
    df["anomaly_flag"] = ~df["is_valid_length"]

    n_anomalies = df["anomaly_flag"].sum()
    if n_anomalies:
        print(
            f"[compute_sequence_features] ⚠  {n_anomalies} anomalous sequence(s) "
            f"detected (expected length: {MIRNA_MIN_LEN}–{MIRNA_MAX_LEN} nt)."
        )

    return df


# ──────────────────────────────────────────────────────────────────────────────
# 3. Exploratory Data Analysis
# ──────────────────────────────────────────────────────────────────────────────


def summarise_dataset(df: pd.DataFrame) -> dict:
    """
    Compute and print summary statistics for the processed miRNA dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Processed DataFrame from ``compute_sequence_features``.

    Returns
    -------
    dict
        Key statistics dictionary (also printed to stdout).
    """
    valid = df[~df["anomaly_flag"]]

    stats = {
        "total_sequences": len(df),
        "valid_length_sequences": len(valid),
        "anomalous_sequences": df["anomaly_flag"].sum(),
        "length_mean": df["length"].mean(),
        "length_median": df["length"].median(),
        "length_min": df["length"].min(),
        "length_max": df["length"].max(),
        "length_std": df["length"].std(),
        "gc_mean": df["gc_content"].mean(),
        "avg_pct_A": df["pct_A"].mean(),
        "avg_pct_U": df["pct_U"].mean(),
        "avg_pct_C": df["pct_C"].mean(),
        "avg_pct_G": df["pct_G"].mean(),
    }

    separator = "─" * 55
    print(f"\n{separator}")
    print("  miRNA Sequence Dataset — Summary Statistics")
    print(separator)
    print(f"  Total sequences        : {stats['total_sequences']:>6,}")
    print(f"  Within miRNA range     : {stats['valid_length_sequences']:>6,}  ({MIRNA_MIN_LEN}–{MIRNA_MAX_LEN} nt)")
    print(f"  Anomalous sequences    : {stats['anomalous_sequences']:>6,}")
    print(separator)
    print(f"  Length  mean           : {stats['length_mean']:>6.1f} nt")
    print(f"  Length  median         : {stats['length_median']:>6.1f} nt")
    print(f"  Length  min / max      : {stats['length_min']:>4} / {stats['length_max']:>4} nt")
    print(f"  Length  std dev        : {stats['length_std']:>6.2f} nt")
    print(separator)
    print(f"  Mean GC content        : {stats['gc_mean']:>5.1f} %")
    print(f"  Avg nucleotide %  A    : {stats['avg_pct_A']:>5.1f} %")
    print(f"  Avg nucleotide %  U    : {stats['avg_pct_U']:>5.1f} %")
    print(f"  Avg nucleotide %  C    : {stats['avg_pct_C']:>5.1f} %")
    print(f"  Avg nucleotide %  G    : {stats['avg_pct_G']:>5.1f} %")
    print(separator + "\n")

    # ── Anomaly details ───────────────────────────────────────────────────────
    anomalies = df[df["anomaly_flag"]]
    if not anomalies.empty:
        print("  Anomalous sequences (outside expected miRNA length range):")
        for _, row in anomalies.iterrows():
            print(f"    • {row['sequence_id']}  →  {row['length']} nt")
        print()

    return stats


# ──────────────────────────────────────────────────────────────────────────────
# 4. Visualisation
# ──────────────────────────────────────────────────────────────────────────────


def plot_length_distribution(df: pd.DataFrame, output_dir: str | Path) -> Path:
    """
    Save a histogram of sequence length distribution with miRNA range annotation.

    Parameters
    ----------
    df : pd.DataFrame
    output_dir : str or Path

    Returns
    -------
    Path to the saved figure.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "length_distribution.png"

    fig, ax = plt.subplots(figsize=(9, 5))

    # Separate valid and anomalous lengths for colour-coding
    valid_lengths = df.loc[~df["anomaly_flag"], "length"]
    anom_lengths = df.loc[df["anomaly_flag"], "length"]

    all_lengths = df["length"]
    bins = range(int(all_lengths.min()), int(all_lengths.max()) + 2)

    ax.hist(valid_lengths, bins=bins, color="#4C9BE8", alpha=0.85,
            label="Within miRNA range", edgecolor="white", linewidth=0.6)
    if not anom_lengths.empty:
        ax.hist(anom_lengths, bins=bins, color="#E07B54", alpha=0.85,
                label="Anomalous length", edgecolor="white", linewidth=0.6)

    # Shade the expected miRNA length zone
    ax.axvspan(MIRNA_MIN_LEN, MIRNA_MAX_LEN, alpha=0.08, color="#4C9BE8",
               label=f"Expected range ({MIRNA_MIN_LEN}–{MIRNA_MAX_LEN} nt)")

    ax.set_xlabel("Sequence Length (nt)", fontsize=12)
    ax.set_ylabel("Number of Sequences", fontsize=12)
    ax.set_title("Distribution of Mature miRNA Sequence Lengths", fontsize=14, fontweight="bold")
    ax.xaxis.set_major_locator(mticker.MultipleLocator(1))
    ax.legend(frameon=True, framealpha=0.9)

    # Annotate mean
    mean_len = df["length"].mean()
    ax.axvline(mean_len, color="#333333", linestyle="--", linewidth=1.2,
               label=f"Mean = {mean_len:.1f} nt")
    ax.legend(frameon=True, framealpha=0.9)

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[plot] Saved → {out_path}")
    return out_path


def plot_nucleotide_composition(df: pd.DataFrame, output_dir: str | Path) -> Path:
    """
    Save a grouped bar chart of mean nucleotide composition across all sequences.

    Parameters
    ----------
    df : pd.DataFrame
    output_dir : str or Path

    Returns
    -------
    Path to the saved figure.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "nucleotide_composition.png"

    # Compute mean percentage for each nucleotide
    mean_pct = {nuc: df[f"pct_{nuc}"].mean() for nuc in NUCLEOTIDES}
    colors = [PALETTE[nuc] for nuc in NUCLEOTIDES]

    fig, ax = plt.subplots(figsize=(7, 5))

    bars = ax.bar(NUCLEOTIDES, mean_pct.values(), color=colors,
                  edgecolor="white", linewidth=0.8, width=0.55)

    # Annotate bars with percentage values
    for bar, (nuc, val) in zip(bars, mean_pct.items()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{val:.1f}%",
            ha="center", va="bottom", fontsize=11, fontweight="bold",
        )

    ax.set_xlabel("Nucleotide", fontsize=12)
    ax.set_ylabel("Mean Frequency (%)", fontsize=12)
    ax.set_title("Average Nucleotide Composition of Mature miRNAs", fontsize=14, fontweight="bold")
    ax.set_ylim(0, max(mean_pct.values()) * 1.2)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[plot] Saved → {out_path}")
    return out_path


def plot_gc_content_boxplot(df: pd.DataFrame, output_dir: str | Path) -> Path:
    """
    Save a box-and-strip plot of GC content to visualise spread and outliers.

    Parameters
    ----------
    df : pd.DataFrame
    output_dir : str or Path

    Returns
    -------
    Path to the saved figure.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "gc_content_distribution.png"

    valid = df[~df["anomaly_flag"]].copy()

    fig, ax = plt.subplots(figsize=(6, 5))

    ax.boxplot(
        valid["gc_content"].dropna(),
        vert=True,
        patch_artist=True,
        boxprops=dict(facecolor="#6BCB77", alpha=0.6),
        medianprops=dict(color="#1a1a2e", linewidth=2),
        whiskerprops=dict(color="#555"),
        capprops=dict(color="#555"),
        flierprops=dict(marker="o", color="#E07B54", markersize=6, alpha=0.7),
        widths=0.4,
    )
    # Overlay individual points
    jitter = np.random.default_rng(42).uniform(-0.08, 0.08, size=len(valid))
    ax.scatter(
        1 + jitter,
        valid["gc_content"].dropna(),
        color="#4C9BE8", alpha=0.6, s=40, zorder=3,
    )

    ax.set_xticks([1])
    ax.set_xticklabels(["miRNA sequences"])
    ax.set_ylabel("GC Content (%)", fontsize=12)
    ax.set_title("GC Content Distribution\n(canonical-length miRNAs only)", fontsize=13, fontweight="bold")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[plot] Saved → {out_path}")
    return out_path


# ──────────────────────────────────────────────────────────────────────────────
# 5. Output
# ──────────────────────────────────────────────────────────────────────────────


def save_processed_data(df: pd.DataFrame, output_dir: str | Path) -> Path:
    """
    Save the fully processed DataFrame to a CSV file.

    Parameters
    ----------
    df : pd.DataFrame
    output_dir : str or Path

    Returns
    -------
    Path to the saved CSV.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "mirna_analysis.csv"

    df.to_csv(out_path, index=False)
    print(f"[save] Processed dataset saved → {out_path}  ({len(df):,} rows)")
    return out_path
