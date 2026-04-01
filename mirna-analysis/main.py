"""
main.py — miRNA Sequence Analysis Pipeline
==========================================
Entry point for the miRNA data analysis project.

Usage
-----
    python main.py [--fasta PATH] [--output-dir PATH]

Defaults
--------
    --fasta      data/sample_mirna.fasta
    --output-dir outputs/
"""

import argparse
import sys
from pathlib import Path

from analysis import (
    compute_sequence_features,
    parse_fasta,
    plot_gc_content_boxplot,
    plot_length_distribution,
    plot_nucleotide_composition,
    save_processed_data,
    summarise_dataset,
)
from comparative import (
    build_conservation_table,
    build_presence_matrix,
    plot_conservation_overview,
    plot_species_heatmap,
    save_conservation_results,
    summarise_conservation,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="miRNA Sequence Data Analysis Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--fasta",
        type=Path,
        default=Path("data/sample_mirna.fasta"),
        help="Path to the input FASTA file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for saving results and figures.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    figures_dir = args.output_dir / "figures"

    print("\n" + "=" * 55)
    print("  miRNA Sequence Analysis Pipeline")
    print("=" * 55)

    # ── Step 1: Parse FASTA ───────────────────────────────────────────────────
    print("\n[Step 1] Parsing FASTA file …")
    df = parse_fasta(args.fasta)

    # ── Step 2: Compute features ──────────────────────────────────────────────
    print("\n[Step 2] Computing sequence features …")
    df = compute_sequence_features(df)

    # ── Step 3: EDA — summary statistics ─────────────────────────────────────
    print("\n[Step 3] Exploratory data analysis …")
    _ = summarise_dataset(df)

    # ── Step 4: Visualisations ────────────────────────────────────────────────
    print("[Step 4] Generating visualisations …")
    plot_length_distribution(df, figures_dir)
    plot_nucleotide_composition(df, figures_dir)
    plot_gc_content_boxplot(df, figures_dir)

    # ── Step 5: Save processed data ───────────────────────────────────────────
    print("\n[Step 5] Saving processed dataset …")
    save_processed_data(df, args.output_dir)

    # ── Step 6: Cross-species conservation ───────────────────────────────────
    print("\n[Step 6] Building cross-species conservation table …")
    conservation_df = build_conservation_table(df)
    summarise_conservation(conservation_df)

    # ── Step 7: Presence / absence matrix ────────────────────────────────────
    print("[Step 7] Building presence/absence matrix …")
    matrix = build_presence_matrix(conservation_df, min_species=1)

    # ── Step 8: Conservation visualisations ──────────────────────────────────
    print("\n[Step 8] Generating conservation visualisations …")
    plot_conservation_overview(conservation_df, figures_dir)
    plot_species_heatmap(matrix, figures_dir, top_n=40)

    # ── Step 9: Save conservation outputs ────────────────────────────────────
    print("\n[Step 9] Saving conservation results …")
    save_conservation_results(conservation_df, matrix, args.output_dir)

    print("\n" + "=" * 55)
    print("  ✓ Pipeline complete.")
    print(f"  Results saved to: {args.output_dir.resolve()}")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()
