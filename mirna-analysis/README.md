# miRNA Sequence Analysis Pipeline

> A data analysis portfolio project exploring mature microRNA sequences from miRBase.
> Emphasis on data processing, exploratory analysis, and reproducible reporting.

---

## Project Overview

MicroRNAs (miRNAs) are a class of short, non-coding RNA molecules (~18–25 nucleotides) that play critical roles in the post-transcriptional regulation of gene expression. Subtle changes in their sequence or abundance are associated with cancer, neurological diseases, and developmental disorders.

This project implements a **clean, reproducible data analysis pipeline** that:

1. Parses a miRBase-formatted FASTA file
2. Computes sequence-derived features (length, nucleotide composition, GC content)
3. Flags biologically anomalous sequences (outliers outside the 18–25 nt range)
4. Produces publication-ready visualisations
5. Exports a structured CSV for downstream analysis
6. **Compares every human miRNA against all other species** by exact sequence identity, producing a conservation table and a presence/absence matrix across 270+ species

---

## Technologies

| Library | Purpose |
|---------|---------|
| `pandas` | Structured data handling and feature engineering |
| `numpy` | Vectorised numerical operations |
| `matplotlib` | Core visualisation engine |
| `seaborn` | Statistical plot theming |

Python ≥ 3.10 is required.

---

## Project Structure

```
mirna-analysis/
├── main.py                       # Pipeline entry point (CLI)
├── analysis.py                   # Sequence parsing, EDA, and visualisations
├── comparative.py                # Cross-species conservation analysis
├── requirements.txt              # Python dependencies
├── data/
│   └── sample_mirna.fasta        # Sample miRNA dataset (miRBase format)
└── outputs/
    ├── mirna_analysis.csv        # Processed sequence dataset
    ├── mirna_conservation.csv    # Human miRNAs with per-species conservation info
    ├── mirna_presence_matrix.csv # Binary matrix: human miRNAs × species
    └── figures/
        ├── length_distribution.png
        ├── nucleotide_composition.png
        ├── gc_content_distribution.png
        ├── conservation_overview.png
        └── conservation_heatmap.png
```

---

## Workflow

```
FASTA file
    │
    ▼
parse_fasta()               →  DataFrame [sequence_id, description, sequence]
    │
    ▼
compute_sequence_features()  →  + length, A/U/C/G counts & %, GC content,
    │                              is_valid_length, anomaly_flag
    ▼
summarise_dataset()          →  Printed EDA summary (mean, min, max, anomalies …)
    │
    ▼
EDA Visualisations           →  3 figures saved to outputs/figures/
    │
    ▼
save_processed_data()        →  outputs/mirna_analysis.csv
    │
    ▼
build_conservation_table()   →  For each human miRNA: which species share the
    │                              exact same sequence? → mirna_conservation.csv
    ▼
build_presence_matrix()      →  Binary matrix (870 miRNAs × 117 species)
    │                              → mirna_presence_matrix.csv
    ▼
Conservation Visualisations  →  conservation_overview.png
                                 conservation_heatmap.png
```

---

## Getting Started

### 1. Clone / download the project

```bash
git clone <repo-url>
cd mirna-analysis
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the pipeline

```bash
# Using the included sample FASTA:
python main.py

# Using your own miRBase FASTA file:
python main.py --fasta path/to/your_mirnas.fasta --output-dir my_results/
```

### 4. Use a real miRBase dataset (optional)

Download `mature.fa.gz` from [miRBase](https://mirbase.org/download/):

```bash
wget https://mirbase.org/download/mature.fa.gz
gunzip mature.fa.gz
python main.py --fasta mature.fa
```

---

## Example Output

### Console summary

```
═══════════════════════════════════════════════════════
  miRNA Sequence Dataset — Summary Statistics
───────────────────────────────────────────────────────
  Total sequences        :     30
  Within miRNA range     :     29  (18–25 nt)
  Anomalous sequences    :      1
───────────────────────────────────────────────────────
  Length  mean           :   22.3 nt
  Length  median         :   22.0 nt
  Length  min / max      :   21 /   64 nt
  Length  std dev        :   7.42 nt
───────────────────────────────────────────────────────
  Mean GC content        :  45.2 %
  Avg nucleotide %  A    :  19.8 %
  Avg nucleotide %  U    :  30.1 %
  Avg nucleotide %  C    :  21.4 %
  Avg nucleotide %  G    :  28.7 %
───────────────────────────────────────────────────────

  Anomalous sequences (outside expected miRNA length range):
    • hsa-miR-TOOLONG  →  64 nt
```

### Key biological insights (EDA)

- **Mean length ~22 nt** — consistent with known mature miRNA biology.
- **High U content (~30%)** — characteristic of RNA molecules; reflects the uracil substitution for thymine.
- **GC content ~45%** — within the typical range for functional miRNAs; GC-rich miRNAs tend to have more stable secondary structures.
- **Anomaly detection** — sequences outside 18–25 nt are automatically flagged (e.g. precursor miRNAs accidentally included, or data quality issues).

### Cross-species conservation (on full miRBase `mature.fa`)

```
  Total human miRNAs analysed   : 2,656
  Conserved in ≥1 other species : 870  (33%)
  Human-specific                : 1,786 (67%)
  Other species in dataset      : 270
  Most conserved miRNA          : hsa-miR-125b-5p  →  81 species
```

Top conserved human miRNAs:

| Human miRNA | # Species | Note |
|---|---|---|
| `hsa-miR-125b-5p` | 81 | Ancient, deeply conserved across metazoans |
| `hsa-miR-9-5p` | 68 | Highly conserved neuronal miRNA |
| `hsa-let-7a-5p` | 62 | let-7 is one of the most ancestral miRNA families |
| `hsa-miR-100-5p` | 56 | Conserved across vertebrates and invertebrates |
| `hsa-miR-26a-5p` | 50 | Involved in cell cycle regulation |

---

## Visualisations

### Sequence EDA

| Figure | Description |
|--------|-------------|
| `length_distribution.png` | Histogram of sequence lengths with expected range highlighted |
| `nucleotide_composition.png` | Bar chart of mean A/U/C/G frequencies across all sequences |
| `gc_content_distribution.png` | Box-and-strip plot of GC content for canonical-length sequences |

### Cross-Species Conservation

| Figure | Description |
|--------|-------------|
| `conservation_overview.png` | (a) Distribution of conservation breadth across all human miRNAs; (b) Top 20 most conserved human miRNAs |
| `conservation_heatmap.png` | Presence/absence heatmap — top 40 human miRNAs × top 30 species |

---

## Module Reference

### `analysis.py` — Sequence EDA

| Function | Description |
|----------|-------------|
| `parse_fasta(filepath)` | Reads a FASTA file → `pd.DataFrame` |
| `compute_sequence_features(df)` | Adds length, nucleotide counts/%, GC content, anomaly flags |
| `summarise_dataset(df)` | Prints EDA statistics; returns summary `dict` |
| `plot_length_distribution(df, out)` | Saves length histogram PNG |
| `plot_nucleotide_composition(df, out)` | Saves nucleotide bar chart PNG |
| `plot_gc_content_boxplot(df, out)` | Saves GC content box plot PNG |
| `save_processed_data(df, out)` | Saves CSV to disk |

### `comparative.py` — Cross-Species Conservation

| Function | Description |
|----------|-------------|
| `build_conservation_table(df)` | For each human miRNA, finds all other species sharing an identical sequence → conservation CSV |
| `build_presence_matrix(df)` | Pivots the conservation table into a binary species × miRNA matrix |
| `summarise_conservation(df)` | Prints conservation statistics and top-10 most conserved miRNAs |
| `plot_conservation_overview(df, out)` | Conservation breadth histogram + top-20 bar chart |
| `plot_species_heatmap(matrix, out)` | Presence/absence heatmap for top miRNAs × top species |
| `save_conservation_results(df, matrix, out)` | Saves both CSVs to disk |

---

## Notes on Reproducibility

- All random state (jitter in plots) uses `numpy.random.default_rng(seed=42)`.
- Figures are saved at 150 DPI with tight bounding boxes.
- Empty or malformed sequences trigger `warnings.warn` rather than silent failure, making data quality issues visible.

---

## Licence

MIT — free to use, adapt, and share.
