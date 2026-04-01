# `analysis.py` — Logic & Design Explained

> This document is a complete walkthrough of every decision made in `analysis.py`.
> It is written for a reader who wants to understand not just *what* the code does,
> but *why* each choice was made — algorithmically, biologically, and from a
> software engineering perspective.

---

## Table of Contents

1. [Module-level setup](#1-module-level-setup)
2. [Constants and configuration](#2-constants-and-configuration)
3. [`parse_fasta()` — Reading the input file](#3-parse_fasta--reading-the-input-file)
4. [`compute_sequence_features()` — Feature engineering](#4-compute_sequence_features--feature-engineering)
5. [`summarise_dataset()` — Exploratory Data Analysis](#5-summarise_dataset--exploratory-data-analysis)
6. [`plot_length_distribution()` — Histogram](#6-plot_length_distribution--histogram)
7. [`plot_nucleotide_composition()` — Bar chart](#7-plot_nucleotide_composition--bar-chart)
8. [`plot_gc_content_boxplot()` — Box plot](#8-plot_gc_content_boxplot--box-plot)
9. [`save_processed_data()` — Output](#9-save_processed_data--output)
10. [Data flow summary](#10-data-flow-summary)

---

## 1. Module-level setup

```python
import re
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
```

### Why these libraries?

| Import | Role |
|--------|------|
| `warnings` | Used instead of `print()` for non-fatal data quality issues (empty sequences, bad characters). `warnings.warn()` is the Python-idiomatic way to alert without crashing. |
| `pathlib.Path` | Cross-platform file paths. More robust than raw strings — handles `/` vs `\`, path existence checks, and directory creation cleanly. |
| `numpy (np)` | Used for vectorised conditional operations (`np.where`) and reproducible random number generation (`np.random.default_rng`). Faster than Python loops on large arrays. |
| `pandas (pd)` | Core data structure. All sequence data is stored and manipulated as a `DataFrame` — columnar, labelled, and optimised for tabular analysis. |
| `matplotlib.pyplot` | Low-level plotting engine. Gives full control over figure composition, styling, and saving. |
| `matplotlib.ticker` | Provides fine-grained control over axis tick formatting (e.g. percent labels, integer-only spacing). |
| `seaborn (sns)` | Sets a clean global theme and provides statistical plot helpers. Applied once at module level, not per-function. |

> `re` and `sys` are imported but not actively used in the current version — they were retained for anticipated future use (e.g. regex-based header parsing, CLI error exits).

### Why apply theme at module level?

```python
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
plt.rcParams.update({"figure.dpi": FIG_DPI, "savefig.bbox": "tight"})
```

Applying the theme globally (at import time) ensures **all figures in the module share a consistent visual style** without each plot function needing to re-apply it. `savefig.bbox: "tight"` prevents labels from being clipped at the edges of saved figures.

---

## 2. Constants and configuration

```python
MIRNA_MIN_LEN = 18
MIRNA_MAX_LEN = 25
NUCLEOTIDES = ["A", "U", "C", "G"]
PALETTE = {"A": "#4C9BE8", "U": "#E07B54", "C": "#6BCB77", "G": "#FFD166"}
FIG_DPI = 150
```

### Biological basis of the length range

Mature miRNAs are produced by Dicer cleavage of pre-miRNA hairpins. The resulting
fragments are characteristically **18–25 nucleotides long**. This range is well-established
in the literature and in miRBase annotations:

- Sequences **shorter than 18 nt** are likely degradation products or annotation artefacts.
- Sequences **longer than 25 nt** may be precursor miRNAs (pre-miRNA) included mistakenly,
  or poorly trimmed reads in sequencing-derived datasets.

By encoding these thresholds as named constants (not magic numbers buried in code),
the range can be changed in one place and propagate everywhere automatically.

### Why RNA alphabet (U, not T)?

miRBase `mature.fa` stores sequences in **RNA alphabet** — uracil (U) instead of thymine (T).
The `NUCLEOTIDES` list reflects this. The parser still accepts T-alphabet files (some tools
output FASTA with T), handling this gracefully via the `valid_bases = set("AUCGT")` check
in `compute_sequence_features`.

### Colour palette logic

Each nucleotide has a consistent, distinct colour used across all figures. This makes it
immediately clear across different plots which nucleotide is being referred to, without
needing to re-read the legend. Colours were chosen to be visually distinct and aesthetically
harmonious (avoid pure red/blue/green).

---

## 3. `parse_fasta()` — Reading the input file

### What it does

Reads a `.fa` / `.fasta` file and returns a structured `pd.DataFrame` with three columns:
`sequence_id`, `description`, and `sequence`.

### The FASTA format

A FASTA file is a plain text format where each record consists of:
1. A **header line** starting with `>`, containing an ID and optional description
2. One or more **sequence lines** (the actual nucleotide/amino acid data)

Example:
```
>hsa-miR-21-5p MIMAT0000076 Homo sapiens miR-21-5p
UAGCUUAUCAGACUGAUGUUGA
```

### Parsing strategy: stateful line-by-line reading

```python
current_id = None
current_desc = ""
current_seq_parts: list[str] = []

for line_num, raw_line in enumerate(fh, start=1):
    line = raw_line.strip()
    if not line:
        continue
    if line.startswith(">"):
        # flush the previous record, start a new one
        ...
    else:
        current_seq_parts.append(line)
```

The parser uses a **state machine approach**:
- It tracks the *current* record being assembled (`current_id`, `current_seq_parts`)
- When it encounters a new `>` header, it **first saves** the record it was building,
  then **resets** state for the new record
- This handles multi-line sequences correctly (a single sequence can span many lines)

**Why not use `str.split(">")` or a regex?**
Line-by-line reading is memory-efficient for very large files (like the full `mature.fa`
with 48,000+ sequences). It never loads the entire file into memory at once.

### Header parsing

```python
header_tokens = line[1:].split(maxsplit=1)
current_id = header_tokens[0] if header_tokens else f"unnamed_{line_num}"
current_desc = header_tokens[1] if len(header_tokens) > 1 else ""
```

`line[1:]` strips the leading `>`. Then `split(maxsplit=1)` splits on the **first whitespace only**,
giving exactly two parts: the ID and everything else (the description). This correctly handles
descriptions that contain spaces — e.g. `"MIMAT0000076 Homo sapiens miR-21-5p"` stays intact
as the description.

The `f"unnamed_{line_num}"` fallback handles the edge case of a header with no content.

### The "last record" problem

```python
# Don't forget the last record
if current_id is not None:
    records.append(...)
```

Because the record is only saved when a *new* `>` header is encountered, the **final record
in the file would never be flushed** without this explicit save after the loop ends.
This is a classic off-by-one pattern in stateful parsers.

### Sequence normalisation

```python
"sequence": "".join(current_seq_parts).upper()
```

- `"".join(current_seq_parts)` concatenates all sequence lines (handles multi-line sequences)
- `.upper()` normalises to uppercase — FASTA files sometimes use lowercase for repeat-masked
  regions or soft-masked bases

### Error handling

| Scenario | Behaviour |
|---|---|
| File does not exist | `FileNotFoundError` raised immediately — fail fast with a clear message |
| Sequence data before any header | `warnings.warn()` — skipped but the user is informed |
| File contains no valid records | `ValueError` raised after the loop — catches empty or entirely malformed files |

Using `warnings.warn` (not `raise`) for orphaned sequence lines is deliberate: the data
is likely recoverable (rest of file may be fine), so crashing would be too aggressive.

---

## 4. `compute_sequence_features()` — Feature engineering

### Defensive copy

```python
df = df.copy()
```

The function always works on a **copy** of the input DataFrame. This is a best practice in
pandas: it prevents accidental mutation of the caller's data (a common source of subtle bugs).

### Sequence length

```python
df["length"] = df["sequence"].str.len()
```

`pandas.Series.str.len()` vectorises the length operation across all rows in a single
C-level call — much faster than `.apply(len)` for large DataFrames.

### Empty sequence detection

```python
empty_mask = df["length"] == 0
if empty_mask.any():
    warnings.warn(...)
```

Empty sequences (header present, but no nucleotides) are **retained** in the DataFrame
rather than dropped. This is intentional: dropping them silently would hide data quality
issues. Instead, they are flagged and will naturally produce `NaN` in percentage columns
(handled by the safe-division logic below).

### Unexpected character detection

```python
valid_bases = set("AUCGT")  # includes T for DNA-alphabet FASTA files
df["invalid_chars"] = df["sequence"].apply(
    lambda seq: "".join(sorted({c for c in seq if c not in valid_bases})) or ""
)
```

This scans each sequence for characters outside the expected RNA/DNA alphabet.
The set comprehension `{c for c in seq if c not in valid_bases}` collects *unique*
unexpected characters per sequence. Sorting them makes the output deterministic
and readable. The column stores an empty string `""` for clean sequences (not `None`
or `NaN`), making it easy to filter: `df[df["invalid_chars"] != ""]`.

**Why include `T` in `valid_bases`?**
Some tools (e.g. BLAST, genome assemblers) output miRNA sequences in DNA alphabet
(with T instead of U). Including `T` means those files don't trigger false-positive
warnings.

### Nucleotide counts

```python
for nuc in NUCLEOTIDES:
    df[nuc] = df["sequence"].str.count(nuc)
```

`str.count(nuc)` counts non-overlapping occurrences of the single character `nuc`
across all rows simultaneously. The loop iterates over `["A", "U", "C", "G"]` —
looping over 4 items is negligible overhead, and keeps the code DRY (no repetition).

### Nucleotide percentages — safe division

```python
total_counted = df[NUCLEOTIDES].sum(axis=1)
for nuc in NUCLEOTIDES:
    df[f"pct_{nuc}"] = np.where(
        total_counted > 0, df[nuc] / total_counted * 100, np.nan
    )
```

`df[NUCLEOTIDES].sum(axis=1)` sums across columns (A + U + C + G) for each row —
giving the total number of *counted* bases per sequence.

**Why not just use `df["length"]` as the denominator?**
Because `length` counts *all* characters, including any unexpected ones (e.g. `N` for
ambiguous bases). Using the sum of known nucleotide counts as the denominator ensures
percentages are based only on recognised bases, and always sum to 100%.

`np.where(condition, value_if_true, value_if_false)` is the vectorised equivalent of
a conditional expression. For empty sequences (total = 0), it returns `np.nan` instead
of causing a division-by-zero error.

### GC content

```python
df["gc_content"] = np.where(
    total_counted > 0,
    (df["G"] + df["C"]) / total_counted * 100,
    np.nan,
)
```

GC content = (G + C) / total × 100. It is a fundamental metric in molecular biology:
- **High GC content** → more thermodynamically stable RNA secondary structures
  (G-C base pairs have 3 hydrogen bonds vs. 2 for A-U pairs)
- For functional miRNAs, GC content typically falls in the 40–60% range
- Extreme values may indicate sequencing artefacts or non-canonical entries

The same safe-division pattern as above applies here.

### Biological validity flags

```python
df["is_valid_length"] = df["length"].between(MIRNA_MIN_LEN, MIRNA_MAX_LEN)
df["anomaly_flag"] = ~df["is_valid_length"]
```

`Series.between(lo, hi)` is inclusive on both ends (equivalent to `lo <= x <= hi`).

Two columns are created rather than one, because they serve different semantic purposes:
- `is_valid_length` — a **positive assertion** (useful for filtering to canonical sequences)
- `anomaly_flag` — a **negative flag** (useful for identifying problem entries quickly)

Both are kept so downstream analysis can use whichever reads more naturally in context.

---

## 5. `summarise_dataset()` — Exploratory Data Analysis

### What it does

Computes and prints a structured summary of the dataset, and returns a `dict` of
key statistics for programmatic use.

### Why compute stats on the full dataset (not just valid sequences)?

```python
"length_mean": df["length"].mean(),
...
```

Statistics like mean and standard deviation are computed over **all sequences**, including
anomalies. This is intentional — it gives a true picture of the raw data. If the user
wants stats on clean sequences only, they can filter `df[~df["anomaly_flag"]]`.

The `valid` subset is used internally only for the "Within miRNA range" count label.

### Why return a `dict` when we already print?

```python
return stats
```

Printing is for the user's immediate feedback. Returning the `dict` allows calling code
(e.g. a notebook or automated test) to programmatically inspect or assert on the values
without having to parse stdout. This separates **display** from **data**.

### Anomaly enumeration

```python
anomalies = df[df["anomaly_flag"]]
if not anomalies.empty:
    for _, row in anomalies.iterrows():
        print(f"    • {row['sequence_id']}  →  {row['length']} nt")
```

Iterating with `iterrows()` is generally slow for large DataFrames, but here it is only
called on the **anomaly subset**, which should be small (typically < 1% of the data).
The trade-off is justified: readable code with no measurable performance cost.

---

## 6. `plot_length_distribution()` — Histogram

### Goal

Show how sequence lengths are distributed across the dataset, with visual cues for
the expected miRNA range and anomalies.

### Colour-coded dual histogram

```python
valid_lengths = df.loc[~df["anomaly_flag"], "length"]
anom_lengths  = df.loc[df["anomaly_flag"],  "length"]

ax.hist(valid_lengths, bins=bins, color="#4C9BE8", ...)
ax.hist(anom_lengths,  bins=bins, color="#E07B54", ...)
```

Two overlapping histograms are drawn on the same axes with different colours. This
immediately shows *where* anomalies fall relative to the healthy population, without
needing a separate panel.

### Bin strategy

```python
bins = range(int(all_lengths.min()), int(all_lengths.max()) + 2)
```

Using `range()` creates **integer-width bins**, one bin per nucleotide length. This is
appropriate because sequence length is a discrete integer — fractional bins would be
meaningless and would create misleading gaps or merging between adjacent lengths.
The `+ 2` ensures the maximum value gets its own bin (Python's `range` is exclusive
at the upper bound).

### Expected range shading

```python
ax.axvspan(MIRNA_MIN_LEN, MIRNA_MAX_LEN, alpha=0.08, ...)
```

`axvspan` shades the entire vertical band between x = 18 and x = 25. The very low
alpha (0.08) makes it a subtle background cue — visible but not distracting.

### Mean line annotation

```python
ax.axvline(mean_len, color="#333333", linestyle="--", ...)
```

A dashed vertical line marks the sample mean. Combined with the expected-range shading,
it lets the reader immediately see whether the dataset is centred in the biological norm.

### Figure cleanup

```python
plt.close(fig)
```

Explicitly closing the figure after saving frees matplotlib's internal figure registry.
Without this, running many plots in a loop would accumulate figures in memory.

---

## 7. `plot_nucleotide_composition()` — Bar chart

### Goal

Show the average percentage of each nucleotide (A, U, C, G) across all sequences.

### Computing the mean

```python
mean_pct = {nuc: df[f"pct_{nuc}"].mean() for nuc in NUCLEOTIDES}
```

`NaN` values (from empty sequences) are automatically excluded by `pandas.Series.mean()`.
The result is the mean over all sequences that had at least one counted nucleotide.

### Bar annotations

```python
for bar, (nuc, val) in zip(bars, mean_pct.items()):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.5,
        f"{val:.1f}%",
        ...
    )
```

Percentage labels are placed just above each bar. `bar.get_x() + bar.get_width() / 2`
centres the text horizontally on the bar. `bar.get_height() + 0.5` places it 0.5 units
above the top edge (in data coordinates) — providing a small, consistent gap.

### Y-axis ceiling

```python
ax.set_ylim(0, max(mean_pct.values()) * 1.2)
```

The upper limit is set to 120% of the tallest bar. This guarantees there is always
enough headroom for the annotation labels, regardless of the actual data values.

---

## 8. `plot_gc_content_boxplot()` — Box plot

### Goal

Show the distribution of GC content across canonical-length miRNAs, including the
spread, median, and any outliers.

### Why filter to valid-length sequences here?

```python
valid = df[~df["anomaly_flag"]].copy()
```

Anomalous sequences (e.g. extremely long ones) would dominate the distribution and
skew the box boundaries, making the plot misleading for the majority of the data.
The title explicitly states this filtering: *"(canonical-length miRNAs only)"*.

### Box plot with overlaid strip

The plot combines two layers:

1. **Box plot** — shows the five-number summary (min, Q1, median, Q3, max) and statistical outliers
2. **Strip plot** (scatter with jitter) — shows every individual data point

```python
jitter = np.random.default_rng(42).uniform(-0.08, 0.08, size=len(valid))
ax.scatter(1 + jitter, valid["gc_content"].dropna(), ...)
```

The **seed 42** in `default_rng(42)` makes the jitter positions reproducible — running
the script twice will produce identical figures. This is important for reproducibility.

The jitter magnitude (`±0.08`) is small enough to keep points visually near the box
but large enough to separate overlapping points.

### Why `dropna()` on scatter?

```python
valid["gc_content"].dropna()
```

Empty sequences have `NaN` in `gc_content`. Passing `NaN` to `ax.scatter` would raise
a warning and skip the point anyway — but `dropna()` makes the intent explicit and
avoids the warning. Note: the box plot uses `dropna()` too, for the same reason.

> ⚠️ A subtle bug to be aware of: if `len(valid)` differs from `len(valid["gc_content"].dropna())`,
> the jitter array and y-values would have different lengths, causing a crash. This is avoided
> here because in practice, only sequences with `length == 0` produce `NaN` GC values —
> and those would never pass the `anomaly_flag` filter (zero-length sequences are flagged).

---

## 9. `save_processed_data()` — Output

```python
df.to_csv(out_path, index=False)
```

`index=False` omits the pandas row index (0, 1, 2, …) from the CSV. The index carries
no meaningful information and would create an unnamed column when the file is re-read
— a common source of confusion.

`output_dir.mkdir(parents=True, exist_ok=True)` ensures the directory exists before
writing, and does nothing if it already exists (`exist_ok=True` suppresses the error).

---

## 10. Data flow summary

```
parse_fasta(filepath)
    │
    │  Returns DataFrame with columns:
    │    sequence_id | description | sequence
    ▼
compute_sequence_features(df)
    │
    │  Adds columns:
    │    length | A | U | C | G | pct_A | pct_U | pct_C | pct_G
    │    gc_content | is_valid_length | anomaly_flag | invalid_chars
    ▼
summarise_dataset(df)          → prints EDA summary, returns dict
    │
    ├─► plot_length_distribution(df, out_dir)    → length_distribution.png
    ├─► plot_nucleotide_composition(df, out_dir) → nucleotide_composition.png
    └─► plot_gc_content_boxplot(df, out_dir)     → gc_content_distribution.png
    │
    ▼
save_processed_data(df, out_dir) → mirna_analysis.csv
```

Every function is **pure with respect to the DataFrame** (they copy before modifying)
and **side-effect-explicit** (files written are announced via `print()`, errors via
`warnings.warn()` or exceptions). This makes the pipeline easy to test, debug, and extend.
