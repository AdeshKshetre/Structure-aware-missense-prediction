# Structure-Aware Missense Pathogenicity Prediction

**Can a Graph Neural Network trained on AlphaFold-predicted 3D structure predict whether a genetic mutation is disease-causing — and does explicitly modeling AlphaFold's own prediction confidence (PAE) make it better?**

This project builds a full pipeline from raw ClinVar variant records to a trained Graph Attention Network (GATv2) that predicts missense variant pathogenicity from protein structure, benchmarks it against four baselines (GCN, GraphSAGE, XGBoost, and an unweighted GATv2 ablation), and finally compares it head-to-head against **AlphaMissense** (Cheng et al., *Science* 2023) — the current published state of the art — on an identical held-out test set.

> 🧪 **This is a negative/nuanced result, reported honestly.** The project's core hypothesis — that weighting graph edges by AlphaFold's Predicted Aligned Error (PAE) improves prediction — was tested rigorously with paired statistical tests and **did not hold up**. That finding, and the process of establishing it, is the actual point of the project. See [Results](#results) below.

---

## Why this project

Missense mutations swap one amino acid for another. Most are harmless; some cause disease. Distinguishing the two — pathogenicity prediction — is a real, actively-researched problem in clinical genomics, and AlphaFold's structural predictions have created a new source of signal for it: instead of just asking "is this position evolutionarily conserved," you can ask "does this substitution sit somewhere structurally critical, like a folded core or a binding interface?"

This project asks a specific, falsifiable question about *how* to use that structural signal: AlphaFold also outputs a Predicted Aligned Error (PAE) matrix — its own confidence about the relative position of every pair of residues. Does telling the GNN "trust this contact more than that one" via PAE-weighted edges actually help? The pipeline was built to answer that question end-to-end, with the same rigor a wet-lab or clinical-genomics team would expect: leak-free data splits, independent cross-validation of every join in the pipeline, and paired significance testing rather than eyeballing metric deltas.

## Pipeline overview

```
Phase 1                Phase 2                  Phase 3                    Phase 4                Phase 5
ClinVar    ─────▶  AlphaFold structure  ─────▶  Structural graphs   ─────▶  GNN training   ─────▶  AlphaMissense
extraction         + PAE download &              (ESM-2 + contact             & evaluation           head-to-head
& QC               re-validation                  map + PAE edges)           (5 models)              benchmark
```

| Phase | Notebook | What it does | Key output |
|---|---|---|---|
| **1. Data Extraction** | `phase1_data_extraction_cleaned.ipynb` | Downloads ClinVar's full variant catalog (~9M records), applies 6 sequential filters (assembly, variant type, germline origin, review confidence, HGVS missense parsing, deduplication), maps genes to UniProt via the official ID-mapping API, and validates every reference amino acid against the live UniProt sequence | `clinvar_missense_filtered.csv` — 49.8K high-confidence missense variants across ~7,200 proteins |
| **2. Asset Download** | `phase2_asset_download.ipynb` | Fetches AlphaFold structure (`.pdb`) and PAE matrix (`.json`) for every unique protein via AlphaFold DB's official metadata API (not hardcoded URLs), with retry/backoff and idempotent resume. Independently re-validates every `(Ref_AA, Position)` against the exact sequence AlphaFold modeled | `clinvar_with_structures.csv` + cached structure/PAE files |
| **3. Graph Construction** | `phase3_graph_construction.ipynb` | Converts each protein into a graph: residues = nodes (ESM-2 evolutionary embeddings), edges = Cα atoms within 8 Å, edge weights = PAE-derived confidence. A third independent Ref_AA check closes the loop before training | `protein_graphs/*.pt` — one cached graph per protein, shared across all its variants |
| **4. Model Training** | `phase4_model_training.ipynb` | Protein-level (leak-free) train/val/test split, memory-safe node-budget batching, trains GATv2 (PAE-weighted), GATv2 (unweighted ablation), GCN, GraphSAGE, and an XGBoost structure-free baseline, then runs hyperparameter tuning and paired statistical tests | 5 trained models + significance test results |
| **5. AlphaMissense Comparison** | `phase5_alphamissense_comparison.ipynb` | Benchmarks the top 2 models against AlphaMissense's precomputed scores on the identical test set, with bootstrap and DeLong significance testing | Final head-to-head comparison table |

## Dataset

- **Source:** [NCBI ClinVar](https://www.ncbi.nlm.nih.gov/clinvar/) `variant_summary.txt.gz`, filtered to GRCh38 single-nucleotide missense variants with ≥2-star clinical review confidence and unambiguous Pathogenic/Benign labels (conflicting-interpretation variants excluded before labeling)
- **Structures:** [AlphaFold Protein Structure Database](https://alphafold.ebi.ac.uk/) (EBI), fetched per canonical UniProt accession
- **Comparison baseline:** [AlphaMissense](https://zenodo.org/records/8208688) (Cheng et al., 2023) precomputed substitution scores
- **Final dataset:** 49,303 variants across 6,597 proteins (20,151 pathogenic / 29,152 benign), split by **protein**, not by variant, into train/val/test (34,732 / 7,800 / 6,771) to prevent structural leakage between splits

## Model architecture

- **Node features:** ESM-2 (`esm2_t33_650M_UR50D`, 1280-dim) evolutionary embeddings + wild-type amino-acid one-hot + variant-site flag + substituted amino-acid one-hot
- **Edges:** Cα–Cα distance ≤ 8 Å, weighted by `[distance, PAE-derived confidence]` (PAE-weighted variant only)
- **Backbone:** `GATv2Conv` (Brody et al., 2022), which natively accepts an edge-feature vector to modulate attention
- **Readout:** rather than pooling the whole protein graph (which would dilute one substitution's signal across a 1,000+ residue protein), the model reads out the embedding of *only* the mutated residue's node after message passing and feeds it to a small classifier head
- **Baselines:** GCN (attention ablation), GraphSAGE (Hamilton et al., 2017 — a second, architecturally distinct non-attention baseline), and an XGBoost model with no graph at all (sequence/identity features only) — isolating, respectively, whether attention matters and whether structure matters at all

## Results

**Primary metric: AUPRC** (chosen over accuracy because the classes are imbalanced, ~40% pathogenic / 60% benign).

### Phase 4 — internal model comparison (test set, n=6,771)

| Model | AUPRC | AUROC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| GraphSAGE (baseline) | **0.915** | 0.939 | 0.799 | 0.886 | 0.841 |
| XGBoost (structure-free) | 0.912 | 0.935 | 0.827 | 0.834 | 0.830 |
| GATv2 (PAE-weighted) | 0.911 | 0.937 | 0.832 | 0.850 | 0.841 |
| GATv2 (unweighted ablation) | 0.911 | 0.936 | 0.778 | 0.883 | 0.827 |
| GCN (baseline) | 0.894 | 0.926 | 0.808 | 0.813 | 0.810 |

Paired bootstrap and DeLong's tests showed **no statistically significant difference** between the PAE-weighted GATv2 and its unweighted ablation (p = 0.94 on AUPRC, p = 0.27 on AUROC), even after dedicated hyperparameter tuning of the PAE-weighted model. A diagnostic check confirmed why: with the `1/(1+PAE)` transform used, over 50% of edges saturate at the same weight ceiling, leaving limited signal for attention to actually discriminate on.

### Phase 5 — vs. AlphaMissense (matched subset, n=6,647)

| Model | AUPRC | AUROC | Accuracy |
|---|---|---|---|
| **AlphaMissense** (Cheng et al., 2023) | **0.929** | **0.948** | **0.882** |
| GraphSAGE (baseline) | 0.916 | 0.941 | 0.865 |
| GATv2 (PAE-weighted, tuned) | 0.907 | 0.935 | 0.863 |

AlphaMissense — pretrained on population-scale evolutionary data far beyond this project's ~50K-variant training set — outperformed both GNNs by a statistically significant margin (p < 0.001 on all comparisons). This is an expected and informative result: it quantifies exactly how much a domain-specific model trained from scratch on a modest, curated dataset gives up against a much larger pretrained system, on the same variants.

### Takeaways
- **3D structure is a genuinely useful signal** for pathogenicity prediction: every structure-aware model landed within ~0.02 AUPRC of the structure-free XGBoost baseline, and GraphSAGE modestly outperformed it.
- **Attention over a fixed contact graph is competitive but not obviously better** than mean-aggregation (GraphSAGE) here — GCN lagged both, suggesting attention itself helps, but PAE-weighting specifically did not add to it on top of GATv2.
- **The core novelty (PAE-weighting) did not survive statistical testing.** Reporting that clearly — with the diagnostic that explains *why* — was treated as more valuable than quietly dropping the ablation or cherry-picking a favorable run.

## Engineering practices worth noting

- **Leak-free splitting.** Train/val/test are split by *protein*, not by variant, since many variants share one structure — otherwise the model could implicitly memorize a structure it saw in training.
- **Three independent reference-amino-acid validations** at three different pipeline stages (against live UniProt, against AlphaFold's modeled sequence, against the literal cached graph node) so an upstream data error can never silently propagate into training.
- **Memory-safe batching.** A custom node-budget batch sampler caps total residues per batch (not graph count), after empirically measuring a worst-case batch exceeding available 6.4 GB GPU VRAM under naive batching.
- **Idempotent, resumable downloads** for both AlphaFold assets (Phase 2) and the 390 MB AlphaMissense score file (Phase 5), with retry-with-backoff distinguishing permanent 404s from transient network errors.
- **Statistical rigor over metric-eyeballing.** Every model comparison in Phases 4–5 is backed by McNemar's test, paired bootstrap on AUPRC (2,000 resamples), and DeLong's test on AUROC — not just a table of numbers a fraction of a point apart.
- **Reproducibility.** Fixed seeds, cached intermediate artifacts (embeddings, graphs, predictions) at every phase boundary, and a 3-fold cross-validation check on the final model.

## Tech stack

`PyTorch` · `PyTorch Geometric` (GATv2Conv, GCNConv, SAGEConv) · `Transformers` (ESM-2, Meta AI) · `XGBoost` · `BioPython` · `py3Dmol` · `pandas` / `NumPy` / `SciPy` · `scikit-learn`

**Data sources:** NCBI ClinVar · EMBL-EBI AlphaFold DB · UniProt REST API · AlphaMissense (Zenodo)

## Repository structure

```
├── phase1_data_extraction_cleaned.ipynb      # ClinVar download, filtering, UniProt mapping
├── phase2_asset_download.ipynb               # AlphaFold structure/PAE download & validation
├── phase3_graph_construction.ipynb           # ESM-2 embeddings + structural graph building
├── phase4_model_training.ipynb               # 5-model training, tuning, statistical comparison
└── phase5_alphamissense_comparison.ipynb     # Head-to-head benchmark vs. published SOTA
```

Each notebook is self-contained with markdown explaining *why* each design decision was made, not just what the code does — including the diagnostics (Phase 4, Section 2) and negative results discussed above.

## Running it

1. `phase1` → `phase2` → `phase3` → `phase4` → `phase5`, in order — each phase reads the previous phase's CSV/cache output.
2. Requires a CUDA GPU for ESM-2 embedding generation and GNN training (tested on an RTX 4050, 6.4 GB VRAM — the node-budget batching in Phase 4 is specifically designed to make this pipeline runnable on a consumer laptop GPU rather than requiring a data-center card).
3. Large downloads (ClinVar ~420 MB, AlphaMissense ~390 MB) are cached to disk after first run.
4. Key packages: `torch`, `torch_geometric`, `transformers`, `xgboost`, `biopython`, `py3Dmol`, `scikit-learn`, `scipy`, `pandas`.

## References

- Jumper, J. et al. (2021). *Highly accurate protein structure prediction with AlphaFold.* Nature.
- Cheng, J. et al. (2023). *Accurate proteome-wide missense variant effect prediction with AlphaMissense.* Science.
- Brody, S., Alon, U., & Yahav, E. (2022). *How Attentive are Graph Attention Networks?* (GATv2)
- Hamilton, W., Ying, R., & Leskovec, J. (2017). *Inductive Representation Learning on Large Graphs.* (GraphSAGE)
- Lin, Z. et al. (2023). *Evolutionary-scale prediction of atomic-level protein structure with a language model.* (ESM-2)
