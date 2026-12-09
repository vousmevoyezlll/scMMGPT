# scMMGPT · KG + UOT

Knowledge-guided, unpaired integration of single-cell RNA and ATAC profiles. The release contains the KG + unbalanced optimal transport (UOT) pipeline and the final downstream atlas for PBMC and Human Kidney.

## Method

1. **Base-KG.** Use nearest genes and cis peak–gene edges to project ATAC fragments into gene space. Use motif–TF and TF–gene edges to construct a separate regulatory channel. Public gene–cell-type associations form marker programs.
2. **UOT.** Combine nearest, cis, motif/TF and marker-program similarities, then solve entropy-regularized UOT with relaxed marginals. Keep the 64 largest weights per ATAC query and normalize within the retained support.
3. **Gene fingerprints.** Cluster RNA cells in the molecular latent space. Within each parent, keep sibling-cluster contrasts with matching effect directions in two RNA halves and detectable signals in both modalities. Use these contrasts to redistribute candidate weights within each parent while preserving its original transport mass.
4. **Evaluation and interpretation.** Transfer each query's highest-weight eligible RNA candidate's subtype. Read the original cell annotations during evaluation. For PBMC, exclude the same-nucleus RNA candidate at evaluation time. The atlas uses an independent ATAC UMAP with identical positions in the original and transferred views. Literature-derived regulatory edges and GO results are post-hoc annotations.

## Final results

| Dataset | ATAC cells | Method | ACC | Macro-F1 | Label ARI | Label NMI |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| PBMC | 9,631 | KG + UOT | 83.23% | 75.37% | 0.780 | 0.769 |
| PBMC | 9,631 | KG + UOT + gene fingerprints | **84.84%** | **77.44%** | 0.802 | 0.781 |
| Human Kidney | 24,205 | KG + UOT | 92.89% | **86.61%** | 0.897 | 0.840 |
| Human Kidney | 24,205 | KG + UOT + gene fingerprints | **92.92%** | 86.24% | 0.900 | 0.843 |

The task measures whether the highest-weight eligible RNA cell has the same annotated subtype. Label ARI and NMI compare the original and transferred labels. The Kidney reference annotations come from a study with RNA-informed ATAC preprocessing, which limits their independence as an evaluation reference.

- [PBMC main figure](results/figures/PBMC_whole_ATAC_alignment.svg) · [Network](results/figures/PBMC_expanded_KG.svg) · [GO](results/figures/PBMC_subtype_GO.svg) · [Peak readouts](results/figures/PBMC_KG_peak_evidence.svg)
- [Human Kidney main figure](results/figures/Human_Kidney_whole_ATAC_alignment.svg) · [Network](results/figures/Human_Kidney_expanded_KG.svg) · [GO](results/figures/Human_Kidney_subtype_GO.svg) · [Peak readouts](results/figures/Human_Kidney_KG_peak_evidence.svg)
- [Full metrics](results/alignment_metrics.csv) · [PBMC tables](results/PBMC) · [Human Kidney tables](results/Kidney)

The final transport files use integer row offsets in the prepared matrices. The result bundle also contains the two transferred-label vectors, ATAC coordinates and tables used for the final figures.

## Reproduce metrics and figures from bundled results

Run from the repository root with Python 3.12.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

for dataset in PBMC Kidney; do
  python -m scMMGPT_v3_Text evaluate \
    --matches results/"$dataset"/matches_EVALUATION_ONLY.csv \
    --out runs/"$dataset"_metrics.csv
done
python -m scMMGPT_v3_Text.render_figures --out redrawn
```

The bundled SVGs can be edited in a vector editor. Graph edges represent KG associations, motif mappings or cited evidence at the indicated scope. GO terms and focal examples are exploratory.

## Run alignment with your own input files

The commands below require the original annotated matrices and Base-KG inputs, supplied separately from the release. Use the [PBMC reference inputs](https://www.10xgenomics.com/datasets) or [Muto Human Kidney study](https://doi.org/10.1038/s41467-021-22368-w) and prepare them in the following format.

| File | Required fields |
| --- | --- |
| RNA AnnData | Count matrix in `X`, gene names in `var_names` |
| ATAC AnnData | Peak counts in `X`, peak coordinates in `var_names`, `Nearest_Gene` and `Distance_to_TSS` in `var`, motif names in `uns['motif_names']`, matching cell × motif matrix in `obsm['motif_freq']` |
| Base-KG directory | `alias_edges_gene.csv` with `alias,gene`; `gene_edges_celltype.csv` with `gene,relation,cell_type`; `motif_edges_gene_stimulation.csv` and `motif_edges_gene_inhibition.csv` with `motif,gene` |
| Peak–gene guidance graph | GraphML or `.graphml.gz`; accepts peak-to-gene edges with `type=rev`, `sign=1` and a numeric `weight` |

In the development workspace, the exact Base-KG CSVs are in `scMMGPT_v3_Text/RAG/neo4j-community-5.26.0/import/`. The GraphMLs are `scMMGPT_v3_Text/RAG/PBMC/guidance.graphml_PBMC.gz` and `scMMGPT_v3_Text/RAG/human_kidney_unpaired/guidance_human_kidney.graphml.gz`. The local tables have high overlap with CellMarker2 and DoRothEA snapshots; the original extraction version and full sign provenance are uncertain. The preparation path preserves the archived signed inputs. For new priors, supply inhibition only when the source explicitly supports it.

```sh
python -m scMMGPT_v3_Text prepare \
  --rna /path/to/rna.h5ad --atac /path/to/annotated_atac.h5ad \
  --kg /path/to/base_kg --guidance /path/to/guidance.graphml.gz \
  --out runs/PBMC/prepared
python -m scMMGPT_v3_Text align --dataset PBMC \
  --inputs runs/PBMC/prepared --out runs/PBMC/alignment
```

For Human Kidney, use `--dataset Kidney` and its corresponding input and output paths. Input preparation permutes modalities independently. Full-size UOT stores an ATAC × RNA matrix on disk, with float64 kernel and float32 similarity and score arrays. Plan for at least 8 GB of free temporary disk space for the Kidney run, in addition to its input files. The archived PBMC branch recovers centered similarities from a balanced K1 pass before the relaxed solve. The Kidney branch centers the similarities directly.

Optional scoring of a fresh PBMC run requires `obs['cell_type']` in both source files. Only the evaluation command uses the resulting key.

```sh
python -m scMMGPT_v3_Text evaluation-key \
  --rna /path/to/rna.h5ad --atac /path/to/annotated_atac.h5ad \
  --exclude-same-nucleus --out runs/PBMC/evaluation.json
python -m scMMGPT_v3_Text evaluate \
  --predictions runs/PBMC/alignment/blind_predictions.npz \
  --key runs/PBMC/evaluation.json --out runs/PBMC/metrics.csv
```

Omit `--exclude-same-nucleus` for Human Kidney's independently profiled modalities. The `fingerprint` subcommand also accepts an existing sparse candidate plan (`references`, `baseline_weights`) and an RNA vector NPZ (`rna`) in the same prepared row order.
