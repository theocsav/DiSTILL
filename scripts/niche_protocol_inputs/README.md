# Dataset builders for the cross-organ niche protocol

These turn each organ's raw downloads into the `prepared/` inputs that the `visium_cell2loc` and `niche_protocol`
stages read. Each organ gets one h5ad per section plus `section_qc.csv`, `folds.json` and `gene_index.npz`,
and one cell2location reference h5ad. They are copied unchanged from the `deliverables/` folders that produced
the thesis inputs (line endings normalised only), so they stay provenance records. They still run from their
own folder with the arguments their docstrings give.

| Organ | Files | Source |
|---|---|---|
| brain (GSE307403) | `prepare_inputs.py`, `prepare_reference.py`, `run_cell2location.py`, `brain_input_checks.py` | `deliverables/brain_visium_feasibility/` |
| kidney (KPMP) | `kidney_prepare_inputs.py`, `kidney_prepare_reference.py` | `deliverables/kidney_kpmp_visium/` |
| skin (SSc, ICBCB) | `skin_prepare_shared.py` (archived and physical coordinates) | `deliverables/skin_shared_protocol/` |
| placenta (GSE319236) | `placenta_prepare_inputs.py`, `placenta_author_reference.py` (primary reference, from the authors' labels), `placenta_export_author_labels.R`, `placenta_annotate_reference.py` + `placenta_prepare_reference.py` (our own annotation, sensitivity), `donor_labels.csv` | `deliverables/placenta_preeclampsia_visium/` |

Brain deconvolution used its own `run_cell2location.py`, which predates the shared stage. Kidney and placenta
used the script that became `pipeline_assets/niche_protocol/visium_section_cell2location.py`. Skin abundances
come from the accepted ICBCB section-wise cell2location outputs, which `skin_prepare_shared.py` converts.
