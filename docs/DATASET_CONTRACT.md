# Dataset Contract

This document describes the expected evolution of the IBD CosMx data and the
minimum dataset structure required by each pipeline stage.

It is based on the example lineage in `test_files/`:

- `GSE234713_CosMx_normalized_matrix.converted.h5ad`
- `GSE234713_CosMx_combined.h5ad`
- `GSE234713_CosMx_annotated.h5ad`
- `GSE234713_CosMx_annotated_with_predicted_cell_type.h5ad`
- `GSE234713_CosMx_annotated_with_celltype_and_nmf_factor.h5ad`
- `CompleteCosMx_singlecellspatialresolution.h5ad`
- `Corrected_CompleteCosMx.h5ad`
- `reference.h5ad`

## Data Evolution

The CosMx files in `test_files/` show a clear progression:

1. `GSE234713_CosMx_normalized_matrix.converted.h5ad`
   - Matrix-only intermediate.
   - Not app-ready.
   - No usable `obs` columns.

2. `GSE234713_CosMx_combined.h5ad`
   - First usable spatial expression h5ad.
   - `obs` contains:
     - `patient`
     - `cell_id`
     - `fov`
   - `unique_cell_id` is the index.

3. `GSE234713_CosMx_annotated.h5ad`
   - Adds explicit annotation columns:
     - `cell_id`
     - `fov`
     - `patient`
     - `subset`
     - `unique_cell_id`

4. `GSE234713_CosMx_annotated_with_predicted_cell_type.h5ad`
   - Adds `PredictedCellType`.

5. `GSE234713_CosMx_annotated_with_celltype_and_nmf_factor.h5ad`
   - Adds `NMF_factor`.

6. `CompleteCosMx_singlecellspatialresolution.h5ad`
   - Adds the spatial morphology fields required for robust downstream analysis:
     - `cell_ID`
     - `Area`
     - `Width`
     - `Height`
     - `CenterX_global_px`
     - `CenterY_global_px`
     - additional stain/intensity columns

7. `Corrected_CompleteCosMx.h5ad`
   - Same rich schema as the previous file.
   - Uses `unique_cell_id` as the index.
   - This is the cleanest example of a downstream-ready spatial h5ad.

## Supported Input Contracts

### 1. Reference h5ad

Used for the scRNA reference.

Required:

- cells in `obs`
- genes in `var`

Recommended `obs` fields:

- `annotation`
- `group`
- `n_counts`

Spatial fields are not required.

### 2. Basic CosMx Upload

This is the minimum acceptable starting point for the early spatial pipeline.

Required in the spatial h5ad and/or metadata CSV:

- `fov`
- `cell_ID` or `cell_id`
- `CenterX_global_px`
- `CenterY_global_px`

Strongly recommended:

- `patient`
- `unique_cell_id`

This tier supports:

- `cell2loc_nmf`
- generation of `cosmx_with_nmf.h5ad`

This tier does not guarantee reliable neighborhood analysis unless morphology is
also available.

### 3. Full CosMx Upload

Preferred for full e2e and standalone downstream stages.

Required:

- `fov`
- `cell_ID` or `cell_id`
- `patient`
- `unique_cell_id`
- `CenterX_global_px`
- `CenterY_global_px`
- `Area` or both `Width` and `Height`

Optional but useful:

- `PredictedCellType`
- `NMF_factor`
- `dominant_nmf_factor`
- stain/intensity columns

This tier supports:

- `cell2loc_nmf`
- `post_nmf`
- `rcausal_mgm`
- derived MLP/report stages

## Stage Requirements

### `cell2loc_nmf`

Required at run start:

- `cosmx_h5ad_path`
- `reference_h5ad_path`
- `cell_metadata_path`
- `fov`
- cell identifier
- spatial coordinates

Produced by this stage:

- `cosmx_with_nmf.h5ad`
- `NMF_factor` or `dominant_nmf_factor`

### `post_nmf`

If `cell2loc_nmf` is included in the same run:

- input data does not need to already contain `NMF_factor`
- the stage can consume the `cosmx_with_nmf.h5ad` produced earlier in the run

If `post_nmf` runs standalone:

- provide `cosmx_with_nmf_path` or an existing `cosmx_with_nmf.h5ad`
- that artifact must contain `NMF_factor` or `dominant_nmf_factor`

Always required:

- `CenterX_global_px`
- `CenterY_global_px`
- `Area` or both `Width` and `Height`

### `rcausal_mgm`

If `cell2loc_nmf` is included in the same run:

- it can consume the `cosmx_with_nmf.h5ad` artifact produced earlier

If `rcausal_mgm` runs standalone:

- provide `rcausal_h5ad_path`, `rcausal_niche_h5ad_path`, or another
  NMF-annotated h5ad artifact

Recommended:

- `CenterX_global_px`
- `CenterY_global_px`
- `Area` or `Width` and `Height`

### `mlp`

This stage consumes derived feature tables, not the raw upload directly.

## Join-Key Rules

Supported join strategies:

- preferred: `unique_cell_id`
- fallback: `fov + cell_ID`

The metadata CSV should use:

- `fov`
- `cell_ID`
- `CenterX_global_px`
- `CenterY_global_px`

For full downstream support it should also include:

- `Area` or both `Width` and `Height`

## User Guidance

For a new user upload, recommend one of these:

1. A fully merged spatial h5ad similar to `Corrected_CompleteCosMx.h5ad`
2. A base CosMx h5ad plus a metadata CSV containing coordinates and morphology

Recommended user-facing guidance:

- Minimum upload: spatial h5ad + metadata CSV with `fov`, cell ID, and global coordinates
- Recommended upload: include `patient`, `unique_cell_id`, and `Area`
- Best upload: a fully merged spatial h5ad with coordinates, morphology, and stable join keys
