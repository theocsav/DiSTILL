"""Prepare section-level AnnData counts and frozen slide-grouped splits for GSE307403."""

import argparse
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import tarfile

import anndata as ad
import numpy as np
import pandas as pd
from scipy.io import mmread

ROOT = Path(__file__).resolve().parent
SOURCES = ROOT / "sources"
PILOT_SLIDE = "V13F27-293"
TILE_UM = 1000


def load_manifest():
    cohort = pd.read_json(ROOT / "gse307403_manifest.json")
    if cohort["donor"].duplicated().any() or cohort.duplicated(["slide", "area"]).any():
        raise ValueError("A donor or slide/capture key appears more than once")
    groups = pd.crosstab(cohort.slide, cohort.diagnosis)
    mixed_slides = groups.index[(groups["NTC"] == 2) & (groups["SCZ"] == 2)]
    cohort["primary"] = cohort.slide.isin(mixed_slides)
    if cohort.primary.sum() != 56 or len(cohort) != 63:
        raise ValueError("Unexpected primary or full cohort size")
    return cohort.sort_values(["slide", "area"]).reset_index(drop=True)


def fold_spec(cohort):
    primary = cohort[cohort.primary]
    # The two single-diagnosis slides share a date prefix in the author manifest.
    # Hold them out together when generating full-cohort sensitivity predictions.
    sensitivity = [[slide] for slide in sorted(primary.slide.unique())]
    sensitivity.append(sorted(cohort.loc[~cohort.primary, "slide"].unique()))
    result = {}
    for name, rows, held_slide_groups in (
        ("primary", primary, [[slide] for slide in sorted(primary.slide.unique())]),
        ("all_donors_sensitivity", cohort, sensitivity),
    ):
        folds = []
        for slides in held_slide_groups:
            is_test = rows.slide.isin(slides)
            test = rows.loc[is_test, "donor"].tolist()
            train = rows.loc[~is_test, "donor"].tolist()
            if set(rows.loc[is_test, "diagnosis"]) != {"NTC", "SCZ"}:
                raise ValueError(f"Both diagnoses required in test block {slides}")
            folds.append({"test_slides": slides, "train_donors": train, "test_donors": test})
        if sorted(donor for fold in folds for donor in fold["test_donors"]) != sorted(rows.donor):
            raise ValueError(f"Incomplete test coverage for {name}")
        result[name] = folds
    return result


def open_input(stack, row, suffix, archive, members):
    name, = [url.rsplit("/", 1)[1] for url in row.links if url.endswith(suffix)]
    local = SOURCES / row.gsm / name
    if local.exists():
        raw = stack.enter_context(local.open("rb"))
    elif archive is not None and name in members:
        raw = stack.enter_context(archive.extractfile(members[name]))
    else:
        raise FileNotFoundError(name)
    return stack.enter_context(gzip.GzipFile(fileobj=raw))


def build_section(row, archive, members):
    with ExitStack() as stack:
        def source(suffix):
            return open_input(stack, row, suffix, archive, members)

        # Open sequentially. A TAR uses one shared file handle.
        matrix = mmread(source("_matrix.mtx.gz")).tocsc()
        features = pd.read_table(source("_features.tsv.gz"), header=None,
                                 names=["gene_id", "gene_symbol", "feature_type"])
        barcodes = pd.read_table(source("_barcodes.tsv.gz"), header=None, dtype=str)[0]
        positions = pd.read_csv(source("tissue_positions.csv.gz")).set_index("barcode")
        scale = json.load(source("scalefactors_json.json.gz"))

    if matrix.shape != (len(features), len(barcodes)) or not features.gene_id.is_unique:
        raise ValueError(f"Invalid count or gene dimensions for {row.gsm}")
    if not positions.index.is_unique or not barcodes.is_unique or not set(barcodes) <= set(positions.index):
        raise ValueError(f"Cannot align unique spatial barcodes for {row.gsm}")
    if not set(positions.index[positions.in_tissue == 1]) <= set(barcodes):
        raise ValueError(f"Tissue positions lack matching expression columns for {row.gsm}")
    if matrix.dtype.kind not in "iu" or matrix.data.min() < 0:
        raise ValueError(f"Expected nonnegative integer counts for {row.gsm}")
    positions = positions.reindex(barcodes)
    if not (positions["in_tissue"].isin([0, 1]).all() and positions["in_tissue"].any()):
        raise ValueError(f"Invalid tissue mask for {row.gsm}")
    if (features.feature_type != "Gene Expression").any():
        raise ValueError(f"Unexpected feature types in {row.gsm}")
    diameter_px = float(scale["spot_diameter_fullres"])
    pixels = positions[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=float)
    grid = positions[["array_col", "array_row"]].to_numpy() * [50, 50 * np.sqrt(3)]
    if not (np.isfinite(pixels).all() and np.isfinite(grid).all() and diameter_px > 0):
        raise ValueError(f"Invalid spatial coordinates or scale for {row.gsm}")
    # Confirm that the hex grid axes and image axes describe the same spots.
    design = np.column_stack([grid, np.ones(len(grid))])
    affine = np.linalg.lstsq(design, pixels, rcond=None)[0]
    residual = np.linalg.norm(design @ affine - pixels, axis=1).max()
    if residual > 2:
        raise ValueError(f"Grid/image coordinates disagree by {residual:.2f} pixels for {row.gsm}")

    matrix.eliminate_zeros()
    tissue = positions.in_tissue.to_numpy(bool)
    n_umi = np.asarray(matrix.sum(axis=0)).ravel()
    n_gene = np.diff(matrix.indptr)
    keep = tissue & (n_umi >= 100) & (n_gene >= 200)
    if not keep.any():
        raise ValueError(f"No spots passed initial QC for {row.gsm}")
    grid = grid[keep]
    tile = np.floor((grid - grid.min(axis=0)) / TILE_UM).astype(int)
    pixels = pixels[keep]
    obs = positions.iloc[np.flatnonzero(keep)].copy()
    obs["barcode"] = obs.index.astype(str)
    obs["donor_id"] = obs["patient"] = row.donor
    obs["sample_id"] = obs["section_id"] = row.gsm
    obs["slide_ID"] = row.slide
    obs["capture_area"] = row.area
    obs["Diagnosis"] = obs["Disease_State"] = obs["disease_state"] = row.diagnosis
    obs["platform"] = "visium"
    obs["primary_cohort"] = row.primary
    obs["CenterX_global_px"], obs["CenterY_global_px"] = pixels.T
    obs["x_um"], obs["y_um"] = grid.T
    obs["spot_diameter_um"] = 55.0
    obs["spot_visualization_diameter_px"] = diameter_px
    obs["tile_x"], obs["tile_y"] = tile.T
    obs["fov"] = [f"{row.gsm}_tile{x}_{y}" for x, y in tile]
    obs["field_of_view"] = obs["fov"]
    obs["total_counts"] = n_umi[keep]
    obs["n_genes_by_counts"] = n_gene[keep]
    obs["unique_spot_id"] = row.gsm + "_" + obs.barcode
    obs.index = pd.Index(obs.unique_spot_id, name="spot_id")
    features = features.set_index("gene_id", drop=False)
    kept_counts = matrix[:, keep].T.tocsr().astype(np.int32)
    section = ad.AnnData(X=kept_counts, obs=obs, var=features)
    section.obsm["spatial"] = pixels
    section.obsm["spatial_um"] = grid
    section.uns["source"] = {"geo": row.gsm, "slide": row.slide, "files": list(row.links),
                             "initial_qc": "in_tissue, at least 100 UMIs and 200 detected genes",
                             "geometry": "nominal original Visium array grid with 100-um pitch",
                             "tile_um": TILE_UM, "max_image_fit_residual_px": float(residual)}
    return section, int(tissue.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Use only the four downloaded pilot sections.")
    parser.add_argument("--resume", action="store_true", help="Reuse validated section files in the same cohort.")
    args = parser.parse_args()
    cohort = load_manifest()
    rows = cohort[cohort.slide == PILOT_SLIDE] if args.pilot else cohort
    out = ROOT / "prepared" / ("pilot" if args.pilot else "full")
    out.mkdir(parents=True, exist_ok=True)
    (out / "folds.json").write_text(json.dumps(fold_spec(cohort), indent=2) + "\n", encoding="utf-8")
    metrics = []
    pseudobulk = []
    genes = None
    with ExitStack() as stack:
        archive = None if args.pilot else stack.enter_context(tarfile.open(SOURCES / "GSE307403_RAW.tar"))
        members = {}
        if archive is not None:
            for member in archive.getmembers():
                if member.isfile():
                    name = member.name.rsplit("/", 1)[-1]
                    if name in members:
                        raise ValueError(f"Duplicate archive basename {name}")
                    members[name] = member
        for row in rows.itertuples():
            output = out / f"{row.gsm}.h5ad"
            if args.resume and output.is_file():
                section = ad.read_h5ad(output)
                with ExitStack() as positions_stack:
                    source = open_input(positions_stack, row, "tissue_positions.csv.gz", archive, members)
                    spots = int(pd.read_csv(source, usecols=["in_tissue"]).in_tissue.sum())
                if (section.uns["source"]["geo"] != row.gsm or
                        set(section.obs.patient) != {row.donor} or
                        set(section.obs.slide_ID) != {row.slide} or
                        set(section.obs.Diagnosis) != {row.diagnosis} or
                        set(section.obs.primary_cohort) != {row.primary} or
                        section.uns["source"]["tile_um"] != TILE_UM or
                        section.n_obs > spots):
                    raise ValueError(f"Cached section doesn't match the preparation contract: {output}")
            else:
                section, spots = build_section(row, archive, members)
                staging = output.with_suffix(".partial")
                section.write_h5ad(staging, compression="lzf")
                staging.replace(output)
            if genes is None:
                genes = section.var_names.copy()
            elif not genes.equals(section.var_names):
                raise ValueError(f"Gene order mismatch for {row.gsm}")
            metrics.append({"gsm": row.gsm, "donor": row.donor, "slide": row.slide,
                            "diagnosis": row.diagnosis, "primary": row.primary,
                            "spots_under_tissue": spots, "spots_after_initial_qc": section.n_obs,
                            "pseudo_fovs": int(section.obs.fov.nunique()),
                            "median_umi": float(section.obs.total_counts.median()),
                            "median_genes": float(section.obs.n_genes_by_counts.median())})
            pseudobulk.append(np.asarray(section.X.sum(axis=0)).ravel())
            print(row.gsm, row.donor, section.shape, section.obs.fov.nunique(), flush=True)
    pd.DataFrame(metrics).to_csv(out / "section_qc.csv", index=False)
    np.savez_compressed(out / "pseudobulk.npz", counts=np.stack(pseudobulk),
                        donor_ids=np.array(rows.donor.tolist()), gene_ids=genes.to_numpy(dtype=str))


if __name__ == "__main__":
    main()
