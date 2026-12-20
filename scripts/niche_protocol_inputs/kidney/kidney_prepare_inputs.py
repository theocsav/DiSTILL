"""Prepare KPMP Visium sections and frozen slide-grouped folds for the skin-protocol comparison.

Reads the open-tier Space Ranger bundles listed in kpmp_download_manifest.psv, applies the brain/skin
spot QC (in tissue, >=100 UMIs, >=200 genes), puts spots on the nominal Visium grid in micrometres,
tiles 1000 um pseudo-FOVs from each section's minimum, and writes one h5ad per section plus
section_qc.csv and folds.json (one fold list per contrast).

Usage: kidney_prepare_inputs.py <project_root> [--resume]
  project_root holds bundles/, kpmp_download_manifest.psv and kpmp_visium_open_sections.tsv.
"""

import argparse
import io
import json
from pathlib import Path
import tarfile
import zipfile

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import StratifiedGroupKFold

TILE_UM = 1000
SPOT_DIAMETER_UM = 55.0
MIN_UMI, MIN_GENES = 100, 200
MIN_SECTION_SPOTS = 50          # declared before any modelling: smaller sections are excluded
MIN_PASS_FRACTION = 0.5         # failed sections: under half the in-tissue spots pass spot QC
N_FOLDS, FOLD_SEED = 10, 20261218
CODES = {"Healthy Reference": "HR", "CKD": "CKD", "DM-R": "DMR"}
# 28-12265 has a cortex and a medulla section; one section per participant, so keep the cortex.
DROP_FILES = {"space_ranger_outs_28-12265-M.zip"}
KIDNEY_ADJUDICATED = {"Diabetic Kidney Disease", "Hypertensive Kidney Disease"}
POSITION_COLUMNS = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row_in_fullres", "pxl_col_in_fullres"]


def archive_members(path):
    if path.suffix == ".zip":
        z = zipfile.ZipFile(path)
        return {n: (lambda n=n: z.read(n)) for n in z.namelist() if not n.endswith("/") and "__MACOSX" not in n}
    t = tarfile.open(path)
    return {m.name: (lambda m=m: t.extractfile(m).read()) for m in t.getmembers() if m.isfile()}


def one(members, suffix):
    hits = sorted(n for n in members if n.endswith(suffix))
    if len(hits) != 1:
        raise ValueError(f"Expected one *{suffix}, found {hits}")
    return members[hits[0]]()


def read_h5(raw):
    with h5py.File(io.BytesIO(raw)) as f:
        g = f["matrix"]
        shape = tuple(g["shape"][:])
        X = sparse.csc_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=shape)
        barcodes = pd.Index([b.decode() for b in g["barcodes"][:]])
        feat = g["features"]
        var = pd.DataFrame({"gene_symbol": [x.decode() for x in feat["name"][:]],
                            "feature_type": [x.decode() for x in feat["feature_type"][:]]},
                           index=pd.Index([x.decode() for x in feat["id"][:]], name="gene_id"))
    return X, barcodes, var


def read_positions(members):
    new = [n for n in members if n.endswith("tissue_positions.csv")]
    if new:
        return pd.read_csv(io.BytesIO(members[sorted(new)[0]]()))
    return pd.read_csv(io.BytesIO(one(members, "tissue_positions_list.csv")), header=None, names=POSITION_COLUMNS)


def build_section(row, bundle):
    members = archive_members(bundle)
    X, barcodes, var = read_h5(one(members, "filtered_feature_bc_matrix.h5"))
    scale = json.loads(one(members, "scalefactors_json.json"))
    positions = read_positions(members).set_index("barcode")
    if not var.index.is_unique or (var.feature_type != "Gene Expression").any():
        raise ValueError(f"Unexpected features in {bundle.name}")
    if X.dtype.kind not in "iu" or (X.data < 0).any():
        raise ValueError(f"Expected nonnegative integer counts in {bundle.name}")
    if set(barcodes) != set(positions.index[positions.in_tissue == 1]):
        raise ValueError(f"Filtered barcodes are not the in-tissue spots in {bundle.name}")
    positions = positions.loc[barcodes]
    pixels = positions[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(float)
    grid = positions[["array_col", "array_row"]].to_numpy(float) * [50, 50 * np.sqrt(3)]
    design = np.column_stack([grid, np.ones(len(grid))])
    affine = np.linalg.lstsq(design, pixels, rcond=None)[0]
    px_per_um = float(np.sqrt(abs(np.linalg.det(affine[:2]))))
    residual = float(np.linalg.norm(design @ affine - pixels, axis=1).max()) / px_per_um
    # Hand-aligned images bend a little off the nominal grid (up to ~30 um seen). Geometry uses the
    # grid, so this is a diagnostic; stop only beyond one 100 um pitch (a scrambled array layout).
    if residual > 100:
        raise ValueError(f"Grid/image coordinates disagree by {residual:.1f} um in {bundle.name}")
    X = X.tocsc()
    X.eliminate_zeros()
    n_umi = np.asarray(X.sum(axis=0)).ravel()
    n_gene = np.diff(X.indptr)
    keep = (n_umi >= MIN_UMI) & (n_gene >= MIN_GENES)
    grid, pixels = grid[keep], pixels[keep]
    tile = np.floor((grid - grid.min(axis=0)) / TILE_UM).astype(int) if keep.any() else np.zeros((0, 2), int)
    obs = pd.DataFrame(index=pd.Index(row.section_id + "_" + barcodes[keep], name="spot_id"))
    obs["barcode"] = barcodes[keep]
    obs["patient"] = obs["donor_id"] = row.participant
    obs["section_id"] = row.section_id
    obs["slide_ID"] = row.batch_unit
    obs["Diagnosis"] = row.diagnosis
    obs["x_um"], obs["y_um"] = grid.T
    obs["spot_diameter_um"] = SPOT_DIAMETER_UM
    obs["fov"] = [f"{row.section_id}_tile{x}_{y}" for x, y in tile]
    obs["total_counts"] = n_umi[keep]
    obs["n_genes_by_counts"] = n_gene[keep]
    section = ad.AnnData(X=X[:, keep].T.tocsr().astype(np.int32), obs=obs, var=var[["gene_symbol"]])
    section.obsm["spatial"] = pixels
    section.obsm["spatial_um"] = grid
    section.uns["source"] = {"bundle": bundle.name, "participant": row.participant, "slide": row.batch_unit,
                             "initial_qc": f"in_tissue, >={MIN_UMI} UMIs and >={MIN_GENES} genes",
                             "geometry": "nominal Visium array grid, 100 um pitch", "tile_um": TILE_UM,
                             "max_image_fit_residual_um": residual, "spots_under_tissue": int(len(barcodes)),
                             "spot_diameter_fullres_px": float(scale["spot_diameter_fullres"])}
    return section, int(len(barcodes))


def contrast_folds(qc, controls, cases):
    """StratifiedGroupKFold by slide/batch unit over the included sections of one contrast."""
    rows = qc[qc.included & (qc.index.isin(controls) | qc.index.isin(cases))]
    y = rows.index.isin(cases).astype(int)
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=FOLD_SEED)
    folds = []
    for train, test in splitter.split(np.zeros(len(rows)), y, rows.slide.to_numpy()):
        test_rows = rows.iloc[test]
        # Many HR slides hold only HR sections, so a held-out block may have one class; predictions are
        # pooled over folds per participant. Training must still see both classes.
        if len(set(y[train])) < 2:
            raise ValueError("A training fold lacks one of the two classes")
        folds.append({"test_slides": sorted(test_rows.slide.unique()), "train_donors": list(rows.index[train]),
                      "test_donors": list(test_rows.index)})
    if sorted(d for f in folds for d in f["test_donors"]) != sorted(rows.index):
        raise ValueError("Incomplete test coverage")
    return folds


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Smoke tests only: first N sections.")
    args = parser.parse_args()
    manifest = pd.read_csv(args.root / "kpmp_download_manifest.psv", sep="|", dtype=str, keep_default_na=False)
    manifest["file"] = manifest.file_name.str[37:]
    sections = pd.read_csv(args.root / "kpmp_visium_open_sections.tsv", sep="\t", dtype=str)
    cohort = manifest.merge(sections[["file", "participant", "batch_unit"]], on="file", how="left", validate="1:1")
    if cohort.participant.isna().any():
        raise ValueError("A manifest file is missing from the section table")
    cohort = cohort[~cohort.file.isin(DROP_FILES)].copy()
    if cohort.participant.duplicated().any():
        raise ValueError("More than one section per participant")
    cohort["diagnosis"] = cohort.category.map(CODES)
    cohort["section_id"] = "KPMP_" + cohort.participant.str.replace(r"[^A-Za-z0-9-]", "-", regex=True)
    if args.limit:
        cohort = cohort.groupby("diagnosis").head(max(1, args.limit // 3))
    out = args.root / "prepared" / ("smoke" if args.limit else "full")
    out.mkdir(parents=True, exist_ok=True)
    metrics, genes = [], None
    for row in cohort.itertuples():
        output = out / f"{row.section_id}.h5ad"
        section = ad.read_h5ad(output) if args.resume and output.is_file() else None
        if section is not None and "spots_under_tissue" in section.uns["source"]:
            if section.uns["source"]["bundle"] != row.file or section.uns["source"]["tile_um"] != TILE_UM:
                raise ValueError(f"Cached section doesn't match: {output}")
            spots = int(section.uns["source"]["spots_under_tissue"])
        else:
            section, spots = build_section(row, args.root / "bundles" / row.file)
            section.write_h5ad(output.with_suffix(".partial"), compression="lzf")
            output.with_suffix(".partial").replace(output)
        if genes is None:
            genes = section.var_names.copy()
        elif not genes.equals(section.var_names):
            raise ValueError(f"Gene order mismatch for {row.section_id}")
        metrics.append({"gsm": row.section_id, "donor": row.section_id, "participant": row.participant,
                        "slide": row.batch_unit, "diagnosis": row.diagnosis, "category": row.category,
                        "sample_type": row.sample_type, "adjudicated": row.adjudicated, "age": row.age,
                        "sex": row.sex, "egfr": row.egfr, "bundle": row.file,
                        "spots_under_tissue": spots, "spots_after_initial_qc": section.n_obs,
                        "pseudo_fovs": int(section.obs.fov.nunique()),
                        "grid_residual_um": section.uns["source"]["max_image_fit_residual_um"],
                        "median_umi": float(section.obs.total_counts.median()) if section.n_obs else np.nan,
                        "median_genes": float(section.obs.n_genes_by_counts.median()) if section.n_obs else np.nan})
        print(row.section_id, row.diagnosis, section.shape, section.obs.fov.nunique(), flush=True)
    qc = pd.DataFrame(metrics).set_index("donor", drop=False)
    qc["pass_fraction"] = qc.spots_after_initial_qc / qc.spots_under_tissue
    qc["included"] = (qc.spots_after_initial_qc >= MIN_SECTION_SPOTS) & (qc.pass_fraction >= MIN_PASS_FRACTION)
    qc["living_donor"] = qc.sample_type.eq("Transplant Pre-perfusion Biopsy")
    qc["dmr_clean"] = qc.diagnosis.eq("DMR") & ~qc.adjudicated.isin(KIDNEY_ADJUDICATED)
    qc.to_csv(out / "section_qc.csv", index=False)
    hr, ckd, dmr = (qc.index[qc.diagnosis == code] for code in ("HR", "CKD", "DMR"))
    contrasts = {
        "primary": (hr, ckd),
        "living_donor": (qc.index[qc.living_donor], ckd),
        "dmr": (dmr, ckd),
        "dmr_clean": (qc.index[qc.dmr_clean], ckd),
    }
    if not args.limit:
        folds = {name: contrast_folds(qc, controls, cases) for name, (controls, cases) in contrasts.items()}
        folds["_settings"] = {"n_folds": N_FOLDS, "seed": FOLD_SEED, "grouping": "slide or old single-section batch; test blocks may hold one class",
                              "min_section_spots": MIN_SECTION_SPOTS, "min_pass_fraction": MIN_PASS_FRACTION,
                              "excluded": qc.index[~qc.included].tolist(),
                              "controls": {"primary": "HR", "living_donor": "HR (living donors)", "dmr": "DMR",
                                           "dmr_clean": "DMR (not adjudicated DKD/HKD)"}, "case": "CKD"}
        (out / "folds.json").write_text(json.dumps(folds, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(out / "gene_index.npz", gene_ids=genes.to_numpy(dtype=str),
                        symbols=section.var.gene_symbol.to_numpy(dtype=str))
    print(qc.groupby(["diagnosis", "included"]).size().to_string())


if __name__ == "__main__":
    main()
