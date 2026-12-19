"""Prepare GSE319236 placenta Visium libraries and frozen folds for the skin-protocol comparison.

Same spot rules as kidney/brain/skin: in tissue, >=100 UMIs, >=200 genes; spots on the nominal Visium grid
in micrometres (100 um pitch); 1000 um pseudo-FOVs tiled from each library's own minimum. A library is
excluded with <50 passing spots or a pass fraction <0.5 (kidney rule, declared before modelling).

Unit of analysis = donor. Each donor contributes one file per region holding all of that donor's libraries for
the region; pseudo-FOV keys carry the library name, and each extra library is shifted by 100 mm in x so no
neighbourhood can span two libraries; every library starts at its own minimum, so tiling the file
from its minimum (the shared script's retile rule) reproduces per-library tiles.
Regions (from library names): A, B, AB = placental villi/basal plate (PVBP); CAM = chorioamniotic membranes;
CD = myometrium (MYO).
Labels: donor_labels.csv (authors' repository). Folds: leave one donor out (skin rule; donors are on their own
slides), one fold list per design:
  primary      PVBP, Control vs PE        membranes   CAM, Control vs PE
  myometrium   MYO, Control vs PE         pvbp_late   PVBP, late-gestation donors only (GA control)

Usage: placenta_prepare_inputs.py <raw_dir> <donor_labels.csv> <out_dir>
"""
import json
import re
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import io, sparse

TILE_UM = 1000
SPOT_DIAMETER_UM = 55.0
MIN_UMI, MIN_GENES = 100, 200
MIN_SECTION_SPOTS, MIN_PASS_FRACTION = 50, 0.5
LIBRARY_SHIFT_UM = 100_000
REGIONS = {"A": "PVBP", "B": "PVBP", "AB": "PVBP", "CAM": "CAM", "CD": "MYO"}
DESIGNS = {"primary": ("PVBP", None), "membranes": ("CAM", None), "myometrium": ("MYO", None),
           "pvbp_late": ("PVBP", "Late")}
NAME = re.compile(r"^(GSM\d+)_(F[A-Z]+)-sp-([A-Z]+)-gex(-2)?_matrix\.mtx\.gz$")


def read_library(raw, mtx):
    stem = mtx.name[: -len("_matrix.mtx.gz")]
    x = io.mmread(mtx).T.tocsr()
    feats = pd.read_csv(raw / f"{stem}_features.tsv.gz", sep="\t", header=None)
    bcs = pd.read_csv(raw / f"{stem}_barcodes.tsv.gz", sep="\t", header=None)[0].astype(str).to_numpy()
    pos = pd.read_csv(raw / f"{stem}_tissue_positions.csv.gz").set_index("barcode")
    if x.shape != (len(bcs), len(feats)):
        raise ValueError(f"Shape mismatch in {stem}")
    if not set(bcs) <= set(pos.index):
        raise ValueError(f"Barcodes without positions in {stem}")
    if (x.data < 0).any() or not np.equal(x.data, np.floor(x.data)).all():
        raise ValueError(f"Expected nonnegative integer counts in {stem}")
    if len(feats.columns) >= 3 and (feats[2] != "Gene Expression").any():
        raise ValueError(f"Non-gene features in {stem}")
    in_tissue = pos.loc[bcs, "in_tissue"].to_numpy() == 1
    x, bcs = x[in_tissue], bcs[in_tissue]
    pos = pos.loc[bcs]
    var = pd.DataFrame({"gene_symbol": feats[1].astype(str).to_numpy()}, index=pd.Index(feats[0].astype(str), name="gene_id"))
    return stem.split("_", 1)[1], x, bcs, pos, var


def grid_and_residual(pos):
    pixels = pos[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(float)
    grid = pos[["array_col", "array_row"]].to_numpy(float) * [50, 50 * np.sqrt(3)]
    design = np.column_stack([grid, np.ones(len(grid))])
    affine = np.linalg.lstsq(design, pixels, rcond=None)[0]
    px_per_um = float(np.sqrt(abs(np.linalg.det(affine[:2]))))
    residual = float(np.linalg.norm(design @ affine - pixels, axis=1).max()) / px_per_um
    if residual > 100:
        raise ValueError(f"Grid/image coordinates disagree by {residual:.1f} um")
    return grid, residual


def main():
    raw, labels_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=False)
    labels = pd.read_csv(labels_path).set_index("donor")
    libs = []
    for mtx in sorted(raw.glob("GSM*-sp-*_matrix.mtx.gz")):
        m = NAME.match(mtx.name)
        if not m:
            raise ValueError(f"Unexpected library name {mtx.name}")
        libs.append({"path": mtx, "gsm": m.group(1), "participant": m.group(2), "region": REGIONS[m.group(3)],
                     "region_code": m.group(3)})
    libs = pd.DataFrame(libs)
    missing = set(libs.participant) - set(labels.index)
    if missing:
        raise ValueError(f"Donors without labels: {sorted(missing)}")

    lib_rows, sections, genes = [], [], None
    for (participant, region), group in libs.groupby(["participant", "region"], sort=True):
        parts = []
        for shift, row in enumerate(group.itertuples()):
            library, x, bcs, pos, var = read_library(raw, row.path)
            if genes is None:
                genes = var
            elif not genes.index.equals(var.index):
                raise ValueError(f"Gene order differs in {library}")
            grid, residual = grid_and_residual(pos)
            n_umi = np.asarray(x.sum(axis=1)).ravel()
            n_gene = np.diff(x.tocsr().indptr)
            keep = (n_umi >= MIN_UMI) & (n_gene >= MIN_GENES)
            passing, total = int(keep.sum()), int(len(bcs))
            included = passing >= MIN_SECTION_SPOTS and passing / max(total, 1) >= MIN_PASS_FRACTION
            lib_rows.append({"library": library, "gsm_library": row.gsm, "participant": participant, "region": region,
                             "region_code": row.region_code, "spots_under_tissue": total, "spots_after_qc": passing,
                             "pass_fraction": passing / max(total, 1), "grid_residual_um": residual,
                             "median_umi": float(np.median(n_umi[keep])) if passing else np.nan,
                             "included": included})
            if not included:
                continue
            # Each library starts at its own minimum, shifted by a whole number of tiles (100 mm per extra
            # library). Tiling the merged file from its minimum (the shared script's rule, at 500, 1000 or
            # 2000 um) then reproduces per-library tiles, and no tile or neighbourhood spans two libraries.
            g = grid[keep] - grid[keep].min(axis=0) + [LIBRARY_SHIFT_UM * len(parts), 0]
            tile = np.floor((g - [LIBRARY_SHIFT_UM * len(parts), 0]) / TILE_UM).astype(int)
            obs = pd.DataFrame(index=pd.Index([f"{library}_{b}" for b in bcs[keep]], name="spot_id"))
            obs["barcode"], obs["library"] = bcs[keep], library
            obs["patient"] = obs["donor_id"] = participant
            obs["Diagnosis"] = labels.at[participant, "diagnosis"]
            obs["x_um"], obs["y_um"] = g.T
            obs["spot_diameter_um"] = SPOT_DIAMETER_UM
            obs["fov"] = [f"{library}_tile{a}_{b}" for a, b in tile]
            obs["total_counts"], obs["n_genes_by_counts"] = n_umi[keep], n_gene[keep]
            part = ad.AnnData(X=sparse.csr_matrix(x[keep]).astype(np.int32), obs=obs, var=var)
            part.obsm["spatial_um"] = g
            parts.append(part)
        stem = f"PL_{participant}_{region}"
        if not parts:
            sections.append({"gsm": stem, "participant": participant, "region": region, "included": False,
                             "libraries": "", "spots_after_initial_qc": 0, "pseudo_fovs": 0})
            continue
        section = ad.concat(parts, merge="same")
        section.var = genes.copy()
        section.obsm["spatial_um"] = np.vstack([p.obsm["spatial_um"] for p in parts])
        section.uns["source"] = {"dataset": "GSE319236", "participant": participant, "region": region,
                                 "libraries": [p.obs.library.iloc[0] for p in parts],
                                 "initial_qc": f"in_tissue, >={MIN_UMI} UMIs and >={MIN_GENES} genes",
                                 "geometry": "nominal Visium array grid, 100 um pitch; libraries shifted 100 mm in x",
                                 "tile_um": TILE_UM}
        section.write_h5ad(out / f"{stem}.h5ad", compression="lzf")
        sections.append({"gsm": stem, "participant": participant, "region": region, "included": True,
                         "libraries": ";".join(section.uns["source"]["libraries"]),
                         "spots_after_initial_qc": int(section.n_obs), "pseudo_fovs": int(section.obs.fov.nunique())})
        print(stem, labels.at[participant, "diagnosis"], section.shape, section.obs.fov.nunique(), flush=True)

    pd.DataFrame(lib_rows).to_csv(out / "library_qc.csv", index=False)
    qc = pd.DataFrame(sections)
    qc["donor"] = qc.gsm
    qc["slide"] = qc.participant  # grouping unit: each donor's capture areas are on that donor's own slides
    qc["diagnosis"] = qc.participant.map(labels.diagnosis)
    qc["ga_category"] = qc.participant.map(labels.ga_category)
    qc["condition"] = qc.participant.map(labels.condition)
    qc.to_csv(out / "section_qc.csv", index=False)

    folds = {}
    for name, (region, ga) in DESIGNS.items():
        rows = qc[qc.included & (qc.region == region)]
        if ga:
            rows = rows[rows.ga_category == ga]
        if rows.diagnosis.nunique() != 2:
            raise ValueError(f"Design {name} lacks a class")
        folds[name] = [{"test_slides": [r.participant], "test_donors": [r.donor],
                        "train_donors": rows.donor[rows.donor != r.donor].tolist()} for r in rows.itertuples()]
    folds["_settings"] = {"scheme": "leave one donor out (skin rule)", "labels": "Control vs PE",
                          "min_section_spots": MIN_SECTION_SPOTS, "min_pass_fraction": MIN_PASS_FRACTION,
                          "excluded_libraries": [r["library"] for r in lib_rows if not r["included"]],
                          "designs": {k: {"region": v[0], "ga_category": v[1]} for k, v in DESIGNS.items()}}
    (out / "folds.json").write_text(json.dumps(folds, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(out / "gene_index.npz", gene_ids=genes.index.to_numpy(dtype=str),
                        symbols=genes.gene_symbol.to_numpy(dtype=str))
    print(qc.groupby(["region", "diagnosis", "included"]).size().to_string())
    print({k: len(v) for k, v in folds.items() if not k.startswith("_")})


if __name__ == "__main__":
    main()
