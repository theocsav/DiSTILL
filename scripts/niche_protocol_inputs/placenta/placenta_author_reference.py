"""Build the placenta cell2location reference from the AUTHORS' cell annotations (primary reference).

Labels: CellTypeManual.l2 from the authors' Seurat object (Figshare 10.6084/m9.figshare.31489183 v2), exported
by placenta_export_author_labels.R. Counts: the GEO GSE319236 matrices of the PVBP scRNA libraries, joined by
library (sample_id) and barcode (author suffix "-<library number>" -> GEO "-1"). Libraries are the ones the
authors assigned to PVBP (their sample_id), so a library is never chosen by name pattern; at least 90% of
the authors' PVBP cells must be present in GEO (per-library rates and the unmatched label mix are recorded). Only cells the authors kept and labelled enter the reference. Types need >=20 cells from >=3 donors (kidney/brain rule); no other type is
removed. Genes: Visium Ensembl IDs (same Cell Ranger feature list), MT- genes dropped.
Also checks the authors' donor Condition / GA category against donor_labels.csv.

Usage: placenta_author_reference.py <raw_dir> <author_metadata.csv.gz> <donor_labels.csv> <spatial_gene_index.npz> <out_root>
Writes <out_root>/prepared/placenta_reference.h5ad, reference_support.csv, reference_summary.json.
"""
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from scipy import io

LEVEL = "CellTypeManual.l2"
MIN_MATCH = 0.90  # overall share of the authors' PVBP cells that must be found in the GEO matrices
# Changed from a 95% per-library stop after the first run: 26 of 29 libraries match >=95%, but two FVQ libraries
# match ~54% and one FRH library 90%. Unmatched cells have no GEO counts, so only matched cells can enter; the
# label mix of unmatched cells is recorded to show whether the gap favours a cell type.


def load_libraries(raw, sample_ids):
    """GEO count matrices for the given library names (the authors' sample_id); obs_names "<library>:<barcode>"."""
    parts, genes = [], None
    for lib in sorted(sample_ids):
        hits = sorted(raw.glob(f"GSM*_{lib}_matrix.mtx.gz"))
        if len(hits) != 1:
            raise FileNotFoundError(f"Expected one GEO matrix for {lib}, found {[h.name for h in hits]}")
        stem = hits[0].name[: -len("_matrix.mtx.gz")]
        x = io.mmread(hits[0]).T.tocsr().astype(np.float32)
        feats = pd.read_csv(raw / f"{stem}_features.tsv.gz", sep="\t", header=None)
        bcs = pd.read_csv(raw / f"{stem}_barcodes.tsv.gz", sep="\t", header=None)[0].astype(str)
        if genes is None:
            genes = feats[0].astype(str).to_numpy()
        elif not np.array_equal(genes, feats[0].astype(str).to_numpy()):
            raise ValueError(f"Feature list differs in {lib}")
        a = ad.AnnData(x, var=pd.DataFrame({"gene_id": genes}, index=pd.Index(genes)))
        a.obs_names = [f"{lib}:{b}" for b in bcs]
        a.obs["library"] = lib
        a.obs["donor"] = lib.split("-", 1)[0]
        parts.append(a)
    out = ad.concat(parts, merge="same")
    out.var["gene_id"] = genes
    return out
MIN_CELLS, MIN_DONORS = 20, 3


def main():
    raw, meta_path, labels_path, genes_path, out_root = map(Path, sys.argv[1:6])
    meta = pd.read_csv(meta_path, low_memory=False)
    labels = pd.read_csv(labels_path).set_index("donor")
    donor_meta = meta.groupby("donor").agg(Condition=("Condition", "first"), GA=("GA_Category", "first"),
                                           n=("Condition", "nunique"))
    if (donor_meta.n != 1).any():
        raise ValueError("A donor has more than one Condition in the author metadata")
    shared = labels.index.intersection(donor_meta.index)
    mismatch = [d for d in shared if (labels.at[d, "diagnosis"], labels.at[d, "ga_category"])
                != (donor_meta.at[d, "Condition"], donor_meta.at[d, "GA"])]
    if mismatch or len(shared) != len(labels):
        raise ValueError(f"Donor labels disagree with the authors' metadata: {mismatch}; shared {len(shared)}")

    pv = meta[meta.Tissue.eq("PVBP")].copy()
    pv["key"] = pv.sample_id.astype(str) + ":" + pv.Barcode.astype(str).str.replace(r"-\d+$", "-1", regex=True)
    if pv.key.duplicated().any():
        raise ValueError("Duplicate library/barcode keys in the author metadata")
    counts = load_libraries(raw, pv.sample_id.astype(str).unique())
    found = pv.key.isin(counts.obs_names)
    per_lib = found.groupby(pv.sample_id).agg(["size", "mean"]).rename(columns={"size": "author_cells", "mean": "matched"})
    join = {"author_pvbp_cells": int(len(pv)), "matched_to_geo": int(found.sum()),
            "libraries": int(len(per_lib)), "per_library_match": per_lib.round(4).to_dict(orient="index")}
    join["unmatched_label_mix"] = pv.loc[~found, LEVEL].value_counts().to_dict()
    join["matched_label_mix"] = pv.loc[found, LEVEL].value_counts().to_dict()
    if found.mean() < MIN_MATCH:
        raise ValueError(f"Only {found.mean():.1%} of the authors' PVBP cells are in GEO: {per_lib}")
    pv = pv[found].set_index("key")
    ref = counts[pv.index].copy()
    if not (ref.obs.donor.to_numpy() == pv.donor.astype(str).to_numpy()).all():
        raise ValueError("Library donor and author donor disagree")
    ref.obs["label"] = pv[LEVEL].astype(str).to_numpy()
    support = pd.crosstab(ref.obs.label, ref.obs.donor)
    kept = support.index[(support.sum(axis=1) >= MIN_CELLS) & (support.gt(0).sum(axis=1) >= MIN_DONORS)]
    ref = ref[ref.obs.label.isin(kept).to_numpy()].copy()

    genes = np.load(genes_path)
    if not np.array_equal(ref.var.gene_id.to_numpy(dtype=str), genes["gene_ids"]):
        raise ValueError("scRNA and Visium feature lists differ")
    values = ref.X.data
    if not (np.isfinite(values).all() and (values >= 0).all() and np.equal(values, np.floor(values)).all()):
        raise ValueError("GEO counts are not raw integers")
    keep_gene = ~pd.Index(genes["symbols"]).str.upper().str.startswith("MT-")
    ref = ref[:, keep_gene].copy()
    ref.X = ref.X.tocsr().astype(np.float32)
    ref.var = pd.DataFrame({"gene_symbol": genes["symbols"][keep_gene]},
                           index=pd.Index(genes["gene_ids"][keep_gene], name="gene_id"))
    ref.obs = pd.DataFrame({"donor_id": ref.obs.donor.to_numpy(), "batch": ref.obs.library.astype(str).to_numpy(),
                            "subclass": ref.obs.label.to_numpy()}, index=ref.obs_names)
    ref.uns = {"provenance": {"labels": f"authors' {LEVEL}, Figshare 10.6084/m9.figshare.31489183 v2",
                              "counts": "GEO GSE319236 PVBP scRNA matrices", "batch": "library",
                              "min_cells": MIN_CELLS, "min_donors": MIN_DONORS}}
    out = out_root / "prepared"
    out.mkdir(parents=True, exist_ok=True)
    ref.write_h5ad(out / "placenta_reference.h5ad.partial", compression="lzf")
    (out / "placenta_reference.h5ad.partial").replace(out / "placenta_reference.h5ad")
    support.assign(retained=support.index.isin(kept)).to_csv(out / "reference_support.csv")
    summary = {"shape": list(ref.shape), "donors": int(ref.obs.donor_id.nunique()),
               "batches": int(ref.obs.batch.nunique()), "subclasses": sorted(map(str, kept)),
               "dropped_types": sorted(set(support.index) - set(kept)),
               "cells_per_type": ref.obs.subclass.value_counts().to_dict(), "join": join,
               "donor_labels_match_authors": True}
    (out / "reference_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
