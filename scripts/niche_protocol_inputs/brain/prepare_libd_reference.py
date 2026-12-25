"""Build the brain cell2location reference from the LIBD spatialDLPFC snRNA-seq (Huuki-Myers et al. 2024).

Replaces the 4-donor SEA-AD pilot reference (prepare_reference.py). Rules, fixed before any brain result
with this reference was seen (2026-12-19):

- Source: spatialLIBD::fetch_data("spatialDLPFC_snRNAseq"), the HDF5-backed SingleCellExperiment
  sce_DLPFC_annotated (zip sha256 recorded by the download job). Counts are assay001 ("counts").
- Labels: cellType_layer, the layer-resolved annotation the authors defined for this dataset. Nuclei the
  authors left unannotated (NA, the "Ambiguous" hc clusters) and labels named "*ambig*" are dropped.
- Donors: any reference donor (BrNum) who also appears in the spatial cohort is removed, so no held-out
  section is deconvolved with its own nuclei (the kidney rule).
- A type is kept with >= 20 nuclei from >= 3 donors (the rule used for every organ).
- Mitochondrial genes are removed (as in the earlier brain reference). Counts must be nonnegative integers.
- batch = donor (BrNum), subclass = cellType_layer, the keys the shared cell2location script expects.

Usage: prepare_libd_reference.py <extracted sce dir> <meta dir> <spatial prepared/full> <project root>
"""
import hashlib
import json
import sys
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

MIN_NUCLEI, MIN_DONORS, CHUNK = 20, 3, 2000
LABEL = "cellType_layer"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def spatial_donor_ids(prepared):
    """Every donor-like identifier in the spatial sections, for the overlap check."""
    ids, rows = set(), []
    qc = pd.read_csv(prepared / "section_qc.csv")
    for gsm in qc.gsm:
        section = ad.read_h5ad(prepared / f"{gsm}.h5ad", backed="r")
        values = {c: sorted(set(section.obs[c].astype(str))) for c in ("donor_id", "patient", "sample_id", "BrNum")
                  if c in section.obs}
        section.file.close()
        rows.append({"gsm": gsm, **{c: ";".join(v) for c, v in values.items()}})
        for v in values.values():
            ids.update(v)
    ids.update(qc.donor.astype(str))
    return ids, pd.DataFrame(rows), qc


def main():
    src, meta, prepared, root = map(Path, sys.argv[1:5])
    col = pd.read_csv(meta / "libd_coldata.csv", low_memory=False)
    row = pd.read_csv(meta / "libd_rowdata.csv")
    with h5py.File(src / "assays.h5", "r") as h5:
        shape = h5["assay001"].shape
    if shape != (len(col), len(row)):
        raise ValueError(f"assay001 shape {shape} does not match colData {len(col)} x rowData {len(row)}")

    gene_id = row["gene_id"].astype(str) if "gene_id" in row else row["row_name"].astype(str)
    symbol = row["gene_name"].astype(str) if "gene_name" in row else row["row_name"].astype(str)
    example = ad.read_h5ad(next(prepared.glob("GSM*.h5ad")), backed="r")
    spatial_genes = example.var_names.astype(str)
    example.file.close()
    if not set(gene_id) >= set(spatial_genes):
        missing = len(set(spatial_genes) - set(gene_id))
        raise ValueError(f"{missing} spatial genes are missing from the reference gene IDs")

    ids, donor_table, qc = spatial_donor_ids(prepared)
    overlap = sorted(set(col.BrNum.astype(str)) & ids)
    donor_table.to_csv(root / "prepared" / "spatial_donor_ids.csv", index=False)

    label = col[LABEL].astype("string")
    keep = label.notna() & ~label.str.contains("ambig", case=False, na=False) & ~col.BrNum.isin(overlap)
    support = pd.crosstab(label[keep], col.BrNum[keep])
    retained = support.index[(support.sum(axis=1) >= MIN_NUCLEI) & ((support > 0).sum(axis=1) >= MIN_DONORS)]
    keep &= label.isin(retained)
    cells = np.flatnonzero(keep.to_numpy())
    genes = np.flatnonzero(~symbol.str.upper().str.startswith("MT-").to_numpy())

    parts = []
    with h5py.File(src / "assays.h5", "r") as h5:
        counts = h5["assay001"]
        for start in range(0, len(cells), CHUNK):
            block = counts[cells[start:start + CHUNK], :][:, genes]
            if not np.isfinite(block).all() or (block < 0).any() or not np.equal(block, np.round(block)).all():
                raise ValueError("Counts are not nonnegative integers")
            parts.append(sparse.csr_matrix(block.astype(np.int32)))
            print(f"read {min(start + CHUNK, len(cells))}/{len(cells)} nuclei", flush=True)
    matrix = sparse.vstack(parts, format="csr")
    obs = pd.DataFrame({"batch": col.BrNum.iloc[cells].astype(str).to_numpy(),
                        "subclass": label.iloc[cells].astype(str).to_numpy(),
                        "sample": col.Sample.iloc[cells].astype(str).to_numpy()},
                       index=col.key.iloc[cells].astype(str).to_numpy())
    var = pd.DataFrame({"gene_symbol": symbol.iloc[genes].to_numpy()}, index=pd.Index(gene_id.iloc[genes].to_numpy(), name="gene_id"))
    reference = ad.AnnData(matrix, obs=obs, var=var)
    reference.uns["provenance"] = {
        "source": "LIBD spatialDLPFC snRNA-seq, spatialLIBD fetch_data('spatialDLPFC_snRNAseq'), sce_DLPFC_annotated",
        "label": LABEL, "min_nuclei": MIN_NUCLEI, "min_donors": MIN_DONORS,
        "removed_overlapping_donors": overlap, "dropped": "NA labels and labels containing 'ambig'"}
    out = root / "prepared" / "brain_libd_reference.h5ad"
    reference.write_h5ad(out.with_suffix(".partial"), compression="lzf")
    out.with_suffix(".partial").replace(out)
    support.assign(retained=support.index.isin(retained)).to_csv(root / "prepared" / "reference_support.csv")
    summary = {"nuclei": int(reference.n_obs), "genes": int(reference.n_vars), "types": sorted(retained.tolist()),
               "n_types": len(retained), "donors": sorted(set(obs.batch)), "removed_overlapping_donors": overlap,
               "spatial_sections": int(len(qc)), "reference_sha256": sha256(out)}
    (root / "prepared" / "reference_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (root / "sections.txt").write_text("\n".join(qc.gsm.astype(str)) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
