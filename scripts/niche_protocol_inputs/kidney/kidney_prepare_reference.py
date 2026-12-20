"""Build the kidney cell2location reference from the KPMP/HuBMAP snRNA-seq atlas (GSE183277).

Removes every reference participant who also has a KPMP Visium section, keeps subclass.l1 labels with
at least 20 nuclei from at least 3 participants (brain rule), drops MT- genes, and renames genes to
the Ensembl IDs used by the Visium sections (symbols that are unique in the Visium gene list only).

Usage: kidney_prepare_reference.py <reference.h5ad> <project_root>
"""

import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

LABEL = "subclass.l1"
BATCH = "library"
SPATIAL_OVERLAP = ("29-10012", "29-10013", "31-10013", "33-10005", "32-10003")


def main():
    source, root = Path(sys.argv[1]), Path(sys.argv[2])
    sections = pd.read_csv(root / "kpmp_visium_open_sections.tsv", sep="\t", dtype=str)
    genes = np.load(root / "prepared/full/gene_index.npz")
    symbols = pd.Series(genes["gene_ids"], index=genes["symbols"])
    symbols = symbols[~symbols.index.duplicated(keep=False)]
    reference = ad.read_h5ad(source)
    reference.obs["patient"] = reference.obs.patient.astype(str).str.strip()
    overlap = sorted(set(reference.obs.patient) & set(sections.participant))
    if sorted(overlap) != sorted(SPATIAL_OVERLAP):
        raise ValueError(f"Reference/Visium overlap changed: {overlap}")
    reference = reference[~reference.obs.patient.isin(overlap)]
    support = pd.crosstab(reference.obs[LABEL], reference.obs.patient)
    retained = support.index[(support.gt(0).sum(axis=1) >= 3) & (support.sum(axis=1) >= 20)]
    keep_gene = reference.var_names.isin(symbols.index) & ~reference.var_names.str.startswith("MT-")
    reference = reference[reference.obs[LABEL].isin(retained), keep_gene].copy()
    values = reference.X.data
    if not (np.isfinite(values).all() and (values >= 0).all() and np.equal(values, np.floor(values)).all()):
        raise ValueError("Reference X is not raw counts")
    reference.X = reference.X.tocsr().astype(np.float32)
    reference.var = pd.DataFrame({"gene_symbol": reference.var_names}, index=pd.Index(
        symbols.loc[reference.var_names].to_numpy(), name="gene_id"))
    reference.obs = pd.DataFrame({"donor_id": reference.obs.patient.to_numpy(),
                                  "batch": reference.obs[BATCH].astype(str).to_numpy(),
                                  "subclass": reference.obs[LABEL].astype(str).to_numpy(),
                                  "condition": reference.obs["condition.l1"].astype(str).to_numpy()},
                                 index=reference.obs_names)
    reference.uns = {"provenance": {"source": source.name, "label": LABEL, "batch": BATCH,
                                    "removed_spatial_overlap": overlap, "subclass_min_nuclei": 20,
                                    "subclass_min_donors": 3}}
    out = root / "prepared"
    reference.write_h5ad(out / "kidney_reference.h5ad.partial", compression="lzf")
    (out / "kidney_reference.h5ad.partial").replace(out / "kidney_reference.h5ad")
    support.assign(retained=support.index.isin(retained)).to_csv(out / "reference_support.csv")
    summary = {"shape": list(reference.shape), "donors": int(reference.obs.donor_id.nunique()),
               "batches": int(reference.obs.batch.nunique()), "subclasses": list(map(str, retained)),
               "by_condition": reference.obs.groupby("condition").donor_id.nunique().to_dict()}
    (out / "reference_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
