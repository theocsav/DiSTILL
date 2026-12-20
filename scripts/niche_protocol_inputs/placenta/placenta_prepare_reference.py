"""Turn the annotated PVBP scRNA (placenta_annotate_reference.py) into the cell2location reference.

Keeps raw counts, renames genes to the Ensembl IDs used by the Visium sections (same Cell Ranger feature
list), drops MT- genes (kidney rule), and uses library as the batch and the marker-based label as subclass.

Usage: placenta_prepare_reference.py <reference_annotation_dir> <project_root>
"""
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


def main():
    source, root = Path(sys.argv[1]), Path(sys.argv[2])
    genes = np.load(root / "prepared/full/gene_index.npz")
    reference = ad.read_h5ad(source / "reference.h5ad")
    if not np.array_equal(reference.var.gene_id.to_numpy(dtype=str), genes["gene_ids"]):
        raise ValueError("scRNA and Visium feature lists differ")
    values = reference.X.data
    if not (np.isfinite(values).all() and (values >= 0).all() and np.equal(values, np.floor(values)).all()):
        raise ValueError("Reference X is not raw counts")
    keep = ~pd.Index(genes["symbols"]).str.upper().str.startswith("MT-")
    reference = reference[:, keep].copy()
    reference.X = reference.X.tocsr().astype(np.float32)
    reference.var = pd.DataFrame({"gene_symbol": genes["symbols"][keep]},
                                 index=pd.Index(genes["gene_ids"][keep], name="gene_id"))
    support = pd.crosstab(reference.obs.label, reference.obs.donor)
    reference.obs = pd.DataFrame({"donor_id": reference.obs.donor.astype(str).to_numpy(),
                                  "batch": reference.obs.library.astype(str).to_numpy(),
                                  "subclass": reference.obs.label.astype(str).to_numpy()},
                                 index=reference.obs_names)
    reference.uns = {"provenance": {"source": str(source / "reference.h5ad"),
                                    "label": "marker-based annotation v1 (placenta_annotate_reference.py)",
                                    "batch": "library", "note": "same donors as the Visium sections; see notes"}}
    out = root / "prepared"
    reference.write_h5ad(out / "placenta_reference.h5ad.partial", compression="lzf")
    (out / "placenta_reference.h5ad.partial").replace(out / "placenta_reference.h5ad")
    support.to_csv(out / "reference_support.csv")
    summary = {"shape": list(reference.shape), "donors": int(reference.obs.donor_id.nunique()),
               "batches": int(reference.obs.batch.nunique()),
               "subclasses": sorted(reference.obs.subclass.unique().tolist())}
    (out / "reference_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
