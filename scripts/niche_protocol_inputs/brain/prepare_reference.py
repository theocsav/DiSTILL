"""Build a cortical pilot count reference from four public SEA-AD donor files."""

import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from brain_input_checks import sha256

ROOT = Path(__file__).resolve().parent
DONORS = ("H19.33.004", "H20.33.038", "H21.33.020", "H21.33.034")


def text_column(group, name):
    node = group[name]
    if isinstance(node, h5py.Dataset):
        return node.asstr()[:]
    categories = node["categories"].asstr()[:]
    codes = node["codes"][:]
    if (codes < 0).any():
        raise ValueError(f"Missing annotation in {name}")
    return categories[codes]


def read_reference(path, donor):
    with h5py.File(path, "r") as h5:
        layer = h5["layers/UMIs"]
        if layer.attrs["encoding-type"] != "csr_matrix":
            raise ValueError(f"Expected a CSR UMI layer in {path.name}")
        values = layer["data"][:]
        if not (np.isfinite(values).all() and (values >= 0).all() and np.equal(values, np.floor(values)).all()):
            raise ValueError(f"Invalid UMI counts in {path.name}")
        matrix = csr_matrix((values.astype(np.int32), layer["indices"][:], layer["indptr"][:]),
                            shape=tuple(layer.attrs["shape"]))
        obs = h5["obs"]
        if set(text_column(obs, "Donor ID")) != {donor}:
            raise ValueError(f"Donor identity mismatch in {path.name}")
        metadata = pd.DataFrame({"donor_id": donor, "subclass": text_column(obs, "Subclass")},
                                index=donor + ":" + text_column(obs, obs.attrs["_index"]))
        var = h5["var"]
        gene_id = text_column(var, "gene_ids")
        features = pd.DataFrame({"gene_symbol": text_column(var, var.attrs["_index"])},
                                index=pd.Index(gene_id, name="gene_id"))
    return ad.AnnData(matrix, obs=metadata, var=features)


def main():
    references = []
    inputs = []
    for donor in DONORS:
        path, = (ROOT / "sources").glob(f"{donor}_*.h5ad")
        data = read_reference(path, donor)
        inputs.append({"file": path.name, "donor": donor, "nuclei": data.n_obs, "sha256": sha256(path)})
        if references and not references[0].var_names.equals(data.var_names):
            raise ValueError("Reference donor input gene orders disagree")
        references.append(data)
    reference = ad.concat(references, merge="same")
    support = pd.crosstab(reference.obs.subclass, reference.obs.donor_id)
    retained = support.index[(support.gt(0).sum(axis=1) >= 3) & (support.sum(axis=1) >= 20)]
    keep_gene = ~reference.var.gene_symbol.str.startswith("MT-").to_numpy()
    reference = reference[reference.obs.subclass.isin(retained), keep_gene].copy()
    reference.uns["provenance"] = {"umi_source": "layers/UMIs", "donor_ids": list(DONORS),
                                   "subclass_min_nuclei": 20, "subclass_min_donors": 3}
    out = ROOT / "prepared"
    out.mkdir(exist_ok=True)
    reference.write_h5ad(out / "seaad_pilot_reference.h5ad.partial", compression="lzf")
    (out / "seaad_pilot_reference.h5ad.partial").replace(out / "seaad_pilot_reference.h5ad")
    support.assign(retained=support.index.isin(retained)).to_csv(out / "reference_support.csv")
    (out / "reference_sources.json").write_text(json.dumps(inputs, indent=2) + "\n", encoding="utf-8")
    print(reference.shape, f"{len(retained)} subclasses", support.sum().to_dict())


if __name__ == "__main__":
    main()
