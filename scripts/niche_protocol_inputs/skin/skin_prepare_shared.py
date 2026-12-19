"""Convert the accepted ICBCB skin inputs into the shared protocol format (one h5ad + abundance npz per sample).

Inputs: the raw spot counts, the archived A2 spot/FOV tables, and the 14 section-wise cell2location outputs
used for the revised manuscript. Two coordinate versions:

  archived  pixels / (1335.53 px per 1000 um), the scale skin used for every sample. The 1000 um tiles then
            reproduce the archived 225 pseudo-FOVs exactly; this is the accepted-paper setting.
  physical  pixels * 55 um / spot width of that sample. Sample images differ in resolution (spot width
            56-139 px), so the archived tiles span ~400-1050 um of tissue; this version makes every tile
            1000 um of tissue. Sensitivity only.

The neighbour radius (2 x spot diameter) is the same in both, because each sample keeps its own spot size.

Usage: skin_prepare_shared.py <raw.h5ad> <archive_dir> <section_abundances_dir> <out_dir> {archived,physical}
"""

import hashlib
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

LABELS = {"HC": "HC", "SSc": "SSc"}
VISIUM_SPOT_UM = 55.0


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    raw_path, archive, abund_dir, out = (Path(a) for a in sys.argv[1:5])
    mode = sys.argv[5]
    if mode not in ("archived", "physical"):
        raise ValueError(mode)
    obs = pd.read_csv(archive / "post_nmf_obs.csv")
    fov_meta = pd.read_csv(archive / "fov_metadata_qc.csv", index_col="fov_key")
    states = pd.read_csv(archive / "reference.csv", index_col=0, nrows=0).columns
    raw = ad.read_h5ad(raw_path)
    if not raw.obs_names.is_unique or not set(obs.unique_cell_id) <= set(raw.obs_names):
        raise ValueError("Raw counts do not cover the archived spots")
    prepared, abund = out / "prepared", out / "abund"
    prepared.mkdir(parents=True)
    abund.mkdir()
    pd.DataFrame(columns=states).rename_axis("gene").to_csv(abund / "reference_signatures.csv")
    rows = []
    for sample, part in obs.groupby("patient", sort=False):
        tile_px = float(part.pseudo_fov_tile_px.iloc[0])
        diameter_px = np.sqrt(4 * part.Area.to_numpy(float) / np.pi)
        px_per_um = tile_px / 1000 if mode == "archived" else float(np.median(diameter_px)) / VISIUM_SPOT_UM
        xy = part[["CenterX_global_px", "CenterY_global_px"]].to_numpy(float) / px_per_um
        if mode == "archived":
            fov = part.fov_key.to_numpy()
        else:
            tile = np.floor((xy - xy.min(axis=0)) / 1000).astype(int)
            fov = np.array([f"{sample}_mm{x}_{y}" for x, y in tile])
        label = fov_meta.loc[part.fov_key, "Disease_State"].unique()
        if len(label) != 1:
            raise ValueError(f"Mixed labels in {sample}")
        section = raw[part.unique_cell_id.to_numpy()].copy()
        section.X = sparse.csr_matrix(section.X)
        section.obs = pd.DataFrame({"fov": fov, "spot_diameter_um": diameter_px / px_per_um},
                                   index=pd.Index(part.unique_cell_id.to_numpy(), name="spot_id"))
        section.var = pd.DataFrame({"gene_symbol": section.var_names.astype(str)}, index=section.var_names)
        section.obsm = {"spatial_um": xy}
        section.uns = {"source": {"sample": sample, "mode": mode, "px_per_um": px_per_um, "tile_px": tile_px}}
        path = prepared / f"{sample}.h5ad"
        section.write_h5ad(path)
        table = pd.read_csv(abund_dir / sample / "abundance.csv", index_col="unique_cell_id",
                            float_precision="round_trip")
        summary = json.loads((abund_dir / sample / "summary.json").read_text())
        if summary["section"] != sample or summary["abundance_sha256"] != sha256(abund_dir / sample / "abundance.csv"):
            raise ValueError(f"Abundance identity check failed for {sample}")
        if not table.columns.equals(states):
            raise ValueError("State order differs")
        values = table.loc[section.obs_names].to_numpy(dtype=np.float32)
        np.savez_compressed(abund / f"{sample}_abundances.npz", abundances=values,
                            spot_ids=section.obs_names.to_numpy(dtype=str), subclasses=states.to_numpy(dtype=str),
                            spatial_sha256=sha256(path))
        rows.append({"gsm": sample, "donor": sample, "slide": sample, "diagnosis": LABELS[label[0]],
                     "spots": section.n_obs, "pseudo_fovs": int(pd.Series(fov).nunique()),
                     "px_per_um": px_per_um, "spot_width_px": float(np.median(diameter_px)),
                     "tile_tissue_um": tile_px / (float(np.median(diameter_px)) / VISIUM_SPOT_UM)})
        print(sample, section.shape, rows[-1]["pseudo_fovs"], flush=True)
    qc = pd.DataFrame(rows)
    qc.to_csv(prepared / "section_qc.csv", index=False)
    folds = [{"test_slides": [s], "train_donors": [d for d in qc.donor if d != s], "test_donors": [s]}
             for s in sorted(qc.donor)]
    (prepared / "folds.json").write_text(json.dumps({"primary": folds}, indent=2) + "\n")
    print(qc.to_string(index=False))


if __name__ == "__main__":
    main()
