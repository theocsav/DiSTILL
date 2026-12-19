"""Fit a frozen cell2location reference once, then infer each Visium section on its own (skin settings).

DiSTILL ``visium_cell2loc`` stage. Ported from ``deliverables/kidney_kpmp_visium/kidney_cell2location.py``
(placenta used an identical copy); the only change is that the reference file name is an argument
(``--reference-name``: kidney_reference.h5ad, placenta_reference.h5ad, ...).

Skin protocol settings: reference gene filter (5 cells, 3%, 1.12), RegressionModel 500 epochs, lr 0.002,
batch 2500, 1000 posterior samples; Cell2location per section with N_cells_per_location=1,
detection_alpha=20 (default), 3000 epochs, full batch, 500 posterior samples.

Usage: visium_section_cell2location.py <project_root> --reference-name <file>.h5ad --reference-only
       visium_section_cell2location.py <project_root> --reference-name <file>.h5ad --section <section id>
"""

import argparse
import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

SETTINGS = {"reference_epochs": 500, "reference_samples": 1000, "section_epochs": 3000, "section_samples": 500,
            "n_cells_per_location": 1.0, "detection_alpha": 20.0,
            "gene_filter": {"cell_count_cutoff": 5, "cell_percentage_cutoff2": 0.03, "nonz_mean_cutoff": 1.12}}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def signature_fit(source, out, accelerator, epochs):
    from cell2location.models import RegressionModel
    from cell2location.utils.filtering import filter_genes
    import scvi
    reference = ad.read_h5ad(source)
    selected = filter_genes(reference, **SETTINGS["gene_filter"])
    reference = reference[:, selected].copy()
    scvi.settings.seed = 42
    RegressionModel.setup_anndata(reference, batch_key="batch", labels_key="subclass")
    model = RegressionModel(reference)
    print(f"Training reference on {reference.shape}: {epochs} epochs", flush=True)
    model.train(max_epochs=epochs, batch_size=2500, train_size=1, lr=.002, accelerator=accelerator)
    pd.DataFrame(model.history["elbo_train"]).to_csv(out / "reference_history.csv")
    reference = model.export_posterior(reference, sample_kwargs={
        "num_samples": SETTINGS["reference_samples"], "batch_size": 2500, "accelerator": accelerator})
    factors = reference.uns["mod"]["factor_names"]
    signatures = reference.varm["means_per_cluster_mu_fg"][[f"means_per_cluster_mu_fg_{f}" for f in factors]].copy()
    signatures.columns = factors
    if not np.isfinite(signatures).all().all() or (signatures <= 0).any().any():
        raise ValueError("Reference signatures are not finite and positive")
    model.save(str(out / "reference_model"), overwrite=True)
    signatures.to_csv(out / "reference_signatures.csv.partial")
    (out / "reference_signatures.csv.partial").replace(out / "reference_signatures.csv")
    return signatures


def section_fit(source, out, signatures, accelerator, epochs):
    from cell2location.models import Cell2location
    import scvi
    data = ad.read_h5ad(source)
    if not signatures.index.isin(data.var_names).all():
        raise ValueError(f"Missing reference genes in {source.name}")
    model_input = data[:, signatures.index].copy()
    scvi.settings.seed = 43
    Cell2location.setup_anndata(model_input)
    model = Cell2location(model_input, cell_state_df=signatures,
                          N_cells_per_location=SETTINGS["n_cells_per_location"],
                          detection_alpha=SETTINGS["detection_alpha"])
    print(f"Inferring {source.stem} on {model_input.shape}: {epochs} epochs", flush=True)
    model.train(max_epochs=epochs, batch_size=None, train_size=1, accelerator=accelerator)
    loss = model.history["elbo_train"].iloc[:, 0].to_numpy(float)
    if not np.isfinite(loss).all():
        raise ValueError("Non-finite training loss")
    model_input = model.export_posterior(model_input, sample_kwargs={
        "num_samples": SETTINGS["section_samples"], "batch_size": model_input.n_obs, "accelerator": accelerator})
    factors = list(model_input.uns["mod"]["factor_names"])
    abundance = np.asarray(model_input.uns["mod"]["post_sample_means"]["w_sf"])
    if (factors != signatures.columns.tolist() or abundance.shape != (data.n_obs, len(factors))
            or not np.isfinite(abundance).all() or (abundance < 0).any()):
        raise ValueError("Invalid spatial posterior")
    output = out / f"{source.stem}_abundances.npz"
    with output.with_suffix(".partial").open("wb") as staged:
        np.savez_compressed(staged, abundances=abundance.astype(np.float32),
                            spot_ids=data.obs_names.to_numpy(dtype=str), subclasses=np.array(factors, dtype=str),
                            spatial_sha256=sha256(source), final_elbo=loss[-1])
    output.with_suffix(".partial").replace(output)
    print(source.stem, "inferred", abundance.shape, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reference-name", required=True, help="Reference h5ad under <root>/prepared/.")
    parser.add_argument("--accelerator", default="gpu", choices=["gpu", "cpu"])
    parser.add_argument("--smoke", action="store_true", help="20-epoch fits on prepared/smoke, output cell2location/smoke.")
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--reference-only", action="store_true")
    stage.add_argument("--section")
    args = parser.parse_args()
    mode = "smoke" if args.smoke else "full"
    prepared = args.root / "prepared"
    out = args.root / "cell2location" / mode
    out.mkdir(parents=True, exist_ok=True)
    ref_epochs, sec_epochs = (5, 20) if args.smoke else (SETTINGS["reference_epochs"], SETTINGS["section_epochs"])
    reference = prepared / ("smoke_reference.h5ad" if args.smoke else args.reference_name)
    settings = {**SETTINGS, "reference_sha256": sha256(reference), "reference_epochs": ref_epochs,
                "section_epochs": sec_epochs}
    manifest, signature_path = out / "fit_settings.json", out / "reference_signatures.csv"
    if args.reference_only:
        if manifest.exists():
            raise FileExistsError(f"{manifest} exists; the reference is fitted once")
        signature_fit(reference, out, args.accelerator, ref_epochs)
        manifest.write_text(json.dumps({**settings, "signature_sha256": sha256(signature_path)}, indent=2) + "\n",
                            encoding="utf-8")
        return
    prior = json.loads(manifest.read_text(encoding="utf-8"))
    if prior.pop("signature_sha256") != sha256(signature_path) or prior != settings:
        raise ValueError("Saved reference or fit settings differ")
    signatures = pd.read_csv(signature_path, index_col=0)
    source = prepared / mode / f"{args.section}.h5ad"
    if (out / f"{args.section}_abundances.npz").exists():
        print("Already done", args.section)
        return
    section_fit(source, out, signatures, args.accelerator, sec_epochs)


if __name__ == "__main__":
    main()
