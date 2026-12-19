"""Fit a frozen brain reference and infer spot abundances one section at a time."""

import argparse
import json
from pathlib import Path

import anndata as ad
from cell2location.models import Cell2location, RegressionModel
import numpy as np
import pandas as pd
import scvi
from brain_input_checks import sha256

ROOT = Path(__file__).resolve().parent


def signature_fit(source, out, epochs, gene_cap, accelerator):
    reference = ad.read_h5ad(source)
    gene_totals = np.asarray(reference.X.sum(axis=0)).ravel()
    positive_nuclei = np.asarray(reference.X.getnnz(axis=0)).ravel()
    mean_positive = np.divide(gene_totals, positive_nuclei, out=np.zeros_like(gene_totals, dtype=float),
                              where=positive_nuclei > 0)
    keep = (positive_nuclei >= 5) & ((positive_nuclei / reference.n_obs >= .03) | (mean_positive >= 1.12))
    genes = np.flatnonzero(keep)
    if gene_cap is not None:
        order = np.argsort(-gene_totals[genes], kind="stable")
        genes = np.sort(genes[order[:gene_cap]])
    if not len(genes):
        raise ValueError("No genes passed reference filtering")
    reference = reference[:, genes].copy()
    scvi.settings.seed = 42
    RegressionModel.setup_anndata(reference, batch_key="donor_id", labels_key="subclass")
    model = RegressionModel(reference)
    print(f"Training reference on {reference.shape}: {epochs} epochs", flush=True)
    model.train(max_epochs=epochs, batch_size=2500, lr=.002, accelerator=accelerator, device=1,
                default_root_dir=out / "training_logs")
    reference = model.export_posterior(reference, export_slot="brain_reference",
                                       add_to_varm=["means"],
                                       sample_kwargs={"num_samples": 50, "batch_size": 2500,
                                                      "accelerator": accelerator, "device": 1,
                                                      "return_sites": ["per_cluster_mu_fg", "detection_y_c"]})
    factors = reference.uns["brain_reference"]["factor_names"]
    signatures = reference.varm["means_per_cluster_mu_fg"]
    signatures = signatures.loc[:, [f"means_per_cluster_mu_fg_{label}" for label in factors]].copy()
    signatures.columns = factors
    if not np.isfinite(signatures).all().all() or (signatures <= 0).any().any():
        raise ValueError("Reference signatures are not finite and positive")
    model.save(out / "reference_model", overwrite=True)
    signatures.to_csv(out / "reference_signatures.csv.partial")
    (out / "reference_signatures.csv.partial").replace(out / "reference_signatures.csv")
    return signatures


def section_fit(source, out, signatures, epochs, expected_cells, accelerator):
    data = ad.read_h5ad(source)
    if not signatures.index.isin(data.var_names).all():
        raise ValueError(f"Missing reference genes in {source.name}")
    model_input = data[:, signatures.index].copy()
    scvi.settings.seed = 43
    Cell2location.setup_anndata(model_input)
    model = Cell2location(model_input, cell_state_df=signatures, N_cells_per_location=expected_cells,
                          detection_alpha=20)
    print(f"Inferring {source.stem} on {model_input.shape}: {epochs} epochs", flush=True)
    model.train(max_epochs=epochs, batch_size=1024, train_size=1, accelerator=accelerator, device=1,
                default_root_dir=out / "training_logs" / source.stem)
    model_input = model.export_posterior(model_input, export_slot="brain_spatial",
                                          add_to_obsm=["means"],
                                          sample_kwargs={"num_samples": 50, "batch_size": 1024,
                                                         "accelerator": accelerator, "device": 1,
                                                         "return_sites": ["w_sf"]})
    factors = model_input.uns["brain_spatial"]["factor_names"]
    abundance = model_input.obsm["means_cell_abundance_w_sf"]
    abundance = abundance.loc[:, [f"meanscell_abundance_w_sf_{label}" for label in factors]].copy()
    abundance.columns = factors
    if list(factors) != signatures.columns.tolist() or not data.obs_names.equals(abundance.index):
        raise ValueError("Posterior factor or spot order differs from input")
    if not np.isfinite(abundance).all().all() or (abundance < 0).any().any():
        raise ValueError("Invalid spatial posterior means")
    output = out / f"{source.stem}_abundances.npz"
    with output.with_suffix(".partial").open("wb") as staged:
        np.savez_compressed(staged, abundances=abundance.to_numpy(dtype=np.float32),
                            spot_ids=abundance.index.to_numpy(dtype=str), subclasses=np.array(factors, dtype=str),
                            spatial_sha256=sha256(source))
    output.with_suffix(".partial").replace(output)
    print(source.stem, "inferred", abundance.shape, "spot-by-subclass abundances", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Short runtime check on one pilot section.")
    parser.add_argument("--expected-cells", required=True, type=float)
    parser.add_argument("--accelerator", default="gpu", choices=["gpu", "cpu"])
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--reference-only", action="store_true")
    stages.add_argument("--section", help="Infer one prepared GEO section using an already saved reference.")
    args = parser.parse_args()
    if args.expected_cells <= 0 or not np.isfinite(args.expected_cells):
        raise ValueError("Expected cells per spot must be finite and positive")
    mode = "pilot" if args.pilot else "full"
    out = ROOT / "cell2location" / mode
    out.mkdir(parents=True, exist_ok=True)
    reference_epochs, section_epochs = (20, 20) if args.pilot else (500, 3000)
    inputs = sorted((ROOT / "prepared" / mode).glob("GSM*.h5ad"))
    if len(inputs) != (4 if args.pilot else 63):
        raise ValueError(f"Incomplete prepared {mode} cohort")
    if args.section:
        inputs = [path for path in inputs if path.stem == args.section]
        if len(inputs) != 1:
            raise ValueError(f"No section named {args.section} in {mode}")
    # Reference fit is shared. Each section then uses only its own counts and
    # these frozen signatures, so held-out sections cannot influence training abundance.
    reference = ROOT / "prepared/seaad_pilot_reference.h5ad"
    gene_cap = 2000 if args.pilot else None
    settings = {"reference_sha256": sha256(reference), "reference_epochs": reference_epochs,
                "section_epochs": section_epochs, "expected_cells": args.expected_cells,
                "reference_gene_cap": gene_cap, "posterior_samples": 50}
    manifest_path = out / "fit_settings.json"
    signature_path = out / "reference_signatures.csv"
    if manifest_path.exists():
        prior = json.loads(manifest_path.read_text(encoding="utf-8"))
        signature_hash = prior.pop("signature_sha256")
        if prior != settings or sha256(signature_path) != signature_hash:
            raise ValueError(f"Saved reference or fit settings differ under {out}")
        signatures = pd.read_csv(signature_path, index_col=0)
    else:
        if args.section:
            raise FileNotFoundError("Run --reference-only to save the reference before section-specific inference")
        signatures = signature_fit(reference, out, reference_epochs, gene_cap, args.accelerator)
        manifest_path.write_text(json.dumps({**settings, "signature_sha256": sha256(signature_path)},
                                            indent=2) + "\n", encoding="utf-8")
    if args.reference_only:
        return
    for path in (inputs[:1] if args.pilot else inputs):
        previous = out / f"{path.stem}_abundances.npz"
        if previous.exists():
            with np.load(previous) as old:
                if str(old["spatial_sha256"]) != sha256(path) or not np.array_equal(
                        old["subclasses"], signatures.columns.to_numpy()):
                    raise ValueError(f"Cached posterior doesn't match current inputs for {path.name}")
            print("Verified existing", previous.name, flush=True)
            continue
        section_fit(path, out, signatures, section_epochs, args.expected_cells, args.accelerator)


if __name__ == "__main__":
    main()
