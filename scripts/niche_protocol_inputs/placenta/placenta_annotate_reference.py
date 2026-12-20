"""Marker-based annotation of the GSE319236 placenta (PVBP) scRNA-seq, for use as a cell2location reference.

Why: the authors deposited counts but not their cell annotations (we asked them; if their labels arrive they
replace these, and these become a sensitivity check). Marker genes are taken from the authors' own
annotation notebook (sources/sc-FMI-all-dotplots-2025-05-21.md) plus standard canonical markers, listed below.

Procedure (fixed before looking at any cluster):
  1. Load every placental villi/basal plate library (sc-AB*, sc-AB2*) with its donor ID.
  2. Cell QC: >=200 genes, <=20% mitochondrial counts, >=500 UMIs.
  3. Stage 1, compartments: log-normalize, 3000 HVGs, 50 PCs, k-means (k=60, seed 0) over-clustering; each
     cluster gets the compartment whose marker score (scanpy score_genes, averaged over the cluster) is highest.
  4. Stage 2, cell types: within each compartment, re-select HVGs, PCA, k-means (k=25 or fewer); each cluster
     gets the cell type whose marker score is highest among that compartment's types.
  5. A cluster is "unassigned" when its best score is <= 0 (no marker set above background) or the margin over
     the runner-up is below 0.05 (mixed / doublet-like). Erythroid and platelet clusters are recorded but not
     kept in the reference (not nucleated tissue cells; mostly maternal blood).
  6. Keep types with >=20 cells from >=3 donors (kidney/brain reference rule).
Outputs: reference.h5ad (raw counts, obs: donor, library, compartment, label), and an annotation report with
per-cluster marker means, scores and margins so every assignment can be reviewed.

Usage: placenta_annotate_reference.py <raw_dir> <out_dir>
"""
import json
import re
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import io, sparse
from sklearn.cluster import KMeans

SEED = 0
MIN_GENES, MAX_MT, MIN_UMI = 200, 20.0, 500
N_HVG, N_PCS, K_STAGE1, K_STAGE2 = 3000, 50, 60, 25
MIN_MARGIN = 0.05
MIN_CELLS, MIN_DONORS = 20, 3

COMPARTMENTS = {
    "Trophoblast": ["KRT7", "GATA3", "PAGE4", "PEG10", "CGA", "HLA-G", "TFAP2A", "KRT8", "KRT19"],
    "Stromal": ["COL1A1", "COL1A2", "COL6A2", "DCN", "PECAM1", "CDH5", "ACTA2", "IGFBP1", "PDGFRA"],
    "Lymphoid": ["CD3D", "CD3E", "CD2", "NKG7", "GNLY", "MS4A1", "CD79A", "MZB1", "IL7R"],
    "Myeloid": ["CD14", "LYZ", "C1QA", "CD68", "TYROBP", "FCER1G", "CD163", "TPSAB1", "CPA3"],
    "Erythroid": ["HBB", "HBA1", "HBA2", "ALAS2"],
    "Platelet": ["PPBP", "PF4", "GP9", "ITGA2B"],
}
CELL_TYPES = {
    "Trophoblast": {
        "STB": ["CGA", "CYP19A1", "ERVW-1", "ERVFRD-1", "KISS1", "CSH1", "CSH2", "GH2", "PSG4"],
        "CTB": ["PAGE4", "PEG10", "LDHB", "PARP1", "TP63", "ITGB6", "TEAD4"],
        "EVT": ["HLA-G", "PAPPA2", "DIO2", "AOC1", "ASCL2", "NOTUM", "ITGA5", "PRG2"],
        "SC-trophoblast": ["KRT14", "KRT17", "KRT6A", "LAMB3"],
    },
    "Stromal": {
        "Endothelial": ["PECAM1", "CDH5", "TIE1", "CD34", "VWF", "CLDN5"],
        "Decidual stromal": ["IGFBP1", "PRL", "IL1RL1", "DKK1", "IGFBP6", "IGFBP2"],
        "Fibroblast": ["COL1A1", "COL1A2", "COL6A2", "PDGFRA", "DCN", "LUM"],
        "Smooth muscle": ["MYH11", "ACTA2", "LMOD1", "OXTR", "CNN1", "DES"],
        "Epithelium": ["EPCAM", "MUC16", "MUC1", "PAEP"],
    },
    "Lymphoid": {
        "T": ["CD3D", "CD3E", "CD3G", "IL7R", "TRAC", "CD2"],
        "NK": ["NKG7", "GNLY", "KLRD1", "NCAM1", "KLRC1", "PRF1"],
        "B": ["MS4A1", "CD79A", "CD19", "BANK1", "CD79B"],
        "Plasma": ["MZB1", "JCHAIN", "XBP1", "IGHG1", "PRDM1"],
    },
    "Myeloid": {
        "Monocyte": ["CD14", "VCAN", "S100A8", "S100A9", "FCN1"],
        "Macrophage": ["C1QA", "C1QC", "CD68", "CD163", "APOE", "MRC1", "FOLR2", "LYVE1"],
        "Dendritic": ["CLEC9A", "CD1C", "CLEC10A", "LAMP3", "FCER1A"],
        "pDC": ["LILRA4", "IL3RA", "PLD4"],
        "Mast": ["TPSAB1", "CPA3", "MS4A2", "KIT"],
        "Neutrophil": ["FCGR3B", "CXCR2", "CSF3R", "CD177"],
    },
}
DROP_COMPARTMENTS = ("Erythroid", "Platelet")
LIBRARY = re.compile(r"^(GSM\d+)_(F[A-Z]+)-sc-(AB2?)-gex(?:-(\d|reprep))?_matrix\.mtx\.gz$")


def load(raw):
    parts = []
    for mtx in sorted(raw.glob("GSM*_F*-sc-AB*-gex*_matrix.mtx.gz")):
        m = LIBRARY.match(mtx.name)
        if not m:
            raise ValueError(f"Unexpected library name {mtx.name}")
        stem = mtx.name[: -len("_matrix.mtx.gz")]
        x = io.mmread(mtx).T.tocsr().astype(np.float32)
        feats = pd.read_csv(raw / f"{stem}_features.tsv.gz", sep="\t", header=None)
        bcs = pd.read_csv(raw / f"{stem}_barcodes.tsv.gz", sep="\t", header=None)[0].astype(str)
        if len(feats.columns) >= 3:
            feats = feats[feats[2] == "Gene Expression"] if (feats[2] == "Gene Expression").any() else feats
            x = x[:, feats.index.to_numpy()]
        a = ad.AnnData(x, var=pd.DataFrame({"gene_id": feats[0].to_numpy()}, index=feats[1].astype(str).to_numpy()))
        a.var_names_make_unique()
        library = stem.split("_", 1)[1]
        a.obs_names = [f"{library}:{b}" for b in bcs]
        a.obs["library"], a.obs["donor"], a.obs["gsm"] = library, m.group(2), m.group(1)
        parts.append(a)
    if not parts:
        raise FileNotFoundError("No PVBP scRNA libraries found")
    genes = parts[0].var_names
    for p in parts[1:]:
        if not p.var_names.equals(genes):
            raise ValueError("Feature lists differ between libraries")
    out = ad.concat(parts, join="outer", merge="same")
    out.var["gene_id"] = parts[0].var.gene_id.to_numpy()
    return out


def embed(a, n_hvg, n_pcs):
    b = a.copy()
    sc.pp.normalize_total(b, target_sum=1e4)
    sc.pp.log1p(b)
    sc.pp.highly_variable_genes(b, n_top_genes=n_hvg, flavor="seurat", batch_key=None)
    hv = b[:, b.var.highly_variable].copy()
    sc.pp.scale(hv, max_value=10)
    sc.tl.pca(hv, n_comps=min(n_pcs, hv.n_obs - 1, hv.n_vars - 1), random_state=SEED)
    return b, hv.obsm["X_pca"]


def score_clusters(lognorm, clusters, sets):
    present = {k: [g for g in v if g in lognorm.var_names] for k, v in sets.items()}
    for k, v in present.items():
        if len(v) < 2:
            raise ValueError(f"Marker set {k} has fewer than 2 genes in the data: {v}")
        sc.tl.score_genes(lognorm, v, score_name=f"score_{k}", random_state=SEED)
    scores = lognorm.obs[[f"score_{k}" for k in sets]].copy()
    scores.columns = list(sets)
    means = scores.groupby(clusters).mean()
    ranked = np.sort(means.to_numpy(), axis=1)
    table = means.copy()
    table["best"] = means.idxmax(axis=1)
    table["best_score"] = ranked[:, -1]
    table["margin"] = ranked[:, -1] - ranked[:, -2]
    table["n_cells"] = pd.Series(clusters).value_counts().reindex(means.index).to_numpy()
    table["assigned"] = np.where((table.best_score > 0) & (table.margin >= MIN_MARGIN), table.best, "unassigned")
    genes = sorted({g for v in present.values() for g in v})
    x = lognorm[:, genes].X
    x = x.toarray() if sparse.issparse(x) else np.asarray(x)
    marker_means = pd.DataFrame(x, columns=genes).groupby(np.asarray(clusters)).mean()
    return table, marker_means


def kmeans(pcs, k):
    k = min(k, max(2, len(pcs) // 50))
    return KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(pcs).astype(str)


def main():
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=False)
    a = load(raw)
    n_loaded = a.n_obs
    a.var["mt"] = a.var_names.str.startswith("MT-")
    sc.pp.calculate_qc_metrics(a, qc_vars=["mt"], inplace=True, percent_top=None, log1p=False)
    keep = (a.obs.n_genes_by_counts >= MIN_GENES) & (a.obs.pct_counts_mt <= MAX_MT) & (a.obs.total_counts >= MIN_UMI)
    a = a[keep.to_numpy()].copy()

    lognorm, pcs = embed(a, N_HVG, N_PCS)
    c1 = np.array([f"s1_{c}" for c in kmeans(pcs, K_STAGE1)])
    t1, m1 = score_clusters(lognorm, c1, COMPARTMENTS)
    a.obs["stage1_cluster"] = c1
    a.obs["compartment"] = pd.Series(c1, index=a.obs_names).map(t1.assigned).to_numpy()

    a.obs["label"] = "unassigned"
    a.obs["stage2_cluster"] = ""
    reports2, markers2 = [], []
    for comp, types in CELL_TYPES.items():
        idx = np.flatnonzero(a.obs.compartment.to_numpy() == comp)
        if len(idx) < 100:
            continue
        sub = a[idx].copy()
        sub_log, sub_pcs = embed(sub, 2000, 30)
        c2 = np.array([f"{comp}_{c}" for c in kmeans(sub_pcs, K_STAGE2)])
        t2, m2 = score_clusters(sub_log, c2, types)
        a.obs.iloc[idx, a.obs.columns.get_loc("stage2_cluster")] = c2
        a.obs.iloc[idx, a.obs.columns.get_loc("label")] = pd.Series(c2).map(t2.assigned).to_numpy()
        reports2.append(t2.assign(compartment=comp))
        markers2.append(m2)

    support = pd.crosstab(a.obs.label, a.obs.donor)
    eligible = support.index[(support.sum(axis=1) >= MIN_CELLS) & (support.gt(0).sum(axis=1) >= MIN_DONORS)]
    kept_labels = [l for l in eligible if l != "unassigned"]
    ref = a[a.obs.label.isin(kept_labels).to_numpy()].copy()
    ref.obs["label"] = ref.obs.label.astype("category")
    ref.obs = ref.obs[["library", "donor", "gsm", "compartment", "label", "stage1_cluster", "stage2_cluster",
                       "total_counts", "n_genes_by_counts", "pct_counts_mt"]]
    ref.write_h5ad(out / "reference.h5ad", compression="gzip")

    t1.to_csv(out / "stage1_cluster_scores.csv")
    m1.to_csv(out / "stage1_cluster_marker_means.csv")
    pd.concat(reports2).to_csv(out / "stage2_cluster_scores.csv")
    pd.concat(markers2).to_csv(out / "stage2_cluster_marker_means.csv")
    support.to_csv(out / "label_support_by_donor.csv")
    a.obs[["library", "donor", "compartment", "label", "stage1_cluster", "stage2_cluster"]].to_csv(
        out / "all_cell_labels.csv.gz")
    summary = {
        "libraries": sorted(a.obs.library.unique().tolist()),
        "donors": sorted(a.obs.donor.unique().tolist()),
        "cells_loaded": int(n_loaded), "cells_after_qc": int(a.n_obs), "cells_in_reference": int(ref.n_obs),
        "compartments": a.obs.compartment.value_counts().to_dict(),
        "labels_all": a.obs.label.value_counts().to_dict(),
        "labels_kept": sorted(kept_labels),
        "dropped_compartments": list(DROP_COMPARTMENTS),
        "settings": {"min_genes": MIN_GENES, "max_mt": MAX_MT, "min_umi": MIN_UMI, "n_hvg": N_HVG, "n_pcs": N_PCS,
                     "k_stage1": K_STAGE1, "k_stage2": K_STAGE2, "min_margin": MIN_MARGIN,
                     "min_cells": MIN_CELLS, "min_donors": MIN_DONORS, "seed": SEED},
        "markers": {"compartments": COMPARTMENTS, "cell_types": CELL_TYPES},
    }
    (out / "annotation_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("cells_loaded", "cells_after_qc", "cells_in_reference",
                                              "compartments", "labels_all", "labels_kept")}, indent=1))


if __name__ == "__main__":
    main()
