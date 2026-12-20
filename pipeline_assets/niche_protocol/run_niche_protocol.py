"""Score a control-versus-case Visium cohort with the accepted SSc skin protocol (DiSTILL ``niche_protocol`` stage).

Ported from ``deliverables/brain_visium_feasibility/run_skin_protocol_comparison.py``. Only the import
header and the argument defaults differ: the brain-relative default paths are gone, so ``--prepared``,
``--abundances`` and (unless ``--rank`` is given) ``--rank-file`` must be passed. The analysis is unchanged.

Written for brain (GSE307403, NTC vs SCZ, the defaults) and reused for kidney (KPMP; --design picks a
contrast from folds.json and --control/--case name its labels). Labels are mapped to the roles
"control" and "case" on loading; predictions keep the original label in the ``diagnosis`` column.

This mirrors ``deliverables/ssc_icbcb_2027_revision/run_comparison.py`` in its
``sectionwise`` mode. That mode uses section-wise cell2location with one frozen reference,
fits NMF on training samples only, filters genes on raw-spot support, trains weighted
logistic regression on FOV rows, averages held-out FOV probabilities within each sample and
thresholds at 0.5. Brain-specific choices are recorded in ``PROTOCOL`` and in ``run.json``.

On top of the skin core, ``compare`` can run robustness checks that leave the core unchanged
(see ``ROBUSTNESS``): a QC-only arm, a spatial-shuffle control for enrichment, a label
permutation test, repeated grouped splits, nested tuning of C, and other pseudo-FOV sizes.

Stages:
  select-rank   KL-NMF rank sweep over k=2..20 using the skin 75%-improvement rule.
  compare       Score the C/E/G arms (plus Q) on the primary leave-one-slide-out folds.
"""

import argparse
from itertools import combinations  # noqa: F401  (kept for callers that import it from here)
import inspect
import json
import os
from pathlib import Path
import sys
import warnings

import anndata as ad
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import NMF
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, log_loss,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
# The runner copies the spatial feature builder next to this script; inside the repository it lives in scripts/.
for _path in (HERE, HERE.parents[1] / "scripts"):
    if (_path / "controlled_rank_generic_fov_features.py").exists():
        sys.path.insert(0, str(_path))
        break
from controlled_rank_generic_fov_features import build_spatial_features  # noqa: E402


def sha256(path):
    """Hex SHA-256 of a file (same as brain_input_checks.sha256)."""
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

CONTROL, CASE = "control", "case"  # internal roles; cohort labels are mapped on loading
# Skin settings, copied from ssc_icbcb_2027_revision/run_comparison.py and corrected_a2_classifier.py.
NMF_SEED, NMF_MAX_ITER, NMF_TOL, NMF_EPS = 2, 5000, 1e-4, 1e-8
RANK_GRID, RANK_RUNS, RANK_TARGET = tuple(range(2, 21)), 10, 0.75
TOP_PER_FACTOR = GENE_BUDGET = 20
MIN_DETECTION_FRACTION, MIN_SAMPLE_SUPPORT = 0.10, 2
LR_C, LR_MAX_ITER, LR_SEED, THRESHOLD = 1.0, 5000, 42, 0.5
# Classifier sensitivity (--classifier). Settings copied from the skin classifier comparison
# (ssc_additional_classifier_comparison_20261103_v1/run_experiment2.py); "logistic" is the protocol.
CLASSIFIERS = {
    "logistic": "LogisticRegression(C=1, l2, lbfgs, max_iter=5000, seed=42); predicted probability",
    "linear_svm": "LinearSVC(C=1, seed=42); FOV score = logistic(decision margin), so 0.5 = margin 0; not calibrated",
    "rbf_svm": "SVC(rbf, C=1, gamma=scale, seed=42); FOV score = logistic(decision margin); not calibrated",
    "random_forest": "RandomForestClassifier(300 trees, max_features=sqrt, seed=42); predicted probability",
    "mlp": "MLPClassifier(one hidden layer of 16, alpha=0.01, max_iter=500, seed=42); predicted probability; "
           "sample_weight used when scikit-learn supports it (>=1.7)",
}
CLASSIFIER = "logistic"
BOOTSTRAP_DRAWS, BOOTSTRAP_SEED = 10_000, 20261028
# Skin kept every pseudo-FOV, including one-spot FOVs.
MIN_SPOTS_PER_FOV = 1
TILE_UM = 1000
ARMS = ("C", "E", "G", "CE", "CG", "EG", "CEG")
# Robustness additions (not part of the skin core).
QC_ARM = "Q"
SHUFFLE_ARMS = ("Es", "EsG", "CEsG")
PERMUTATION_SEED, SHUFFLE_SEED, SPLIT_SEED = 20261218, 20261219, 20261220
C_GRID = (0.01, 0.1, 1.0, 10.0)
PRIMARY_CONTRAST = ("EG", "G")

PROTOCOL = {
    "source_protocol": "ssc_icbcb_2027_revision/run_comparison.py, sectionwise mode",
    "same_as_skin": [
        "section-wise cell2location with one frozen reference",
        "KL NMF (nndsvda, mu, seed 2, max_iter 5000, tol 1e-4, +1e-8) fit on training spots only; "
        "held-out spots use transform(); dominant factor per spot",
        "rank by the smallest k in 2..20 whose mean reconstruction error reaches 75% of the k=2 to k=20 reduction, "
        "10 seeds per k, using all samples without labels",
        "composition = factor fraction per pseudo-FOV",
        "enrichment = log2((O+1)/(T p_i p_j + 1)), radius 2 x spot diameter, self-edge excluded, "
        "unique i<=j pairs after a reciprocity check; neighbors are searched only among spots of the same "
        "pseudo-FOV, so spots across a tile boundary never contribute (ICBCB reviewer 1, comment 1)",
        "factor-gene features = raw-count spot means per factor and pseudo-FOV, empty factor-FOVs encoded as 0, MT- genes excluded",
        "gene eligibility: positive in >=10% of the factor's training spots and in >=2 training samples",
        "gene ranking: |SMD| of sample-equal training means; top 20 per factor, then top 20 overall",
        "FOV-row weights balance classes, samples within class, and FOVs within sample",
        "weighted StandardScaler + L2 logistic regression (C=1, lbfgs, 5000 iterations, seed 42)",
        "held-out FOV probabilities averaged per sample and thresholded at 0.5",
        "all seven nonempty C/E/G combinations",
        "10,000 class-stratified sample resamples of frozen predictions (PCG64 seed 20261028)",
        "held-out mutation check on one fold",
    ],
    "brain_differences": [
        "unit: donor (one section per donor), labels NTC=control role (HC), SCZ=case role (SSc)",
        "folds: leave-one-slide-out (4 donors per held-out slide), because donors share Visium slides",
        "coordinates: Visium array grid in micrometres with a 55 um spot diameter, in place of skin's pixel area",
        "pseudo-FOVs: 1000 um square tiles, floor((grid - section minimum) / 1000 um), the same size as skin",
        "rank: chosen once from all donors without labels, as in skin; cell2location and NMF are otherwise "
        "inductive (reviewer 2, comment 1)",
        "an additional slide-block bootstrap for the primary contrast, because donors cluster by slide",
    ],
}

ROBUSTNESS = {
    "primary_contrast": "EG vs G, balanced accuracy and AUC, declared before any robustness run; "
                        "every other contrast is secondary",
    "qc_arm": "Q = log spots per pseudo-FOV, mean log1p UMIs and mean log1p detected genes per spot "
              "(all genes, before MT- removal); measures how far batch or depth alone separates the classes",
    "spatial_shuffle": "within every pseudo-FOV the dominant-factor labels are permuted across spots (positions "
                       "fixed), so composition is unchanged and only the spatial arrangement is destroyed; "
                       "enrichment is recomputed and the Es, EsG and CEsG arms are refit with the true labels. "
                       "p = (1 + #{shuffle >= observed}) / (1 + shuffles)",
    "label_permutation": "donor labels permuted globally, the same permutation used in every fold; NMF, "
                         "composition, enrichment and gene eligibility are label-free and reused; gene ranking "
                         "and all classifiers are refit. p = (1 + #{permutation >= observed}) / (1 + permutations)",
    "repeated_splits": "StratifiedGroupKFold over donors grouped by slide, several shuffled repeats; the whole "
                       "pipeline including NMF is refit per fold; reports the spread of every arm and of EG-G",
    "tuned_c": "sensitivity only: C chosen per arm and outer fold from {0.01, 0.1, 1, 10} by inner "
               "leave-one-slide-out donor-level log loss, with genes re-ranked on each inner training set",
    "tile_um": "pseudo-FOV edge length; 1000 um is the skin setting, other sizes are sensitivity runs",
}


# ---------------------------------------------------------------------------- inputs

def read_abundance(path, counts_path, obs_names, subclasses):
    digest = sha256(counts_path)
    with np.load(path) as source:
        if (str(source["spatial_sha256"]) != digest or
                not np.array_equal(source["spot_ids"], obs_names.to_numpy()) or
                not np.array_equal(source["subclasses"], subclasses)):
            raise ValueError(f"Count/abundance provenance mismatch for {path.name}")
        return source["abundances"].astype(np.float64)


def feature_gene_names(var):
    symbols = var.gene_symbol.astype(str)
    duplicated = symbols.duplicated(keep=False)
    return pd.Index(np.where(duplicated, symbols + "|" + var.index.astype(str), symbols))


def load_cohort(prep, abund_dir, qc, donors, *, with_counts=True, expression="raw"):
    subclasses = pd.read_csv(abund_dir / "reference_signatures.csv", index_col=0).columns.to_numpy()
    obs_parts, abundance_parts, count_parts, expr_parts = [], [], [], []
    var = keep = None
    for donor in donors:
        gsm = qc.at[donor, "gsm"]
        path = prep / f"{gsm}.h5ad"
        section = ad.read_h5ad(path, backed=None if with_counts else "r")
        try:
            abundance_parts.append(read_abundance(abund_dir / f"{gsm}_abundances.npz", path,
                                                  section.obs_names, subclasses))
            xy = np.asarray(section.obsm["spatial_um"], dtype=float)
            part = pd.DataFrame({
                "spot_id": section.obs_names.to_numpy(), "donor": donor, "slide": qc.at[donor, "slide"],
                "diagnosis": qc.at[donor, "diagnosis"], "fov_key": section.obs.fov.astype(str).to_numpy(),
                "x_um": xy[:, 0], "y_um": xy[:, 1],
                "diameter_um": section.obs.spot_diameter_um.to_numpy(float),
            })
            if with_counts:
                if var is None:
                    var = section.var.copy()
                    keep = ~var.gene_symbol.astype(str).str.upper().str.startswith("MT-").to_numpy()
                elif not var.index.equals(section.var_names):
                    raise ValueError(f"Gene order mismatch for {gsm}")
                counts = sparse.csr_matrix(section.X)
                totals = np.asarray(counts.sum(axis=1)).ravel()
                part["qc_umi"], part["qc_genes"] = totals, np.diff(counts.indptr)
                counts = counts[:, keep].tocsr()
                counts.eliminate_zeros()
                count_parts.append(counts.astype(np.float32))
                if expression == "log_cpm":
                    scaled = sparse.diags(1e6 / totals) @ counts.astype(np.float64)
                    scaled.data = np.log1p(scaled.data)
                    expr_parts.append(scaled.astype(np.float32).tocsr())
            obs_parts.append(part)
        finally:
            if not with_counts:
                section.file.close()
    obs = pd.concat(obs_parts, ignore_index=True)
    if obs.spot_id.duplicated().any():
        raise ValueError("Duplicate spot identifiers across sections")
    abundance = np.concatenate(abundance_parts)
    if not np.isfinite(abundance).all() or (abundance < 0).any():
        raise ValueError("Invalid abundance values")
    if not with_counts:
        return obs, abundance, subclasses
    counts = sparse.vstack(count_parts, format="csr")
    expr = counts if expression == "raw" else sparse.vstack(expr_parts, format="csr")
    names = feature_gene_names(var.loc[keep])
    return obs, abundance, subclasses, counts, expr, names


def retile(obs, tile_um):
    """Pseudo-FOVs as tile_um squares from each section's minimum grid coordinate (prepare_inputs rule)."""
    xy = obs[["x_um", "y_um"]].to_numpy(float)
    low = obs.groupby("donor")[["x_um", "y_um"]].transform("min").to_numpy(float)
    tile = np.floor((xy - low) / tile_um).astype(int)
    keys = np.array([f"{d}_t{tile_um:g}_{x}_{y}" for d, (x, y) in zip(obs.donor.astype(str), tile)], dtype=object)
    if tile_um == TILE_UM:
        pairs = pd.DataFrame({"old": obs.fov_key.to_numpy(), "new": keys}).drop_duplicates()
        if pairs.old.duplicated().any() or pairs.new.duplicated().any():
            raise ValueError("Recomputed 1000 um tiles do not reproduce the prepared pseudo-FOVs")
    out = obs.copy()
    out["fov_key"] = keys
    return out


def fov_table(obs):
    fovs = obs.groupby("fov_key", sort=False).agg(donor=("donor", "first"), slide=("slide", "first"),
                                                 diagnosis=("diagnosis", "first"),
                                                 n_spots=("spot_id", "size"))
    if (obs.groupby("fov_key").donor.nunique() != 1).any():
        raise ValueError("A pseudo-FOV spans more than one donor")
    return fovs


def qc_features(obs, fovs):
    """Q arm: depth and size of each pseudo-FOV, with no niche or gene information."""
    frame = pd.DataFrame({"fov_key": obs.fov_key.to_numpy(), "umi": np.log1p(obs.qc_umi.to_numpy(float)),
                          "genes": np.log1p(obs.qc_genes.to_numpy(float))})
    means = frame.groupby("fov_key", sort=False)[["umi", "genes"]].mean().reindex(fovs.index)
    return np.column_stack([np.log(fovs.n_spots.to_numpy(float)), means.umi.to_numpy(), means.genes.to_numpy()])


# ---------------------------------------------------------------------------- factors

def make_nmf(rank, seed=NMF_SEED):
    return NMF(n_components=rank, init="nndsvda", solver="mu", beta_loss="kullback-leibler",
               max_iter=NMF_MAX_ITER, tol=NMF_TOL, random_state=seed)


def fit_factors(abundance, fit_spots, rank):
    """Skin fit_factors: training-spot fit, held-out transform, dominant factor."""
    model = make_nmf(rank)
    x = abundance + NMF_EPS
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        train = model.fit_transform(x[fit_spots])
        assignment = np.empty(len(x), dtype=np.int16)
        assignment[fit_spots] = train.argmax(axis=1)
        if not fit_spots.all():
            assignment[~fit_spots] = model.transform(x[~fit_spots]).argmax(axis=1)
    if np.unique(assignment[fit_spots]).size != rank:
        raise ValueError("At least one factor is unrepresented in the training assignment")
    return assignment, model.components_, model.n_iter_


def _rank_error(x, rank, seed):
    model = make_nmf(rank, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(x)
    return rank, seed, float(model.reconstruction_err_), int(model.n_iter_)


def rank_grid(n_types):
    """Skin grid k=2..20, capped at the number of cell types (nndsvda needs k <= features; kidney has 16)."""
    return tuple(k for k in RANK_GRID if k <= n_types)


def choose_rank(curve, grid=RANK_GRID):
    """Smallest k whose mean error reaches 75% of the k=2 to k=max reduction (skin rule, max = 20)."""
    curve = curve.sort_values("k")
    if curve.k.tolist() != list(grid) or (curve.n_runs != RANK_RUNS).any():
        raise ValueError(f"Rank sweep must have exactly 10 runs for every k in {grid[0]}..{grid[-1]}")
    errors = curve.mean_reconstruction_error.to_numpy()
    if errors[0] - errors[-1] <= 0:
        raise ValueError("Reconstruction error did not decrease from k=2 to k=20")
    fraction = (errors[0] - errors) / (errors[0] - errors[-1])
    return int(curve.k.to_numpy()[np.flatnonzero(fraction >= RANK_TARGET)[0]]), fraction


# ---------------------------------------------------------------------------- features

def fov_rows(obs, fovs):
    rows = obs.groupby("fov_key", sort=False).indices
    return [rows[key] for key in fovs.index]


def geometry_arrays(rows, xy, diameter, assignment, rank):
    upper = np.triu_indices(rank)
    composition = np.zeros((len(rows), rank))
    enrichment = np.zeros((len(rows), len(upper[0])))
    for position, ids in enumerate(rows):
        features = build_spatial_features(assignment[ids], xy[ids], diameter[ids], k=rank, unit="spot")
        if not np.array_equal(features["observed_pairs"], features["observed_pairs"].T):
            raise ValueError(f"Neighborhood graph is not reciprocal in pseudo-FOV {position}")
        composition[position] = features["composition"]
        enrichment[position] = features["enrichment"].reshape(rank, rank)[upper]
    return composition, enrichment


def geometry(obs, fovs, assignment, rank):
    """Composition and unique-pair enrichment for every pseudo-FOV."""
    return geometry_arrays(fov_rows(obs, fovs), obs[["x_um", "y_um"]].to_numpy(float),
                           obs.diameter_um.to_numpy(float), assignment, rank)


def shuffle_within_fovs(rows, assignment, rng):
    """Permute dominant-factor labels across spots inside each pseudo-FOV; positions stay fixed."""
    shuffled = assignment.copy()
    for ids in rows:
        shuffled[ids] = assignment[ids][rng.permutation(len(ids))]
    return shuffled


def enrichment_names(rank):
    return [f"enrichment_{i + 1}-{j + 1}" for i, j in zip(*np.triu_indices(rank))]


def gene_candidates(counts, expr, names, obs, fovs, assignments, train_fovs, rank):
    """Label-free part of skin gene selection: eligibility and sample-level means per factor."""
    tile = fovs.index.get_indexer(obs.fov_key)
    donors, section_for_tile = np.unique(fovs.donor.to_numpy(), return_inverse=True)
    section_count = len(donors)
    sample_weights = 1 / np.bincount(section_for_tile)[section_for_tile]
    sample_averaging = sparse.csr_matrix(
        (sample_weights[train_fovs], (section_for_tile[train_fovs], np.flatnonzero(train_fovs))),
        shape=(section_count, len(fovs)))
    factors, eligible_count = [], 0
    for factor in range(rank):
        spots = np.flatnonzero(assignments == factor)
        tile_for_spot = tile[spots]
        denominator = np.bincount(tile_for_spot, minlength=len(fovs))
        averaging = sparse.csr_matrix((1 / denominator[tile_for_spot], (tile_for_spot, np.arange(len(spots)))),
                                      shape=(len(fovs), len(spots)))
        means = (averaging @ expr[spots]).tocsc()
        train_spots = train_fovs[tile_for_spot]
        positive = counts[spots[train_spots]].astype(bool)
        detections = np.asarray(positive.getnnz(axis=0))
        section_for_spot = section_for_tile[tile_for_spot[train_spots]]
        sections = sparse.csr_matrix((np.ones(len(section_for_spot)),
                                      (section_for_spot, np.arange(len(section_for_spot)))),
                                     shape=(section_count, len(section_for_spot)))
        support = (sections @ positive).getnnz(axis=0)
        # Integer form of the skin rule (detections * 10 >= assigned training spots).
        eligible = (detections * round(1 / MIN_DETECTION_FRACTION) >= train_spots.sum()) & (support >= MIN_SAMPLE_SUPPORT)
        eligible_count += int(eligible.sum())
        columns = np.flatnonzero(eligible)
        fov_means = means[:, columns].tocsc()
        factors.append({
            "factor": factor, "names": np.asarray([str(names[c]) for c in columns], dtype=object),
            "sample_means": (sample_averaging @ fov_means).toarray() if len(columns) else np.zeros((section_count, 0)),
            "fov_means": fov_means, "detections": detections[columns], "support": np.asarray(support)[columns],
            "train_spots": int(train_spots.sum()),
        })
    return {"donors": donors, "section_for_tile": section_for_tile,
            "has_train": sample_averaging.getnnz(axis=1) > 0, "factors": factors, "eligible": eligible_count}


def rank_genes(cache, donor_labels, use=None):
    """Label-dependent part: |SMD| ranking on the donors in ``use`` (default: every training donor)."""
    use = cache["has_train"] if use is None else (use & cache["has_train"])
    control, case = (donor_labels == CONTROL) & use, (donor_labels == CASE) & use
    candidates = []
    for f in cache["factors"]:
        if not len(f["names"]):
            continue
        a, b = f["sample_means"][control], f["sample_means"][case]
        pooled = (((len(a) - 1) * a.var(axis=0, ddof=1) + (len(b) - 1) * b.var(axis=0, ddof=1))
                  / (len(a) + len(b) - 2))
        valid = np.flatnonzero(pooled > 0)
        score = np.abs(b[:, valid].mean(axis=0) - a[:, valid].mean(axis=0)) / np.sqrt(pooled[valid])
        ordered = sorted(zip(valid, score), key=lambda item: (-item[1], f["names"][item[0]]))
        for local, value in ordered[:TOP_PER_FACTOR]:
            candidates.append((f"niche_{f['factor']}_gene_{f['names'][local]}", float(value), f, int(local)))
    ranked = sorted(candidates, key=lambda item: (-item[1], item[0]))[:GENE_BUDGET]
    if len(ranked) < GENE_BUDGET:
        raise ValueError("Fewer than 20 nonconstant eligible genes in the training fold")
    panel = np.column_stack([f["fov_means"][:, local].toarray().ravel() for _, _, f, local in ranked])
    records = [{"rank": position, "feature": name, "smd": score, "detection_spots": int(f["detections"][local]),
                "assigned_training_spots": f["train_spots"], "training_sample_support": int(f["support"][local])}
               for position, (name, score, f, local) in enumerate(ranked, start=1)]
    return panel, records


def donor_label_vector(cache, fovs):
    return fovs.drop_duplicates("donor").set_index("donor").diagnosis.reindex(cache["donors"]).to_numpy()


def gene_features(counts, expr, names, obs, fovs, assignments, train_fovs, rank):
    """Skin gene_features with the raw-spot support filter, generalized to any rank and labels."""
    cache = gene_candidates(counts, expr, names, obs, fovs, assignments, train_fovs, rank)
    panel, records = rank_genes(cache, donor_label_vector(cache, fovs))
    return panel, records, cache["eligible"]


# ---------------------------------------------------------------------------- classifier

def normalize_weights(labels, groups):
    """Skin weights: each class totals 0.5, samples equal within class, FOVs equal within sample."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    if set(labels) != {CONTROL, CASE}:
        raise ValueError("Training labels must contain both diagnoses")
    unique = pd.DataFrame({"g": groups, "y": labels}).drop_duplicates()
    if unique.g.duplicated().any():
        raise ValueError("A sample has inconsistent labels")
    counts = unique.groupby("y").g.nunique().to_dict()
    result = np.empty(len(labels))
    for cls in (CONTROL, CASE):
        mask = labels == cls
        for group in np.unique(groups[mask]):
            ix = mask & (groups == group)
            result[ix] = 0.5 / counts[cls] / ix.sum()
    result *= len(result) / result.sum()
    return result


def mlp_supports_weights():
    return "sample_weight" in inspect.signature(MLPClassifier.fit).parameters


def fit_fold(xtrain, ytrain, gtrain, xtest, C=LR_C, clf=None):
    """Weighted scaler + classifier; returns the held-out FOV score for the case class (0.5 = decision boundary)."""
    clf = clf or CLASSIFIER
    if not np.isfinite(xtrain).all() or not np.isfinite(xtest).all():
        raise ValueError("Nonfinite fold data")
    weights = normalize_weights(ytrain, gtrain)
    scaler = StandardScaler().fit(xtrain, sample_weight=weights)
    xtr, xte = scaler.transform(xtrain), scaler.transform(xtest)
    fit_kwargs = {"sample_weight": weights}
    if clf == "logistic":
        model = LogisticRegression(C=C, penalty="l2", solver="lbfgs", max_iter=LR_MAX_ITER, random_state=LR_SEED)
    elif clf == "linear_svm":
        model = LinearSVC(C=1, random_state=LR_SEED)
    elif clf == "rbf_svm":
        model = SVC(C=1, kernel="rbf", gamma="scale", probability=False, random_state=LR_SEED)
    elif clf == "random_forest":
        model = RandomForestClassifier(n_estimators=300, max_features="sqrt", random_state=LR_SEED, n_jobs=1)
    elif clf == "mlp":
        model = MLPClassifier(hidden_layer_sizes=(16,), alpha=0.01, max_iter=500, random_state=LR_SEED)
        if not mlp_supports_weights():
            fit_kwargs = {}
    else:
        raise ValueError(f"Unknown classifier {clf}")
    with warnings.catch_warnings():
        # The protocol's logistic fit must converge; the MLP's 500-iteration cap is part of its setting.
        warnings.simplefilter("error" if clf == "logistic" else "ignore", ConvergenceWarning)
        model.fit(xtr, ytrain, **fit_kwargs)
    if clf in ("linear_svm", "rbf_svm"):
        margin = model.decision_function(xte)
        if list(model.classes_).index(CASE) == 0:
            margin = -margin
        return 1.0 / (1.0 + np.exp(-margin))
    return model.predict_proba(xte)[:, list(model.classes_).index(CASE)]


def arm_matrices(c, e, g, q=None):
    families = {"C": c, "E": e, "G": g}
    arms = {arm: np.column_stack([families[letter] for letter in arm]) for arm in ARMS}
    if q is not None:
        arms[QC_ARM] = q
    return arms


def arm_label(arm, rank):
    sizes = {"C": rank, "E": rank * (rank + 1) // 2, "Es": rank * (rank + 1) // 2, "G": GENE_BUDGET, "Q": 3}
    letters = [part for part in ("C", "Es", "E", "G", "Q") if part in arm]
    if "Es" in letters:
        letters.remove("E")
    return arm + str(sum(sizes[letter] for letter in letters))


def donor_means(groups, probability):
    """Average held-out FOV probabilities per donor; returns sorted donors and means."""
    frame = pd.DataFrame({"donor": groups, "p": probability}).groupby("donor", sort=True).p.mean()
    return frame.index.to_numpy(), frame.to_numpy()


# ---------------------------------------------------------------------------- robustness workers

def _permutation_worker(cache, families, fov_donor, train, groups, label_rows, arms, clf="logistic"):
    """Refit gene ranking and every arm for a block of permuted donor-label vectors."""
    with threadpool_limits(limits=1):
        out = np.empty((len(label_rows), len(arms), len(np.unique(groups[~train]))))
        for r, donor_labels in enumerate(label_rows):
            fov_labels = donor_labels[fov_donor]
            panel, _ = rank_genes(cache, donor_labels)
            mats = arm_matrices(families["C"], families["E"], panel, families.get("Q"))
            for a, arm in enumerate(arms):
                p = fit_fold(mats[arm][train], fov_labels[train], groups[train], mats[arm][~train], clf=clf)
                out[r, a] = donor_means(groups[~train], p)[1]
        return out


def _shuffle_worker(rows, xy, diameter, assignment, rank, c, panel, labels, groups, train, seeds, clf="logistic"):
    with threadpool_limits(limits=1):
        out = np.empty((len(seeds), len(SHUFFLE_ARMS), len(np.unique(groups[~train]))))
        for r, seed in enumerate(seeds):
            shuffled = shuffle_within_fovs(rows, assignment, np.random.default_rng(seed))
            c_s, e_s = geometry_arrays(rows, xy, diameter, shuffled, rank)
            if not np.allclose(c_s, c):
                raise AssertionError("Shuffling changed composition")
            mats = {"Es": e_s, "EsG": np.column_stack([e_s, panel]), "CEsG": np.column_stack([c, e_s, panel])}
            for a, arm in enumerate(SHUFFLE_ARMS):
                p = fit_fold(mats[arm][train], labels[train], groups[train], mats[arm][~train], clf=clf)
                out[r, a] = donor_means(groups[~train], p)[1]
        return out


def tune_c(arm, families, cache, fovs, train, labels, groups, inner_groups):
    """Pick C by inner leave-one-group-out donor-level log loss; genes re-ranked per inner training set."""
    donor_labels = donor_label_vector(cache, fovs)
    donor_index = np.searchsorted(cache["donors"], groups)
    losses = {}
    inner = np.unique(inner_groups[train])
    for C in C_GRID:
        y_all, p_all = [], []
        for held in inner:
            val = train & (inner_groups == held)
            fit = train & ~val
            if len(set(labels[fit])) < 2:
                continue
            use = np.zeros(len(cache["donors"]), bool)
            use[np.unique(donor_index[fit])] = True
            panel = rank_genes(cache, donor_labels, use)[0] if "G" in arm else None
            mats = arm_matrices(families["C"], families["E"], panel if panel is not None else families["C"],
                                families.get("Q"))
            p = fit_fold(mats[arm][fit], labels[fit], groups[fit], mats[arm][val], C=C)
            donors, means = donor_means(groups[val], p)
            y_all.extend(donor_labels[np.searchsorted(cache["donors"], donors)] == CASE)
            p_all.extend(means)
        losses[C] = log_loss(np.asarray(y_all, int), np.clip(p_all, 1e-15, 1 - 1e-15), labels=[0, 1])
    best = min(C_GRID, key=lambda C: (round(losses[C], 12), C))
    return best, losses


# ---------------------------------------------------------------------------- scoring

def _scores(y, p):
    pred = (p >= THRESHOLD).astype(int)
    return balanced_accuracy_score(y, pred), roc_auc_score(y, p)


def metrics_row(frame, arm):
    d = frame[frame.arm == arm].sort_values("donor")
    y = (d.true_label.to_numpy() == CASE).astype(int)
    p = d.mean_p_case.to_numpy()
    pred = (p >= THRESHOLD).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    return {"arm": arm, "arm_label": d.arm_label.iloc[0], "n_donors": len(d), "correct": int((y == pred).sum()),
            "accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
            "auc": roc_auc_score(y, p), "log_loss": log_loss(y, np.clip(p, 1e-15, 1 - 1e-15), labels=[0, 1]),
            "control_recall": recall_score(y, pred, pos_label=0), "case_recall": recall_score(y, pred, pos_label=1),
            "tn_control": int(cm[0, 0]), "fp_control_as_case": int(cm[0, 1]), "fn_case_as_control": int(cm[1, 0]),
            "tp_case": int(cm[1, 1])}


def stratified_bootstrap(pred):
    """Skin Table IV resampling: stratified donors, frozen predictions, paired across arms."""
    wide = pred.pivot(index="donor", columns="arm", values="mean_p_case").sort_index()
    y = (pred.drop_duplicates("donor").set_index("donor").true_label.reindex(wide.index) == CASE).astype(int).to_numpy()
    classes = [np.flatnonzero(y == 0), np.flatnonzero(y == 1)]
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    draws = {arm: [] for arm in wide.columns}
    for _ in range(BOOTSTRAP_DRAWS):
        sample = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in classes])
        for arm in wide.columns:
            draws[arm].append(_scores(y[sample], wide[arm].to_numpy()[sample]))
    rows = []
    for arm, values in draws.items():
        values = np.asarray(values)
        rows.append({"arm": arm, "balanced_accuracy_sd": values[:, 0].std(ddof=1),
                     "auc_sd": values[:, 1].std(ddof=1)})
    differences = {}
    for left, right in (("EG", "G"), ("CEG", "G"), ("CG", "G"), ("E", "C")):
        delta = np.asarray(draws[left]) - np.asarray(draws[right])
        observed = np.subtract(_scores(y, wide[left].to_numpy()), _scores(y, wide[right].to_numpy()))
        differences[f"{left}_minus_{right}"] = {
            "balanced_accuracy": float(observed[0]), "auc": float(observed[1]),
            "balanced_accuracy_sd": float(delta[:, 0].std(ddof=1)), "auc_sd": float(delta[:, 1].std(ddof=1)),
            "balanced_accuracy_2.5_97.5": np.percentile(delta[:, 0], [2.5, 97.5]).tolist(),
            "auc_2.5_97.5": np.percentile(delta[:, 1], [2.5, 97.5]).tolist(),
        }
    return pd.DataFrame(rows), differences


def slide_block_contrast(pred, left="EG", right="G"):
    from slide_bootstrap import summarize
    a = pred[pred.arm == left].sort_values("donor").reset_index(drop=True)
    b = pred[pred.arm == right].set_index("donor").loc[a.donor]
    frame = pd.DataFrame({"held_out_slides": a.held_out_slides, "donor": a.donor,
                          "true": (a.true_label == CASE).astype(int), "p_scz": a.mean_p_case})
    return summarize(frame, b.mean_p_case.to_numpy())


def upper_p(null, observed):
    null = np.asarray(null)
    return float((1 + np.sum(null >= observed - 1e-12)) / (1 + len(null)))


def permutation_summary(perm, donors, perm_labels, observed, arms):
    """perm: (permutations, arms, donors) probabilities; observed: dict arm -> (BA, AUC)."""
    out, null = {}, {}
    scored = ~np.isnan(perm[0, 0])  # smoke runs score only the donors of the folds that ran
    perm, perm_labels, donors = perm[:, :, scored], perm_labels[:, scored], np.asarray(donors)[scored]
    for a, arm in enumerate(arms):
        scores = np.array([_scores((perm_labels[r] == CASE).astype(int), perm[r, a]) for r in range(len(perm))])
        null[arm] = scores
        out[arm] = {"observed_balanced_accuracy": observed[arm][0], "observed_auc": observed[arm][1],
                    "null_mean_balanced_accuracy": float(scores[:, 0].mean()),
                    "null_mean_auc": float(scores[:, 1].mean()),
                    "p_balanced_accuracy": upper_p(scores[:, 0], observed[arm][0]),
                    "p_auc": upper_p(scores[:, 1], observed[arm][1])}
    left, right = PRIMARY_CONTRAST
    delta = null[left] - null[right]
    obs_delta = np.subtract(observed[left], observed[right])
    out[f"{left}_minus_{right}"] = {
        "observed_balanced_accuracy": float(obs_delta[0]), "observed_auc": float(obs_delta[1]),
        "null_2.5_97.5_balanced_accuracy": np.percentile(delta[:, 0], [2.5, 97.5]).tolist(),
        "null_2.5_97.5_auc": np.percentile(delta[:, 1], [2.5, 97.5]).tolist(),
        "p_balanced_accuracy": upper_p(delta[:, 0], obs_delta[0]), "p_auc": upper_p(delta[:, 1], obs_delta[1])}
    out["permutations"] = len(perm)
    out["donors"] = [str(d) for d in donors]
    return out


def shuffle_summary(shuf, y, observed):
    scored = ~np.isnan(shuf[0, 0])
    shuf, y = shuf[:, :, scored], y[scored]
    out = {"shuffles": len(shuf)}
    scores = {arm: np.array([_scores(y, shuf[r, a]) for r in range(len(shuf))])
              for a, arm in enumerate(SHUFFLE_ARMS)}
    for arm, real in (("Es", "E"), ("EsG", "EG"), ("CEsG", "CEG")):
        out[f"{real}_vs_{arm}"] = {
            "observed_balanced_accuracy": observed[real][0], "observed_auc": observed[real][1],
            "shuffled_mean_balanced_accuracy": float(scores[arm][:, 0].mean()),
            "shuffled_mean_auc": float(scores[arm][:, 1].mean()),
            "shuffled_2.5_97.5_balanced_accuracy": np.percentile(scores[arm][:, 0], [2.5, 97.5]).tolist(),
            "shuffled_2.5_97.5_auc": np.percentile(scores[arm][:, 1], [2.5, 97.5]).tolist(),
            "p_balanced_accuracy": upper_p(scores[arm][:, 0], observed[real][0]),
            "p_auc": upper_p(scores[arm][:, 1], observed[real][1])}
    out["EsG_minus_G_mean"] = {
        "balanced_accuracy": float(scores["EsG"][:, 0].mean() - observed["G"][0]),
        "auc": float(scores["EsG"][:, 1].mean() - observed["G"][1])}
    return out


# ---------------------------------------------------------------------------- stages

def load_design(prep, design="primary", control="NTC", case="SCZ"):
    """Folds of one design in folds.json ("all" = every donor of every design, label-free stages only)."""
    spec = json.loads((prep / "folds.json").read_text(encoding="utf-8"))
    qc = pd.read_csv(prep / "section_qc.csv").set_index("donor", verify_integrity=True)
    qc["label"] = qc.diagnosis.astype(str)
    if design == "all":
        folds = None
        donors = sorted({d for name, fs in spec.items() if not name.startswith("_") for f in fs
                         for d in f["test_donors"]})
        return folds, qc, donors
    folds = spec[design]
    donors = sorted({d for fold in folds for d in fold["test_donors"]})
    labels = set(qc.loc[donors, "label"])
    if not labels <= {control, case} or len(labels) != 2:
        raise ValueError(f"Design {design} has labels {sorted(labels)}, expected {control} and {case}")
    qc["diagnosis"] = qc.label.map({control: CONTROL, case: CASE})
    return folds, qc, donors


def select_rank(args):
    folds, qc, donors = load_design(args.prepared, args.design, args.control, args.case)
    _, abundance, subclasses = load_cohort(args.prepared, args.abundances, qc, donors, with_counts=False)
    x = abundance + NMF_EPS
    grid = rank_grid(len(subclasses))
    jobs = [(rank, seed) for rank in grid for seed in range(RANK_RUNS)]
    with threadpool_limits(limits=1):
        results = Parallel(n_jobs=args.jobs, verbose=5)(delayed(_rank_error)(x, r, s) for r, s in jobs)
    runs = pd.DataFrame(results, columns=["k", "seed", "reconstruction_error", "n_iter"])
    curve = runs.groupby("k").agg(mean_reconstruction_error=("reconstruction_error", "mean"),
                                  sd_reconstruction_error=("reconstruction_error", "std"),
                                  n_runs=("seed", "size"), max_iter_hits=("n_iter", lambda s: int((s >= NMF_MAX_ITER).sum())))
    curve = curve.reset_index()
    rank, fraction = choose_rank(curve, grid)
    curve["fraction_total_improvement"] = fraction
    args.output.mkdir(parents=True, exist_ok=True)
    runs.to_csv(args.output / "rank_sweep_runs.csv", index=False)
    curve.to_csv(args.output / "rank_sweep_curve.csv", index=False)
    summary = {"selected_rank": rank, "rule": f"smallest k with >=75% of the k=2..{grid[-1]} mean reconstruction error reduction",
               "grid": list(grid), "grid_capped_at_cell_types": grid[-1] < RANK_GRID[-1],
               "runs_per_k": RANK_RUNS, "spots": int(len(x)), "donors": len(donors),
               "subclasses": subclasses.tolist(), "label_free": True,
               "design": args.design,
               "note": "Uses every donor of the design without labels, as the skin rank sweep did."}
    (args.output / "rank_selection.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def grouped_splits(qc, donors, n_splits, repeat):
    """Repeated StratifiedGroupKFold over donors, grouped by slide."""
    d = qc.loc[donors]
    # StratifiedGroupKFold ignores its shuffle seed when every group has the same class mix (each brain
    # slide holds 2 NTC + 2 SCZ), so relabel the slides in a random order per repeat before splitting.
    slides = np.sort(d.slide.unique())
    code = dict(zip(slides, np.random.default_rng(SPLIT_SEED + repeat).permutation(len(slides))))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SPLIT_SEED + repeat)
    folds = []
    for train_ix, test_ix in splitter.split(np.zeros(len(d)), d.diagnosis.to_numpy(), d.slide.map(code).to_numpy()):
        test = d.index[test_ix]
        folds.append({"test_slides": sorted(d.slide.iloc[test_ix].unique()), "train_donors": list(d.index[train_ix]),
                      "test_donors": list(test)})
    return folds


def run_folds(ctx, folds, args, *, permutations=0, shuffles=0, tune=False, audit_fold=-1, save_dir=None):
    obs, abundance, counts, expr, names, fovs, qc, rank = (ctx[k] for k in
                                                         ("obs", "abundance", "counts", "expr", "names", "fovs", "qc", "rank"))
    labels, groups = fovs.diagnosis.to_numpy(), fovs.donor.to_numpy()
    slides_per_fov = fovs.slide.to_numpy()
    rows = fov_rows(obs, fovs)
    xy, diameter = obs[["x_um", "y_um"]].to_numpy(float), obs.diameter_um.to_numpy(float)
    q = qc_features(obs, fovs)
    main_arms = ARMS + (QC_ARM,)
    donors_all = np.unique(groups)
    true_donor = fovs.drop_duplicates("donor").set_index("donor").diagnosis.reindex(donors_all).to_numpy()
    perm_labels = None
    if permutations:
        rng = np.random.default_rng(PERMUTATION_SEED)
        perm_labels = np.array([rng.permutation(true_donor) for _ in range(permutations)])
        perm_store = np.full((permutations, len(main_arms), len(donors_all)), np.nan)
    if shuffles:
        shuf_store = np.full((shuffles, len(SHUFFLE_ARMS), len(donors_all)), np.nan)
    predictions, selections, diagnostics = [], [], []
    for number, fold in enumerate(folds):
        key = "+".join(fold["test_slides"])
        test = set(fold["test_donors"])
        if set(qc.loc[fold["train_donors"], "slide"]) & set(fold["test_slides"]):
            raise ValueError("Slide leaked between folds")
        train_spots = ~obs.donor.isin(test).to_numpy()
        train = ~fovs.donor.isin(test).to_numpy()
        assignment, loadings, n_iter = fit_factors(abundance, train_spots, rank)
        c, e = geometry_arrays(rows, xy, diameter, assignment, rank)
        cache = gene_candidates(counts, expr, names, obs, fovs, assignment, train, rank)
        panel, chosen = rank_genes(cache, donor_label_vector(cache, fovs))
        eligible = cache["eligible"]
        audited = number == audit_fold
        if audited:
            holdout_mutation_check(abundance, counts, expr, names, obs, fovs, train_spots, train, rank,
                                   loadings, assignment, panel, chosen, eligible, c, e)
        families = {"C": c, "E": e, "Q": q}
        chosen_c = {}
        test_donors = np.unique(groups[~train])
        donor_pos = np.searchsorted(donors_all, test_donors)
        for arm, matrix in arm_matrices(c, e, panel, q).items():
            C = LR_C
            if tune:
                C, _ = tune_c(arm, families, cache, fovs, train, labels, groups, slides_per_fov)
                chosen_c[arm] = C
            probability = fit_fold(matrix[train], labels[train], groups[train], matrix[~train], C=C)
            held = pd.DataFrame({"donor": groups[~train], "p": probability, "label": labels[~train]})
            for donor, part in held.groupby("donor", sort=True):
                mean = float(part.p.mean())
                predictions.append({"arm": arm, "arm_label": arm_label(arm, rank), "donor": donor,
                                    "held_out_slides": key, "diagnosis": qc.at[donor, "label"],
                                    "true_label": part.label.iloc[0],
                                    "mean_p_case": mean, "predicted_label": CASE if mean >= THRESHOLD else CONTROL,
                                    "n_fovs": len(part), "C": C})
        fov_donor = np.searchsorted(donors_all, groups)
        if permutations:
            blocks = np.array_split(np.arange(permutations), max(1, args.jobs))
            parts = Parallel(n_jobs=args.jobs)(
                delayed(_permutation_worker)(cache, families, fov_donor, train, groups, perm_labels[b], main_arms,
                                             CLASSIFIER)
                for b in blocks if len(b))
            perm_store[:, :, donor_pos] = np.concatenate(parts)
        if shuffles:
            seeds = [[SHUFFLE_SEED, number, r] for r in range(shuffles)]
            blocks = np.array_split(np.arange(shuffles), max(1, args.jobs))
            parts = Parallel(n_jobs=args.jobs)(
                delayed(_shuffle_worker)(rows, xy, diameter, assignment, rank, c, panel, labels, groups, train,
                                         [seeds[i] for i in b], CLASSIFIER)
                for b in blocks if len(b))
            shuf_store[:, :, donor_pos] = np.concatenate(parts)
        selections.extend({"held_out_slides": key, **record} for record in chosen)
        diagnostics.append({"held_out_slides": key, "nmf_iterations": n_iter, "eligible_features": eligible,
                            "training_spots": int(train_spots.sum()), "training_fovs": int(train.sum()),
                            "holdout_mutation_check": "PASS" if audited else "",
                            **({f"C_{arm}": C for arm, C in chosen_c.items()} if tune else {})})
        if save_dir is not None:
            # kidney folds hold many slides, so long keys fall back to the fold number
            np.save(save_dir / f"{key if len(key) <= 100 else f'fold{number:02d}'}_H.npy", loadings)
        print(f"{key}: {n_iter} NMF iterations, {eligible} eligible features", flush=True)
    pred = pd.DataFrame(predictions)
    if pred.duplicated(["arm", "donor"]).any():
        raise ValueError("Duplicate held-out predictions")
    extras = {}
    observed = {arm: _scores((pred[pred.arm == arm].sort_values("donor").true_label == CASE).astype(int).to_numpy(),
                             pred[pred.arm == arm].sort_values("donor").mean_p_case.to_numpy())
                for arm in main_arms}
    if permutations:
        extras["permutation"] = permutation_summary(perm_store, donors_all, perm_labels, observed, main_arms)
    if shuffles:
        y = (true_donor == CASE).astype(int)
        extras["spatial_shuffle"] = shuffle_summary(shuf_store, y, observed)
    return pred, selections, diagnostics, extras


def build_context(args):
    folds, qc, donors = load_design(args.prepared, args.design, args.control, args.case)
    if args.rank is None and args.rank_file is None:
        raise SystemExit("compare needs --rank or --rank-file")
    rank = args.rank if args.rank is not None else \
        json.loads(args.rank_file.read_text(encoding="utf-8"))["selected_rank"]
    obs, abundance, subclasses, counts, expr, names = load_cohort(
        args.prepared, args.abundances, qc, donors, expression=args.expression)
    obs = retile(obs, args.tile_um)
    fovs = fov_table(obs)
    keep_fov = fovs.n_spots.to_numpy() >= MIN_SPOTS_PER_FOV
    if not keep_fov.all():
        fovs = fovs[keep_fov]
        keep = obs.fov_key.isin(fovs.index).to_numpy()
        obs, abundance = obs[keep].reset_index(drop=True), abundance[keep]
        counts, expr = counts[keep], expr[keep]
    ctx = {"obs": obs, "abundance": abundance, "counts": counts, "expr": expr, "names": names, "fovs": fovs,
           "qc": qc, "rank": rank, "subclasses": subclasses, "donors": donors}
    return folds, ctx


def compare(args):
    folds, ctx = build_context(args)
    if args.max_folds:
        folds = folds[:args.max_folds]
    args.output.mkdir(parents=True, exist_ok=False)
    run_info = {**PROTOCOL, "robustness": ROBUSTNESS, "rank": ctx["rank"], "expression": args.expression,
                "tile_um": args.tile_um, "threshold": THRESHOLD, "C": "tuned" if args.tune_c else LR_C,
                "classifier": {"name": CLASSIFIER, "setting": CLASSIFIERS[CLASSIFIER],
                               "mlp_sample_weight": mlp_supports_weights() if CLASSIFIER == "mlp" else None},
                "spots": len(ctx["obs"]), "pseudo_fovs": len(ctx["fovs"]), "genes": len(ctx["names"]),
                "subclasses": ctx["subclasses"].tolist(), "enrichment_columns": enrichment_names(ctx["rank"]),
                "permutations": args.permutations, "shuffles": args.shuffles,
                "cohort": {"prepared": str(args.prepared), "design": args.design,
                           "control": args.control, "case": args.case,
                           "donors_by_label": {str(k): int(v) for k, v in
                                               ctx["qc"].loc[ctx["donors"], "label"].value_counts().items()}}}
    if args.repeat_splits:
        rows = []
        for repeat in range(args.repeat_splits):
            split = grouped_splits(ctx["qc"], ctx["donors"], args.split_folds, repeat)
            pred, *_ = run_folds(ctx, split, args)
            pred["repeat"] = repeat
            pred.to_csv(args.output / f"predictions_repeat{repeat}.csv", index=False)
            for arm in ARMS + (QC_ARM,):
                rows.append({"repeat": repeat, **metrics_row(pred, arm)})
            print(f"repeat {repeat} done", flush=True)
        table = pd.DataFrame(rows)
        table.to_csv(args.output / "repeated_split_metrics.csv", index=False)
        wide = table.pivot(index="repeat", columns="arm", values=["balanced_accuracy", "auc"])
        left, right = PRIMARY_CONTRAST
        delta = {m: (wide[m][left] - wide[m][right]) for m in ("balanced_accuracy", "auc")}
        summary = {"repeats": args.repeat_splits, "folds_per_repeat": args.split_folds,
                   "arms": {arm: {m: {"mean": float(wide[m][arm].mean()), "sd": float(wide[m][arm].std(ddof=1)),
                                      "min": float(wide[m][arm].min()), "max": float(wide[m][arm].max())}
                                  for m in ("balanced_accuracy", "auc")} for arm in ARMS + (QC_ARM,)},
                   f"{left}_minus_{right}": {m: {"mean": float(v.mean()), "sd": float(v.std(ddof=1)),
                                                  "min": float(v.min()), "max": float(v.max()),
                                                  "repeats_positive": int((v > 0).sum())}
                                              for m, v in delta.items()}}
        (args.output / "repeated_split_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (args.output / "run.json").write_text(json.dumps({**run_info, "mode": "repeated_splits",
                                                          "donors": len(ctx["donors"])}, indent=2) + "\n",
                                              encoding="utf-8")
        print(json.dumps(summary[f"{left}_minus_{right}"], indent=2))
        return
    pred, selections, diagnostics, extras = run_folds(
        ctx, folds, args, permutations=args.permutations, shuffles=args.shuffles, tune=args.tune_c,
        audit_fold=args.audit_fold, save_dir=args.output)
    pred.to_csv(args.output / "predictions.csv", index=False)
    pd.DataFrame(selections).to_csv(args.output / "selected_genes.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(args.output / "folds.csv", index=False)
    metrics = pd.DataFrame([metrics_row(pred, arm) for arm in ARMS + (QC_ARM,)])
    if pred.donor.nunique() >= 4 and not args.max_folds:
        sds, differences = stratified_bootstrap(pred)
        metrics = metrics.merge(sds, on="arm")
        try:
            differences["EG_minus_G_slide_block"] = slide_block_contrast(pred)
        except ValueError as error:  # kidney: some held-out blocks hold one class
            differences["EG_minus_G_slide_block"] = {"not_applicable": str(error)}
        (args.output / "paired_differences.json").write_text(json.dumps(differences, indent=2) + "\n",
                                                             encoding="utf-8")
    for name, payload in extras.items():
        (args.output / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    metrics.to_csv(args.output / "metrics.csv", index=False)
    (args.output / "run.json").write_text(json.dumps({**run_info, "mode": "primary_folds",
                                                      "donors": int(pred.donor.nunique()), "folds": len(folds)},
                                                     indent=2) + "\n", encoding="utf-8")
    print(metrics.to_string(index=False))
    for name, payload in extras.items():
        key = f"{PRIMARY_CONTRAST[0]}_minus_{PRIMARY_CONTRAST[1]}" if name == "permutation" else "EG_vs_EsG"
        print(name, json.dumps(payload.get(key), indent=2))


def holdout_mutation_check(abundance, counts, expr, names, obs, fovs, train_spots, train, rank,
                           loadings, assignment, panel, chosen, eligible, c, e):
    """Skin audit: changing held-out inputs must not change anything learned from training samples."""
    changed = abundance.copy()
    changed[~train_spots] = changed[~train_spots, ::-1]
    changed_factors, changed_loadings, _ = fit_factors(changed, train_spots, rank)
    np.testing.assert_array_equal(changed_loadings, loadings)
    np.testing.assert_array_equal(changed_factors[train_spots], assignment[train_spots])
    order = np.arange(counts.shape[0])
    order[~train_spots] = order[~train_spots][::-1]
    changed_panel, changed_chosen, changed_eligible = gene_features(
        counts[order], expr[order], names, obs, fovs, changed_factors, train, rank)
    if chosen != changed_chosen or eligible != changed_eligible:
        raise AssertionError("Held-out input changed training eligibility or ranks")
    np.testing.assert_array_equal(changed_panel[train], panel[train])
    changed_c, changed_e = geometry(obs, fovs, changed_factors, rank)
    np.testing.assert_array_equal(changed_c[train], c[train])
    np.testing.assert_array_equal(changed_e[train], e[train])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("select-rank", "compare"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--abundances", type=Path, required=True)
    parser.add_argument("--design", default="primary",
                        help="Fold set in folds.json (kidney: primary, living_donor, dmr, dmr_clean); "
                             "select-rank also accepts all.")
    parser.add_argument("--control", default="NTC", help="Label taking the control role (kidney: HR or DMR).")
    parser.add_argument("--case", default="SCZ", help="Label taking the case role (kidney: CKD).")
    parser.add_argument("--rank", type=int, help="Override the swept rank, for example 4 to match the colon study.")
    parser.add_argument("--rank-file", type=Path, help="rank_selection.json from select-rank (compare without --rank).")
    parser.add_argument("--expression", choices=("raw", "log_cpm"), default="raw",
                        help="raw matches skin. log_cpm is a depth-normalized sensitivity analysis.")
    parser.add_argument("--tile-um", type=float, default=TILE_UM, help="Pseudo-FOV edge; 1000 matches skin.")
    parser.add_argument("--permutations", type=int, default=0, help="Label permutations (e.g. 1000).")
    parser.add_argument("--shuffles", type=int, default=0, help="Spatial shuffles per fold (e.g. 100).")
    parser.add_argument("--tune-c", action="store_true", help="Sensitivity: nested choice of C per arm.")
    parser.add_argument("--repeat-splits", type=int, default=0, help="Repeated grouped K-fold instead of primary folds.")
    parser.add_argument("--split-folds", type=int, default=5)
    parser.add_argument("--audit-fold", type=int, default=0, help="Fold index for the held-out mutation check; -1 skips it.")
    parser.add_argument("--max-folds", type=int, default=0, help="Smoke tests only.")
    parser.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    parser.add_argument("--classifier", choices=tuple(CLASSIFIERS), default="logistic",
                        help="Sensitivity: classifier in place of the protocol's logistic regression.")
    args = parser.parse_args()
    global CLASSIFIER
    CLASSIFIER = args.classifier
    if args.tune_c and CLASSIFIER != "logistic":
        parser.error("--tune-c applies to the logistic classifier only")
    if args.stage == "select-rank":
        select_rank(args)
    else:
        with threadpool_limits(limits=1):
            compare(args)


if __name__ == "__main__":
    main()
