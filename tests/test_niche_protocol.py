"""Tests for the DiSTILL ``niche_protocol`` analysis (pipeline_assets/niche_protocol/run_niche_protocol.py).

Ported from deliverables/brain_visium_feasibility/test_robustness_checks.py and test_skin_protocol_parity.py.
The parity tests compare against the accepted ICBCB skin code, which lives in the (git-ignored) deliverables
folder; they are skipped when that code is not present.
"""

import importlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

REPO = Path(__file__).resolve().parents[1]
DELIVERABLES = REPO / "deliverables"
sys.path.insert(0, str(REPO / "pipeline_assets" / "niche_protocol"))
brain = importlib.import_module("run_niche_protocol")

try:
    sys.path.insert(0, str(DELIVERABLES / "ssc_skin_reference_corrected_20261026"))
    sys.path.insert(0, str(DELIVERABLES / "ssc_icbcb_2027_revision"))
    skin_run = importlib.import_module("run_comparison")
    skin_features = importlib.import_module("build_corrected_nmf_features")
    skin_classifier = importlib.import_module("corrected_a2_classifier")
    HAVE_SKIN = True
except Exception:  # noqa: BLE001  (missing deliverables or their dependencies)
    HAVE_SKIN = False
needs_skin = pytest.mark.skipif(not HAVE_SKIN, reason="accepted ICBCB skin code (deliverables/) not available")

RANK = 9
LABELS = {"HC": brain.CONTROL, "SSc": brain.CASE}
SOURCE = {"HC": "healthy", "SSc": "systemic_sclerosis"}


def synthetic_cohort(seed=0, samples=(("HC", 3), ("SSc", 4)), genes=160):
    """Hexagonal Visium-like sections with spatially clustered factors and sparse counts."""
    rng = np.random.default_rng(seed)
    rows = []
    for label, count in samples:
        for number in range(count):
            sample = f"{label}{number}"
            col, row = np.meshgrid(np.arange(0, 40), np.arange(0, 30))
            col = col * 2 + (row % 2)
            x, y = col.ravel() * 50.0, row.ravel() * 50 * np.sqrt(3)
            keep = rng.random(len(x)) < 0.8
            x, y = x[keep], y[keep]
            tiles = np.floor(np.c_[x, y] / 1000).astype(int)
            centers = rng.uniform(0, 4000, size=(RANK, 2))
            nearest = np.argmin(((np.c_[x, y][:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
            noisy = np.where(rng.random(len(x)) < 0.15, rng.integers(0, RANK, len(x)), nearest)
            for i in range(len(x)):
                rows.append({"unique_cell_id": f"{sample}_{i}", "patient": sample, "label": label,
                             "fov_key": f"{sample}_t{tiles[i, 0]}_{tiles[i, 1]}", "x_um": x[i], "y_um": y[i],
                             "factor": int(noisy[i])})
    obs = pd.DataFrame(rows)
    effect = rng.normal(0, 0.6, size=(RANK, genes))
    base = rng.gamma(0.4, 1.0, size=genes)
    rate = base[None, :] * np.exp(effect[obs.factor.to_numpy()])
    rate *= np.where(obs.label.eq("SSc").to_numpy()[:, None], np.exp(rng.normal(0, 0.3, genes))[None], 1)
    counts = sparse.csr_matrix(rng.poisson(rate).astype(np.float32))
    counts.eliminate_zeros()
    names = pd.Index([f"G{j:03d}" for j in range(genes)])
    return obs, counts, names


def skin_tables(obs):
    meta = obs.groupby("fov_key", sort=False).agg(patient=("patient", "first"), label=("label", "first"),
                                                 n_spots=("unique_cell_id", "size")).reset_index()
    skin_obs = obs.assign(Disease_State=obs.label.map(SOURCE),
                          CenterX_global_px=obs.x_um, CenterY_global_px=obs.y_um,
                          Area=np.pi * 55.0 ** 2 / 4)
    skin_meta = meta.assign(Disease_State=meta.label.map(SOURCE))
    skin_fovs = meta.set_index("fov_key").assign(Disease_State=meta.label.to_numpy())
    return skin_obs, skin_meta, skin_fovs


def brain_tables(obs):
    brain_obs = obs.rename(columns={"unique_cell_id": "spot_id", "patient": "donor"}).assign(
        diagnosis=obs.label.map(LABELS), slide="s", diameter_um=55.0)
    return brain_obs, brain.fov_table(brain_obs)



@pytest.fixture(scope="module")
def cohort():
    obs, counts, names = synthetic_cohort(seed=3, samples=(("HC", 4), ("SSc", 4)))
    brain_obs, fovs = brain_tables(obs)
    factors = obs.factor.to_numpy()
    test_donor = "SSc1"
    train = ~fovs.donor.eq(test_donor).to_numpy()
    cache = brain.gene_candidates(counts, counts, names, brain_obs, fovs, factors, train, RANK)
    rows = brain.fov_rows(brain_obs, fovs)
    xy = brain_obs[["x_um", "y_um"]].to_numpy(float)
    diameter = brain_obs.diameter_um.to_numpy(float)
    c, e = brain.geometry_arrays(rows, xy, diameter, factors, RANK)
    return dict(obs=brain_obs, fovs=fovs, counts=counts, names=names, factors=factors, train=train, cache=cache,
                rows=rows, xy=xy, diameter=diameter, c=c, e=e)


def test_rank_genes_matches_gene_features(cohort):
    d = cohort
    panel, records, eligible = brain.gene_features(d["counts"], d["counts"], d["names"], d["obs"], d["fovs"],
                                                   d["factors"], d["train"], RANK)
    labels = brain.donor_label_vector(d["cache"], d["fovs"])
    panel2, records2 = brain.rank_genes(d["cache"], labels)
    np.testing.assert_array_equal(panel, panel2)
    assert records == records2 and eligible == d["cache"]["eligible"]
    # Passing every training donor explicitly is the same as the default.
    panel3, _ = brain.rank_genes(d["cache"], labels, np.ones(len(labels), bool))
    np.testing.assert_array_equal(panel, panel3)


def test_shuffle_keeps_composition_and_breaks_arrangement(cohort):
    d = cohort
    shuffled = brain.shuffle_within_fovs(d["rows"], d["factors"], np.random.default_rng(0))
    for ids in d["rows"]:
        assert sorted(shuffled[ids]) == sorted(d["factors"][ids])
    c_s, e_s = brain.geometry_arrays(d["rows"], d["xy"], d["diameter"], shuffled, RANK)
    np.testing.assert_allclose(c_s, d["c"])
    # The synthetic factors are spatially clustered, so same-factor (diagonal) enrichment must fall.
    diagonal = [i for i, (a, b) in enumerate(zip(*np.triu_indices(RANK))) if a == b]
    assert e_s[:, diagonal].mean() < d["e"][:, diagonal].mean()


def test_permutation_worker_with_true_labels_reproduces_direct_fit(cohort):
    d = cohort
    fovs, train = d["fovs"], d["train"]
    labels, groups = fovs.diagnosis.to_numpy(), fovs.donor.to_numpy()
    donors = d["cache"]["donors"]
    fov_donor = np.searchsorted(donors, groups)
    true = brain.donor_label_vector(d["cache"], fovs)
    families = {"C": d["c"], "E": d["e"]}
    out = brain._permutation_worker(d["cache"], families, fov_donor, train, groups, true[None], ("G", "EG"))
    panel, _ = brain.rank_genes(d["cache"], true)
    for a, matrix in enumerate((panel, np.column_stack([d["e"], panel]))):
        p = brain.fit_fold(matrix[train], labels[train], groups[train], matrix[~train])
        np.testing.assert_allclose(out[0, a], brain.donor_means(groups[~train], p)[1])


def test_shuffle_worker_is_deterministic(cohort):
    d = cohort
    fovs, train = d["fovs"], d["train"]
    labels, groups = fovs.diagnosis.to_numpy(), fovs.donor.to_numpy()
    panel, _ = brain.rank_genes(d["cache"], brain.donor_label_vector(d["cache"], fovs))
    args = (d["rows"], d["xy"], d["diameter"], d["factors"], RANK, d["c"], panel, labels, groups, train)
    first = brain._shuffle_worker(*args, [[1, 0, 0], [1, 0, 1]])
    second = brain._shuffle_worker(*args, [[1, 0, 0], [1, 0, 1]])
    np.testing.assert_array_equal(first, second)
    assert first.shape == (2, len(brain.SHUFFLE_ARMS), 1)


def test_tune_c_returns_grid_value(cohort):
    d = cohort
    fovs, train = d["fovs"], d["train"]
    labels, groups = fovs.diagnosis.to_numpy(), fovs.donor.to_numpy()
    inner = groups.copy()  # one donor per inner group in this synthetic cohort
    C, losses = brain.tune_c("EG", {"C": d["c"], "E": d["e"]}, d["cache"], fovs, train, labels, groups, inner)
    assert C in brain.C_GRID and set(losses) == set(brain.C_GRID)


def test_upper_p():
    assert brain.upper_p([0.1, 0.2, 0.3], 0.25) == pytest.approx(2 / 4)
    assert brain.upper_p([0.1, 0.2, 0.3], 0.9) == pytest.approx(1 / 4)


def test_retile_matches_section_minimum_rule():
    obs = pd.DataFrame({"donor": ["a"] * 4 + ["b"] * 2, "x_um": [100, 1099, 1100, 2500, 5000, 5999],
                        "y_um": [0, 0, 999, 1000, 10, 10], "fov_key": list("pprstt")})
    tiled = brain.retile(obs, 1000)
    assert tiled.fov_key.tolist() == ["a_t1000_0_0", "a_t1000_0_0", "a_t1000_1_0", "a_t1000_2_1",
                                      "b_t1000_0_0", "b_t1000_0_0"]
    tiled = brain.retile(obs, 500)
    assert tiled.fov_key.tolist() == ["a_t500_0_0", "a_t500_1_0", "a_t500_2_1", "a_t500_4_2",
                                      "b_t500_0_0", "b_t500_1_0"]


def test_grouped_splits_differ_between_repeats():
    slides = [f"S{i:02d}" for i in range(14)]
    qc = pd.DataFrame({"slide": np.repeat(slides, 4), "diagnosis": np.tile(["NTC", "NTC", "SCZ", "SCZ"], 14)},
                      index=[f"D{i}" for i in range(56)])
    parts = []
    for repeat in range(3):
        folds = brain.grouped_splits(qc, qc.index, 5, repeat)
        assert sorted(d for f in folds for d in f["test_donors"]) == sorted(qc.index)
        for f in folds:
            assert not set(qc.loc[f["test_donors"], "slide"]) & set(qc.loc[f["train_donors"], "slide"])
        parts.append(sorted(tuple(f["test_slides"]) for f in folds))
    assert parts[0] != parts[1] and parts[1] != parts[2]


def test_rank_grid_is_capped_at_cell_types():
    assert brain.rank_grid(23) == tuple(range(2, 21))
    assert brain.rank_grid(16) == tuple(range(2, 17))
    curve = pd.DataFrame({"k": range(2, 17), "n_runs": 10,
                          "mean_reconstruction_error": np.linspace(10, 0, 15) ** 2})
    rank, _ = brain.choose_rank(curve, brain.rank_grid(16))
    assert 2 <= rank <= 16


def _toy_fold(seed=0):
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"d{i}" for i in range(8)], 6)
    labels = np.where(np.isin(groups, ["d0", "d1", "d2", "d3"]), brain.CONTROL, brain.CASE)
    x = rng.normal(size=(len(groups), 5)) + (labels == brain.CASE)[:, None] * 1.5
    train = ~np.isin(groups, ["d0", "d4"])
    return x, labels, groups, train


def test_default_classifier_is_the_protocol_logistic():
    x, y, g, tr = _toy_fold()
    assert brain.CLASSIFIER == "logistic"
    np.testing.assert_array_equal(brain.fit_fold(x[tr], y[tr], g[tr], x[~tr]),
                                  brain.fit_fold(x[tr], y[tr], g[tr], x[~tr], clf="logistic"))


@pytest.mark.parametrize("clf", ["linear_svm", "rbf_svm", "random_forest", "mlp"])
def test_alternative_classifiers_score_the_case_class(clf):
    x, y, g, tr = _toy_fold()
    p = brain.fit_fold(x[tr], y[tr], g[tr], x[~tr], clf=clf)
    assert p.shape == ((~tr).sum(),) and np.all((p >= 0) & (p <= 1))
    case = y[~tr] == brain.CASE
    assert p[case].mean() > p[~case].mean()  # separable toy data: higher score must mean "case"
    np.testing.assert_array_equal(p, brain.fit_fold(x[tr], y[tr], g[tr], x[~tr], clf=clf))  # deterministic


def test_svm_score_is_half_at_the_decision_boundary():
    x, y, g, tr = _toy_fold(1)
    p = brain.fit_fold(x[tr], y[tr], g[tr], x[~tr], clf="linear_svm")
    weights = brain.normalize_weights(y[tr], g[tr])
    scaler = brain.StandardScaler().fit(x[tr], sample_weight=weights)
    model = brain.LinearSVC(C=1, random_state=brain.LR_SEED).fit(scaler.transform(x[tr]), y[tr], sample_weight=weights)
    margin = model.decision_function(scaler.transform(x[~tr]))
    sign = 1 if list(model.classes_).index(brain.CASE) == 1 else -1
    np.testing.assert_array_equal(p >= 0.5, sign * margin >= 0)


def test_permutation_worker_passes_classifier(cohort):
    fovs, cache = cohort["fovs"], cohort["cache"]
    labels = np.where(fovs.donor.str.startswith("SSc"), brain.CASE, brain.CONTROL)
    donor_labels = brain.donor_label_vector(cache, fovs)
    fov_donor = np.searchsorted(cache["donors"], fovs.donor.to_numpy())
    groups = fovs.donor.to_numpy()
    families = {"C": cohort["c"], "E": cohort["e"]}
    out = {clf: brain._permutation_worker(cache, families, fov_donor, cohort["train"], groups,
                                          donor_labels[None, :], ("G",), clf) for clf in ("logistic", "random_forest")}
    assert not np.allclose(out["logistic"], out["random_forest"])


# Parity with the accepted skin code

@needs_skin
def test_geometry_matches_skin_c9_e45():
    obs, _, _ = synthetic_cohort()
    skin_obs, skin_meta, _ = skin_tables(obs)
    composition, ordered, _ = skin_features.build_fov_features(skin_obs, skin_meta, obs.factor.to_numpy())
    brain_obs, fovs = brain_tables(obs)
    c, e = brain.geometry(brain_obs, fovs, obs.factor.to_numpy(), RANK)
    np.testing.assert_allclose(c, composition.reindex(fovs.index).to_numpy(), atol=1e-12, rtol=0)
    expected = ordered.reindex(fovs.index).loc[:, list(skin_classifier.e45_columns())].to_numpy()
    np.testing.assert_allclose(e, expected, atol=1e-12, rtol=0)
    assert brain.enrichment_names(RANK) == list(skin_classifier.e45_columns())


@needs_skin
@pytest.mark.parametrize("held_out", ["HC0", "SSc2"])
def test_gene_selection_matches_skin_spot_filter(held_out):
    obs, counts, names = synthetic_cohort(seed=1)
    skin_obs, _, skin_fovs = skin_tables(obs)
    train = skin_fovs.patient.ne(held_out).to_numpy()
    factors = obs.factor.to_numpy()
    skin_panel, skin_records, skin_eligible = skin_run.gene_features(
        counts, names, skin_obs, skin_fovs, factors, train, apply_filter=True)
    brain_obs, fovs = brain_tables(obs)
    assert fovs.index.equals(skin_fovs.index)
    panel, records, eligible = brain.gene_features(counts, counts, names, brain_obs, fovs, factors, train, RANK)
    assert eligible == skin_eligible
    assert [r["feature"] for r in records] == [r["feature"] for r in skin_records]
    np.testing.assert_allclose([r["smd"] for r in records], [r["smd"] for r in skin_records], rtol=1e-12)
    np.testing.assert_allclose(panel, skin_panel, rtol=1e-12, atol=0)


@needs_skin
def test_weighted_logistic_matches_skin():
    rng = np.random.default_rng(3)
    groups = np.repeat([f"s{i}" for i in range(7)], rng.integers(3, 12, 7))
    skin_labels = np.where(np.isin(groups, ["s0", "s1", "s2"]), "HC", "SSc")
    x = rng.normal(size=(len(groups), 6)) + (skin_labels == "SSc")[:, None] * 0.5
    test = rng.normal(size=(9, 6))
    expected = skin_classifier._fit_fold(x, skin_labels, groups, test, range(6))
    actual = brain.fit_fold(x, pd.Series(skin_labels).map(LABELS).to_numpy(), groups, test)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(brain.normalize_weights(pd.Series(skin_labels).map(LABELS).to_numpy(), groups),
                               skin_classifier.normalize_weights(skin_labels, groups), rtol=0, atol=1e-15)


def test_rank_rule_matches_skin_selector():
    errors = 100 * np.exp(-0.35 * (np.arange(2, 21) - 2)) + 5
    curve = pd.DataFrame({"k": range(2, 21), "mean_reconstruction_error": errors, "n_runs": 10})
    rank, fraction = brain.choose_rank(curve)
    first = next(k for k, f in zip(range(2, 21), (errors[0] - errors) / (errors[0] - errors[-1])) if f >= 0.75)
    assert rank == first and fraction[rank - 2] >= 0.75 > fraction[rank - 3]
