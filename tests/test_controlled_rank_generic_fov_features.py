from __future__ import annotations

import numpy as np
import pytest

from scripts.controlled_rank_generic_fov_features import (
    ContractError,
    aggregate_gene_expression,
    build_spatial_features,
    feature_names,
)


def test_rank_two_directed_focal_radii_diagonal_order_and_smoothing():
    # d0=3 gives radius 6; d1=1 gives radius 2. At distance 5 only 0 -> 1.
    result = build_spatial_features(
        labels=[0, 1], coordinates=[[0, 0], [5, 0]],
        diameters_in_coordinate_units=[3, 1], k=2, unit="cell",
    )
    assert result["composition_columns"] == ("nmf_prop_0", "nmf_prop_1")
    assert result["enrichment_columns"] == (
        "enrichment_1-1", "enrichment_1-2", "enrichment_2-1", "enrichment_2-2"
    )
    assert result["observed_pairs"].tolist() == [[0, 1], [0, 0]]
    assert result["n_edges"] == 1
    assert result["composition"].tolist() == [0.5, 0.5]
    expected = np.log2(np.array([1.0, 2.0, 1.0, 1.0]) / 1.25)
    np.testing.assert_allclose(result["enrichment"], expected)


def test_rank_four_counts_distinct_same_niche_diagonal_pairs_and_c_order():
    # Two distinct niche-0 observations are exactly at radius 2 and see one
    # another in both directions; other observations are beyond their radii.
    result = build_spatial_features(
        labels=[0, 0, 2, 3],
        coordinates=[[0, 0], [2, 0], [4.01, 0], [100, 0]],
        diameters_in_coordinate_units=[1, 1, 0.01, 1], k=4, unit="spot",
    )
    assert result["observed_pairs"].tolist() == [
        [2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]
    ]
    assert result["n_edges"] == 2
    expected = 2 * np.outer([0.5, 0.0, 0.25, 0.25], [0.5, 0.0, 0.25, 0.25])
    expected_score = np.log2((result["observed_pairs"] + 1) / (expected + 1)).ravel(order="C")
    np.testing.assert_allclose(result["enrichment"], expected_score)
    assert result["enrichment_columns"] == tuple(
        f"enrichment_{i + 1}-{j + 1}" for i in range(4) for j in range(4)
    )


def test_boundary_is_included_and_just_beyond_has_zero_edges():
    at_boundary = build_spatial_features(
        [0, 1], [[0, 0], [2, 0]], [1, 1], k=2, unit="spot"
    )
    beyond = build_spatial_features(
        [0, 1], [[0, 0], [2.0001, 0]], [1, 1], k=2, unit="spot"
    )
    assert at_boundary["n_edges"] == 2
    assert at_boundary["observed_pairs"].tolist() == [[0, 1], [1, 0]]
    assert beyond["n_edges"] == 0
    assert (beyond["enrichment"] == 0).all()


def test_singleton_zero_edge_fov_is_retained_with_finite_zero_scores():
    result = build_spatial_features([2], [[10, 4]], [0.25], k=4, unit="cell")
    assert result["composition"].tolist() == [0.0, 0.0, 1.0, 0.0]
    assert result["n_edges"] == 0
    assert np.isfinite(result["enrichment"]).all()
    assert (result["enrichment"] == 0).all()


def test_absent_niche_gene_means_are_nan_and_masked_without_imputation():
    means, absent = aggregate_gene_expression(
        [0, 2, 2], [[1, 10], [3, 30], [5, 50]], k=4
    )
    np.testing.assert_allclose(means[0], [1, 10])
    assert np.isnan(means[1]).all() and np.isnan(means[3]).all()
    np.testing.assert_allclose(means[2], [4, 40])
    assert absent.tolist() == [False, True, False, True]


def test_cell_and_spot_are_provenance_labels_only():
    args = ([0, 1], [[0, 0], [1, 0]], [1, 1])
    cell = build_spatial_features(*args, k=2, unit="cell")
    spot = build_spatial_features(*args, k=2, unit="spot")
    np.testing.assert_array_equal(cell["observed_pairs"], spot["observed_pairs"])
    np.testing.assert_array_equal(cell["enrichment"], spot["enrichment"])
    assert cell["unit"] == cell["provenance"]["unit"] == "cell"
    assert spot["unit"] == spot["provenance"]["unit"] == "spot"
    assert cell["provenance"]["unit_equivalence_claim"] is False
    assert spot["provenance"]["unit_equivalence_claim"] is False
    assert "explicit" in cell["provenance"]["diameter_source"]


def test_names_are_rank_generic_and_deterministic():
    names = feature_names(2)
    assert names == feature_names(2)
    assert names == (
        ("nmf_prop_0", "nmf_prop_1"),
        ("enrichment_1-1", "enrichment_1-2", "enrichment_2-1", "enrichment_2-2"),
    )
    assert len(feature_names(4)[1]) == 16


@pytest.mark.parametrize(
    "labels,coords,diameters,k,match",
    [
        ([], [], [], 2, "nonempty"),
        ([0, 1], [[0, 0]], [1, 1], 2, "shape"),
        ([0, 1], [[0, 0], [np.nan, 0]], [1, 1], 2, "finite"),
        ([0, 1], [[0, 0], [1, 0]], [1], 2, "one value per observation"),
        ([0, 1], [[0, 0], [1, 0]], [1, 0], 2, "positive"),
        ([0], [[0, 0]], [np.finfo(float).max], 1, "twice each diameter"),
        ([0, 2], [[0, 0], [1, 0]], [1, 1], 2, "0..k-1"),
        ([0, 1.5], [[0, 0], [1, 0]], [1, 1], 2, "finite integers"),
        ([0, np.nan], [[0, 0], [1, 0]], [1, 1], 2, "finite integers"),
        ([0, 1e300], [[0, 0], [1, 0]], [1, 1], 2, "0..k-1"),
    ],
)
def test_rejects_invalid_spatial_inputs(labels, coords, diameters, k, match):
    with pytest.raises(ContractError, match=match):
        build_spatial_features(labels, coords, diameters, k=k, unit="cell")


def test_rejects_string_arrays_instead_of_coercing_them_to_numbers():
    with pytest.raises(ContractError, match="real numeric"):
        build_spatial_features(["0"], [[0, 0]], [1], k=1, unit="cell")
    with pytest.raises(ContractError, match="real numeric"):
        build_spatial_features([0], [["0", "0"]], [1], k=1, unit="cell")
    with pytest.raises(ContractError, match="real numeric"):
        aggregate_gene_expression([0], [["1.5"]], k=1)


def test_rejects_complex_geometry_and_gene_values_without_truncation():
    with pytest.raises(ContractError, match="real numeric"):
        build_spatial_features([0], [[1 + 2j, 0]], [1], k=1, unit="cell")
    with pytest.raises(ContractError, match="real numeric"):
        build_spatial_features([0], [[0, 0]], [1 + 2j], k=1, unit="cell")
    with pytest.raises(ContractError, match="real numeric"):
        aggregate_gene_expression([0], [[1 + 2j]], k=1)


def test_rejects_invalid_unit_rank_and_gene_matrix():
    with pytest.raises(ContractError, match="unit"):
        build_spatial_features([0], [[0, 0]], [1], k=1, unit="um")
    with pytest.raises(ContractError, match="unit"):
        build_spatial_features([0], [[0, 0]], [1], k=1, unit=[])
    with pytest.raises(ContractError, match="positive integer"):
        feature_names(0)
    with pytest.raises(ContractError, match="finite"):
        aggregate_gene_expression([0, 1], [[1.0], [np.inf]], k=2)
    with pytest.raises(ContractError, match="finite"):
        aggregate_gene_expression([0, 1], [[1.0], [np.nan]], k=2)
    with pytest.raises(ContractError, match="means must remain finite"):
        aggregate_gene_expression(
            [0, 0], [[np.finfo(float).max], [np.finfo(float).max]], k=1
        )
    with pytest.raises(ContractError, match="shape"):
        aggregate_gene_expression([0, 1], [[1.0]], k=2)
    with pytest.raises(ContractError, match="finite integers"):
        aggregate_gene_expression([0, np.nan], [[1.0], [2.0]], k=2)
