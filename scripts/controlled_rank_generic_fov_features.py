#!/usr/bin/env python3
"""Synthetic-testable rank-generic spatial features for one in-memory FOV.

This module does not load study data, choose a rank, fit a model, or make
biological/statistical decisions. Coordinates and diameters must use the same
caller-supplied units; the unit label is recorded, never converted.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial import cKDTree


class ContractError(ValueError):
    """An input does not satisfy the synthetic FOV feature contract."""


def _real_float_array(value: Any, name: str) -> np.ndarray:
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf":
        raise ContractError(f"{name} must use a real integer or floating-point dtype")
    return raw.astype(float)


def feature_names(k: int) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return composition and C-order pair names for rank ``k``."""
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ContractError("k must be a positive integer")
    composition = tuple(f"nmf_prop_{i}" for i in range(k))
    enrichment = tuple(f"enrichment_{i + 1}-{j + 1}" for i in range(k) for j in range(k))
    return composition, enrichment


def _validated_inputs(
    labels: Any,
    coordinates: Any,
    diameters_in_coordinate_units: Any,
    k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feature_names(k)
    raw_labels = np.asarray(labels)
    try:
        numeric_labels = _real_float_array(raw_labels, "labels")
        coords = _real_float_array(coordinates, "coordinates")
        diameters = _real_float_array(diameters_in_coordinate_units, "diameters")
    except ContractError as exc:
        raise ContractError("labels, coordinates, and diameters must be real numeric arrays") from exc

    if raw_labels.ndim != 1 or raw_labels.size == 0:
        raise ContractError("labels must be a nonempty one-dimensional array")
    if (not np.isfinite(numeric_labels).all() or
            not np.equal(numeric_labels, np.floor(numeric_labels)).all()):
        raise ContractError("labels must be finite integers in 0..k-1")
    if ((numeric_labels < 0) | (numeric_labels >= k)).any():
        raise ContractError("labels must be in 0..k-1")
    niche_labels = numeric_labels.astype(np.intp)

    n_observations = len(niche_labels)
    if coords.shape != (n_observations, 2) or not np.isfinite(coords).all():
        raise ContractError("coordinates must have shape (n_observations, 2) and be finite")
    if diameters.shape != (n_observations,) or not np.isfinite(diameters).all():
        raise ContractError("diameters must be finite with one value per observation")
    if (diameters <= 0).any():
        raise ContractError("diameters must be positive")
    if (diameters > np.finfo(float).max / 2.0).any():
        raise ContractError("twice each diameter must remain finite")
    return niche_labels, coords, diameters


def build_spatial_features(
    labels: Any,
    coordinates: Any,
    diameters_in_coordinate_units: Any,
    *,
    k: int,
    unit: str,
) -> dict[str, Any]:
    """Compute composition and directed focal-radius enrichment for one FOV.

    Each observation ``i`` uses radius ``2 * diameters[i]``. The cKDTree
    neighborhood includes its radius boundary; only index ``i`` itself is
    removed, so distinct same-niche observations contribute diagonal pairs.
    """
    if not isinstance(unit, str) or unit not in {"cell", "spot"}:
        raise ContractError("unit must be 'cell' or 'spot'")
    composition_columns, enrichment_columns = feature_names(k)
    niche_labels, coords, diameters = _validated_inputs(
        labels, coordinates, diameters_in_coordinate_units, k
    )
    n_observations = len(niche_labels)
    composition = np.bincount(niche_labels, minlength=k).astype(float) / n_observations
    observed = np.zeros((k, k), dtype=np.int64)
    tree = cKDTree(coords)
    for focal in range(n_observations):
        neighbors = tree.query_ball_point(coords[focal], r=2.0 * diameters[focal])
        neighbor_indices = np.asarray([index for index in neighbors if index != focal], dtype=np.intp)
        if neighbor_indices.size:
            observed[niche_labels[focal], :] += np.bincount(
                niche_labels[neighbor_indices], minlength=k
            )

    n_edges = int(observed.sum())
    expected = n_edges * np.outer(composition, composition)
    enrichment = np.log2((observed + 1.0) / (expected + 1.0)).ravel(order="C")
    return {
        "composition": composition,
        "composition_columns": composition_columns,
        "enrichment": enrichment,
        "enrichment_columns": enrichment_columns,
        "observed_pairs": observed,
        "n_edges": n_edges,
        "unit": unit,
        "provenance": {
            "unit": unit,
            "diameter_source": "explicit diameters_in_coordinate_units argument",
            "radius_rule": "2 * focal observation diameter, in coordinate units",
            "unit_equivalence_claim": False,
        },
    }


def aggregate_gene_expression(
    labels: Any,
    expression: Any,
    *,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return mean expression by niche and a per-niche absent boolean mask.

    ``expression`` is observations-by-genes and must be finite. Missing niches
    have NaN means and a True mask entry; values are never imputed.
    """
    # Gene aggregation does not use geometry, but shares the label/rank contract.
    feature_names(k)
    raw_labels = np.asarray(labels)
    try:
        numeric_labels = _real_float_array(raw_labels, "labels")
        matrix = _real_float_array(expression, "expression")
    except ContractError as exc:
        raise ContractError("labels and expression must be real numeric arrays") from exc
    if raw_labels.ndim != 1 or raw_labels.size == 0:
        raise ContractError("labels must be a nonempty one-dimensional array")
    if (not np.isfinite(numeric_labels).all() or
            not np.equal(numeric_labels, np.floor(numeric_labels)).all()):
        raise ContractError("labels must be finite integers in 0..k-1")
    if ((numeric_labels < 0) | (numeric_labels >= k)).any():
        raise ContractError("labels must be in 0..k-1")
    niche_labels = numeric_labels.astype(np.intp)
    if matrix.ndim != 2 or matrix.shape[0] != len(niche_labels) or matrix.shape[1] < 1:
        raise ContractError("expression must have shape (n_observations, n_genes), with at least one gene")
    if not np.isfinite(matrix).all():
        raise ContractError("expression must be finite")

    means = np.full((k, matrix.shape[1]), np.nan, dtype=float)
    absent = np.ones(k, dtype=bool)
    for niche in range(k):
        members = niche_labels == niche
        if members.any():
            with np.errstate(over="ignore", invalid="ignore"):
                niche_mean = matrix[members].mean(axis=0)
            if not np.isfinite(niche_mean).all():
                raise ContractError("gene-expression means must remain finite")
            means[niche] = niche_mean
            absent[niche] = False
    return means, absent
