#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for lab search algorithm behavior."""

from vpin_lab.lab.search.bayes import generate_bayes
from vpin_lab.lab.search.hyperband import generate_hyperband
from vpin_lab.lab.search.grid import generate_grid
from vpin_lab.lab.search.random import generate_random


def test_bayes_search_not_fixed_first_choice():
    params = {
        "a": [1, 2, 3],
        "b": [10, 20, 30],
    }
    samples = list(generate_bayes(params, n_samples=6, seed=7))
    assert len(samples) == 6
    assert any(sample["a"] != params["a"][0] for sample in samples)
    assert any(sample["b"] != params["b"][0] for sample in samples)


def test_bayes_empty_parameters():
    samples = list(generate_bayes({}, n_samples=3, seed=0))
    assert samples == [{}, {}, {}]


def test_bayes_ignores_empty_parameter_lists():
    params = {"keep": [1, 2], "skip": []}
    samples = list(generate_bayes(params, n_samples=4, seed=1))
    assert len(samples) == 4
    assert all("skip" not in sample for sample in samples)


def test_bayes_respects_maximize_direction():
    samples = list(
        generate_bayes(
            {"alpha": [1, 2, 3]},
            n_samples=3,
            seed=4,
            objective_direction="maximize",
        )
    )
    assert samples[0]["alpha"] == 3


def test_bayes_respects_minimize_direction():
    samples = list(
        generate_bayes(
            {"alpha": [1, 2, 3]},
            n_samples=3,
            seed=4,
            objective_direction="minimize",
        )
    )
    assert samples[0]["alpha"] == 1


def test_hyperband_search_produces_diverse_configs():
    params = {
        "x": [0.1, 0.2, 0.3],
        "y": [5, 10],
    }
    samples = list(generate_hyperband(params, n_samples=5, seed=11))
    assert len(samples) == 5
    unique = {tuple(sorted(sample.items())) for sample in samples}
    assert len(unique) > 1


def test_hyperband_empty_parameters():
    samples = list(generate_hyperband({}, n_samples=4, seed=3))
    assert samples == [{}, {}, {}, {}]


def test_hyperband_deterministic_with_seed():
    p = {"x": [1, 2, 3], "y": [4, 5]}
    first = list(generate_hyperband(p, n_samples=6, seed=8))
    second = list(generate_hyperband(p, n_samples=6, seed=8))
    assert first == second


def test_grid_search_combinations():
    params = {"a": [1, 2], "b": ["x", "y"], "c": [True]}
    combinations = list(generate_grid(params))
    assert combinations == [
        {"a": 1, "b": "x", "c": True},
        {"a": 1, "b": "y", "c": True},
        {"a": 2, "b": "x", "c": True},
        {"a": 2, "b": "y", "c": True},
    ]


def test_grid_empty_values_or_parameters():
    assert list(generate_grid({"a": [1], "b": []})) == []
    assert list(generate_grid({})) == [{}]


def test_random_search_produces_correct_count():
    params = {"a": [1, 2, 3], "b": [10, 20]}
    samples = list(generate_random(params, n_samples=5, seed=42))
    assert len(samples) == 5
    for s in samples:
        assert set(s.keys()) == {"a", "b"}
        assert s["a"] in [1, 2, 3]
        assert s["b"] in [10, 20]


def test_random_search_deterministic_with_seed():
    params = {"x": [1, 2, 3], "y": [4, 5]}
    first = list(generate_random(params, n_samples=6, seed=7))
    second = list(generate_random(params, n_samples=6, seed=7))
    assert first == second


def test_random_search_empty_parameters():
    samples = list(generate_random({}, n_samples=3, seed=0))
    assert samples == [{}, {}, {}]


def test_random_search_single_value_parameters():
    params = {"only": [42]}
    samples = list(generate_random(params, n_samples=4, seed=1))
    assert all(s == {"only": 42} for s in samples)
