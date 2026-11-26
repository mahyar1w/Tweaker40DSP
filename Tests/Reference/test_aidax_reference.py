"""Tests for offline AIDA-X LSTM(12)+Dense(1) model loader and evaluator."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from Tools.Validation.aidax_ref import AidaXModel, load_all_models, load_model, verify_model


EXPECTED_MODELS = {
    "tw40_blues_deluxe_deerinkstudios",
    "tw40_blues_solo_deerinkstudios",
    "tw40_british_lead_deerinkstudios",
    "tw40_british_rhythm_deerinkstudios",
    "tw40_california_clean_deerinkstudios",
    "tw40_california_crunch_deerinkstudios",
}


@pytest.fixture(scope="module")
def models() -> list[AidaXModel]:
    try:
        return load_all_models("References/AIDA-X")
    except FileNotFoundError:
        pytest.skip("Optional References/AIDA-X captures not present")


def test_all_six_models_present_and_metadata_valid(models: list[AidaXModel]) -> None:
    assert len(models) == 6
    assert {m.name for m in models} == EXPECTED_MODELS
    for m in models:
        assert m.sample_rate == 48000
        assert m.hidden_size == 12
        assert m.param_count == 685
        assert m.layer_shapes == [
            ("lstm", [(1, 48), (12, 48), (48,)]),
            ("dense", [(12, 1), (1,)]),
        ]
        assert m.license == "CC BY-NC-ND 4.0"
        assert m.metadata.get("based") == "Egnater Tweaker 40"
        assert m.metadata.get("author") == "deer ink studios"
        assert m.input_batch.shape == (2048,)
        assert m.output_batch.shape == (2048,)


@pytest.mark.parametrize("idx", range(6))
def test_reference_batch_gate_order_topology_and_chunk_continuity(
    models: list[AidaXModel], idx: int
) -> None:
    model = models[idx]
    res = verify_model(model, max_abs_tol=2e-6)
    assert res.passed
    assert res.max_abs_err < 2e-6
    assert res.max_abs_err < res.residual_max_abs_err * 0.01
    assert res.chunk_continuity_max_abs_err < 1e-13
    assert res.swapped_gate_min_err > 1e-2


def test_stateful_forward_does_not_mutate_caller_state_and_handles_empty(
    models: list[AidaXModel],
) -> None:
    model = models[0]
    h0, c0 = model.initial_state()
    h0_copy, c0_copy = h0.copy(), c0.copy()

    y_empty, (h_empty, c_empty) = model.forward([], state=(h0, c0))
    assert y_empty.shape == (0,)
    assert np.array_equal(h_empty, h0)
    assert np.array_equal(c_empty, c0)

    # Multi-chunk run starting with 1-sample steps must match full-batch output.
    x = model.input_batch[:64]
    y_full = model.evaluate(x)
    state = (h0, c0)
    ys = []
    for sample in x[:10]:
        y1, state = model.forward([sample], state=state)
        ys.append(y1)
    y_rest, _ = model.forward(x[10:], state=state)
    ys.append(y_rest)
    assert np.allclose(np.concatenate(ys), y_full, atol=1e-14, rtol=0.0)
    # Caller's initial tuple arrays must remain untouched.
    assert np.array_equal(h0, h0_copy)
    assert np.array_equal(c0, c0_copy)

    # Resetting state mid-stream must diverge from continuing with nonzero state.
    y_reset, _ = model.forward(x[10:], state=None)
    assert np.max(np.abs(y_reset - y_rest)) > 1e-4


def test_input_and_schema_validation(models: list[AidaXModel], tmp_path: Path) -> None:
    model = models[0]
    with pytest.raises(ValueError, match="1D"):
        model.forward(np.zeros((4, 2)))
    with pytest.raises(ValueError, match="non-finite"):
        model.forward([0.0, np.nan])
    with pytest.raises(ValueError, match="gate_order"):
        model.forward([0.0], gate_order="bad!")
    with pytest.raises(ValueError, match="State shapes"):
        model.forward([0.0], state=(np.zeros(3), np.zeros(12)))

    bad_json = tmp_path / "bad.json"
    data = json.loads(model.path.read_text(encoding="utf-8"))
    data["layers"][1]["type"] = "gru"
    bad_json.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="layers"):
        load_model(bad_json)
