"""Offline loader and NumPy evaluator for AIDA-X LSTM(12)+Dense(1) JSON models."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def _sigmoid(u: np.ndarray) -> np.ndarray:
    # tanh identity avoids exp overflow while matching 1/(1+exp(-u)) to float64 precision.
    return 0.5 * (1.0 + np.tanh(0.5 * u))


def _as_1d_finite(x: Any, name: str = "x") -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


@dataclass(frozen=True)
class AidaXModel:
    """Immutable weights and metadata for an AIDA-X LSTM + Dense reference model."""

    path: Path
    sha256: str
    hidden_size: int
    sample_rate: int
    metadata: dict[str, Any]
    w_x: np.ndarray  # (4 * H,) flattened from (1, 4 * H)
    w_h: np.ndarray  # (H, 4 * H)
    b_lstm: np.ndarray  # (4 * H,)
    w_dense: np.ndarray  # (H,) flattened from (H, 1)
    b_dense: float
    input_batch: np.ndarray
    output_batch: np.ndarray

    @property
    def name(self) -> str:
        return str(self.metadata.get("name", self.path.stem))

    @property
    def license(self) -> str:
        return str(self.metadata.get("license", ""))

    @property
    def param_count(self) -> int:
        return int(self.w_x.size + self.w_h.size + self.b_lstm.size + self.w_dense.size + 1)

    @property
    def layer_shapes(self) -> list[tuple[str, list[tuple[int, ...]]]]:
        return [
            ("lstm", [(1, 4 * self.hidden_size), self.w_h.shape, self.b_lstm.shape]),
            ("dense", [(self.hidden_size, 1), (1,)]),
        ]

    def initial_state(self) -> tuple[np.ndarray, np.ndarray]:
        h = np.zeros(self.hidden_size, dtype=np.float64)
        c = np.zeros(self.hidden_size, dtype=np.float64)
        return h, c

    def forward(
        self,
        x: Any,
        state: tuple[np.ndarray, np.ndarray] | None = None,
        *,
        gate_order: str = "ifco",
    ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
        """Evaluate y = dense(lstm(x)) (non-residual), returning (output, (h_n, c_n))."""
        x_arr = _as_1d_finite(x, "x")
        h_size = self.hidden_size

        if len(gate_order) != 4 or set(gate_order) != {"i", "f", "c", "o"}:
            raise ValueError(f"Invalid gate_order {gate_order!r}; expected permutation of 'ifco'")
        gate_idx = {g: idx for idx, g in enumerate(gate_order)}

        if state is None:
            h, c = self.initial_state()
        else:
            h_in, c_in = state
            h = _as_1d_finite(h_in, "h").copy()
            c = _as_1d_finite(c_in, "c").copy()
            if h.shape != (h_size,) or c.shape != (h_size,):
                raise ValueError(f"State shapes must be ({h_size},), got h={h.shape}, c={c.shape}")

        if x_arr.size == 0:
            return np.empty(0, dtype=np.float64), (h, c)

        i_sl = slice(gate_idx["i"] * h_size, (gate_idx["i"] + 1) * h_size)
        f_sl = slice(gate_idx["f"] * h_size, (gate_idx["f"] + 1) * h_size)
        c_sl = slice(gate_idx["c"] * h_size, (gate_idx["c"] + 1) * h_size)
        o_sl = slice(gate_idx["o"] * h_size, (gate_idx["o"] + 1) * h_size)

        # Precompute input projection x_t * w_x + b_lstm outside the recurrent loop.
        x_proj = x_arr[:, None] * self.w_x[None, :] + self.b_lstm[None, :]
        h_seq = np.empty((x_arr.size, h_size), dtype=np.float64)

        w_h = self.w_h
        for t in range(x_arr.size):
            z = x_proj[t] + h @ w_h
            i_gate = _sigmoid(z[i_sl])
            f_gate = _sigmoid(z[f_sl])
            g_cand = np.tanh(z[c_sl])
            o_gate = _sigmoid(z[o_sl])
            c = f_gate * c + i_gate * g_cand
            h = o_gate * np.tanh(c)
            h_seq[t] = h

        y = h_seq @ self.w_dense + self.b_dense
        return y, (h, c)

    def evaluate(self, x: Any) -> np.ndarray:
        """Stateless full-sequence evaluation starting from zero (h, c) state."""
        y, _ = self.forward(x, state=None)
        return y


@dataclass(frozen=True)
class VerificationResult:
    """Numerical check summary for one AIDA-X reference JSON."""

    name: str
    sha256: str
    sample_rate: int
    hidden_size: int
    param_count: int
    max_abs_err: float
    rmse: float
    esr: float
    residual_max_abs_err: float
    chunk_continuity_max_abs_err: float
    swapped_gate_min_err: float
    passed: bool


def load_model(path: str | Path) -> AidaXModel:
    """Load and validate an AIDA-X LSTM + Dense JSON file."""
    model_path = Path(path)
    raw = model_path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw.decode("utf-8"))

    in_shape = data.get("in_shape")
    if not isinstance(in_shape, list) or len(in_shape) != 3 or in_shape[2] != 1:
        raise ValueError(f"{model_path}: expected in_shape [None, None, 1], got {in_shape!r}")

    layers = data.get("layers")
    if not isinstance(layers, list) or len(layers) != 2:
        raise ValueError(f"{model_path}: expected 2 layers (lstm + dense), got {len(layers) if isinstance(layers, list) else type(layers)}")

    lstm_layer, dense_layer = layers
    if lstm_layer.get("type") != "lstm" or dense_layer.get("type") != "dense":
        raise ValueError(
            f"{model_path}: expected (lstm, dense) layers, got ({lstm_layer.get('type')}, {dense_layer.get('type')})"
        )
    if lstm_layer.get("activation", "") not in ("", None) or dense_layer.get("activation", "") not in ("", "linear", None):
        raise ValueError(
            f"{model_path}: unexpected activations ({lstm_layer.get('activation')!r}, {dense_layer.get('activation')!r})"
        )

    lstm_shape = lstm_layer.get("shape")
    dense_shape = dense_layer.get("shape")
    if not (isinstance(lstm_shape, list) and len(lstm_shape) == 3 and isinstance(lstm_shape[2], int)):
        raise ValueError(f"{model_path}: invalid lstm shape {lstm_shape!r}")
    h_size = int(lstm_shape[2])
    if dense_shape != [None, None, 1]:
        raise ValueError(f"{model_path}: expected dense shape [None, None, 1], got {dense_shape!r}")

    lstm_weights = lstm_layer.get("weights", [])
    dense_weights = dense_layer.get("weights", [])
    if len(lstm_weights) != 3 or len(dense_weights) != 2:
        raise ValueError(f"{model_path}: unexpected weight tensor counts")

    w_x_raw = np.asarray(lstm_weights[0], dtype=np.float64)
    w_h_raw = np.asarray(lstm_weights[1], dtype=np.float64)
    b_raw = np.asarray(lstm_weights[2], dtype=np.float64)
    w_d_raw = np.asarray(dense_weights[0], dtype=np.float64)
    b_d_raw = np.asarray(dense_weights[1], dtype=np.float64)

    if w_x_raw.shape != (1, 4 * h_size) or w_h_raw.shape != (h_size, 4 * h_size) or b_raw.shape != (4 * h_size,):
        raise ValueError(f"{model_path}: LSTM weight shapes mismatch for hidden_size={h_size}")
    if w_d_raw.shape != (h_size, 1) or b_d_raw.shape != (1,):
        raise ValueError(f"{model_path}: Dense weight shapes mismatch for hidden_size={h_size}")

    metadata = dict(data.get("metadata", {}))
    sr_raw = metadata.get("samplerate")
    if sr_raw is None:
        raise ValueError(f"{model_path}: missing metadata.samplerate")
    sample_rate = int(sr_raw)

    input_batch = _as_1d_finite(data["input_batch"], "input_batch")
    output_batch = _as_1d_finite(data["output_batch"], "output_batch")
    if input_batch.shape != output_batch.shape or input_batch.size == 0:
        raise ValueError(f"{model_path}: input_batch/output_batch shape mismatch")

    return AidaXModel(
        path=model_path,
        sha256=sha256,
        hidden_size=h_size,
        sample_rate=sample_rate,
        metadata=metadata,
        w_x=w_x_raw[0].copy(),
        w_h=w_h_raw.copy(),
        b_lstm=b_raw.copy(),
        w_dense=w_d_raw[:, 0].copy(),
        b_dense=float(b_d_raw[0]),
        input_batch=input_batch,
        output_batch=output_batch,
    )


def load_all_models(directory: str | Path = "References/AIDA-X") -> list[AidaXModel]:
    """Load all tw40_*.json models sorted by filename."""
    base = Path(directory)
    paths = sorted(base.glob("tw40_*.json"))
    if not paths:
        raise FileNotFoundError(f"No tw40_*.json files found in {base}")
    return [load_model(p) for p in paths]


def verify_model(model: AidaXModel, max_abs_tol: float = 2e-6) -> VerificationResult:
    """Verify gate ordering, non-residual topology, chunked state continuity, and batch agreement."""
    x = model.input_batch
    y_ref = model.output_batch

    y = model.evaluate(x)
    diff = y - y_ref
    max_err = float(np.max(np.abs(diff)))
    rmse_val = float(np.sqrt(np.mean(diff**2)))
    esr_val = float(np.mean(diff**2) / (np.mean(y_ref**2) + 1e-24))

    res_err = float(np.max(np.abs((y + x) - y_ref)))

    # Chunked evaluation across uneven boundaries must preserve exact (h, c) continuity.
    splits = [1, 17, 255, 512]
    chunks: list[np.ndarray] = []
    state = model.initial_state()
    pos = 0
    for size in splits:
        if pos >= x.size:
            break
        end = min(pos + size, x.size)
        y_chunk, state = model.forward(x[pos:end], state=state)
        chunks.append(y_chunk)
        pos = end
    if pos < x.size:
        y_tail, _ = model.forward(x[pos:], state=state)
        chunks.append(y_tail)
    y_chunked = np.concatenate(chunks)
    chunk_err = float(np.max(np.abs(y_chunked - y)))

    # Verify [i, f, c, o] specifically rather than alternative gate orderings.
    alt_errs = []
    for alt_order in ("icfo", "fico"):
        y_alt, _ = model.forward(x, state=None, gate_order=alt_order)
        alt_errs.append(float(np.max(np.abs(y_alt - y_ref))))
    swapped_min_err = min(alt_errs)

    passed = (
        max_err < max_abs_tol
        and max_err < res_err
        and chunk_err < 1e-13
        and swapped_min_err > 1e-2
    )
    return VerificationResult(
        name=model.name,
        sha256=model.sha256,
        sample_rate=model.sample_rate,
        hidden_size=model.hidden_size,
        param_count=model.param_count,
        max_abs_err=max_err,
        rmse=rmse_val,
        esr=esr_val,
        residual_max_abs_err=res_err,
        chunk_continuity_max_abs_err=chunk_err,
        swapped_gate_min_err=swapped_min_err,
        passed=passed,
    )


def main() -> int:
    models = load_all_models()
    all_ok = True
    for model in models:
        res = verify_model(model)
        status = "PASS" if res.passed else "FAIL"
        print(
            f"[{status}] {res.name} | sha256={res.sha256[:12]} | sr={res.sample_rate} | "
            f"H={res.hidden_size} params={res.param_count} | license={model.license} | "
            f"max_abs_err={res.max_abs_err:.3e} rmse={res.rmse:.3e} "
            f"res_err={res.residual_max_abs_err:.3e} chunk_err={res.chunk_continuity_max_abs_err:.3e}"
        )
        all_ok = all_ok and res.passed
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
