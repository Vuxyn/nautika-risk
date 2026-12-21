from __future__ import annotations

import json
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import h5py
import numpy as np


def _apply_activation(x: np.ndarray, activation: str | None) -> np.ndarray:
    if not activation or activation == "linear":
        return x
    if activation == "relu":
        return np.maximum(x, 0.0)
    if activation == "softmax":
        shifted = x - np.max(x, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        return exps / np.sum(exps, axis=-1, keepdims=True)
    if activation == "sigmoid":
        return 1.0 / (1.0 + np.exp(-x))
    if activation == "tanh":
        return np.tanh(x)
    raise NotImplementedError(f"Aktivasi '{activation}' belum didukung di NumPy runner.")


def _conv1d(
    x: np.ndarray,
    kernel: np.ndarray,
    bias: np.ndarray | None,
    strides: int = 1,
    padding: str = "valid",
    dilation: int = 1,
    activation: str | None = None,
) -> np.ndarray:
    # x: (N, T, C_in), kernel: (K, C_in, C_out)
    n, t_in, c_in = x.shape
    k, k_cin, c_out = kernel.shape
    if c_in != k_cin:
        raise ValueError(f"Channel input ({c_in}) tidak cocok dengan kernel ({k_cin}).")

    eff_k = (k - 1) * dilation + 1
    if padding == "same":
        t_out = int(np.ceil(t_in / strides))
        pad_total = max((t_out - 1) * strides + eff_k - t_in, 0)
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        x_pad = np.pad(x, ((0, 0), (pad_left, pad_right), (0, 0)), mode="constant")
    elif padding == "causal":
        pad_left = eff_k - 1
        x_pad = np.pad(x, ((0, 0), (pad_left, 0), (0, 0)), mode="constant")
        t_out = (x_pad.shape[1] - eff_k) // strides + 1
    elif padding == "valid":
        x_pad = x
        t_out = (t_in - eff_k) // strides + 1
    else:
        raise NotImplementedError(f"Padding '{padding}' belum didukung.")

    out = np.zeros((n, t_out, c_out), dtype=np.float32)
    for t in range(t_out):
        start = t * strides
        patch = x_pad[:, start : start + eff_k : dilation, :]  # (N, K, C_in)
        out[:, t, :] = np.tensordot(patch, kernel, axes=([1, 2], [0, 1]))

    if bias is not None:
        out += bias.reshape(1, 1, c_out)

    return _apply_activation(out, activation)


def _maxpool1d(
    x: np.ndarray,
    pool_size: int = 2,
    strides: int | None = None,
    padding: str = "valid",
) -> np.ndarray:
    if strides is None:
        strides = pool_size
    n, t_in, c = x.shape
    if padding == "same":
        t_out = int(np.ceil(t_in / strides))
        pad_total = max((t_out - 1) * strides + pool_size - t_in, 0)
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        x_pad = np.pad(
            x,
            ((0, 0), (pad_left, pad_right), (0, 0)),
            mode="constant",
            constant_values=-np.inf,
        )
    else:
        x_pad = x
        t_out = (t_in - pool_size) // strides + 1

    out = np.empty((n, t_out, c), dtype=np.float32)
    for t in range(t_out):
        start = t * strides
        out[:, t, :] = np.max(x_pad[:, start : start + pool_size, :], axis=1)
    return out


def _as_int(val: Any, default: int = 1) -> int:
    if val is None:
        return default
    if isinstance(val, (list, tuple)):
        return int(val[0])
    return int(val)


def _read_layer_vars(h5_file: h5py.File, layer_name: str) -> list[np.ndarray]:
    base = f"layers/{layer_name}/vars"
    if base not in h5_file:
        return []
    grp = h5_file[base]
    keys = sorted(grp.keys(), key=lambda s: int(s))
    return [np.asarray(grp[k][:], dtype=np.float32) for k in keys]


class LightweightKeras1DCNN:
    """
    Pure-NumPy inference engine for standard Keras 3 1D-CNN models
    (Conv1D, MaxPooling1D, GlobalAveragePooling1D, GlobalMaxPooling1D,
    BatchNormalization, Flatten, Dropout, Dense).
    Loads both directory format (config.json + model.weights.h5) and .keras zip archives
    without requiring TensorFlow.
    """

    SUPPORTED_LAYERS = {
        "InputLayer",
        "Conv1D",
        "MaxPooling1D",
        "GlobalAveragePooling1D",
        "GlobalMaxPooling1D",
        "BatchNormalization",
        "Flatten",
        "Dropout",
        "Dense",
    }

    def __init__(self, layers_spec: list[dict[str, Any]], backend_name: str = "NumPy (Ringan)"):
        self.layers_spec = layers_spec
        self.backend_name = backend_name

    @classmethod
    def from_path(cls, model_path: Path) -> "LightweightKeras1DCNN":
        model_path = Path(model_path)
        if model_path.is_dir():
            cfg_path = model_path / "config.json"
            weights_path = model_path / "model.weights.h5"
            if not cfg_path.exists() or not weights_path.exists():
                raise FileNotFoundError(
                    f"Folder model harus berisi config.json dan model.weights.h5: {model_path}"
                )
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            with h5py.File(weights_path, "r") as h5f:
                return cls._from_config_and_h5(cfg, h5f)

        if model_path.suffix.lower() == ".keras":
            with zipfile.ZipFile(model_path, "r") as zf:
                cfg = json.loads(zf.read("config.json").decode("utf-8"))
                weights_bytes = zf.read("model.weights.h5")
            with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as tmp:
                tmp.write(weights_bytes)
                tmp_path = Path(tmp.name)
            try:
                with h5py.File(tmp_path, "r") as h5f:
                    return cls._from_config_and_h5(cfg, h5f)
            finally:
                tmp_path.unlink(missing_ok=True)

        raise ValueError(f"Format model tidak dikenali: {model_path}")

    @classmethod
    def _from_config_and_h5(
        cls, cfg: dict[str, Any], h5f: h5py.File
    ) -> "LightweightKeras1DCNN":
        raw_layers = cfg.get("config", {}).get("layers", [])
        if not raw_layers:
            raise ValueError("Daftar layer pada config.json kosong.")

        # Verify linear chain for Functional models
        parsed: list[dict[str, Any]] = []
        for idx, layer in enumerate(raw_layers):
            cls_name = layer.get("class_name", "")
            lcfg = layer.get("config", {})
            lname = lcfg.get("name", f"layer_{idx}")

            if cls_name not in cls.SUPPORTED_LAYERS:
                raise NotImplementedError(
                    f"Layer '{cls_name}' belum didukung oleh NumPy runner."
                )

            # For Functional models, reject multi-branch merges (more than 1 inbound tensor)
            inbound = layer.get("inbound_nodes", [])
            if inbound and isinstance(inbound[0], dict):
                args = inbound[0].get("args", [])
                if len(args) > 1 or (len(args) == 1 and isinstance(args[0], list)):
                    raise NotImplementedError(
                        f"Model bercabang pada layer '{lname}' memerlukan Keras/TensorFlow."
                    )

            weights = _read_layer_vars(h5f, lname)
            parsed.append(
                {
                    "class_name": cls_name,
                    "name": lname,
                    "config": lcfg,
                    "weights": weights,
                }
            )
        return cls(parsed)

    def predict(self, x: np.ndarray, verbose: int = 0) -> np.ndarray:
        del verbose
        out = np.asarray(x, dtype=np.float32)

        for layer in self.layers_spec:
            cls_name = layer["class_name"]
            lcfg = layer["config"]
            w = layer["weights"]

            if cls_name in ("InputLayer", "Dropout"):
                continue
            elif cls_name == "Conv1D":
                kernel = w[0]
                bias = w[1] if (lcfg.get("use_bias", True) and len(w) > 1) else None
                out = _conv1d(
                    out,
                    kernel=kernel,
                    bias=bias,
                    strides=_as_int(lcfg.get("strides"), 1),
                    padding=str(lcfg.get("padding", "valid")),
                    dilation=_as_int(lcfg.get("dilation_rate"), 1),
                    activation=lcfg.get("activation"),
                )
            elif cls_name == "MaxPooling1D":
                pool_size = _as_int(lcfg.get("pool_size"), 2)
                strides = _as_int(lcfg.get("strides"), pool_size)
                out = _maxpool1d(
                    out,
                    pool_size=pool_size,
                    strides=strides,
                    padding=str(lcfg.get("padding", "valid")),
                )
            elif cls_name == "GlobalAveragePooling1D":
                out = np.mean(out, axis=1, keepdims=bool(lcfg.get("keepdims", False)))
            elif cls_name == "GlobalMaxPooling1D":
                out = np.max(out, axis=1, keepdims=bool(lcfg.get("keepdims", False)))
            elif cls_name == "Flatten":
                out = out.reshape(out.shape[0], -1)
            elif cls_name == "BatchNormalization":
                eps = float(lcfg.get("epsilon", 1e-3))
                center = bool(lcfg.get("center", True))
                scale = bool(lcfg.get("scale", True))
                idx = 0
                gamma = w[idx] if scale else 1.0
                if scale:
                    idx += 1
                beta = w[idx] if center else 0.0
                if center:
                    idx += 1
                moving_mean = w[idx]
                moving_var = w[idx + 1]
                out = gamma * (out - moving_mean) / np.sqrt(moving_var + eps) + beta
            elif cls_name == "Dense":
                kernel = w[0]
                bias = w[1] if (lcfg.get("use_bias", True) and len(w) > 1) else None
                out = out @ kernel
                if bias is not None:
                    out = out + bias
                out = _apply_activation(out, lcfg.get("activation"))

        return out.astype(np.float32)
