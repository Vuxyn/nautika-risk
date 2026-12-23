"""Kohonen SOM feature enrichment for the SOM+1D-CNN hybrid model.

The hybrid model (notebooks_modular/02_Model_SOM_CNN.ipynb) does NOT take raw
marine features directly. Its 1D-CNN expects 12 input channels per timestep:

    channels 0-2 : RobustScaler-scaled physical features (wvht, wspd, pres)
    channels 3-11: one-hot encoding of the SOM cluster (BMU) of that timestep

The SOM is a 3x3 Kohonen grid trained on the scaled features, so the 9
prototypes live in scaled space and the BMU lookup must run on the scaled
window, exactly as in the notebook:

    som_onehot = np.eye(9, dtype=np.float32)[cluster_ids]
    X_enriched = np.concatenate([X_all, som_onehot], axis=1)
    cluster_ids = bmu_x * 3 + bmu_y

Pure NumPy, no TensorFlow needed, matching numpy_keras_runner.py.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

GRID_X = 3
GRID_Y = 3
N_CLUSTERS = GRID_X * GRID_Y
N_RAW_FEATURES = 3
N_ENRICHED_FEATURES = N_RAW_FEATURES + N_CLUSTERS

SOM_WEIGHTS_FILENAME = "som_weights.npy"


def load_som_prototypes(weights_path: Path | str) -> np.ndarray:
    """Load SOM prototypes as (9, 3), row-major so index == x * 3 + y.

    Accepts the saved (3, 3, 3) grid layout or a flat (9, 3) layout.
    """
    weights = np.load(weights_path).astype(np.float32)
    if weights.shape == (GRID_X, GRID_Y, N_RAW_FEATURES):
        return weights.reshape(N_CLUSTERS, N_RAW_FEATURES)
    if weights.shape == (N_CLUSTERS, N_RAW_FEATURES):
        return weights
    raise ValueError(
        f"Bentuk som_weights tidak dikenali: {weights.shape}, "
        f"diharapkan (3, 3, 3) atau (9, 3)."
    )


def find_som_weights(model_path: Path | str) -> Path | None:
    """Locate som_weights.npy for a hybrid model file.

    Looks next to the model file first, then in the usual models/ folders.
    """
    model_path = Path(model_path)
    candidates = [
        model_path.parent / SOM_WEIGHTS_FILENAME,
        Path(__file__).resolve().parent / "models" / SOM_WEIGHTS_FILENAME,
        Path(__file__).resolve().parent.parent / "models" / SOM_WEIGHTS_FILENAME,
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def som_enrich(scaled: np.ndarray, prototypes: np.ndarray) -> np.ndarray:
    """Turn a scaled (..., 24, 3) window into (..., 24, 12) hybrid input.

    For each timestep, finds the best matching unit (closest prototype by
    Euclidean distance), one-hot encodes its cluster id, and concatenates
    the raw scaled features first, one-hot second, as in the notebook.
    """
    x = np.asarray(scaled, dtype=np.float32)
    if x.shape[-1] != N_RAW_FEATURES:
        raise ValueError(
            f"Input harus punya {N_RAW_FEATURES} channel, diterima {x.shape[-1]}."
        )
    flat = x.reshape(-1, N_RAW_FEATURES)
    # (N*T, 9) squared Euclidean distances to each prototype.
    dists = (
        np.sum((flat[:, None, :] - prototypes[None, :, :]) ** 2, axis=2)
    )
    bmu = np.argmin(dists, axis=1).astype(np.int64)
    onehot = np.zeros((flat.shape[0], N_CLUSTERS), dtype=np.float32)
    onehot[np.arange(flat.shape[0]), bmu] = 1.0
    enriched = np.concatenate([flat, onehot], axis=1)
    return enriched.reshape(*x.shape[:-1], N_ENRICHED_FEATURES)


class SOMHybridModel:
    """Wraps a plain 1D-CNN so it accepts scaled (..., 24, 3) windows.

    The wrapper applies the SOM enrichment first, then delegates the
    12-channel input to the wrapped CNN. Keeps the same predict() API
    the app already uses (predict(x, verbose=0) -> probabilities).
    """

    def __init__(self, base_model, prototypes: np.ndarray):
        self.base_model = base_model
        self.prototypes = np.asarray(prototypes, dtype=np.float32)
        self.backend_name = getattr(base_model, "backend_name", "NumPy (Ringan)")

    def predict(self, x: np.ndarray, verbose: int = 0) -> np.ndarray:
        enriched = som_enrich(np.asarray(x, dtype=np.float32), self.prototypes)
        return self.base_model.predict(enriched, verbose=verbose)
