from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

if "KERAS_HOME" not in os.environ:
    os.environ["KERAS_HOME"] = str(Path(tempfile.gettempdir()) / "keras_cache")

MS_TO_KNOT = 1.943844
WINDOW_SIZE = 24
LABEL_NAMES = ["Aman", "Waspada", "Bahaya"]

# Default RobustScaler parameters from NOAA NDBC training (00_Preprocessing_NOAA_BMKG.ipynb)
DEFAULT_SCALER_CENTER = np.array([1.5, 5.9, 1015.4], dtype=np.float32)
DEFAULT_SCALER_SCALE = np.array(
    [1.3899999260902405, 4.900000095367432, 8.0], dtype=np.float32
)

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
DEFAULT_EXP2_DIR = (
    APP_DIR / "exp2_model"
    if (APP_DIR / "exp2_model" / "model.weights.h5").exists()
    else PROJECT_ROOT / "exp2_model"
)
DEFAULT_NPZ_PATH = (
    APP_DIR / "indonesia_jan2026_features.npz"
    if (APP_DIR / "indonesia_jan2026_features.npz").exists()
    else (
        APP_DIR
        / "notebooks_modular"
        / "dataset_indonesia"
        / "indonesia_jan2026_features.npz"
        if (
            APP_DIR
            / "notebooks_modular"
            / "dataset_indonesia"
            / "indonesia_jan2026_features.npz"
        ).exists()
        else PROJECT_ROOT
        / "notebooks_modular"
        / "dataset_indonesia"
        / "indonesia_jan2026_features.npz"
    )
)


@dataclass(frozen=True)
class PortPreset:
    name: str
    region: str
    lat: float
    lon: float
    note: str


# Offshore coordinates near major Indonesian ports so marine wave grid cells are valid sea points
INDONESIAN_PORTS: list[PortPreset] = [
    PortPreset(
        name="Pelabuhan Merak - Bakauheni (Selat Sunda)",
        region="Banten / Lampung",
        lat=-6.10,
        lon=105.70,
        note="Jalur penyeberangan utama Jawa - Sumatra",
    ),
    PortPreset(
        name="Pelabuhan Cilacap (Samudra Hindia)",
        region="Jawa Tengah Selatan",
        lat=-8.00,
        lon=109.00,
        note="Perairan selatan Jawa dengan paparan swell Samudra Hindia",
    ),
    PortPreset(
        name="Pelabuhan Gilimanuk - Ketapang (Selat Bali)",
        region="Jawa Timur / Bali",
        lat=-8.50,
        lon=114.50,
        note="Lintasan feri Jawa - Bali bagian selatan",
    ),
    PortPreset(
        name="Pelabuhan Benoa (Perairan Selatan Bali)",
        region="Bali",
        lat=-9.00,
        lon=115.25,
        note="Pelabuhan penumpang, wisata, dan logistik Bali",
    ),
    PortPreset(
        name="Pelabuhan Lembar - Padangbai (Selat Lombok)",
        region="Bali / NTB",
        lat=-8.75,
        lon=115.85,
        note="Jalur utama penyeberangan Bali - Lombok",
    ),
    PortPreset(
        name="Pelabuhan Labuan Bajo (Laut Flores)",
        region="NTT",
        lat=-8.25,
        lon=119.75,
        note="Perairan wisata dan pelayaran antar-pulau NTT",
    ),
    PortPreset(
        name="Pelabuhan Tenau Kupang (Laut Sawu)",
        region="NTT",
        lat=-10.00,
        lon=123.30,
        note="Perairan selatan NTT menghadap Laut Sawu / Samudra Hindia",
    ),
    PortPreset(
        name="Pelabuhan Tanjung Priok (Laut Jawa)",
        region="DKI Jakarta",
        lat=-5.85,
        lon=106.90,
        note="Pelabuhan kargo dan penumpang terbesar di Indonesia",
    ),
    PortPreset(
        name="Pelabuhan Tanjung Perak (Perairan Utara Jawa Timur)",
        region="Jawa Timur",
        lat=-6.75,
        lon=112.90,
        note="Hub pelayaran Jawa Timur - Kalimantan - Sulawesi",
    ),
    PortPreset(
        name="Pelabuhan Soekarno-Hatta Makassar (Selat Makassar)",
        region="Sulawesi Selatan",
        lat=-5.20,
        lon=119.10,
        note="Hub logistik Indonesia Tengah dan Timur",
    ),
    PortPreset(
        name="Pelabuhan Bitung (Laut Maluku)",
        region="Sulawesi Utara",
        lat=1.40,
        lon=125.35,
        note="Pelabuhan internasional ujung utara Sulawesi",
    ),
]


def discover_available_models() -> dict[str, Path]:
    """Find locally available Keras models in the project directory."""
    models: dict[str, Path] = {}
    if (DEFAULT_EXP2_DIR / "model.weights.h5").exists():
        models["Exp 2 - 1D-CNN Tuned #1 (NOAA, lokal)"] = DEFAULT_EXP2_DIR

    search_dirs = [
        APP_DIR / "models",
        PROJECT_ROOT / "models",
        PROJECT_ROOT / "notebooks_modular" / "models",
        PROJECT_ROOT / "grib_test",
    ]
    for keras_file in sorted(APP_DIR.glob("*.keras")):
        models[f"{keras_file.stem} (app)"] = keras_file
    for folder in search_dirs:
        if folder.exists():
            for keras_file in sorted(folder.rglob("*.keras")):
                label = f"{keras_file.stem} ({keras_file.parent.name})"
                models[label] = keras_file
    return models


def _build_exp2_fallback():
    import keras
    from keras import layers

    inputs = keras.Input(shape=(WINDOW_SIZE, 3))
    x = layers.Conv1D(64, 3, padding="same", activation="relu")(inputs)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(128, 3, padding="same", activation="relu")(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(3, activation="softmax")(x)
    return keras.Model(inputs, outputs)


def _expected_input_channels(model) -> int | None:
    """Return the model's expected input channels, if it can be read."""
    layers = getattr(model, "layers_spec", None)
    if layers:
        shape = layers[0].get("config", {}).get("batch_shape") or []
        return int(shape[-1]) if shape else None
    shape = getattr(model, "input_shape", None)
    if shape:
        return int(shape[-1])
    return None


def _maybe_wrap_som_hybrid(model, model_path: Path):
    """Wrap 12-channel models with the SOM enrichment step.

    Hybrid SOM+1D-CNN models expect 12 input channels (3 scaled features +
    9 one-hot SOM clusters) while the app feeds scaled (24, 3) windows.
    The wrapper applies the SOM transform first, so no caller changes.
    Requires som_weights.npy next to the model file or in models/.
    """
    if _expected_input_channels(model) != 12:
        return model

    from som_transform import (
        SOMHybridModel,
        find_som_weights,
        load_som_prototypes,
    )

    weights_path = find_som_weights(model_path)
    if weights_path is None:
        raise ValueError(
            "Model hybrid SOM membutuhkan som_weights.npy di folder yang sama "
            "dengan file model atau di folder models/."
        )
    return SOMHybridModel(model, load_som_prototypes(weights_path))


def load_keras_model(model_path: Path):
    """
    Load either the exp2_model directory (config + weights) or a .keras file.
    Uses the lightweight NumPy+h5py runner first for instant startup and minimal RAM
    on cloud tiers (Streamlit Community Cloud / Hugging Face Spaces), and falls back
    to Keras/TensorFlow automatically if a custom/branched architecture is uploaded.

    Hybrid SOM+1D-CNN models (12 input channels) are wrapped automatically so
    the app can keep feeding (24, 3) scaled windows; see som_transform.py.
    """
    model_path = Path(model_path)
    model = None
    try:
        from numpy_keras_runner import LightweightKeras1DCNN

        model = LightweightKeras1DCNN.from_path(model_path)
    except Exception:
        model = None

    if model is None:
        import keras

        if model_path.is_dir():
            config_path = model_path / "config.json"
            weights_path = model_path / "model.weights.h5"
            if config_path.exists():
                with open(config_path, encoding="utf-8") as handle:
                    cfg = json.load(handle)
                try:
                    model = keras.saving.deserialize_keras_object(cfg)
                except Exception:
                    model = _build_exp2_fallback()
            else:
                model = _build_exp2_fallback()
            model.load_weights(weights_path)
        else:
            model = keras.models.load_model(model_path, compile=False)

    return _maybe_wrap_som_hybrid(model, model_path)


def compute_bmkg_class(wvht_m: float, wspd_ms: float) -> int:
    """Compute BMKG composite risk label (0=Aman, 1=Waspada, 2=Bahaya)."""
    wspd_kt = wspd_ms * MS_TO_KNOT
    if wvht_m <= 1.25:
        wave_lvl = 0
    elif wvht_m <= 2.50:
        wave_lvl = 1
    else:
        wave_lvl = 2

    if wspd_kt <= 15.0:
        wind_lvl = 0
    elif wspd_kt <= 21.0:
        wind_lvl = 1
    else:
        wind_lvl = 2

    return max(wave_lvl, wind_lvl)


def fetch_open_meteo_24h(
    lat: float, lon: float, timeout: int = 15
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Fetch the latest 24 consecutive hourly observations of (wvht, wspd, pres)
    from Open-Meteo Marine and Weather APIs (free, no API key required).
    """
    marine_url = "https://marine-api.open-meteo.com/v1/marine"
    weather_url = "https://api.open-meteo.com/v1/forecast"

    marine_params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "wave_height",
        "past_days": 2,
        "forecast_days": 1,
        "timezone": "UTC",
    }
    weather_params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "wind_speed_10m,pressure_msl",
        "wind_speed_unit": "ms",
        "past_days": 2,
        "forecast_days": 1,
        "timezone": "UTC",
    }

    r_marine = requests.get(marine_url, params=marine_params, timeout=timeout)
    r_marine.raise_for_status()
    marine_json = r_marine.json()

    r_weather = requests.get(weather_url, params=weather_params, timeout=timeout)
    r_weather.raise_for_status()
    weather_json = r_weather.json()

    m_hourly = marine_json.get("hourly", {})
    w_hourly = weather_json.get("hourly", {})

    if not m_hourly.get("time") or not w_hourly.get("time"):
        raise ValueError("Data hourly dari Open-Meteo kosong.")

    df_m = pd.DataFrame(
        {
            "time_utc": pd.to_datetime(m_hourly["time"], utc=True),
            "wvht": pd.to_numeric(m_hourly.get("wave_height"), errors="coerce"),
        }
    )
    df_w = pd.DataFrame(
        {
            "time_utc": pd.to_datetime(w_hourly["time"], utc=True),
            "wspd": pd.to_numeric(w_hourly.get("wind_speed_10m"), errors="coerce"),
            "pres": pd.to_numeric(w_hourly.get("pressure_msl"), errors="coerce"),
        }
    )

    df = pd.merge(df_m, df_w, on="time_utc", how="inner").sort_values("time_utc")
    df_valid = df.dropna(subset=["wvht", "wspd", "pres"]).reset_index(drop=True)

    if len(df_valid) < WINDOW_SIZE:
        raise ValueError(
            "Koordinat ini tidak memiliki cukup data gelombang laut valid "
            "(kemungkinan terlalu dekat daratan). Geser koordinat lebih ke arah laut lepas."
        )

    now_utc = pd.Timestamp(datetime.now(timezone.utc)).floor("h")
    past_df = df_valid[df_valid["time_utc"] <= now_utc].reset_index(drop=True)
    if len(past_df) >= WINDOW_SIZE:
        window_df = past_df.tail(WINDOW_SIZE).reset_index(drop=True)
    else:
        window_df = df_valid.tail(WINDOW_SIZE).reset_index(drop=True)

    next_hour_ts = window_df["time_utc"].iloc[-1] + pd.Timedelta(hours=1)
    ref_next = df_valid[df_valid["time_utc"] == next_hour_ts]
    next_hour_ref = None
    if not ref_next.empty:
        row = ref_next.iloc[0]
        next_hour_ref = {
            "time_utc": row["time_utc"],
            "wvht": float(row["wvht"]),
            "wspd": float(row["wspd"]),
            "pres": float(row["pres"]),
            "bmkg_class": compute_bmkg_class(float(row["wvht"]), float(row["wspd"])),
        }

    meta = {
        "source": "Open-Meteo Marine & Weather API (Live)",
        "is_live": True,
        "resolved_lat": float(marine_json.get("latitude", lat)),
        "resolved_lon": float(marine_json.get("longitude", lon)),
        "target_time_utc": next_hour_ts,
        "next_hour_ref": next_hour_ref,
    }
    return window_df, meta


def fetch_offline_fallback_24h(
    lat: float,
    lon: float,
    hour_index: int = 360,
    npz_path: Path = DEFAULT_NPZ_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Load a 24-hour window from the nearest valid sea grid point in the local
    ECMWF Indonesia January 2026 NPZ dataset (offline fallback).
    """
    if not npz_path.exists():
        raise FileNotFoundError(f"Dataset fallback tidak ditemukan: {npz_path}")

    d = np.load(npz_path)
    wvht = d["wvht"].astype(np.float32)
    wspd = d["wspd"].astype(np.float32)
    pres = d["pres"].astype(np.float32)
    lats = d["latitude"].astype(np.float32)
    lons = d["longitude"].astype(np.float32)

    valid_mask = (
        np.isfinite(wvht).all(axis=0)
        & np.isfinite(wspd).all(axis=0)
        & np.isfinite(pres).all(axis=0)
    )
    valid_i, valid_j = np.where(valid_mask)

    dist2 = (lats[valid_i] - lat) ** 2 + (lons[valid_j] - lon) ** 2
    best_k = int(np.argmin(dist2))
    bi, bj = int(valid_i[best_k]), int(valid_j[best_k])

    max_end = wvht.shape[0] - 1
    end_idx = int(np.clip(hour_index, WINDOW_SIZE, max_end))
    start_idx = end_idx - WINDOW_SIZE

    base_time = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")
    times = [base_time + pd.Timedelta(hours=h) for h in range(start_idx, end_idx)]

    window_df = pd.DataFrame(
        {
            "time_utc": times,
            "wvht": wvht[start_idx:end_idx, bi, bj],
            "wspd": wspd[start_idx:end_idx, bi, bj],
            "pres": pres[start_idx:end_idx, bi, bj],
        }
    )

    next_wv = float(wvht[end_idx, bi, bj])
    next_ws = float(wspd[end_idx, bi, bj])
    next_pr = float(pres[end_idx, bi, bj])
    target_ts = base_time + pd.Timedelta(hours=end_idx)

    meta = {
        "source": "Dataset Lokal ECMWF Indonesia Jan 2026 (Mode Offline / Fallback)",
        "is_live": False,
        "resolved_lat": float(lats[bi]),
        "resolved_lon": float(lons[bj]),
        "target_time_utc": target_ts,
        "next_hour_ref": {
            "time_utc": target_ts,
            "wvht": next_wv,
            "wspd": next_ws,
            "pres": next_pr,
            "bmkg_class": compute_bmkg_class(next_wv, next_ws),
        },
    }
    return window_df, meta


def predict_risk_window(
    model,
    window_df: pd.DataFrame,
    tau_bahaya: float | None = None,
    scaler_center: np.ndarray = DEFAULT_SCALER_CENTER,
    scaler_scale: np.ndarray = DEFAULT_SCALER_SCALE,
) -> dict[str, Any]:
    """Run scaling and 1D-CNN inference on a 24-hour window dataframe."""
    if len(window_df) != WINDOW_SIZE:
        raise ValueError(f"Window harus tepat {WINDOW_SIZE} baris, diterima {len(window_df)}.")

    raw = window_df[["wvht", "wspd", "pres"]].to_numpy(dtype=np.float32)
    scaled = (raw - scaler_center) / scaler_scale
    x_input = np.expand_dims(scaled, axis=0)  # (1, 24, 3)

    probs = model.predict(x_input, verbose=0)[0].astype(float)
    argmax_idx = int(np.argmax(probs))

    if tau_bahaya is not None and probs[2] >= tau_bahaya:
        pred_idx = 2
        escalated = argmax_idx != 2
    else:
        pred_idx = argmax_idx
        escalated = False

    last_wvht = float(raw[-1, 0])
    last_wspd = float(raw[-1, 1])
    last_pres = float(raw[-1, 2])
    current_bmkg = compute_bmkg_class(last_wvht, last_wspd)

    return {
        "probs": {
            "Aman": float(probs[0]),
            "Waspada": float(probs[1]),
            "Bahaya": float(probs[2]),
        },
        "pred_idx": pred_idx,
        "pred_label": LABEL_NAMES[pred_idx],
        "argmax_label": LABEL_NAMES[argmax_idx],
        "escalated_by_threshold": escalated,
        "current_bmkg_idx": current_bmkg,
        "current_bmkg_label": LABEL_NAMES[current_bmkg],
        "latest_features": {
            "wvht": last_wvht,
            "wspd_ms": last_wspd,
            "wspd_kt": last_wspd * MS_TO_KNOT,
            "pres": last_pres,
        },
    }


def build_vessel_recommendations(pred_result: dict[str, Any]) -> list[dict[str, str]]:
    """
    Translate 1D-CNN risk prediction + latest marine metrics into BMKG-aligned
    operational sailing recommendations across 4 Indonesian vessel classes.
    """
    pred_idx = pred_result["pred_idx"]
    p_bahaya = pred_result["probs"]["Bahaya"]
    feats = pred_result["latest_features"]
    wv = feats["wvht"]
    kt = feats["wspd_kt"]

    # BMKG maritime safety thresholds per vessel type:
    # Perahu Nelayan: wave >= 1.25 m or wind >= 15 kt
    # Kapal Tongkang: wave >= 1.50 m or wind >= 16 kt
    # Kapal Feri:     wave >= 2.50 m or wind >= 21 kt
    # Kapal Besar:    wave >= 4.00 m or wind >= 27 kt
    vessels = [
        ("Perahu Nelayan", 1.25, 15.0),
        ("Kapal Tongkang", 1.50, 16.0),
        ("Kapal Feri", 2.50, 21.0),
        ("Kapal Kargo / Ukuran Besar", 4.00, 27.0),
    ]

    rows: list[dict[str, str]] = []
    for name, wave_lim, wind_lim in vessels:
        exceeded = (wv >= wave_lim) or (kt >= wind_lim)

        if pred_idx == 2 or p_bahaya >= 0.50:
            if name in ("Perahu Nelayan", "Kapal Tongkang"):
                status = "Tunda Pelayaran"
                advice = (
                    "Risiko Bahaya terdeteksi untuk 1 jam ke depan. "
                    "Disarankan menunda keberangkatan dan mencari perairan terlindung."
                )
            elif name == "Kapal Feri":
                status = "Tunda / Waspada Tinggi"
                advice = (
                    "Kondisi mendekati atau melampaui batas aman feri. "
                    "Ikuti arahan syahbandar dan pertimbangkan penundaan jadwal."
                )
            else:
                status = "Waspada Tinggi"
                advice = (
                    "Tetap dapat melintas dengan kewaspadaan tinggi; "
                    "periksa pengikatan muatan (lashing) dan pantau update BMKG."
                )
        elif pred_idx == 1:
            if name == "Perahu Nelayan" or exceeded:
                status = "Tidak Disarankan / Tunda"
                advice = (
                    f"Status Waspada (batas aman {wave_lim:.2f} m / {wind_lim:.0f} knot). "
                    "Sebaiknya tunda pelayaran hingga gelombang dan angin mereda."
                )
            elif name == "Kapal Tongkang":
                status = "Waspada"
                advice = (
                    "Kondisi gelombang/angin mulai meningkat. "
                    "Pastikan stabilitas muatan dan pantau perubahan tiap jam."
                )
            else:
                status = "Aman dengan Kewaspadaan"
                advice = (
                    "Operasional masih layak, tetapi tetap pantau perkembangan cuaca laut."
                )
        else:
            if exceeded:
                status = "Waspada"
                advice = (
                    "Prediksi model Aman, namun pembacaan terakhir menyentuh batas kapal ini. "
                    "Lakukan pengecekan visual sebelum berangkat."
                )
            else:
                status = "Layak Berlayar"
                advice = (
                    "Kondisi perairan diprediksi kondusif untuk 1 jam ke depan. "
                    "Tetap patuhi prosedur keselamatan standar."
                )

        rows.append(
            {
                "Jenis Kapal": name,
                "Ambang BMKG": f"Gelombang >= {wave_lim:.2f} m / Angin >= {wind_lim:.0f} kt",
                "Rekomendasi": status,
                "Keterangan Operasional": advice,
            }
        )

    return rows
