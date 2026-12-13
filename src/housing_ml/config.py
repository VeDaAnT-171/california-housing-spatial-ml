"""Central configuration, geographic anchors, and domain constants for housing_ml."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class GeographicHub:
    """Named California economic/coastal anchor coordinate."""

    key: str
    name: str
    latitude: float
    longitude: float


RANDOM_STATE: int = 42
EARTH_RADIUS_KM: float = 6371.0088

# Target in sklearn's fetch_california_housing is in units of $100,000.
# Multiplying by 100.0 scales target values to $ thousands (5.00001 -> 500.001).
TARGET_SCALE_TO_THOUSANDS: float = 100.0
CENSORING_CAP_K: float = 500.0

CONFORMAL_ALPHA: float = 0.10
QUANTILES: tuple[float, ...] = (0.10, 0.50, 0.90)

RBF_N_CLUSTERS: int = 12
SPATIAL_BLOCK_CLUSTERS: int = 15
CV_N_SPLITS: int = 5
MORAN_K_NEIGHBORS: int = 8

RAW_FEATURE_NAMES: tuple[str, ...] = (
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
)

NON_SPATIAL_FEATURE_NAMES: tuple[str, ...] = (
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
)

COORDINATE_COLUMNS: tuple[str, str] = ("Latitude", "Longitude")
TARGET_NAME: str = "MedHouseVal"

CALIFORNIA_HUBS: tuple[GeographicHub, ...] = (
    GeographicHub(key="sf", name="San Francisco", latitude=37.7749, longitude=-122.4194),
    GeographicHub(key="sj", name="San Jose / Silicon Valley", latitude=37.3382, longitude=-121.8863),
    GeographicHub(key="la", name="Los Angeles", latitude=34.0522, longitude=-118.2437),
    GeographicHub(key="sd", name="San Diego", latitude=32.7157, longitude=-117.1611),
    GeographicHub(key="sac", name="Sacramento", latitude=38.5816, longitude=-121.4944),
)

CITY_PRESETS: dict[str, dict[str, float | str]] = {
    "San Francisco Bay": {
        "Latitude": 37.7749,
        "Longitude": -122.4194,
        "MedInc": 7.5,
        "HouseAge": 42.0,
        "AveRooms": 5.2,
        "AveBedrms": 1.05,
        "Population": 1250.0,
        "AveOccup": 2.3,
    },
    "Silicon Valley": {
        "Latitude": 37.3861,
        "Longitude": -122.0839,
        "MedInc": 9.8,
        "HouseAge": 30.0,
        "AveRooms": 6.1,
        "AveBedrms": 1.08,
        "Population": 1400.0,
        "AveOccup": 2.7,
    },
    "Los Angeles Coast": {
        "Latitude": 34.0195,
        "Longitude": -118.4912,
        "MedInc": 6.8,
        "HouseAge": 36.0,
        "AveRooms": 5.4,
        "AveBedrms": 1.07,
        "Population": 1600.0,
        "AveOccup": 2.5,
    },
    "San Diego": {
        "Latitude": 32.7157,
        "Longitude": -117.1611,
        "MedInc": 5.6,
        "HouseAge": 26.0,
        "AveRooms": 5.6,
        "AveBedrms": 1.06,
        "Population": 1500.0,
        "AveOccup": 2.6,
    },
    "Fresno / Central Valley": {
        "Latitude": 36.7378,
        "Longitude": -119.7871,
        "MedInc": 2.9,
        "HouseAge": 24.0,
        "AveRooms": 5.1,
        "AveBedrms": 1.04,
        "Population": 1750.0,
        "AveOccup": 3.2,
    },
}

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_CACHE_DIR: Path = PROJECT_ROOT / "data"
RAW_PARQUET_CACHE: Path = DATA_CACHE_DIR / "california_housing_raw.parquet"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
MODELS_DIR: Path = ARTIFACTS_DIR / "models"
