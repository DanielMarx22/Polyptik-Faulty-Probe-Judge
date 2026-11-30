"""shared paths and settings for all scripts."""
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]

# big data lives outside onedrive so it doesn't get synced to cloud.
DATA = Path.home() / "cs523_data"
RAW_IMOS = DATA / "imos_raw"
CLEAN_IMOS = DATA / "imos_clean"
FEATURES_IMOS = DATA / "imos_features"
TANK = DATA / "tank_sim"

# small outputs (figures, summary tables) live in the project folder.
FIGURES = PROJECT / "results" / "figures"
TABLES = PROJECT / "results" / "tables"

SEED = 523

# trained detectors from 06 (small, but still kept out of onedrive)
MODELS = DATA / "models"

# polyptik backend, imported as-is so the grading engine stays unchanged
POLYPTIK = Path.home() / "OneDrive" / "Desktop" / "Polyptik" / "backend"
