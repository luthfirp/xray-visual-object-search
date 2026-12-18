from pathlib import Path

# ==========================================
# APPLICATION CONFIGURATION
# ==========================================

APP_NAME = "XRay Inspect"
APP_DESCRIPTION = "Visual Object Search for X-Ray Baggage Images"

# ==========================================
# PROJECT PATHS
# ==========================================

ROOT_DIR = Path(__file__).resolve().parent.parent

APP_DIR = ROOT_DIR / "app"
ASSETS_DIR = APP_DIR / "assets"
EVALUATION_DIR = ASSETS_DIR / "evaluation"

MODEL_PATH = (
    ROOT_DIR / "models" / "spxray_yolo26n_best.pt"
)

# ==========================================
# MODEL CONFIGURATION
# ==========================================

MODEL_NAME = "YOLO26n"
DATASET_NAME = "SPXray"

CONF_THRESHOLD = 0.30
IOU_THRESHOLD = 0.70
IMAGE_SIZE = 640

# ==========================================
# SUPPORTED CLASSES
# ==========================================

CLASS_NAMES = [
    "Baton",
    "Plier",
    "Hammer",
    "Powerbank",
    "Scissors",
    "Wrench",
    "Gun",
    "Bullet",
    "Sprayer",
    "Handcuffs",
    "Knife",
    "Lighter"
]

NUM_CLASSES = len(CLASS_NAMES)

# ==========================================
# THEME COLORS
# ==========================================

PRIMARY_COLOR = "#38BDF8"
BACKGROUND_COLOR = "#0B1120"
SECONDARY_COLOR = "#151E2E"

SUCCESS_COLOR = "#22C55E"
WARNING_COLOR = "#F59E0B"
ERROR_COLOR = "#EF4444"