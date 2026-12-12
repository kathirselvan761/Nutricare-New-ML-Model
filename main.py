# ============================================================
# NUTRICARE AI
# DEPLOYMENT STEP 5
# FASTAPI BACKEND DEVELOPMENT
# ============================================================

from pathlib import Path
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import json
import logging
import warnings

import joblib

from fastapi import FastAPI, HTTPException
from sklearn.exceptions import InconsistentVersionWarning


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

APP_NAME = "NutriCare AI"

APP_VERSION = "1.0.0"

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"

CLINICAL_USE_ALLOWED = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("nutricare")

warnings.filterwarnings(
    "error",
    category=InconsistentVersionWarning
)


# ============================================================
# 2. MODEL CONFIGURATION
# ============================================================

MODEL_CONFIG = {

    "food_recommendation": {
        "folder": "model1_food",
        "filename": "food_recommendation_model.joblib",
        "algorithm": "LightGBM",
        "task": "classification",
        "expected_features": 28
    },

    "dietary_compliance": {
        "folder": "model2_compliance",
        "filename": "dietary_compliance_model.joblib",
        "algorithm": "LightGBM",
        "task": "regression",
        "expected_features": 8
    },

    "health_trend": {
        "folder": "model3_health",
        "filename": "health_trend_model.joblib",
        "algorithm": "XGBoost",
        "task": "classification",
        "expected_features": 14
    }
}


# ============================================================
# 3. MODEL STORAGE
# ============================================================

LOADED_MODELS = {}

MODEL_METADATA = {}

MODEL_FEATURES = {}

MODEL_STATUS = {}


# ============================================================
# 4. UTILITY FUNCTIONS
# ============================================================

def current_time():

    return datetime.now(timezone.utc).isoformat()


def extract_features(model):

    features = getattr(
        model,
        "feature_names_in_",
        None
    )

    if features is None and hasattr(model, "steps"):

        features = getattr(
            model.steps[0][1],
            "feature_names_in_",
            None
        )

    if features is None:

        raise ValueError(
            "Model input feature names unavailable."
        )

    return [str(feature) for feature in features]


# ============================================================
# 5. LOAD INDIVIDUAL MODEL
# ============================================================

def load_model(model_name, config):

    model_path = (
        MODEL_DIR
        / config["folder"]
        / config["filename"]
    )

    metadata_path = (
        MODEL_DIR
        / config["folder"]
        / "model_metadata.json"
    )

    if not model_path.is_file():

        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    if not metadata_path.is_file():

        raise FileNotFoundError(
            f"Metadata not found: {metadata_path}"
        )

    # Load trusted locally trained model only.

    model = joblib.load(model_path)

    with metadata_path.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        metadata = json.load(file)

    if not isinstance(metadata, dict) or not metadata:

        raise ValueError("Invalid model metadata.")

    if not callable(getattr(model, "predict", None)):

        raise ValueError("predict() unavailable.")

    features = extract_features(model)

    expected_count = config["expected_features"]

    if len(features) != expected_count:

        raise ValueError(
            f"Feature mismatch for {model_name}. "
            f"Expected {expected_count}, "
            f"found {len(features)}."
        )

    if len(set(features)) != len(features):

        raise ValueError("Duplicate feature names.")

    if config["task"] == "classification":

        if not callable(
            getattr(model, "predict_proba", None)
        ):

            raise ValueError(
                "predict_proba() unavailable."
            )

    LOADED_MODELS[model_name] = model

    MODEL_METADATA[model_name] = metadata

    MODEL_FEATURES[model_name] = features

    MODEL_STATUS[model_name] = {

        "status": "LOADED",

        "algorithm": config["algorithm"],

        "task": config["task"],

        "feature_count": len(features),

        "clinical_use_allowed": False
    }

    logger.info(
        "%s loaded successfully | Features: %s",
        model_name,
        len(features)
    )


# ============================================================
# 6. LOAD ALL THREE MODELS
# ============================================================

def load_all_models():

    logger.info("Starting NutriCare AI model loading")

    LOADED_MODELS.clear()
    MODEL_METADATA.clear()
    MODEL_FEATURES.clear()
    MODEL_STATUS.clear()

    for model_name, config in MODEL_CONFIG.items():

        try:

            load_model(model_name, config)

        except Exception:

            logger.exception(
                "Model loading failed: %s",
                model_name
            )

            MODEL_STATUS[model_name] = {
                "status": "FAILED",
                "clinical_use_allowed": False
            }

    if len(LOADED_MODELS) != len(MODEL_CONFIG):

        raise RuntimeError(
            "Required ML models failed to load."
        )

    logger.info(
        "All %s ML models loaded successfully",
        len(LOADED_MODELS)
    )


# ============================================================
# 7. APPLICATION LIFESPAN
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("NutriCare AI API starting")

    load_all_models()

    try:

        yield

    finally:

        LOADED_MODELS.clear()
        MODEL_METADATA.clear()
        MODEL_FEATURES.clear()
        MODEL_STATUS.clear()

        logger.info("NutriCare AI API stopped")


# ============================================================
# 8. CREATE FASTAPI APPLICATION
# ============================================================

app = FastAPI(

    title="NutriCare AI API",

    description=(
        "Research prototype for AI-based nutrition "
        "decision support. Not approved for clinical use."
    ),

    version=APP_VERSION,

    lifespan=lifespan,

    docs_url="/docs",

    redoc_url="/redoc"
)


# ============================================================
# 9. ROOT ENDPOINT
# ============================================================

@app.get("/")
def root():

    return {

        "project": APP_NAME,

        "version": APP_VERSION,

        "message": "Welcome to NutriCare AI API",

        "status": "RUNNING",

        "mode": "RESEARCH_ONLY",

        "clinical_use_allowed": False,

        "documentation": "/docs"
    }


# ============================================================
# 10. HEALTH CHECK ENDPOINT
# ============================================================

@app.get("/health")
def health_check():

    total_models = len(MODEL_CONFIG)

    loaded_models = len(LOADED_MODELS)

    healthy = loaded_models == total_models

    if not healthy:

        raise HTTPException(
            status_code=503,
            detail="Required models unavailable"
        )

    return {

        "status": "healthy",

        "project": APP_NAME,

        "total_models": total_models,

        "loaded_models": loaded_models,

        "failed_models": total_models - loaded_models,

        "clinical_use_allowed": False,

        "timestamp": current_time()
    }


# ============================================================
# 11. MODEL STATUS ENDPOINT
# ============================================================

@app.get("/models")
def get_models():

    return {

        "total_models": len(MODEL_CONFIG),

        "loaded_models": len(LOADED_MODELS),

        "models": MODEL_STATUS,

        "clinical_use_allowed": False
    }


# ============================================================
# 12. INDIVIDUAL MODEL DETAILS
# ============================================================

@app.get("/models/{model_name}")
def get_model_details(model_name: str):

    if model_name not in MODEL_CONFIG:

        raise HTTPException(
            status_code=404,
            detail="Model not found"
        )

    if model_name not in LOADED_MODELS:

        raise HTTPException(
            status_code=503,
            detail="Model unavailable"
        )

    return {

        "model_name": model_name,

        "status": MODEL_STATUS[model_name],

        "input_features": MODEL_FEATURES[model_name],

        "feature_count": len(
            MODEL_FEATURES[model_name]
        ),

        "clinical_use_allowed": False
    }


# ============================================================
# 13. CLINICAL SAFETY STATUS
# ============================================================

@app.get("/safety")
def safety_status():

    return {

        "mode": "RESEARCH_ONLY",

        "clinical_deployment": "NOT APPROVED",

        "clinical_use_allowed": False,

        "patient_predictions_enabled": False,

        "patient_consumption_allowed": False,

        "nutrition_verification": "PENDING",

        "allergen_verification": "PENDING",

        "doctor_approval": "PENDING",

        "clinical_validation": "PENDING",

        "fresh_independent_holdout": "PENDING",

        "message": (
            "This API is a research prototype. "
            "It must not be used to prescribe "
            "patient diets or medical treatment."
        )
    }


# ============================================================
# 14. LOCAL SERVER EXECUTION
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )