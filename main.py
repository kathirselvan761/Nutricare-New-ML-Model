
# ==========================================================
# NUTRICARE AI - FASTAPI ML BACKEND
# Version: 1.2.0
# GET APIs + POST Prediction APIs
# Research Prototype Only
# ==========================================================

import os
import json
import logging
import secrets
import joblib
import uvicorn

from pathlib import Path
from datetime import datetime, timezone
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from prediction import create_prediction_router
from security import ResearchSecurityMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


# ==========================================================
# 1. APPLICATION CONFIGURATION
# ==========================================================

APP_NAME = "NutriCare AI"
APP_VERSION = "1.2.0"

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

CLINICAL_USE_ALLOWED = False

RESEARCH_API_KEY = os.getenv(
    "RESEARCH_API_KEY", ""
)

RESEARCH_PREDICTIONS_ENABLED = (
    os.getenv(
        "ENABLE_RESEARCH_PREDICTIONS",
        "false"
    ).lower() == "true"
)


# ==========================================================
# 2. LOGGING CONFIGURATION
# ==========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("NutriCareAI")


# ==========================================================
# 3. MODEL CONFIGURATION
# ==========================================================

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


# ==========================================================
# 4. GLOBAL MODEL STORAGE
# ==========================================================

LOADED_MODELS = {}

MODEL_METADATA = {}

MODEL_FEATURES = {}

MODEL_STATUS = {}


# ==========================================================
# 5. TIMESTAMP FUNCTION
# ==========================================================

def get_timestamp():

    return datetime.now(
        timezone.utc
    ).isoformat()


# ==========================================================
# 6. EXTRACT MODEL INPUT FEATURES
# ==========================================================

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
            "Model input features unavailable"
        )

    return [
        str(feature)
        for feature in features
    ]


# ==========================================================
# 7. LOAD MODEL METADATA
# ==========================================================

def load_metadata(folder):

    metadata_files = sorted(
        folder.glob("*.json")
    )

    if len(metadata_files) != 1:

        raise ValueError(
            f"Expected exactly one metadata JSON: {folder.name}"
        )

    metadata_path = metadata_files[0]

    with open(
        metadata_path,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    if not isinstance(metadata, dict) or not metadata:

        raise ValueError(
            "Model metadata is invalid or empty"
        )

    return metadata


# ==========================================================
# 8. LOAD INDIVIDUAL ML MODEL
# ==========================================================

def load_model(model_name, config):

    logger.info(
        "Loading model: %s",
        model_name
    )

    folder = MODEL_DIR / config["folder"]

    model_path = folder / config["filename"]

    if not model_path.is_file():

        raise FileNotFoundError(
            f"Model file missing: {model_path}"
        )

    # Load trusted project model files only.
    model = joblib.load(model_path)

    metadata = load_metadata(folder)

    features = extract_features(model)

    expected_count = config["expected_features"]

    if len(features) != expected_count:

        raise ValueError(
            f"{model_name}: Expected "
            f"{expected_count} features, "
            f"found {len(features)}"
        )

    if len(features) != len(set(features)):

        raise ValueError(
            "Duplicate model input features"
        )

    if not callable(
        getattr(model, "predict", None)
    ):

        raise ValueError(
            "Model does not support prediction"
        )

    if config["task"] == "classification":

        if not callable(
            getattr(model, "predict_proba", None)
        ):

            raise ValueError(
                "Classification probability unavailable"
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


# ==========================================================
# 9. LOAD ALL THREE MODELS
# ==========================================================

def load_all_models():

    LOADED_MODELS.clear()

    MODEL_METADATA.clear()

    MODEL_FEATURES.clear()

    MODEL_STATUS.clear()

    logger.info("=" * 60)

    logger.info(
        "NUTRICARE AI - MODEL LOADING STARTED"
    )

    logger.info("=" * 60)

    for model_name, config in MODEL_CONFIG.items():

        try:

            load_model(
                model_name,
                config
            )

        except Exception:

            logger.exception(
                "Model loading failed: %s",
                model_name
            )

            MODEL_STATUS[model_name] = {

                "status": "FAILED",

                "clinical_use_allowed": False
            }

    total_models = len(MODEL_CONFIG)

    loaded_models = len(LOADED_MODELS)

    failed_models = total_models - loaded_models

    logger.info("=" * 60)

    logger.info(
        "Total models: %s",
        total_models
    )

    logger.info(
        "Loaded models: %s",
        loaded_models
    )

    logger.info(
        "Failed models: %s",
        failed_models
    )

    logger.info("=" * 60)

    if failed_models > 0:

        raise RuntimeError(
            "One or more ML models failed to load"
        )


# ==========================================================
# 10. APPLICATION LIFESPAN
# ==========================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info(
        "Starting NutriCare AI Backend"
    )

    if RESEARCH_PREDICTIONS_ENABLED:

        if len(RESEARCH_API_KEY) < 32:

            raise RuntimeError(
                "Research API key must contain "
                "at least 32 characters"
            )

    load_all_models()

    try:

        yield

    finally:

        logger.info(
            "Shutting down NutriCare AI Backend"
        )

        LOADED_MODELS.clear()

        MODEL_METADATA.clear()

        MODEL_FEATURES.clear()

        MODEL_STATUS.clear()


# ==========================================================
# 11. FASTAPI APPLICATION
# ==========================================================

app = FastAPI(

    title="NutriCare AI API",

    description=(
        "AI-based nutrition decision support "
        "research prototype. "
        "Not approved for clinical use."
    ),

    version=APP_VERSION,

    lifespan=lifespan,

    docs_url="/docs",

    redoc_url="/redoc"
)


# Security middleware and privacy-safe schema errors
app.add_middleware(
    ResearchSecurityMiddleware,
    research_enabled=RESEARCH_PREDICTIONS_ENABLED,
    api_key=RESEARCH_API_KEY,
    body_timeout=10,
    max_concurrent=4,
)

@app.exception_handler(RequestValidationError)
async def private_validation_error(request, exc):
    # Do not return input, body, dynamic field names or exception context.
    return JSONResponse(status_code=422, content={"detail": "Invalid request schema"})


# ==========================================================
# 12. RESEARCH API ACCESS CONTROL
# ==========================================================

security = HTTPBearer(auto_error=False)


def require_research_access(
    credentials: HTTPAuthorizationCredentials = Depends(
        security
    )
):

    if not RESEARCH_PREDICTIONS_ENABLED:

        raise HTTPException(
            status_code=403,
            detail="Research predictions are disabled"
        )

    if credentials is None:

        raise HTTPException(
            status_code=401,
            detail="Research API key required",
            headers={"WWW-Authenticate": "Bearer"}
        )

    if not secrets.compare_digest(
        credentials.credentials.encode("utf-8"),
        RESEARCH_API_KEY.encode("utf-8")
    ):

        raise HTTPException(
            status_code=401,
            detail="Invalid research API key",
            headers={"WWW-Authenticate": "Bearer"}
        )


# ==========================================================
# 13. REGISTER POST PREDICTION ROUTER
# ==========================================================

app.include_router(

    create_prediction_router(
        LOADED_MODELS
    ),

    dependencies=[
        Depends(require_research_access)
    ]
)


# ==========================================================
# 14. GET - HOME ENDPOINT
# ==========================================================

@app.get(
    "/",
    tags=["System"]
)
def home():

    return {

        "project": APP_NAME,

        "version": APP_VERSION,

        "message": (
            "NutriCare AI ML Backend is running"
        ),

        "status": "RUNNING",

        "mode": "RESEARCH_ONLY",

        "clinical_use_allowed": False,

        "documentation": "/docs",

        "health_check": "/health",

        "models": "/models",

        "research_predictions_enabled": (
            RESEARCH_PREDICTIONS_ENABLED
        ),

        "timestamp": get_timestamp()
    }


# ==========================================================
# 15. GET - HEALTH CHECK
# ==========================================================

@app.get(
    "/health",
    tags=["System"]
)
def health_check():

    total_models = len(MODEL_CONFIG)

    loaded_models = len(LOADED_MODELS)

    failed_models = total_models - loaded_models

    if failed_models > 0:

        raise HTTPException(

            status_code=503,

            detail={

                "status": "unhealthy",

                "total_models": total_models,

                "loaded_models": loaded_models,

                "failed_models": failed_models
            }
        )

    return {

        "status": "healthy",

        "project": APP_NAME,

        "total_models": total_models,

        "loaded_models": loaded_models,

        "failed_models": failed_models,

        "clinical_use_allowed": False,

        "timestamp": get_timestamp()
    }


# ==========================================================
# 16. GET - ALL ML MODEL STATUS
# ==========================================================

@app.get(
    "/models",
    tags=["ML Models"]
)
def get_all_models():

    return {

        "project": APP_NAME,

        "total_models": len(MODEL_CONFIG),

        "loaded_models": len(LOADED_MODELS),

        "total_input_features": sum(

            len(features)

            for features in MODEL_FEATURES.values()
        ),

        "models": MODEL_STATUS,

        "clinical_use_allowed": False
    }


# ==========================================================
# 17. GET - INDIVIDUAL MODEL DETAILS
# ==========================================================

@app.get(
    "/models/{model_name}",
    tags=["ML Models"]
)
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

    config = MODEL_CONFIG[model_name]

    model = LOADED_MODELS[model_name]

    features = MODEL_FEATURES[model_name]

    classes = getattr(
        model,
        "classes_",
        None
    )

    if classes is not None:

        classes = classes.tolist()

    else:

        classes = []

    return {

        "model_name": model_name,

        "status": "LOADED",

        "algorithm": config["algorithm"],

        "task": config["task"],

        "feature_count": len(features),

        "input_features": features,

        "classes": classes,

        "prediction_supported": True,

        "probability_supported": callable(
            getattr(
                model,
                "predict_proba",
                None
            )
        ),

        "clinical_use_allowed": False
    }


# ==========================================================
# 18. GET - SAFETY STATUS
# ==========================================================

@app.get(
    "/safety",
    tags=["Safety"]
)
def get_safety_status():

    return {

        "project": APP_NAME,

        "mode": "RESEARCH_ONLY",

        "clinical_deployment": "NOT APPROVED",

        "clinical_use_allowed": False,

        "patient_predictions_enabled": False,

        "patient_consumption_allowed": False,

        "research_predictions_enabled": (
            RESEARCH_PREDICTIONS_ENABLED
        ),

        "research_authentication_required": True,

        "nutrition_verification": "PENDING",

        "allergen_verification": "PENDING",

        "doctor_approval": "PENDING",

        "clinical_validation": "PENDING",

        "fresh_independent_holdout": "PENDING",

        "message": (
            "This system is a research prototype. "
            "Do not use predictions to prescribe "
            "diets or medical treatment."
        )
    }


# ==========================================================
# 19. LOCAL SERVER EXECUTION
# ==========================================================

if __name__ == "__main__":

    uvicorn.run(

        app,

        host="127.0.0.1",

        port=8000
    )


# ==========================================================
# END OF NUTRICARE AI BACKEND
# ==========================================================
