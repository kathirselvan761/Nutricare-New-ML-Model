# =====================================================
# NUTRICARE AI - POST PREDICTION API
# Research prototype only
# =====================================================

import math
import logging

import numpy as np
import pandas as pd

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict
from typing import Any

logger = logging.getLogger(__name__)


# =====================================================
# REQUEST SCHEMAS
# =====================================================

class PredictionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    synthetic_data: bool
    features: dict[str, Any]


class CombinedPredictionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    synthetic_data: bool

    food: dict[str, Any]
    compliance: dict[str, Any]
    health: dict[str, Any]


# =====================================================
# JSON CONVERSION
# =====================================================

def json_value(value):

    if isinstance(value, np.generic):
        return value.item()

    return value


# =====================================================
# INPUT VALIDATION
# =====================================================

def prepare_input(model, features):

    expected = [
        str(name)
        for name in model.feature_names_in_
    ]

    missing = sorted(
        set(expected) - set(features)
    )

    extra = sorted(
        set(features) - set(expected)
    )

    if missing or extra:

        raise HTTPException(
            status_code=422,
            detail={
                "message": "Invalid input features",
                "missing_features": missing,
                "unexpected_features": extra
            }
        )

    preprocessor = model.named_steps["preprocessor"]

    cleaned = {}

    for name, transformer, columns in (
        preprocessor.transformers_
    ):

        if name == "numeric":

            for column in columns:

                value = features[column]

                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                ):

                    raise HTTPException(
                        status_code=422,
                        detail=f"{column} must be numeric"
                    )

                try:
                    number = float(value)
                except (ValueError, OverflowError):
                    raise HTTPException(
                        status_code=422,
                        detail=f"Invalid value: {column}"
                    )

                if not math.isfinite(number):

                    raise HTTPException(
                        status_code=422,
                        detail=f"{column} must be finite"
                    )

                cleaned[column] = number

        elif name == "categorical":

            encoder = transformer.named_steps["encoder"]

            for column, categories in zip(
                columns,
                encoder.categories_
            ):

                value = features[column]

                allowed = [
                    json_value(category)
                    for category in categories
                ]

                if not isinstance(value, (str, int, float, bool)):

                    raise HTTPException(
                        status_code=422,
                        detail=f"Invalid category: {column}"
                    )

                matches = [
                    category
                    for category in allowed
                    if type(category) is type(value)
                    and category == value
                ]

                if not matches:

                    raise HTTPException(
                        status_code=422,
                        detail={
                            "message": "Unknown category",
                            "feature": column
                        }
                    )

                cleaned[column] = matches[0]

    if set(cleaned) != set(expected):

        raise HTTPException(
            status_code=500,
            detail="Model schema configuration mismatch"
        )

    return pd.DataFrame(
        [cleaned],
        columns=expected
    )


# =====================================================
# SAFETY CHECK
# =====================================================

def verify_research_mode(synthetic_data):

    if synthetic_data is not True:

        raise HTTPException(
            status_code=403,
            detail=(
                "Only synthetic research inputs are allowed. "
                "Real patient predictions are disabled."
            )
        )


# =====================================================
# PREDICTION ENGINE
# =====================================================

def run_prediction(
    model_name,
    features,
    loaded_models
):

    model = loaded_models.get(model_name)

    if model is None:

        raise HTTPException(
            status_code=503,
            detail="Requested model is unavailable"
        )

    dataframe = prepare_input(
        model,
        features
    )

    try:

        prediction = json_value(
            model.predict(dataframe)[0]
        )

        if (
            isinstance(prediction, float)
            and not math.isfinite(prediction)
        ):
            raise ValueError("Non-finite prediction")

        result = {
            "status": "SUCCESS",
            "model": model_name,
            "prediction": prediction,
            "input_feature_count": len(features),
            "mode": "RESEARCH_ONLY",
            "clinical_use_allowed": False,
            "patient_consumption_allowed": False
        }

        if callable(
            getattr(model, "predict_proba", None)
        ):

            probabilities = model.predict_proba(
                dataframe
            )[0]

            if not np.isfinite(probabilities).all():
                raise ValueError("Invalid probabilities")

            result["class_probabilities"] = {

                str(json_value(label)): float(probability)

                for label, probability in zip(
                    model.classes_,
                    probabilities
                )
            }

        if model_name == "food_recommendation":

            result["interpretation"] = (
                "Synthetic food ordering prediction. "
                "Not nutritional suitability."
            )

        elif model_name == "dietary_compliance":

            result["interpretation"] = (
                "Experimental dietary compliance estimate."
            )

        elif model_name == "health_trend":

            result["interpretation"] = (
                "Experimental health trend class. "
                "Not a medical diagnosis."
            )

        return result

    except Exception:

        logger.exception(
            "Prediction failed for %s",
            model_name
        )

        raise HTTPException(
            status_code=500,
            detail="Model prediction failed"
        )


# =====================================================
# FASTAPI ROUTER
# =====================================================

def create_prediction_router(loaded_models):

    router = APIRouter(
        prefix="/predict",
        tags=["Research Predictions"]
    )

    # -------------------------------------------------
    # MODEL 1 - FOOD RECOMMENDATION
    # -------------------------------------------------

    @router.post("/food")
    def predict_food(request: PredictionRequest):

        verify_research_mode(request.synthetic_data)

        return run_prediction(
            "food_recommendation",
            request.features,
            loaded_models
        )

    # -------------------------------------------------
    # MODEL 2 - DIETARY COMPLIANCE
    # -------------------------------------------------

    @router.post("/compliance")
    def predict_compliance(request: PredictionRequest):

        verify_research_mode(request.synthetic_data)

        return run_prediction(
            "dietary_compliance",
            request.features,
            loaded_models
        )

    # -------------------------------------------------
    # MODEL 3 - HEALTH TREND
    # -------------------------------------------------

    @router.post("/health")
    def predict_health(request: PredictionRequest):

        verify_research_mode(request.synthetic_data)

        return run_prediction(
            "health_trend",
            request.features,
            loaded_models
        )

    # -------------------------------------------------
    # ALL THREE MODELS
    # -------------------------------------------------

    @router.post("/all")
    def predict_all(request: CombinedPredictionRequest):

        verify_research_mode(request.synthetic_data)

        return {
            "project": "NutriCare AI",
            "status": "SUCCESS",
            "mode": "RESEARCH_ONLY",
            "clinical_use_allowed": False,
            "patient_consumption_allowed": False,

            "food_recommendation": run_prediction(
                "food_recommendation",
                request.food,
                loaded_models
            ),

            "dietary_compliance": run_prediction(
                "dietary_compliance",
                request.compliance,
                loaded_models
            ),

            "health_trend": run_prediction(
                "health_trend",
                request.health,
                loaded_models
            )
        }

    return router