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
# NUMERIC FEATURE VALIDATION
# =====================================================

NUMERIC_RANGES = {
    # Food model
    "recorded_condition_count": (0, 11),
    "condition_status_unknown": (0, 1),
    "hour_sin": (-1, 1),
    "hour_cos": (-1, 1),

    # Compliance model
    "health_compliance_rate": (0, 1),
    "previous_week_compliance": (0, 1),
    "weekly_compliance_change": (-1, 1),
    "compliance_rolling_3weeks": (0, 1),
    "compliance_rolling_4weeks": (0, 1),
    "compliance_std_4weeks": (0, 1),
    "month": (1, 12),
    "week_of_year": (1, 53),

    # Health model
    "compliance_rate": (0, 1),
    "previous_quarter_compliance": (0, 1),
    "quarterly_compliance_difference": (-1, 1),
    "compliance_rolling_2quarters": (0, 1),
    "quarter": (1, 4),
}

INTEGER_FEATURES = {
    "recorded_condition_count",
    "condition_status_unknown",
    "month",
    "week_of_year",
    "quarter",
}

POSITIVE_FEATURES = {
    "age",
    "calculated_bmi",
    "current_bmi",
    "previous_quarter_bmi",
    "bmi_rolling_2quarters",
}

NULLABLE_NUMERIC_FEATURES = {
    # Unknown recorded condition history
    "recorded_condition_count",

    # Missing weekly history
    "previous_week_compliance",
    "weekly_compliance_change",
    "compliance_rolling_3weeks",
    "compliance_rolling_4weeks",
    "compliance_std_4weeks",

    # Missing quarterly history
    "previous_quarter_bmi",
    "previous_quarter_compliance",
    "quarterly_bmi_difference",
    "quarterly_compliance_difference",
    "bmi_rolling_2quarters",
    "compliance_rolling_2quarters",
}


def validate_numeric_range(column, number):

    if column.startswith("has_"):

        if number not in (0, 1):

            raise HTTPException(
                status_code=422,
                detail=f"{column} must be 0 or 1"
            )

    if column in POSITIVE_FEATURES:

        if number <= 0:

            raise HTTPException(
                status_code=422,
                detail=f"{column} must be positive"
            )

    if column in INTEGER_FEATURES:

        if not number.is_integer():

            raise HTTPException(
                status_code=422,
                detail=f"{column} must be an integer"
            )

    if column in NUMERIC_RANGES:

        minimum, maximum = NUMERIC_RANGES[column]

        if not minimum <= number <= maximum:

            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Numeric value out of range",
                    "feature": column,
                    "minimum": minimum,
                    "maximum": maximum
                }
            )


# =====================================================
# REQUEST SCHEMAS
# =====================================================

class PredictionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid", strict=True)

    synthetic_data: bool
    features: dict[str, Any]


class CombinedPredictionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid", strict=True)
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

                if value is None:
                    if column in NULLABLE_NUMERIC_FEATURES or column.startswith("has_"):
                        cleaned[column] = np.nan
                        continue
                    raise HTTPException(
                        status_code=422,
                        detail=f"{column} cannot be null"
                    )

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

                validate_numeric_range(column, number)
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

        if model_name == "dietary_compliance":
            if type(prediction) not in (int, float) or not math.isfinite(prediction):
                raise ValueError("Invalid compliance prediction")
            prediction = float(np.clip(prediction, 0.0, 1.0))
        else:
            expected_classes = {
                "food_recommendation": [0, 1],
                "health_trend": [0, 1, 2],
            }[model_name]
            if type(prediction) is not int or prediction not in expected_classes:
                raise ValueError("Invalid predicted class")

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

            labels = [json_value(label) for label in model.classes_]
            if (
                model_name == "dietary_compliance"
                or labels != expected_classes
                or probabilities.shape != (len(labels),)
                or not np.isfinite(probabilities).all()
                or np.any(probabilities < 0)
                or np.any(probabilities > 1)
                or not math.isclose(float(np.sum(probabilities)), 1.0, abs_tol=1e-5)
            ):
                raise ValueError("Invalid probabilities")

            result["class_probabilities"] = {

                str(json_value(label)): float(probability)

                for label, probability in zip(
                    model.classes_,
                    probabilities
                )
            }

        if model_name != "dietary_compliance" and "class_probabilities" not in result:
            raise ValueError("Missing class probabilities")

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

        logger.error(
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