from typing import Literal
import math

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


DecisionStatus = Literal["classified", "controversial", "unknown"]
RecognitionReliability = Literal["high", "medium", "low"]
PortionBasis = Literal[
    "volume_and_density",
    "area_and_typical_portion",
    "typical_portion",
    "unavailable",
]
BalanceLevel = Literal[
    "balanced",
    "moderately_balanced",
    "moderately_unbalanced",
    "unbalanced",
    "uncertain",
]


class NutritionInputFood(BaseModel):
    """Food item sent to the nutrition estimator."""

    model_config = ConfigDict(extra="forbid")

    detection_index: int
    food_name: str = Field(..., min_length=1)
    display_name: str | None = None
    decision_status: DecisionStatus
    recognition_reliability: RecognitionReliability = "low"
    recognition_confidence: float = Field(..., ge=0, le=1)
    candidate_labels: list[dict[str, str | float | None]] = Field(default_factory=list)
    estimated_area_cm2: float | None = Field(default=None, gt=0)
    area_method: str | None = None
    area_status: str | None = None
    volume_cm3: float | None = Field(default=None, gt=0)
    volume_min_cm3: float | None = Field(default=None, ge=0)
    volume_max_cm3: float | None = Field(default=None, ge=0)
    volume_confidence: float = Field(default=0, ge=0, le=1)
    volume_status: str | None = None
    volume_method: str | None = None
    height_overflow_pixel_ratio: float | None = Field(default=None, ge=0, le=1)
    height_minimum_corrected_pixel_ratio: float | None = Field(default=None, ge=0, le=1)
    volume_error_code: str | None = None
    estimated_weight_g: float | None = Field(default=None, gt=0)
    preparation: str | None = None
    include_in_total: bool = True
    exclusion_reason: str | None = None
    assumptions: list[str] = Field(default_factory=list)


class NutritionInputPayload(BaseModel):
    """Payload built from detections before calling OpenAI."""

    model_config = ConfigDict(extra="forbid")

    foods: list[NutritionInputFood]
    metadata: dict = Field(default_factory=dict)
    skipped_items: list[dict] = Field(default_factory=list)


class NutritionItemEstimate(BaseModel):
    """Nutrition estimate for a single detection."""

    model_config = ConfigDict(extra="forbid")

    detection_index: int
    food_name: str = Field(..., min_length=1)
    display_name_zh: str = Field(..., min_length=1)
    decision_status: DecisionStatus
    recognition_reliability: RecognitionReliability
    portion_basis: PortionBasis
    estimated_volume_cm3: float | None = Field(default=None, ge=0)
    estimated_weight_g: float = Field(..., ge=0)
    calories_kcal: float = Field(..., ge=0)
    calories_min_kcal: float = Field(..., ge=0)
    calories_max_kcal: float = Field(..., ge=0)
    protein_g: float = Field(..., ge=0)
    fat_g: float = Field(..., ge=0)
    carbohydrate_g: float = Field(..., ge=0)
    nutrition_confidence: float = Field(..., ge=0, le=1)
    assumptions: list[str] = Field(default_factory=list)
    include_in_total: bool = True
    exclusion_reason: str | None = None

    @field_validator("portion_basis", mode="before")
    @classmethod
    def normalize_portion_basis(cls, value):
        aliases = {
            "measured_weight": "volume_and_density",
            "volume_estimate": "volume_and_density",
            "standard_portion_estimate": "typical_portion",
            "standard_portion": "typical_portion",
            "area_estimate": "area_and_typical_portion",
        }
        if isinstance(value, str):
            return aliases.get(value, value)
        return value

    @field_validator("estimated_volume_cm3", mode="before")
    @classmethod
    def normalize_optional_non_negative(cls, value):
        if value is None:
            return None
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(numeric):
            return None
        return max(numeric, 0)

    @field_validator(
        "estimated_weight_g",
        "calories_kcal",
        "calories_min_kcal",
        "calories_max_kcal",
        "protein_g",
        "fat_g",
        "carbohydrate_g",
        mode="before",
    )
    @classmethod
    def clamp_negative_numbers(cls, value):
        """Clamp model-produced invalid nutrition numbers to zero."""

        if value is None:
            return 0
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return 0
        if not math.isfinite(numeric):
            return 0
        return max(numeric, 0)

    @field_validator("nutrition_confidence", mode="before")
    @classmethod
    def clamp_confidence(cls, value):
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return 0
        if not math.isfinite(numeric):
            return 0
        return min(max(numeric, 0), 1)

    @model_validator(mode="after")
    def normalize_calorie_range(self):
        """Ensure calorie range surrounds the central estimate."""

        values = sorted([
            self.calories_min_kcal,
            self.calories_kcal,
            self.calories_max_kcal,
        ])
        self.calories_min_kcal = values[0]
        self.calories_kcal = values[1]
        self.calories_max_kcal = values[2]
        return self


class NutritionTotals(BaseModel):
    """Python-computed meal totals."""

    model_config = ConfigDict(extra="forbid")

    estimated_weight_g: float = Field(default=0, ge=0)
    calories_kcal: float = Field(default=0, ge=0)
    calories_min_kcal: float = Field(default=0, ge=0)
    calories_max_kcal: float = Field(default=0, ge=0)
    protein_g: float = Field(default=0, ge=0)
    fat_g: float = Field(default=0, ge=0)
    carbohydrate_g: float = Field(default=0, ge=0)
    included_item_count: int = Field(default=0, ge=0)
    excluded_item_count: int = Field(default=0, ge=0)

    @field_validator(
        "estimated_weight_g",
        "calories_kcal",
        "calories_min_kcal",
        "calories_max_kcal",
        "protein_g",
        "fat_g",
        "carbohydrate_g",
        mode="before",
    )
    @classmethod
    def finite_non_negative_totals(cls, value):
        if value is None:
            return 0
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return 0
        if not math.isfinite(numeric):
            return 0
        return max(numeric, 0)


class MealAdvice(BaseModel):
    """Meal-level narrative advice."""

    model_config = ConfigDict(extra="forbid")

    meal_summary: str = ""
    nutritional_summary: str = ""
    balance_level: BalanceLevel = "uncertain"
    positive_aspects: list[str] = Field(default_factory=list)
    main_concerns: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    disclaimer: str = (
        "This nutrition estimate is for general reference only and does not replace medical or dietitian advice."
    )


class NutritionResult(BaseModel):
    """Structured nutrition response returned by the service and API."""

    model_config = ConfigDict(extra="forbid")

    items: list[NutritionItemEstimate]
    totals: NutritionTotals = Field(default_factory=NutritionTotals)
    meal_advice: MealAdvice = Field(default_factory=MealAdvice)
    method: str = "openai_structured_nutrition_estimation"
