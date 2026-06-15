from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, model_validator


MealType = Literal["breakfast", "lunch", "dinner", "snack", "other"]
SortOrder = Literal["asc", "desc"]
TrendGroupBy = Literal["meal", "day"]


class MealTotalsResponse(BaseModel):
    estimated_weight_g: float = 0
    calories_kcal: float
    calories_min_kcal: float
    calories_max_kcal: float
    protein_g: float
    fat_g: float
    carbohydrate_g: float


class MealAdviceResponse(BaseModel):
    meal_summary: str | None = None
    nutritional_summary: str | None = None
    balance_level: str | None = None
    positive_aspects: list[str] = Field(default_factory=list)
    main_concerns: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    disclaimer: str | None = None


class MealItemResponse(BaseModel):
    meal_item_id: str
    detection_index: int
    food_name: str
    display_name: str | None = None
    decision_status: str | None = None
    recognition_confidence: float | None = None
    estimated_area_cm2: float | None = None
    estimated_volume_cm3: float | None = None
    estimated_weight_g: float | None = None
    calories_kcal: float
    calories_min_kcal: float
    calories_max_kcal: float
    protein_g: float
    fat_g: float
    carbohydrate_g: float
    nutrition_confidence: float | None = None
    assumptions: list[str] = Field(default_factory=list)
    include_in_total: bool
    exclusion_reason: str | None = None


class MealListItemResponse(BaseModel):
    meal_id: str
    meal_date: str
    meal_number: int
    meal_label: str
    meal_type: str | None = None
    meal_type_display: str
    recorded_at: str
    food_count: int
    food_names: list[str]
    total_calories_kcal: float
    total_weight_g: float = 0
    calories_min_kcal: float
    calories_max_kcal: float
    total_protein_g: float
    total_fat_g: float
    total_carbohydrate_g: float
    balance_level: str | None = None
    balance_level_display: str


class MealDetailResponse(BaseModel):
    meal_id: str
    meal_date: str
    meal_number: int
    meal_label: str
    meal_type: str | None = None
    meal_type_display: str
    recorded_at: str
    totals: MealTotalsResponse
    items: list[MealItemResponse]
    meal_advice: MealAdviceResponse


class PaginationResponse(BaseModel):
    page: int
    page_size: int
    total_items: int
    total_pages: int
    has_next: bool
    has_previous: bool


class MealListFiltersResponse(BaseModel):
    date_from: str | None = None
    date_to: str | None = None
    meal_type: str | None = None
    sort_order: SortOrder


class MealListResponse(BaseModel):
    items: list[MealListItemResponse]
    pagination: PaginationResponse
    filters: MealListFiltersResponse


class MealUpdateRequest(BaseModel):
    meal_type: MealType | None = None


class MealDeleteResponse(BaseModel):
    status: str
    meal_id: str


class CalorieTrendPoint(BaseModel):
    meal_id: str
    date: str
    recorded_at: str
    meal_number: int
    meal_type: str | None = None
    label: str
    calories_kcal: float
    calories_min_kcal: float
    calories_max_kcal: float


class DailyCalorieTrendPoint(BaseModel):
    date: str
    label: str
    total_calories_kcal: float
    total_protein_g: float
    total_fat_g: float
    total_carbohydrate_g: float
    meal_count: int


class CalorieTrendSummary(BaseModel):
    point_count: int
    average_calories_kcal: float
    minimum_calories_kcal: float
    maximum_calories_kcal: float


class CalorieTrendResponse(BaseModel):
    group_by: TrendGroupBy
    date_from: str
    date_to: str
    points: list[CalorieTrendPoint | DailyCalorieTrendPoint]
    summary: CalorieTrendSummary | None = None


class TodayMealSummaryItem(BaseModel):
    meal_id: str
    meal_number: int
    meal_type: str | None = None
    total_calories_kcal: float


class TodayNutritionSummaryResponse(BaseModel):
    date: str
    meal_count: int
    total_calories_kcal: float
    total_protein_g: float
    total_fat_g: float
    total_carbohydrate_g: float
    meals: list[TodayMealSummaryItem]


class MealListQuery(BaseModel):
    date_from: date | None = None
    date_to: date | None = None
    meal_type: MealType | None = None
    page: int = Field(default=1, ge=1)
    page_size: int = Field(default=20, ge=1, le=100)
    sort_order: SortOrder = "desc"

    @model_validator(mode="after")
    def validate_date_range(self):
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("date_from cannot be later than date_to")
        return self
