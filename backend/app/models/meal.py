from dataclasses import dataclass


@dataclass(frozen=True)
class Meal:
    """Structured nutrition history meal row."""

    id: str
    user_id: str
    job_id: str
    image_id: str
    meal_date: str
    meal_number: int
    recorded_at: str
    nutrition_status: str


@dataclass(frozen=True)
class MealItem:
    """Structured nutrition history item row."""

    id: str
    meal_id: str
    detection_index: int
    food_name: str
