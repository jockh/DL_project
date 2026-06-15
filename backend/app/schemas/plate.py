from typing import Literal

from math import isfinite

from pydantic import BaseModel, Field, field_validator, model_validator


PLATE_DIAMETER_PRESETS_CM = {
    "small": 18.0,
    "medium": 24.0,
    "large": 28.0,
}


class PlateSizeInput(BaseModel):
    """User-provided or default plate size used for geometric estimation."""

    size_option: Literal["small", "medium", "large", "custom"] = "medium"
    diameter_cm: float | None = Field(default=None, ge=10.0, le=50.0)
    source: Literal["default", "user"] = "user"

    @field_validator("diameter_cm")
    @classmethod
    def diameter_must_be_finite(cls, value: float | None) -> float | None:
        if value is not None and not isfinite(float(value)):
            raise ValueError("diameter_cm must be finite")
        return value

    @model_validator(mode="after")
    def resolve_diameter(self) -> "PlateSizeInput":
        if self.size_option == "custom":
            if self.diameter_cm is None:
                raise ValueError("custom plate size requires diameter_cm")
            return self

        object.__setattr__(
            self,
            "diameter_cm",
            PLATE_DIAMETER_PRESETS_CM[self.size_option],
        )
        return self


def default_plate_input() -> PlateSizeInput:
    """Return the default medium plate input used when clients omit a plate."""

    return PlateSizeInput(size_option="medium", diameter_cm=24.0, source="default")
