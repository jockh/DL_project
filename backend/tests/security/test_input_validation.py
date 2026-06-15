import pytest
from pydantic import ValidationError

from app.schemas.plate import PlateSizeInput


@pytest.mark.parametrize("diameter", [float("nan"), float("inf"), float("-inf")])
def test_plate_custom_diameter_rejects_non_finite_values(diameter):
    with pytest.raises(ValidationError):
        PlateSizeInput(size_option="custom", diameter_cm=diameter)
