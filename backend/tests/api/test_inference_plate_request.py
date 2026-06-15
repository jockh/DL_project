import pytest
from pydantic import ValidationError

from app.api.inference import CreateInferenceJobRequest


def test_create_inference_job_request_accepts_plate_preset():
    request = CreateInferenceJobRequest(
        image_id="image-1",
        plate={"size_option": "large", "diameter_cm": 20},
    )

    assert request.plate is not None
    assert request.plate.size_option == "large"
    assert request.plate.diameter_cm == 28.0


def test_create_inference_job_request_allows_missing_plate():
    request = CreateInferenceJobRequest(image_id="image-1")

    assert request.plate is None


def test_create_inference_job_request_accepts_custom_plate():
    request = CreateInferenceJobRequest(
        image_id="image-1",
        plate={"size_option": "custom", "diameter_cm": 31.5},
    )

    assert request.plate is not None
    assert request.plate.size_option == "custom"
    assert request.plate.diameter_cm == 31.5


def test_create_inference_job_request_rejects_invalid_custom_plate():
    with pytest.raises(ValidationError):
        CreateInferenceJobRequest(
            image_id="image-1",
            plate={"size_option": "custom", "diameter_cm": 5},
        )
