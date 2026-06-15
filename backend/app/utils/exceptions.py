class PipelineError(Exception):
    """Base pipeline error."""


class ModelFileNotFoundError(PipelineError):
    """Model file does not exist."""


class ModelLoadError(PipelineError):
    """Model failed to load."""


class ModelPredictError(PipelineError):
    """Model prediction failed."""


class ModelOutputError(PipelineError):
    """Model output is invalid."""


class ImageFileNotFoundError(PipelineError):
    """Image file does not exist."""


class ImageReadError(PipelineError):
    """Image failed to read."""


class CropStageError(PipelineError):
    """Crop stage failed."""


class NutritionServiceError(PipelineError):
    """Nutrition service failed."""


class NutritionUnavailableError(NutritionServiceError):
    """Nutrition service is disabled or missing configuration."""


class NutritionParseError(NutritionServiceError):
    """Nutrition structured output could not be parsed or validated."""


class MealHistoryError(PipelineError):
    """Base meal history error."""


class MealNotFoundError(MealHistoryError):
    """Meal does not exist or is not owned by the current user."""


class MealAccessDeniedError(MealHistoryError):
    """Meal access is denied."""


class MealValidationError(MealHistoryError):
    """Meal input is invalid."""


class MealPersistenceError(MealHistoryError):
    """Meal history could not be persisted."""


class DuplicateMealError(MealPersistenceError):
    """A meal already exists for the same job."""
