from typing import Any

from pydantic import BaseModel


class StageError(BaseModel):
    code: str
    message: str
    detail: str | None = None
    stage: str
    detection_index: int | None = None
    recoverable: bool = True


def stage_error(
    *,
    code: str,
    message: str,
    stage: str,
    detail: str | None = None,
    detection_index: int | None = None,
    recoverable: bool = True,
) -> dict[str, Any]:
    return StageError(
        code=code,
        message=message,
        detail=detail,
        stage=stage,
        detection_index=detection_index,
        recoverable=recoverable,
    ).model_dump()


def unavailable_error(stage: str, code: str = "model_not_found") -> dict[str, Any]:
    return stage_error(
        code=code,
        message="Volume estimation model is unavailable.",
        stage=stage,
        recoverable=True,
    )
