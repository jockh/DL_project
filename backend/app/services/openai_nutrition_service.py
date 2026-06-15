from __future__ import annotations

from time import perf_counter, sleep
from typing import Any, Protocol
import json
import logging
import httpx

from openai import APIConnectionError, APIStatusError, APITimeoutError, AuthenticationError, OpenAI, RateLimitError
from pydantic import ValidationError

from app.config import NutritionSettings, get_nutrition_settings
from app.schemas.nutrition import (
    MealAdvice,
    NutritionItemEstimate,
    NutritionResult,
    NutritionTotals,
)
from app.services.openai_network_diagnostics import (
    classify_connection_error,
    connection_diagnostic_payload,
    resolve_verify_path,
    safe_exception_summary,
)
from app.utils.exceptions import (
    NutritionParseError,
    NutritionServiceError,
    NutritionUnavailableError,
)


logger = logging.getLogger(__name__)

METHOD = "openai_structured_nutrition_estimation"


SYSTEM_PROMPT = """
You are a nutrition estimation component for a food recognition API.
Return structured JSON only. Estimate each input food by detection_index.
Never add, remove, merge, or reorder detection_index values.
Return one nutrition item for every input food, including decision_status=controversial and decision_status=unknown.
Do not exclude uncertain foods just because recognition is not classified; instead lower nutrition_confidence, widen calorie ranges, and explain uncertainty in assumptions.
For controversial foods, use the provided canonical food_name as the main candidate while noting conflicting candidates in assumptions.
For unknown_food, estimate from visible area/volume/candidate_labels when possible and use low confidence with wide ranges.
Use measured volume/area/weight when available; otherwise use a conservative standard portion.
If volume or area is unavailable, keep uncertainty wider and explain it in assumptions.
Lower confidence for unknown foods, low recognition confidence, fallback area, unavailable volume, or corrected depth height.
Do not calculate meal totals; the backend will compute totals from item estimates.
Do not include secrets, API keys, request headers, tracebacks, or private system details.
Nutrition values must be finite non-negative numbers and calorie ranges must contain the central estimate.
Use only these enum values:
- decision_status: classified, controversial, unknown
- recognition_reliability: high, medium, low
- portion_basis: volume_and_density, area_and_typical_portion, typical_portion, unavailable
- balance_level: balanced, moderately_balanced, moderately_unbalanced, unbalanced, uncertain
Do not include fields outside the schema.
"""


class NutritionProviderProtocol(Protocol):
    def evaluate(self, nutrition_input: dict[str, Any]) -> NutritionResult:
        """Return a validated nutrition result."""


class OpenAINutritionService:
    """Evaluate nutrition for a batch of recognized food detections."""

    def __init__(
        self,
        *,
        settings: NutritionSettings | None = None,
        client: Any | None = None,
    ):
        self.settings = settings or get_nutrition_settings()
        self.client = client

    def evaluate(self, nutrition_input: dict[str, Any]) -> NutritionResult:
        """Call OpenAI once for all foods and return validated nutrition results."""

        foods = nutrition_input.get("foods") or []
        if not foods:
            return NutritionResult(
                items=[],
                totals=NutritionTotals(),
                meal_advice=MealAdvice(
                    meal_summary="No eligible food detections were available for nutrition estimation.",
                    nutritional_summary="Nutrition totals are unavailable because no foods were included.",
                    balance_level="uncertain",
                ),
                method=METHOD,
            )

        if not self.settings.nutrition_enabled:
            raise self._unavailable("openai_nutrition_disabled", "Nutrition estimation is disabled.")

        if not self.settings.has_api_key and self.client is None:
            raise self._unavailable("openai_api_key_missing", "OPENAI_API_KEY is not configured.")

        if not self.settings.has_model and self.client is None:
            raise self._unavailable("openai_model_not_configured", "OPENAI_NUTRITION_MODEL is not configured.")

        client = self.client or self._create_client()

        logger.info(
            "OpenAI nutrition request started: model=%s foods=%s skipped=%s",
            self.settings.openai_nutrition_model or "<mock>",
            len(foods),
            nutrition_input.get("metadata", {}).get("skipped_food_count", 0),
        )

        started = perf_counter()
        last_error: Exception | None = None
        attempts = max(1, self.settings.nutrition_max_retries + 1)

        for attempt in range(1, attempts + 1):
            try:
                parsed = self._request_structured_result(client, nutrition_input)
                result = self._postprocess_result(parsed, foods)
                latency_ms = round((perf_counter() - started) * 1000, 2)
                logger.info(
                    "OpenAI nutrition request succeeded: model=%s latency_ms=%s included=%s excluded=%s",
                    self.settings.openai_nutrition_model or "<mock>",
                    latency_ms,
                    result.totals.included_item_count,
                    result.totals.excluded_item_count,
                )
                return result
            except AuthenticationError as exc:
                raise self._service_error("openai_authentication_failed", "OpenAI authentication failed.") from exc
            except APITimeoutError as exc:
                last_error = exc
                error_code = "openai_timeout"
            except RateLimitError as exc:
                last_error = exc
                error_code = "openai_rate_limit"
            except APIConnectionError as exc:
                last_error = exc
                error_code = classify_connection_error(exc)
            except APIStatusError as exc:
                last_error = exc
                error_code = "openai_response_invalid"
            except NutritionParseError:
                raise
            except ValidationError as exc:
                issues = validation_issues(exc)
                logger.warning(
                    "OpenAI nutrition response validation failed: errors=%s",
                    issues,
                )
                raise self._parse_error(
                    "OpenAI response failed nutrition schema validation.",
                    code="nutrition_schema_validation_failed",
                    validation_issues=issues,
                ) from exc
            except (ValueError, AttributeError, TypeError, json.JSONDecodeError) as exc:
                raise self._parse_error(
                    str(exc) or type(exc).__name__,
                    code="openai_structured_parse_failed",
                ) from exc

            logger.warning(
                "OpenAI nutrition request failed: attempt=%s/%s error_code=%s summary=%s",
                attempt,
                attempts,
                error_code,
                safe_exception_summary(last_error) if last_error else "",
            )
            if attempt < attempts:
                sleep(0.5 * attempt)

        raise self._service_error(
            error_code if last_error else "openai_response_invalid",
            "OpenAI nutrition request failed.",
            cause=last_error,
        )

    def _create_client(self) -> OpenAI:
        try:
            http_client = httpx.Client(
                verify=resolve_verify_path(),
                timeout=self.settings.nutrition_timeout_seconds,
            )
            return OpenAI(
                api_key=self.settings.openai_api_key,
                timeout=self.settings.nutrition_timeout_seconds,
                max_retries=0,
                http_client=http_client,
            )
        except Exception as exc:
            raise self._service_error(
                "openai_client_initialization_failed",
                "OpenAI client initialization failed.",
                cause=exc,
            ) from exc

    def _request_structured_result(
        self,
        client: Any,
        nutrition_input: dict[str, Any],
    ) -> NutritionResult:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT.strip()},
            {
                "role": "user",
                "content": json.dumps(nutrition_input, ensure_ascii=False, allow_nan=False),
            },
        ]

        parser = getattr(
            getattr(getattr(client, "beta", None), "chat", None),
            "completions",
            None,
        )

        if parser is not None and hasattr(parser, "parse"):
            response = parser.parse(
                model=self.settings.openai_nutrition_model,
                messages=messages,
                response_format=NutritionResult,
                temperature=self.settings.nutrition_temperature,
            )
            parsed = response.choices[0].message.parsed
            if not isinstance(parsed, NutritionResult):
                parsed = NutritionResult.model_validate(parsed)
            return parsed

        response = client.chat.completions.create(
            model=self.settings.openai_nutrition_model,
            messages=messages,
            temperature=self.settings.nutrition_temperature,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "nutrition_result",
                    "schema": NutritionResult.model_json_schema(),
                    "strict": True,
                },
            },
        )
        content = response.choices[0].message.content
        return NutritionResult.model_validate(json.loads(content))

    def _postprocess_result(
        self,
        result: NutritionResult,
        input_foods: list[dict[str, Any]],
    ) -> NutritionResult:
        input_by_index = {
            int(food["detection_index"]): food
            for food in input_foods
        }
        input_indexes = set(input_by_index)
        output_indexes = [int(item.detection_index) for item in result.items]
        output_index_set = set(output_indexes)

        duplicates = sorted(index for index in output_index_set if output_indexes.count(index) > 1)
        if duplicates:
            raise self._parse_error(
                f"OpenAI response duplicate detection_index: {duplicates}",
                code="nutrition_item_index_validation_failed",
            )

        missing = input_indexes - output_index_set
        extra = output_index_set - input_indexes

        if missing:
            raise self._parse_error(
                f"OpenAI response missing detection_index: {sorted(missing)}",
                code="nutrition_item_index_validation_failed",
            )
        if extra:
            raise self._parse_error(
                f"OpenAI response included unexpected detection_index: {sorted(extra)}",
                code="nutrition_item_index_validation_failed",
            )

        normalized_items: list[NutritionItemEstimate] = []
        for item in result.items:
            source = input_by_index[int(item.detection_index)]
            item.food_name = source["food_name"]
            item.decision_status = source["decision_status"]
            item.include_in_total = bool(source.get("include_in_total", True))
            item.exclusion_reason = source.get("exclusion_reason")

            if source.get("estimated_weight_g"):
                item.portion_basis = "volume_and_density"
                item.estimated_weight_g = max(item.estimated_weight_g, source["estimated_weight_g"])
            if source.get("volume_cm3") and item.estimated_volume_cm3 is None:
                item.estimated_volume_cm3 = source["volume_cm3"]

            normalized_items.append(
                NutritionItemEstimate.model_validate(item.model_dump()),
            )

        return NutritionResult(
            items=normalized_items,
            totals=self._compute_totals(normalized_items),
            meal_advice=result.meal_advice,
            method=METHOD,
        )

    def _compute_totals(
        self,
        items: list[NutritionItemEstimate],
    ) -> NutritionTotals:
        included = [item for item in items if item.include_in_total]
        excluded = [item for item in items if not item.include_in_total]

        def total(field: str) -> float:
            return round(sum(float(getattr(item, field)) for item in included), 2)

        return NutritionTotals(
            estimated_weight_g=total("estimated_weight_g"),
            calories_kcal=total("calories_kcal"),
            calories_min_kcal=total("calories_min_kcal"),
            calories_max_kcal=total("calories_max_kcal"),
            protein_g=total("protein_g"),
            fat_g=total("fat_g"),
            carbohydrate_g=total("carbohydrate_g"),
            included_item_count=len(included),
            excluded_item_count=len(excluded),
        )

    def _unavailable(self, code: str, message: str) -> NutritionUnavailableError:
        exc = NutritionUnavailableError(message)
        exc.code = code
        return exc

    def _service_error(self, code: str, message: str, *, cause: Exception | None = None) -> NutritionServiceError:
        exc = NutritionServiceError(message)
        exc.code = code
        if cause is not None:
            exc.safe_exception_summary = safe_exception_summary(cause)
            exc.exception_class = type(cause).__name__
            exc.connection_diagnostics = connection_diagnostic_payload(cause)
        return exc

    def _parse_error(
        self,
        message: str,
        *,
        code: str = "openai_response_validation_failed",
        validation_issues: list[dict[str, Any]] | None = None,
    ) -> NutritionParseError:
        exc = NutritionParseError(message)
        exc.code = code
        if validation_issues is not None:
            exc.validation_issues = validation_issues
            exc.validation_issue_count = len(validation_issues)
        return exc


def validation_issues(exc: ValidationError) -> list[dict[str, str]]:
    return [
        {
            "location": ".".join(str(part) for part in error.get("loc", ())),
            "type": str(error.get("type", "")),
            "message": str(error.get("msg", "")),
        }
        for error in exc.errors(include_url=False, include_input=False)
    ]
