from pathlib import Path
from time import perf_counter
from typing import Any

from app.pipeline.stages.detect_stage import DetectStage
from app.pipeline.stages.detection_deduplication_stage import DetectionDeduplicationStage
from app.pipeline.stages.crop_stage import CropStage
from app.pipeline.stages.classification_stage import ClassificationStage
from app.pipeline.stages.review_stage import ReviewStage
from app.pipeline.stages.nutrition_input_stage import NutritionInputStage
from app.pipeline.stages.nutrition_stage import NutritionStage
from app.pipeline.stages.parallel_analysis_stage import ParallelAnalysisStage
from app.schemas.plate import PlateSizeInput, default_plate_input

from app.utils.paths import (
    PROJECT_ROOT,
    resolve_project_path,
    to_project_relative_path,
    normalize_paths_for_response,
)


class FoodRecognitionPipeline:
    """
    FoodRecognitionPipeline

    Current stages:
    1. DetectStage
       - Detect food regions using YOLO food detector.
       - YOLO only detects whether a region is food.

    2. CropStage
       - Crop detected food regions.
       - Save crops to backend/data/temp/crops/{job_id}/.

    3. ClassificationStage
       - Use CLIP + FAISS to classify each crop.
       - Output food_name, confidence, top_k, decision_status.

    4. User-visible postprocess
       - Hide duplicated whole-meal boxes.
       - Keep meaningful large boxes such as rice, noodles, pizza, pasta, etc.

    5. ReviewStage
       - Save unknown / controversial samples for later review.

    Future stages:
    6. DecisionStage
       - Merge YOLO + CLIP/CNN/FAISS confidence.
       - Decide confident / unknown / controversial.

    7. CalorieStage
       - Estimate calories and portion size.
    """

    def __init__(
        self,
        pipeline_name: str = "food_recognition_pipeline",
        pipeline_version: str = "v1.0.0",
        yolo_model_path: str = "models/food_detect.pt",
        device: str | None = "cuda:0",
        enable_crop: bool = True,
        enable_classification: bool = True,
        enable_review: bool = True,
        enable_nutrition: bool = True,
        keep_raw_outputs: bool = True,
    ):
        self.pipeline_name = pipeline_name
        self.pipeline_version = pipeline_version
        self.device = device
        self.enable_crop = enable_crop
        self.enable_classification = enable_classification
        self.enable_review = enable_review
        self.enable_nutrition = enable_nutrition
        self.keep_raw_outputs = keep_raw_outputs
        self.project_root = PROJECT_ROOT

        resolved_model_path = resolve_project_path(yolo_model_path)

        self.detect_stage = DetectStage(
            model_path=str(resolved_model_path),
            model_name="yolov8_food_detector",
            model_version="v1.0.0",
            confidence_threshold=0.25,
            iou_threshold=0.45,
            max_detections=20,
            min_box_area_ratio=0.001,
            allowed_class_names={"food"},
            device=self.device,
            fallback_to_full_image=False,
        )

        self.crop_stage = CropStage(
            base_crop_dir=str(resolve_project_path("data/temp/crops")),
            padding_ratio=0.08,
            output_format="JPEG",
            output_quality=90,
            min_crop_size=32,
            min_crop_area_ratio=0.002,
        )

        self.classification_stage = ClassificationStage(
            index_path="food101_faiss/food.index",
            metadata_path="food101_faiss/metadata.csv",
            threshold_path="food101_faiss/best_thresholds.json",
            model_name="ViT-B/32",
            model_version="v1.0.0",
            topk=30,
            device=self.device,
            enable_coarse_classification=True,
        )

        self.review_stage = ReviewStage(
            base_review_dir="data/review",
            save_unknown=True,
            save_controversial=True,
            save_metadata=True,
        )
        self.deduplication_stage = DetectionDeduplicationStage()

        self.nutrition_input_stage = NutritionInputStage()
        self.nutrition_stage = NutritionStage()
        self.parallel_analysis_stage = ParallelAnalysisStage()

    def run(
        self,
        image_path: str,
        job_id: str = "manual_test",
        plate_input: PlateSizeInput | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        pipeline_start = perf_counter()

        path = resolve_project_path(image_path)

        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")

        resolved_plate_input = self._resolve_plate_input(plate_input)

        stage_summaries: dict[str, Any] = {}
        raw_outputs: dict[str, Any] = {}

        # 1. DetectStage
        detect_result = self._run_detect_stage(path)
        detect_result = normalize_paths_for_response(detect_result)
        stage_summaries["detect"] = self._summarize_detect_stage(detect_result)

        if self.keep_raw_outputs:
            raw_outputs["detect"] = detect_result

        dedup_result = self.deduplication_stage.run(detect_result["detections"])
        stage_summaries["detection_deduplication"] = {
            "stage": dedup_result["stage"],
            "status": dedup_result["status"],
            "latency_ms": dedup_result["latency_ms"],
            "input_count": dedup_result["input_count"],
            "kept_count": dedup_result["kept_count"],
            "removed_count": dedup_result["removed_count"],
        }
        detect_result = {
            **detect_result,
            "detections": dedup_result["detections"],
            "num_detections": dedup_result["kept_count"],
            "deduplication": stage_summaries["detection_deduplication"],
        }
        if self.keep_raw_outputs:
            raw_outputs["detection_deduplication"] = dedup_result

        # 2. CropStage
        crop_result: dict[str, Any] | None = None

        if self.enable_crop:
            crop_result = self._run_crop_stage(
                path=path,
                detections=detect_result["detections"],
                job_id=job_id,
            )

            crop_result = normalize_paths_for_response(crop_result)
            stage_summaries["crop"] = self._summarize_crop_stage(crop_result)

            if self.keep_raw_outputs:
                raw_outputs["crop"] = crop_result

        classification_result: dict[str, Any] | None = None
        review_result: dict[str, Any] | None = None
        plate_segmentation: dict[str, Any] | None = None
        plate_estimation: dict[str, Any] | None = None
        volume_estimation: dict[str, Any] | None = None
        parallel_analysis: dict[str, Any] | None = None

        if crop_result is not None:
            parallel_result = self.parallel_analysis_stage.run(
                image_path=path,
                job_id=job_id,
                image_width=detect_result["image_width"],
                image_height=detect_result["image_height"],
                crop_result=crop_result,
                classification_branch=lambda: self._run_classification_review_branch(
                    job_id=job_id,
                    detect_result=detect_result,
                    crop_result=crop_result,
                ),
                plate_input=resolved_plate_input,
            )
            classification_result = parallel_result.get("classification_result")
            review_result = parallel_result.get("review_result")
            all_detections = parallel_result["all_detections"]
            user_visible_detections = parallel_result["user_visible_detections"]
            plate_segmentation = parallel_result.get("plate_segmentation")
            plate_estimation = parallel_result.get("plate_estimation")
            volume_estimation = parallel_result.get("volume_estimation")
            parallel_analysis = parallel_result.get("parallel_analysis")

            if classification_result:
                classification_result = normalize_paths_for_response(classification_result)
                stage_summaries["classification"] = self._summarize_classification_stage(classification_result)
                if self.keep_raw_outputs:
                    raw_outputs["classification"] = classification_result
            if review_result:
                review_result = normalize_paths_for_response(review_result)
                stage_summaries["review"] = self._summarize_review_stage(review_result)
                if self.keep_raw_outputs:
                    raw_outputs["review"] = review_result
            stage_summaries["parallel_analysis"] = parallel_analysis
            stage_summaries["volume"] = volume_estimation
            if self.keep_raw_outputs:
                raw_outputs["volume"] = parallel_result.get("volume_raw")
        else:
            all_detections = self._build_detection_outputs(
                detect_result=detect_result,
                crop_result=crop_result,
                classification_result=None,
            )
            user_visible_detections = self._filter_duplicate_whole_food_boxes(
                detections=all_detections,
            )

        nutrition_context: dict[str, Any] = {
            "job_id": job_id,
            "detections": user_visible_detections,
            "summary": {},
            "stages": {},
            "plate_input": resolved_plate_input.model_dump(),
        }

        if self.enable_nutrition:
            nutrition_context = self._run_nutrition_input_stage(nutrition_context)
            stage_summaries["nutrition_input"] = nutrition_context["stages"][
                "nutrition_input"
            ]

            nutrition_context = self._run_nutrition_stage(nutrition_context)
            stage_summaries["nutrition"] = nutrition_context["stages"]["nutrition"]

            if self.keep_raw_outputs:
                raw_outputs["nutrition_input"] = nutrition_context.get(
                    "nutrition_input",
                )
                raw_outputs["nutrition"] = nutrition_context.get("nutrition")

        latency_ms = round((perf_counter() - pipeline_start) * 1000, 2)

        hidden_detections = [
            det for det in all_detections
            if det.get("is_hidden_from_user") is True
        ]

        summary = {
            "num_detections": len(user_visible_detections),
            "num_all_detections": len(all_detections),
            "num_hidden_detections": len(hidden_detections),

            "num_crops": len(crop_result["crops"]) if crop_result else 0,
            "num_skipped_crops": (
                len(crop_result["skipped_crops"])
                if crop_result
                else 0
            ),

            "num_classifications": (
                len(classification_result["classifications"])
                if classification_result
                else 0
            ),
            "num_classification_failed": (
                classification_result["num_failed"]
                if classification_result
                else 0
            ),

            "num_review_samples": (
                review_result["num_saved_samples"]
                if review_result
                else 0
            ),

            "has_food_detected": len(user_visible_detections) > 0,
            "has_valid_crops": bool(
                crop_result
                and len(crop_result["crops"]) > 0
            ),
            "has_classification": bool(
                classification_result
                and len(classification_result["classifications"]) > 0
            ),
            "has_hidden_detections": len(hidden_detections) > 0,
            "plate_input": resolved_plate_input.model_dump(),
        }

        if nutrition_context.get("summary", {}).get("nutrition"):
            summary["nutrition"] = nutrition_context["summary"]["nutrition"]
        if volume_estimation:
            summary["volume_estimation"] = volume_estimation

        response = {
            "pipeline_name": self.pipeline_name,
            "pipeline_version": self.pipeline_version,
            "status": "success",
            "job_id": job_id,

            "image": {
                "image_path": to_project_relative_path(path),
                "image_width": detect_result["image_width"],
                "image_height": detect_result["image_height"],
            },

            "latency_ms": latency_ms,
            "stages": stage_summaries,

            "summary": summary,
            "plate_input": resolved_plate_input.model_dump(),

            # User-facing detections.
            # This is what food_results should use.
            "detections": user_visible_detections,

            # Full debug detections.
            # This keeps large hidden whole-meal boxes for engineering analysis.
            "all_detections": all_detections,

            "hidden_detections": hidden_detections,

            "crops": crop_result["crops"] if crop_result else [],
            "skipped_crops": crop_result["skipped_crops"] if crop_result else [],

            "classifications": (
                classification_result["classifications"]
                if classification_result
                else []
            ),

            "review": review_result,
            "nutrition": nutrition_context.get("nutrition"),
            "plate_segmentation": plate_segmentation,
            "plate_estimation": plate_estimation,
            "volume_estimation": volume_estimation,
            "parallel_analysis": parallel_analysis,
        }

        if self.keep_raw_outputs:
            raw_outputs["all_detections"] = all_detections
            raw_outputs["hidden_detections"] = hidden_detections
            response["raw"] = raw_outputs

        return normalize_paths_for_response(response)

    # ============================================================
    # Stage runners
    # ============================================================

    def _run_detect_stage(self, path: Path) -> dict[str, Any]:
        try:
            return self.detect_stage.run(str(path))
        except FileNotFoundError:
            raise
        except Exception as e:
            raise RuntimeError(f"DetectStage failed: {str(e)}")

    def _run_crop_stage(
        self,
        path: Path,
        detections: list[dict[str, Any]],
        job_id: str,
    ) -> dict[str, Any]:
        try:
            return self.crop_stage.run(
                image_path=str(path),
                detections=detections,
                job_id=job_id,
            )
        except FileNotFoundError:
            raise
        except Exception as e:
            raise RuntimeError(f"CropStage failed: {str(e)}")

    def _run_classification_stage(
        self,
        crops: list[dict[str, Any]],
    ) -> dict[str, Any]:
        try:
            return self.classification_stage.run(crops=crops)
        except FileNotFoundError:
            raise
        except Exception as e:
            raise RuntimeError(f"ClassificationStage failed: {str(e)}")

    def _run_review_stage(
        self,
        job_id: str,
        detections: list[dict[str, Any]],
    ) -> dict[str, Any]:
        try:
            return self.review_stage.run(
                job_id=job_id,
                detections=detections,
            )
        except Exception as e:
            raise RuntimeError(f"ReviewStage failed: {str(e)}")

    def _run_nutrition_input_stage(
        self,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            return self.nutrition_input_stage.run(context)
        except Exception as e:
            raise RuntimeError(f"NutritionInputStage failed: {str(e)}")

    def _run_nutrition_stage(
        self,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        return self.nutrition_stage.run(context)

    def _resolve_plate_input(
        self,
        plate_input: PlateSizeInput | dict[str, Any] | None,
    ) -> PlateSizeInput:
        if plate_input is None:
            return default_plate_input()
        if isinstance(plate_input, PlateSizeInput):
            return plate_input
        return PlateSizeInput(**plate_input)

    def _run_classification_review_branch(
        self,
        *,
        job_id: str,
        detect_result: dict[str, Any],
        crop_result: dict[str, Any],
    ) -> dict[str, Any]:
        classification_result: dict[str, Any] | None = None
        if self.enable_classification:
            classification_result = self._run_classification_stage(
                crops=crop_result["crops"],
            )

        all_detections = self._build_detection_outputs(
            detect_result=detect_result,
            crop_result=crop_result,
            classification_result=classification_result,
        )
        user_visible_detections = self._filter_duplicate_whole_food_boxes(
            detections=all_detections,
        )

        review_result: dict[str, Any] | None = None
        if self.enable_review:
            review_result = self._run_review_stage(
                job_id=job_id,
                detections=user_visible_detections,
            )

        return {
            "classification_result": classification_result,
            "review_result": review_result,
            "all_detections": all_detections,
            "user_visible_detections": user_visible_detections,
        }

    # ============================================================
    # Merge outputs
    # ============================================================

    def _build_detection_outputs(
        self,
        detect_result: dict[str, Any],
        crop_result: dict[str, Any] | None,
        classification_result: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        crop_map = self._build_crop_map(crop_result)
        classification_map = self._build_classification_map(classification_result)

        detections: list[dict[str, Any]] = []

        for index, item in enumerate(detect_result.get("detections", [])):
            crop_info = crop_map.get(index)
            classification_info = classification_map.get(index)

            if classification_info is not None:
                classification_block = {
                    "food_name": classification_info.get("food_name", "unknown_food"),
                    "confidence": classification_info.get("confidence"),

                    # CLIP / FAISS suggestion.
                    # This is important for unknown / controversial results.
                    "clip_prediction": classification_info.get("clip_prediction"),
                    "clip_best_match": classification_info.get("clip_best_match"),
                    "clip_vote_pred": classification_info.get("clip_vote_pred"),

                    "top_k": classification_info.get("top_k", []),
                    "model_name": "clip_faiss_classifier",
                    "model_version": "v1.0.0",

                    "best_match": classification_info.get("best_match"),
                    "vote_pred": classification_info.get("vote_pred"),
                    "weighted_vote_pred": classification_info.get("weighted_vote_pred"),

                    "top1_score": classification_info.get("top1_score"),
                    "top2_score": classification_info.get("top2_score"),
                    "margin": classification_info.get("margin"),
                    "vote_ratio": classification_info.get("vote_ratio"),
                    "weighted_vote_ratio": classification_info.get("weighted_vote_ratio"),
                    "coarse": classification_info.get("coarse"),
                }

                decision_status = classification_info.get(
                    "decision_status",
                    "classified",
                )

                decision_reason = (
                    "Food region detected by YOLO and classified by CLIP + FAISS."
                )

            else:
                classification_block = {
                    "food_name": "unknown_food",
                    "confidence": None,
                    "clip_prediction": None,
                    "clip_best_match": None,
                    "clip_vote_pred": None,
                    "top_k": [],
                    "model_name": None,
                    "model_version": None,
                    "best_match": None,
                    "vote_pred": None,
                    "weighted_vote_pred": None,
                    "top1_score": None,
                    "top2_score": None,
                    "margin": None,
                    "vote_ratio": None,
                    "weighted_vote_ratio": None,
                    "coarse": None,
                }

                decision_status = "detected_food"
                decision_reason = (
                    "Food region detected by YOLO, but category classification is not available."
                )

            detections.append({
                "detection_index": index,

                "bbox": item["bbox"],
                "detected_label": item["label"],
                "detected_class_id": item["class_id"],
                "detection_confidence": item["confidence"],

                "area": item["area"],
                "area_ratio": item["area_ratio"],

                "crop": {
                    "has_crop": crop_info is not None,
                    "crop_id": crop_info.get("crop_id") if crop_info else None,
                    "crop_path": crop_info.get("crop_path") if crop_info else None,
                    "crop_width": crop_info.get("crop_width") if crop_info else None,
                    "crop_height": crop_info.get("crop_height") if crop_info else None,
                    "original_image_width": crop_info.get("original_image_width") if crop_info else None,
                    "original_image_height": crop_info.get("original_image_height") if crop_info else None,
                    "crop_area_pixels": crop_info.get("crop_area_pixels") if crop_info else None,
                    "original_image_area_pixels": crop_info.get("original_image_area_pixels") if crop_info else None,
                    "crop_area_ratio": crop_info.get("crop_area_ratio") if crop_info else None,
                    "crop_area_percent": crop_info.get("crop_area_percent") if crop_info else None,
                    "source_x1": crop_info.get("source_x1") if crop_info else None,
                    "source_y1": crop_info.get("source_y1") if crop_info else None,
                    "source_x2": crop_info.get("source_x2") if crop_info else None,
                    "source_y2": crop_info.get("source_y2") if crop_info else None,
                    "padding_ratio": crop_info.get("padding_ratio") if crop_info else None,
                },

                "classification": classification_block,

                "decision": {
                    "decision_status": decision_status,
                    "reason": decision_reason,
                },

                "nutrition": {
                    "estimated_calories": None,
                    "estimated_weight_g": None,
                    "portion_size": None,
                },
                "include_in_total": True,
                "exclusion_reason": None,

                # These fields may be updated by postprocess.
                "is_hidden_from_user": False,
                "food_role": "normal_food",
            })

        return detections

    def _build_crop_map(
        self,
        crop_result: dict[str, Any] | None,
    ) -> dict[int, dict[str, Any]]:
        if crop_result is None:
            return {}

        crop_map: dict[int, dict[str, Any]] = {}

        for crop in crop_result.get("crops", []):
            crop_index = crop.get("crop_index")

            if crop_index is not None:
                crop_map[crop_index] = crop

        return crop_map

    def _build_classification_map(
        self,
        classification_result: dict[str, Any] | None,
    ) -> dict[int, dict[str, Any]]:
        if classification_result is None:
            return {}

        classification_map: dict[int, dict[str, Any]] = {}

        for item in classification_result.get("classifications", []):
            crop_index = item.get("crop_index")

            if crop_index is not None:
                classification_map[crop_index] = item

        return classification_map

    # ============================================================
    # User-visible detection filtering
    # ============================================================

    def _filter_duplicate_whole_food_boxes(
        self,
        detections: list[dict[str, Any]],
        *,
        large_area_ratio_threshold: float = 0.65,
        contain_threshold: float = 0.85,
        min_inner_boxes: int = 2,
    ) -> list[dict[str, Any]]:
        """
        Decide which detections should be visible to users.

        This is not a simple duplicate-box remover.

        Important cases:
        1. Whole meal / whole plate box:
           - very large box
           - contains multiple smaller food boxes
           - itself is not meaningful food
           -> hide from user

        2. Base food / main food box:
           - large rice / noodle / pasta / pizza / salad box
           - may contain toppings or side dishes
           -> keep visible

        This prevents removing rice just because side dishes are on top of it.
        """

        if len(detections) <= 1:
            for det in detections:
                det["is_hidden_from_user"] = False
                det["food_role"] = "normal_food"
            return detections

        user_visible_detections: list[dict[str, Any]] = []

        for i, det in enumerate(detections):
            bbox = det.get("bbox")
            area_ratio = det.get("area_ratio", 0)

            det["is_hidden_from_user"] = False
            det["food_role"] = "normal_food"

            if not bbox:
                user_visible_detections.append(det)
                continue

            is_large_box = area_ratio >= large_area_ratio_threshold

            if not is_large_box:
                user_visible_detections.append(det)
                continue

            classification = det.get("classification", {}) or {}
            decision = det.get("decision", {}) or {}

            food_name = classification.get("food_name")
            clip_prediction = (
                classification.get("clip_prediction")
                or classification.get("weighted_vote_pred")
                or classification.get("best_match")
            )
            decision_status = decision.get("decision_status")

            inner_indices: list[int] = []

            for j, other in enumerate(detections):
                if i == j:
                    continue

                other_bbox = other.get("bbox")
                if not other_bbox:
                    continue

                contain_ratio = self._bbox_containment_ratio(
                    outer_bbox=bbox,
                    inner_bbox=other_bbox,
                )

                if contain_ratio >= contain_threshold:
                    inner_indices.append(j)

            inner_count = len(inner_indices)

            if inner_count < min_inner_boxes:
                det["food_role"] = "large_single_food"
                det["contains_detection_indices"] = inner_indices
                user_visible_detections.append(det)
                continue

            is_base_or_main_food = self._is_base_food_or_main_food(
                food_name=food_name,
                clip_prediction=clip_prediction,
                decision_status=decision_status,
            )

            if is_base_or_main_food:
                # Example:
                # rice box contains fried chicken / egg / sauce.
                # This should be kept, because the large box is meaningful food.
                det["food_role"] = "base_food"
                det["is_hidden_from_user"] = False
                det["contains_detection_indices"] = inner_indices
                det["contains_inner_boxes"] = inner_count
                det["large_box_reason"] = "large_box_is_base_or_main_food"
                user_visible_detections.append(det)
                continue

            # Large box contains many smaller boxes, but itself is not meaningful.
            # Treat it as whole-meal container and hide it from user display.
            det["is_hidden_from_user"] = True
            det["food_role"] = "whole_meal_container"
            det["hidden_reason"] = "large_container_box_contains_multiple_food_items"
            det["include_in_total"] = False
            det["exclusion_reason"] = "large_overlapping_detection"
            det["contains_detection_indices"] = inner_indices
            det["contains_inner_boxes"] = inner_count

        return user_visible_detections

    def _is_base_food_or_main_food(
            self,
            *,
            food_name: str | None,
            clip_prediction: str | None,
            decision_status: str | None,
        ) -> bool:
            """
            Decide whether a large box should be kept as base/main food.

            Important:
            - Side dishes may be on top of rice, noodles, pasta, or curry rice.
            These large boxes should be kept.
            - But unknown large boxes predicted as club_sandwich / mixed_meal / meal
            are often whole-meal containers and should be hidden.
            """

            # 這些是真的可能作為底層主食的大框
            base_food_keywords = {
                "rice",
                "fried_rice",
                "curry_rice",
                "risotto",
                "paella",
                "bibimbap",
                "donburi",
                "pilaf",
                "biryani",

                "noodle",
                "ramen",
                "udon",
                "soba",
                "pasta",
                "spaghetti",
                "lasagna",
                "macaroni",
            }

            # 這些在 unknown 大框時，通常比較像整份餐盤或錯誤大框
            weak_or_container_keywords = {
                "club_sandwich",
                "sandwich",
                "burger",
                "meal",
                "mixed_meal",
                "full_meal",
                "whole_meal",
                "food_plate",
                "plate",
                "tray",
                "container",
                "table",
            }

            candidates = [
                food_name or "",
                clip_prediction or "",
            ]

            normalized_candidates = [
                text.lower().replace(" ", "_").replace("-", "_")
                for text in candidates
            ]

            # 1. 如果是 unknown / controversial，而且像整份餐盤或弱分類，不保留大框
            if decision_status in {"unknown", "controversial"}:
                for text in normalized_candidates:
                    for keyword in weak_or_container_keywords:
                        if keyword in text:
                            return False

            # 2. 如果像 rice / noodle / pasta 這種底層主食，即使 unknown 也保留
            for text in normalized_candidates:
                for keyword in base_food_keywords:
                    if keyword in text:
                        return True

            # 3. 如果分類真的是 classified，保守保留
            # 例如大框 classified as pizza / salad / steak，可以保留
            if decision_status == "classified":
                return True

            # 4. 其他 unknown 大框不保留
            return False

    def _bbox_containment_ratio(
        self,
        *,
        outer_bbox: list[float],
        inner_bbox: list[float],
    ) -> float:
        """
        Calculate how much of inner_bbox is inside outer_bbox.

        Return:
            intersection_area / inner_bbox_area
        """

        ox1, oy1, ox2, oy2 = outer_bbox
        ix1, iy1, ix2, iy2 = inner_bbox

        inter_x1 = max(ox1, ix1)
        inter_y1 = max(oy1, iy1)
        inter_x2 = min(ox2, ix2)
        inter_y2 = min(oy2, iy2)

        inter_w = max(0, inter_x2 - inter_x1)
        inter_h = max(0, inter_y2 - inter_y1)

        intersection_area = inter_w * inter_h
        inner_area = max(0, ix2 - ix1) * max(0, iy2 - iy1)

        if inner_area <= 0:
            return 0.0

        return intersection_area / inner_area

    # ============================================================
    # Stage summaries
    # ============================================================

    def _summarize_detect_stage(
        self,
        detect_result: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "stage": detect_result.get("stage"),
            "status": detect_result.get("status"),
            "model_name": detect_result.get("model_name"),
            "model_version": detect_result.get("model_version"),
            "model_path": detect_result.get("model_path"),
            "confidence_threshold": detect_result.get("confidence_threshold"),
            "iou_threshold": detect_result.get("iou_threshold"),
            "latency_ms": detect_result.get("latency_ms"),
            "num_detections": detect_result.get("num_detections"),
        }

    def _summarize_crop_stage(
        self,
        crop_result: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "stage": crop_result.get("stage"),
            "status": crop_result.get("status"),
            "crop_dir": crop_result.get("crop_dir"),
            "padding_ratio": crop_result.get("padding_ratio"),
            "min_crop_size": crop_result.get("min_crop_size"),
            "min_crop_area_ratio": crop_result.get("min_crop_area_ratio"),
            "latency_ms": crop_result.get("latency_ms"),
            "num_crops": crop_result.get("num_crops"),
            "num_skipped_crops": crop_result.get("num_skipped_crops"),
        }

    def _summarize_classification_stage(
        self,
        classification_result: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "stage": classification_result.get("stage"),
            "status": classification_result.get("status"),
            "model_name": classification_result.get("model_name"),
            "model_version": classification_result.get("model_version"),
            "clip_model_name": classification_result.get("clip_model_name"),
            "device": classification_result.get("device"),
            "index_path": classification_result.get("index_path"),
            "metadata_path": classification_result.get("metadata_path"),
            "threshold_path": classification_result.get("threshold_path"),
            "topk": classification_result.get("topk"),
            "latency_ms": classification_result.get("latency_ms"),
            "num_classifications": classification_result.get("num_classifications"),
            "num_failed": classification_result.get("num_failed"),
        }

    def _summarize_review_stage(
        self,
        review_result: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "stage": review_result.get("stage"),
            "status": review_result.get("status"),
            "latency_ms": review_result.get("latency_ms"),
            "base_review_dir": review_result.get("base_review_dir"),
            "num_saved_samples": review_result.get("num_saved_samples"),
            "num_skipped_samples": review_result.get("num_skipped_samples"),
        }
