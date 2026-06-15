from pathlib import Path
from time import perf_counter
from typing import Any
from collections import Counter, defaultdict
import csv
import json

import torch
import faiss
import clip
from PIL import Image

# 專案路徑工具：
# resolve_project_path：把相對路徑轉成 backend 專案內的絕對路徑
# to_project_relative_path：把絕對路徑轉回相對路徑，避免 API 回傳 Windows 絕對路徑
from app.utils.paths import resolve_project_path, to_project_relative_path


class ClassificationStage:
    """
    ClassificationStage

    這個 Stage 的責任：
    1. 接收 CropStage 產生的 crop 圖片
    2. 使用 CLIP 將 crop 圖片轉成 image embedding
    3. 使用 FAISS 搜尋最相似的食物資料
    4. 根據 top1 score、margin、vote ratio、weighted vote ratio 做決策
    5. 輸出每個 crop 的食物分類結果

    注意：
    - 這裡不做 YOLO 偵測
    - 這裡不做 crop
    - 這裡只負責「已裁切食物圖」的分類
    """

    # 粗分類類別，用於 unknown 時的輔助判斷
    # 例如：如果細分類無法確定，可以先判斷它像 soup、sauce、rice_dish 等
    COARSE_LABELS = [
        "soup",
        "stew",
        "curry",
        "rice_dish",
        "noodle_dish",
        "pizza",
        "salad",
        "fried_food",
        "grilled_meat",
        "seafood",
        "bread",
        "dessert",
        "drink",
        "fruit",
        "vegetable",
        "egg_dish",
        "snack",
        "mixed_meal",
        "sauce",
        "dipping_sauce",
        "thick_sauce",
        "salad_dressing",
        "gravy",
    ]

    # 每個 coarse label 對應的 CLIP prompt
    # CLIP 是 image-text model，所以需要文字 prompt 來和圖片做相似度比較
    COARSE_PROMPTS = {
        "soup": "a photo of a bowl of soup",
        "stew": "a photo of a bowl of stew",
        "curry": "a photo of curry or curry sauce",
        "rice_dish": "a photo of a rice dish",
        "noodle_dish": "a photo of a noodle dish",
        "pizza": "a photo of pizza",
        "salad": "a photo of salad",
        "fried_food": "a photo of fried food",
        "grilled_meat": "a photo of grilled meat",
        "seafood": "a photo of seafood",
        "bread": "a photo of bread",
        "dessert": "a photo of dessert",
        "drink": "a photo of a drink",
        "fruit": "a photo of fruit",
        "vegetable": "a photo of vegetables",
        "egg_dish": "a photo of an egg dish",
        "snack": "a photo of a snack",
        "mixed_meal": "a photo of a full meal with multiple foods",
        "sauce": "a photo of food sauce",
        "dipping_sauce": "a photo of dipping sauce in a small dish",
        "thick_sauce": "a photo of thick food sauce",
        "salad_dressing": "a photo of salad dressing",
        "gravy": "a photo of gravy sauce",
    }

    def __init__(
        self,
        index_path: str = "food101_faiss/food.index",
        metadata_path: str = "food101_faiss/metadata.csv",
        threshold_path: str = "food101_faiss/best_thresholds.json",
        model_name: str = "ViT-B/32",
        model_version: str = "v1.0.0",
        topk: int = 5,
        device: str | None = None,
        enable_coarse_classification: bool = True,
    ):
        """
        初始化 ClassificationStage。

        index_path:
            FAISS index 檔案位置。

        metadata_path:
            FAISS index 對應的 metadata。
            metadata.csv 裡至少需要 class_name 欄位。

        threshold_path:
            儲存 unknown / controversial 判斷門檻的 json 檔。

        model_name:
            CLIP 模型名稱，例如 ViT-B/32。

        topk:
            FAISS 搜尋前幾名相似結果。

        device:
            "cuda" 或 "cpu"。
            如果沒有指定，會自動判斷是否可用 GPU。

        enable_coarse_classification:
            是否啟用 coarse classification。
            通常 unknown 時才會用。
        """

        self.stage_name = "classification"
        self.model_name = "clip_faiss_classifier"
        self.model_version = model_version
        self.clip_model_name = model_name
        self.topk = topk
        self.enable_coarse_classification = enable_coarse_classification

        # 將相對路徑轉成專案內可用的絕對路徑
        from app.utils.paths import (
            safe_project_file_path,
            to_project_relative_path,
        )
        self.index_path = safe_project_file_path(
        index_path,
        allowed_suffixes={".index"},
        description="FAISS index",
        )

        self.metadata_path = safe_project_file_path(
            metadata_path,
            allowed_suffixes={".csv"},
            description="FAISS metadata",
        )

        self.threshold_path = safe_project_file_path(
            threshold_path,
            allowed_suffixes={".json"},
            description="Classification threshold config",
        )
               

        # 自動選擇 GPU 或 CPU
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # 檢查必要檔案是否存在
        self._validate_files()

        # 載入 threshold 設定
        self.thresholds = self._load_thresholds(self.threshold_path)

        # 載入 FAISS metadata
        self.metadata = self._load_metadata(self.metadata_path)

        # 載入 FAISS index
        self.index_read_path = to_project_relative_path(self.index_path)
        self.index = faiss.read_index(self.index_read_path)

        # 載入 CLIP 模型與影像前處理器
        self.model, self.preprocess = clip.load(
            self.clip_model_name,
            device=self.device,
        )
        self.model.eval()

        # 如果啟用 coarse classification，先把 coarse prompt 編碼好
        # 避免每次推論都重複 encode text
        self.coarse_text_features = None
        if self.enable_coarse_classification:
            self.coarse_text_features = self._build_coarse_text_features()

    def run(
        self,
        crops: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """
        對一批 crop 圖片進行分類。

        crops:
            CropStage 回傳的 crops list。
            每個 crop 至少應該包含：
            - crop_id
            - crop_index
            - crop_path

        回傳：
            classification stage 的標準化結果。
        """

        start_time = perf_counter()

        classifications: list[dict[str, Any]] = []
        failed_items: list[dict[str, Any]] = []

        for crop in crops:
            crop_path = crop.get("crop_path")
            crop_index = crop.get("crop_index")
            crop_id = crop.get("crop_id")

            try:
                # 對單張 crop 做分類
                result = self.classify_one_crop(
                    crop_path=crop_path,
                    crop_index=crop_index,
                    crop_id=crop_id,
                )
                classifications.append(result)

            except Exception as e:
                # 單張 crop 出錯時，不讓整個 job 失敗
                # 只記錄 failed_items，方便 debug
                failed_items.append({
                    "crop_id": crop_id,
                    "crop_index": crop_index,
                    "crop_path": crop_path,
                    "error": str(e),
                })

        latency_ms = round((perf_counter() - start_time) * 1000, 2)

        return {
            "stage": self.stage_name,
            "status": "success",
            "model_name": self.model_name,
            "model_version": self.model_version,
            "clip_model_name": self.clip_model_name,
            "device": self.device,

            # API 回傳相對路徑，不回傳 Windows 絕對路徑
            "index_path": to_project_relative_path(self.index_path),
            "metadata_path": to_project_relative_path(self.metadata_path),
            "threshold_path": to_project_relative_path(self.threshold_path),

            "topk": self.topk,
            "latency_ms": latency_ms,
            "num_classifications": len(classifications),
            "num_failed": len(failed_items),

            "classifications": classifications,
            "failed_items": failed_items,
        }

    def classify_one_crop(
        self,
        crop_path: str,
        crop_index: int | None = None,
        crop_id: str | None = None,
    ) -> dict[str, Any]:
        """
        對單張 crop 圖片進行分類。

        流程：
        1. 讀取 crop image
        2. CLIP encode image
        3. FAISS search
        4. 根據 threshold 決定 final_pred
        5. unknown 時可執行 coarse classification
        6. 回傳標準化分類結果
        """

        path = resolve_project_path(crop_path)

        if not path.exists():
            raise FileNotFoundError(f"Crop image not found: {path}")

        pil_img = Image.open(path).convert("RGB")

        # 將圖片編碼成 CLIP image embedding
        vec = self._encode_image(pil_img)

        # 用 FAISS 搜尋相似食物
        search_result = self._search_faiss(vec)

        # 根據分數、margin、投票比例做決策
        final_pred = self._decide_label(
            top1_score=search_result["top1_score"],
            margin=search_result["margin"],
            vote_ratio=search_result["vote_ratio"],
            weighted_vote_ratio=search_result["weighted_vote_ratio"],
            weighted_vote_pred=search_result["weighted_vote_pred"],
            score_threshold=self.thresholds["score_threshold"],
            margin_threshold=self.thresholds["margin_threshold"],
            controversial_score_threshold=self.thresholds["controversial_score_threshold"],
            vote_ratio_threshold=self.thresholds["vote_ratio_threshold"],
            weighted_vote_ratio_threshold=self.thresholds["weighted_vote_ratio_threshold"],
        )

        # 預設 coarse 結果
        coarse_result = {
            "coarse_label": "known",
            "coarse_score": 0.0,
            "coarse_topk": [],
        }

        # 如果細分類結果是 unknown，可以再做 coarse classification
        if final_pred == "unknown" and self.enable_coarse_classification:
            coarse_label_raw, coarse_score_raw, coarse_topk = self._predict_coarse(pil_img)

            # 對 soup / sauce / mixed_meal 等容易混淆類型做規則修正
            coarse_label, coarse_score = self._refine_coarse_label(
                coarse_topk=coarse_topk,
                image_size=pil_img.size,
            )

            coarse_result = {
                "coarse_label": coarse_label,
                "coarse_score": round(coarse_score, 4),
                "coarse_topk": [
                    {
                        "label": label,
                        "score": round(score, 4),
                    }
                    for label, score in coarse_topk[:5]
                ],
            }

        # 將 final_pred 轉成系統內部 decision_status
        decision_status = self._map_decision_status(final_pred)

        # 如果結果是 unknown 或 controversial，food_name 不直接使用預測類別
        food_name = final_pred
        confidence = search_result["top1_score"]

        confidence = search_result["top1_score"]

        # CLIP / FAISS 的建議預測
        clip_prediction = search_result["weighted_vote_pred"]
        clip_best_match = search_result["best_match"]
        clip_vote_pred = search_result["vote_pred"]

        # 系統最終食物名稱
        # unknown / controversial 不直接採用 CLIP 結果，但保留為 suggestion
        if final_pred in {"unknown", "controversial"}:
            food_name = "unknown_food"
        else:
            food_name = final_pred

        return {
            "crop_id": crop_id,
            "crop_index": crop_index,
            "crop_path": to_project_relative_path(path),

            "food_name": food_name,
            "confidence": round(confidence, 4),
            "decision_status": decision_status,

            # 新增：即使 unknown / controversial，也保留 CLIP 預測建議
            "clip_prediction": clip_prediction,
            "clip_best_match": clip_best_match,
            "clip_vote_pred": clip_vote_pred,

            "best_match": search_result["best_match"],
            "vote_pred": search_result["vote_pred"],
            "weighted_vote_pred": search_result["weighted_vote_pred"],

            "top1_score": round(search_result["top1_score"], 4),
            "top2_score": round(search_result["top2_score"], 4),
            "margin": round(search_result["margin"], 4),
            "vote_ratio": round(search_result["vote_ratio"], 4),
            "weighted_vote_ratio": round(search_result["weighted_vote_ratio"], 4),

            "top_k": search_result["topk_results"],
            "weighted_scores": search_result["weighted_scores"],
            "coarse": coarse_result,
        }
    def _validate_files(self):
        """
        檢查 CLIP + FAISS 所需檔案是否存在。
        """

        if not self.index_path.exists():
            raise FileNotFoundError(f"FAISS index not found: {self.index_path}")

        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {self.metadata_path}")

        if not self.threshold_path.exists():
            raise FileNotFoundError(f"Threshold file not found: {self.threshold_path}")

    def _load_thresholds(self, threshold_path: Path) -> dict[str, float]:
        """
        載入 unknown / controversial 判斷門檻。

        如果 json 裡沒有某些欄位，會使用預設值。
        """

        with open(threshold_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        return {
            "score_threshold": data.get("score_threshold", 0.28),
            "margin_threshold": data.get("margin_threshold", 0.03),
            "controversial_score_threshold": data.get("controversial_score_threshold", 0.75),
            "vote_ratio_threshold": data.get("vote_ratio_threshold", 0.6),
            "weighted_vote_ratio_threshold": data.get("weighted_vote_ratio_threshold", 0.6),
        }

    def _load_metadata(self, metadata_path: Path) -> list[dict[str, Any]]:
        """
        載入 FAISS index 對應的 metadata.csv。

        metadata.csv 需要至少有：
        - class_name
        """

        rows = []

        with open(metadata_path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)

        if not rows:
            raise ValueError(f"Metadata file is empty: {metadata_path}")

        return rows

    def _encode_image(self, pil_img: Image.Image):
        """
        使用 CLIP 將 PIL image 轉成 normalized image embedding。
        """

        x = self.preprocess(pil_img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            feat = self.model.encode_image(x)
            feat = feat / feat.norm(dim=-1, keepdim=True)

        # FAISS 需要 float32 numpy array
        return feat.cpu().numpy().astype("float32")

    def _search_faiss(self, vec):
        """
        使用 FAISS index 搜尋 top-k 相似圖片。

        改良版：
        - 原本 top1/top2 是單張圖片分數
        - 現在 top1/top2 改成「類別聚合後」的分數
        - 可以避免某個類別只靠一張高分圖片造成誤判
        """

        scores, indices = self.index.search(vec, self.topk)

        s = scores[0]
        idx = indices[0]

        vote_stats = self._get_vote_stats(idx, s)

        class_rank = vote_stats["class_rank"]

        if not class_rank:
            return {
                "best_match": "unknown",
                "top1_score": 0.0,
                "top2_score": 0.0,
                "margin": 0.0,
                "vote_pred": "unknown",
                "vote_count": 0,
                "vote_ratio": 0.0,
                "weighted_vote_pred": "unknown",
                "weighted_vote_score": 0.0,
                "weighted_vote_ratio": 0.0,
                "weighted_scores": {},
                "topk_results": [],
            }

        best_match = class_rank[0]["class_name"]
        top1 = float(class_rank[0]["score"])
        top2 = float(class_rank[1]["score"]) if len(class_rank) > 1 else top1
        margin = top1 - top2

        topk_results = []
        for item in class_rank[:self.topk]:
            topk_results.append({
                "class_name": item["class_name"],
                "score": round(float(item["score"]), 4),
                "raw_max_score": round(float(item["raw_max_score"]), 4),
                "mean_top3_score": round(float(item["mean_top3_score"]), 4),
                "hits": item["hits"],
            })

        return {
            "best_match": best_match,
            "top1_score": top1,
            "top2_score": top2,
            "margin": margin,

            "vote_pred": vote_stats["vote_pred"],
            "vote_count": vote_stats["vote_count"],
            "vote_ratio": vote_stats["vote_ratio"],

            "weighted_vote_pred": vote_stats["weighted_vote_pred"],
            "weighted_vote_score": vote_stats["weighted_vote_score"],
            "weighted_vote_ratio": vote_stats["weighted_vote_ratio"],

            "weighted_scores": vote_stats["weighted_scores"],
            "topk_results": topk_results,
        }

    def _get_vote_stats(self, indices, scores):
        grouped_scores = defaultdict(list)

        for idx, score in zip(indices, scores):
            if idx < 0:
                continue

            cls_name = self.metadata[idx].get("canonical_name") or self.metadata[idx]["class_name"]
            grouped_scores[cls_name].append(float(score))

        class_rank = []

        for cls_name, score_list in grouped_scores.items():
            sorted_scores = sorted(score_list, reverse=True)

            max_score = sorted_scores[0]
            mean_top3 = sum(sorted_scores[:3]) / min(3, len(sorted_scores))
            hits = len(sorted_scores)

            # 類別聚合分數
            final_score = (
                0.7 * max_score
                + 0.3 * mean_top3
                + 0.01 * torch.log1p(torch.tensor(hits)).item()
            )

            class_rank.append({
                "class_name": cls_name,
                "score": float(final_score),
                "raw_max_score": float(max_score),
                "mean_top3_score": float(mean_top3),
                "hits": hits,
            })

        class_rank.sort(key=lambda x: x["score"], reverse=True)

        if not class_rank:
            return {
                "vote_pred": "unknown",
                "vote_count": 0,
                "vote_ratio": 0.0,
                "weighted_vote_pred": "unknown",
                "weighted_vote_score": 0.0,
                "weighted_vote_ratio": 0.0,
                "weighted_scores": {},
                "class_rank": [],
            }

        total_hits = sum(item["hits"] for item in class_rank)
        total_score = sum(item["score"] for item in class_rank)

        vote_pred = class_rank[0]["class_name"]
        vote_count = class_rank[0]["hits"]
        vote_ratio = vote_count / total_hits if total_hits > 0 else 0.0

        weighted_vote_pred = class_rank[0]["class_name"]
        weighted_vote_score = class_rank[0]["score"]
        weighted_vote_ratio = (
            weighted_vote_score / total_score
            if total_score > 0
            else 0.0
        )

        weighted_scores = {
            item["class_name"]: round(item["score"], 4)
            for item in class_rank
        }

        return {
            "vote_pred": vote_pred,
            "vote_count": vote_count,
            "vote_ratio": vote_ratio,
            "weighted_vote_pred": weighted_vote_pred,
            "weighted_vote_score": weighted_vote_score,
            "weighted_vote_ratio": weighted_vote_ratio,
            "weighted_scores": weighted_scores,
            "class_rank": class_rank,
        }
    def _decide_label(
        self,
        top1_score,
        margin,
        vote_ratio,
        weighted_vote_ratio,
        weighted_vote_pred,
        score_threshold,
        margin_threshold,
        controversial_score_threshold,
        vote_ratio_threshold,
        weighted_vote_ratio_threshold,
    ):
        """
        根據 CLIP + FAISS 的結果決定最終分類。

        規則：
        1. top1_score 太低 → unknown
        2. 普通投票與加權投票都夠穩 → 使用 weighted_vote_pred
        3. 分數高但 margin 太小 → controversial
        4. margin 太小 → unknown
        5. 其他情況 → weighted_vote_pred
        """

        if top1_score < score_threshold:
            return "unknown"

        if (
            vote_ratio >= vote_ratio_threshold
            and weighted_vote_ratio >= weighted_vote_ratio_threshold
        ):
            return weighted_vote_pred

        if top1_score >= controversial_score_threshold and margin < margin_threshold:
            return "controversial"

        if margin < margin_threshold:
            return "unknown"

        return weighted_vote_pred

    def _map_decision_status(self, final_pred: str) -> str:
        """
        把 final_pred 轉換成系統 decision_status。
        """

        if final_pred == "unknown":
            return "unknown"

        if final_pred == "controversial":
            return "controversial"

        return "classified"

    def _build_coarse_text_features(self):
        """
        將 coarse prompt 轉成 CLIP text embedding。
        """

        prompts = [
            self.COARSE_PROMPTS[label]
            for label in self.COARSE_LABELS
        ]

        tokens = clip.tokenize(prompts).to(self.device)

        with torch.no_grad():
            text_features = self.model.encode_text(tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        return text_features

    def _predict_coarse(self, img: Image.Image):
        """
        使用 CLIP zero-shot 做 coarse classification。
        """

        if self.coarse_text_features is None:
            return "disabled", 0.0, []

        x = self.preprocess(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            image_features = self.model.encode_image(x)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            logits = 100.0 * image_features @ self.coarse_text_features.T
            probs = logits.softmax(dim=-1)

            values, indices = probs[0].topk(5)

        topk = []

        for score, idx in zip(values.tolist(), indices.tolist()):
            topk.append((self.COARSE_LABELS[idx], float(score)))

        coarse_label = topk[0][0]
        coarse_score = topk[0][1]

        return coarse_label, coarse_score, topk

    def _refine_coarse_label(
        self,
        coarse_topk,
        image_size,
    ):
        """
        修正 coarse classification 的一些常見誤判。

        目前主要處理：
        - soup vs sauce
        - mixed_meal vs sauce family
        """

        width, height = image_size
        area = width * height

        top_labels = [x[0] for x in coarse_topk]
        top_scores = {
            label: score
            for label, score in coarse_topk
        }

        coarse_label = coarse_topk[0][0]
        coarse_score = coarse_topk[0][1]

        soup_score = top_scores.get("soup", 0.0)
        sauce_score = top_scores.get("sauce", 0.0)
        dipping_sauce_score = top_scores.get("dipping_sauce", 0.0)
        thick_sauce_score = top_scores.get("thick_sauce", 0.0)
        gravy_score = top_scores.get("gravy", 0.0)
        dressing_score = top_scores.get("salad_dressing", 0.0)

        sauce_family_best = max(
            sauce_score,
            dipping_sauce_score,
            thick_sauce_score,
            gravy_score,
            dressing_score,
        )

        # 如果 soup 與 sauce family 很接近，且 crop 很小，偏向判斷為 sauce
        if coarse_label == "soup":
            if sauce_family_best > 0 and abs(soup_score - sauce_family_best) < 0.08:
                if area < 120000:
                    sauce_candidates = {
                        "sauce": sauce_score,
                        "dipping_sauce": dipping_sauce_score,
                        "thick_sauce": thick_sauce_score,
                        "gravy": gravy_score,
                        "salad_dressing": dressing_score,
                    }

                    refined_label = max(
                        sauce_candidates.items(),
                        key=lambda x: x[1],
                    )[0]
                    refined_score = sauce_candidates[refined_label]

                    return refined_label, refined_score

        # 如果第一名已經是 sauce family，就直接保留
        if coarse_label in {
            "sauce",
            "dipping_sauce",
            "thick_sauce",
            "gravy",
            "salad_dressing",
        }:
            return coarse_label, coarse_score

        # 如果 top1 是 mixed_meal，但 top3 有 sauce family，且 crop 小，偏向 sauce
        if coarse_label == "mixed_meal":
            sauce_labels = [
                label
                for label in top_labels[:3]
                if label in {
                    "sauce",
                    "dipping_sauce",
                    "thick_sauce",
                    "gravy",
                    "salad_dressing",
                }
            ]

            if sauce_labels and area < 120000:
                best_label = max(
                    sauce_labels,
                    key=lambda label: top_scores.get(label, 0.0),
                )
                return best_label, top_scores.get(best_label, 0.0)

        return coarse_label, coarse_score