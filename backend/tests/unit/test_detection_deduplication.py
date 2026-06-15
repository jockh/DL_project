from app.pipeline.stages.detection_deduplication_stage import DetectionDeduplicationStage


def test_duplicate_detections_are_removed_before_downstream_work():
    detections = [
        {"bbox": [0, 0, 100, 100], "class_id": 0, "confidence": 0.8, "area": 10000},
        {"bbox": [5, 5, 98, 98], "class_id": 0, "confidence": 0.9, "area": 8649},
        {"bbox": [150, 150, 220, 220], "class_id": 0, "confidence": 0.7, "area": 4900},
    ]

    result = DetectionDeduplicationStage().run(detections)

    assert result["kept_count"] == 2
    assert result["removed_count"] == 1
    assert result["removed_detections"][0]["exclusion_reason"] == "duplicate_detection"
    assert [item["deduplicated_detection_index"] for item in result["detections"]] == [0, 1]
