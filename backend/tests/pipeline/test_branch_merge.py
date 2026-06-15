from app.pipeline.stages.merge_inference_stage import MergeInferenceStage


def test_merge_uses_detection_index_not_list_position_and_keeps_inputs_immutable():
    detections = [
        {"detection_index": 9, "label": "nine"},
        {"detection_index": 2, "label": "two"},
        {"detection_index": 5, "label": "five"},
    ]
    updates = [
        {"detection_index": 5, "volume": {"status": "succeeded", "estimated_volume_cm3": 50}},
        {"detection_index": 9, "volume": {"status": "timeout", "estimated_volume_cm3": None}},
        {"detection_index": 2, "area": {"status": "succeeded", "estimated_area_cm2": 20}},
        {"detection_index": 999, "volume": {"status": "succeeded", "estimated_volume_cm3": 999}},
    ]

    merged = MergeInferenceStage().run(detections=detections, volume_updates=updates)

    assert merged[0]["detection_index"] == 9
    assert merged[0]["volume_status"] == "timeout"
    assert merged[1]["detection_index"] == 2
    assert merged[1]["estimated_area_cm2"] == 20
    assert "volume" not in merged[1]
    assert merged[2]["detection_index"] == 5
    assert merged[2]["estimated_volume_cm3"] == 50
    assert "volume" not in detections[0]


def test_merge_ignores_updates_without_detection_index():
    merged = MergeInferenceStage().run(
        detections=[{"detection_index": 1}],
        volume_updates=[{"volume": {"status": "succeeded", "estimated_volume_cm3": 10}}],
    )

    assert merged == [{"detection_index": 1}]
