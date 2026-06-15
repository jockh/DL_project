import os

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None

if load_dotenv is not None:
    load_dotenv()


def get_current_pipeline_metadata() -> dict[str, str]:
    return {
        "pipeline_version": os.getenv("PIPELINE_VERSION", "dev-0.1"),
        "detect_model_version": os.getenv("DETECT_MODEL_VERSION", "dev-detect"),
        "clip_index_version": os.getenv("CLIP_INDEX_VERSION", "dev-clip-index"),
        "cnn_model_version": os.getenv("CNN_MODEL_VERSION", "dev-cnn"),
        "threshold_config_version": os.getenv(
            "THRESHOLD_CONFIG_VERSION",
            "dev-thresholds",
        ),
    }
