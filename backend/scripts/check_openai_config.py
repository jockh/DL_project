from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_nutrition_settings  # noqa: E402


def main() -> int:
    settings = get_nutrition_settings()
    env_file = ROOT / ".env"
    client_creatable = (
        settings.nutrition_enabled
        and settings.has_api_key
        and settings.has_model
    )

    print(f"Environment file loaded : {'yes' if env_file.exists() else 'no'}")
    print(f"Nutrition enabled       : {str(settings.nutrition_enabled).lower()}")
    print(f"API key configured      : {str(settings.has_api_key).lower()}")
    print(f"Model configured        : {str(settings.has_model).lower()}")
    print(f"Model                   : {settings.openai_nutrition_model or '<not configured>'}")
    print(f"Effective enabled       : {str(settings.effectively_enabled).lower()}")
    print(f"Client creatable        : {str(client_creatable).lower()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
