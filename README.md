# NutriVision Food Recognition and Nutrition Analysis

NutriVision is a FastAPI-based food recognition system with a browser frontend. It detects food regions, classifies food with CLIP/FAISS, estimates plate scale, food area, depth, height-corrected volume, and optionally calls OpenAI for structured nutrition estimates.

## Features

- Food detection with YOLO.
- Classification with CLIP, FAISS, and threshold-based review routing.
- Plate segmentation, scale estimation, food area estimation, metric depth, height correction, and volume estimation.
- Structured OpenAI nutrition estimation with strict schema validation.
- Meal history persistence in SQLite with `meals` and `meal_items`.
- Frontend upload, inference, review, nutrition, and history views.
- Smoke tests for OpenAI config/network/live nutrition and full E2E pipeline.

## Repository Layout

```text
backend/       FastAPI app, pipeline stages, services, database code, tests, scripts
frontdend/     Browser frontend
backend/models Model weights tracked with Git LFS
backend/food101_faiss FAISS index and Food-101 metadata tracked with Git LFS where needed
```

## Backend Setup

```powershell
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

API docs:

```text
http://127.0.0.1:8000/docs
```

Health check:

```text
http://127.0.0.1:8000/health
```

## Frontend Setup

The frontend is a static browser app.

```powershell
cd ..
python -m http.server 5500
```

Open:

```text
http://127.0.0.1:5500/frontdend/
```

The default API base URL is `http://127.0.0.1:8000`.

## OpenAI Nutrition Configuration

The public repository never stores real API keys. Copy `backend/.env.example` to `backend/.env` and edit it locally. To obtain complete food and nutritional information, add your own OpenAI API key to the `OPENAI_API_KEY` field and set `OPENAI_NUTRITION_ENABLED=True`.

Safe default:

```env
OPENAI_API_KEY=
OPENAI_NUTRITION_ENABLED=False
OPENAI_NUTRITION_MODEL=
```

To enable live OpenAI nutrition locally:

```env
OPENAI_API_KEY=your_openai_api_key
OPENAI_NUTRITION_ENABLED=True
OPENAI_NUTRITION_MODEL=gpt-5.4-mini
```

Do not commit `backend/.env`. It is ignored by Git.

## Model Files

Large model and index files are tracked with Git LFS:

```powershell
git lfs install
git lfs pull
```

Tracked patterns include:

```text
*.pt
*.pth
*.onnx
*.index
*.bin
```

## Database and Runtime Data

SQLite databases, uploads, generated outputs, review samples, temporary files, and logs are runtime data and are not committed. Schema creation and migration code lives under `backend/app/database/`.

## Useful Checks

```powershell
cd backend
python -m compileall app tests scripts
python -m pytest -q tests app\tests
python scripts/check_openai_config.py
python scripts/check_openai_network.py
python scripts/test_openai_nutrition.py --live
```

Full real E2E pipeline smoke:

```powershell
python scripts/test_full_food_pipeline.py --start-server --server-port 8001 --base-url http://127.0.0.1:8001 --image data\uploads\2026-05-23\07287f39-65f9-43aa-8b82-e80720aff558.jpg --plate-diameter-cm 24 --timeout-seconds 600
```

## Security Notes

- Never commit `OPENAI_API_KEY`.
- Never commit `backend/.env`.
- Do not log Authorization headers or API keys.
- Runtime databases, user uploads, generated review samples, and logs are ignored.
- Before publishing, run:

```powershell
git check-ignore -v backend/.env
git status
```

## License

This project is released under the MIT License. Third-party model weights, datasets, and pretrained components may have their own licenses. Review upstream licenses for YOLO, CLIP, FAISS, Depth Anything V2, Food-101, Taiwan Food-101, and OpenAI API usage before redistribution.
