# Backend

This folder contains the FastAPI backend for NutriVision.

Start locally:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

Keep real secrets only in `backend/.env`. The public example file keeps OpenAI nutrition disabled by default:

```env
OPENAI_API_KEY=
OPENAI_NUTRITION_ENABLED=False
```

Run tests:

```powershell
python -m compileall app tests scripts
python -m pytest -q tests app\tests
```
