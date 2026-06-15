# Inference Jobs

This version supports two queue backends for food recognition work after
`POST /api/inference/jobs` returns.

## Background Mode

```env
QUEUE_BACKEND=background
```

Start the API:

```bash
python -m uvicorn app.main:app --reload
```

The API process schedules inference through FastAPI `BackgroundTasks`.

## Redis / RQ Mode

```env
QUEUE_BACKEND=redis
REDIS_URL=redis://localhost:6379/0
INFERENCE_QUEUE_NAME=food_inference
```

Start Redis:

```bash
redis-server
```

Start the API:

```bash
python -m uvicorn app.main:app --reload
```

Start the worker:

```bash
python -m app.jobs.worker
```

or:

```bash
rq worker food_inference
```

In Redis mode, the API server does not run the model. The worker consumes
queued jobs and the frontend polls job status until completion. If Redis is
unavailable, creating a job returns `QueueUnavailable`.

## Current Limits

- API server restarts can interrupt running background tasks.
- Horizontal scaling is not safe because jobs are not stored in a shared queue.
- Processing jobs cannot be reliably cancelled once model inference starts.
- Heavy model inference still runs in the API server process.
- Retries, priorities, and per-user quotas are basic database checks only.

## Future Worker Architecture

The production path should move model work out of the API process:

- FastAPI API server
- Redis
- RQ or Celery worker
- GPU worker pool
- Job priority
- Retry policy
- Rate limiting
- Per-user quota
- Persistent queue
