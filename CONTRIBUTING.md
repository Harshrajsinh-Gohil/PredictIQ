# Contributing to PredictIQ

Thanks for your interest. This project is an MVP with a frozen v1.0 scope.
Please discuss larger changes in an issue before you write code.

## Ground rules

- Never fabricate metrics, charts or statements about a model. Every number in
  the UI, reports and assistant answers must come from stored results.
- Keep the test set untouched during selection and tuning. Any change to model
  selection must pass the reliability gate in `backend/app/services/automl.py`.
- The deterministic template path must stay the default for summaries and the
  assistant. LLM use is opt-in and provider independent.
- Use simple, short sentences in UI text, docs and messages (ASD-STE100 style).
- Do not commit real personal data. Use the synthetic samples in `samples/`.

## Development setup

```bash
cd backend
python -m pip install -r requirements-dev.txt
python -m pytest -q

cd ../frontend
bun install
bun run typecheck
bun run build
```

Run the backend with `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`
from `backend/`. The Vite dev server proxies `/api` to port 8000.

## Pull requests

1. Keep one topic per pull request.
2. Add or update tests for logic changes under `backend/tests/`.
3. Make sure `python -m pytest -q` and `bun run build` pass.
4. Describe what changed, how you tested it, and what you could not test.
5. Do not include secrets, `.env` files, databases or generated storage data.

## Code style

- Backend: Python 3.12+, type hints, small service functions. Errors use
  `AppError` with a stable code and a clear message.
- Frontend: TypeScript strict mode, function components, Tailwind utility
  classes. Charts need a data-table alternative.
- Security-sensitive changes should update `docs/security.md` or
  `docs/threat_model.md` when behavior changes.
