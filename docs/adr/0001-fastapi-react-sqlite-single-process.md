# ADR 0001: FastAPI, React SPA and SQLite in one deployable unit

- Status: Accepted
- Date: 2026-12-22

## Context

PredictIQ v1.0 is an internship MVP. It must run on a developer laptop with no
external services, and still be deployable as a container. The scope is
tabular classification and regression with reports and an optional assistant.

## Decision

- Backend: FastAPI with SQLAlchemy 2 and SQLite in WAL mode. SQLite needs no
  server and handles the expected single-team load.
- Frontend: React 18, Vite, TypeScript, Tailwind CSS and Plotly. Built static
  files are served by FastAPI with an `index.html` fallback for client routes.
- One origin in production removes CORS complexity and lets the app use
  httpOnly cookies for refresh tokens safely.
- Vite dev server proxies `/api` to the backend during development.

## Consequences

- Simple local start and one container to deploy.
- SQLite serializes writers. The in-memory job runner and rate limiter also
  assume one process. Scaling out needs a server database, shared queue,
  shared limiter and shared storage.
- Serving the SPA from FastAPI couples frontend releases to backend releases.
  This is acceptable for a versioned MVP.

## Alternatives considered

- Postgres and Redis from day one: more moving parts and setup for the MVP.
- Separate frontend host: extra CORS and cookie configuration, more room for
  cross-site mistakes.
