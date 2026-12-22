# ADR 0005: In-memory access tokens, rotating refresh cookies and CSRF header

- Status: Accepted
- Date: 2026-12-22

## Context

A single-page app needs sessions that survive a page reload, resist token
theft and cross-site request forgery, and allow quick revocation. The app is
served from the same origin as the API in production and from another local
port during development.

## Decision

- Access token: JWT (HS256), 15 minutes, returned in JSON and kept in memory
  by the SPA. It carries the user id, role and session id.
- Refresh token: random value in an httpOnly, SameSite=Lax cookie scoped to
  `/api/v1/auth`. The `Secure` flag is on when `PREDICTIQ_ENV=production`.
  Only a hash is stored.
- Rotation: every refresh issues a new token and revokes the old session row.
  Reuse of a revoked token revokes the whole session family.
- Each authenticated request checks that the session row exists and is not
  revoked or expired. Logout, password change, password reset and admin
  disabling take effect immediately.
- CSRF: `refresh`, `logout` and `logout-all` require the header
  `X-Requested-With: PredictIQ`. A cross-site HTML form cannot set custom
  headers; a cross-origin fetch triggers a CORS preflight against the
  allowlist.
- Content Security Policy limits scripts to the app origin and frames to none.
  `style-src` allows inline styles because Plotly injects style tags.

## Consequences

- A page reload calls refresh once to restore the session. The SPA uses a
  single-flight refresh to avoid parallel rotations.
- Development over plain HTTP works because the cookie is not `Secure`
  outside production.
- Cross-origin deployments must list the frontend origin in
  `PREDICTIQ_CORS_ORIGINS` and the SPA must send the custom header.
- A stolen access token is usable until it expires or its session is revoked.

## Alternatives considered

- Tokens in localStorage: rejected, readable by any injected script.
- Session cookie with server-rendered pages: rejected, the UI is a React SPA.
- No refresh rotation: rejected, a stolen refresh token would stay valid for
  its whole lifetime without detection.
