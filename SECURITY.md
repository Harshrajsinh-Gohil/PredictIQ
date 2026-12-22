# Security policy

## Reporting a vulnerability

Please report security issues privately to the maintainer (open a private
security advisory on GitHub or contact the repository owner directly). Do not
open a public issue for a vulnerability. Include the affected endpoint, a
reproduction and the impact. You can expect an initial reply within 5 working
days. This is an internship/MVP project, so there is no bug bounty.

## Supported versions

| Version | Supported |
| --- | --- |
| 1.0.x | Yes |
| Older | No |

## Security controls in v1.0

- Passwords are hashed with Argon2id. Weak or breached passwords are rejected
  when `PREDICTIQ_HIBP_CHECK` is on.
- Access tokens (JWT, 15 minutes) are returned in JSON and kept in memory by
  the SPA. Refresh tokens (7 days) are stored as httpOnly, SameSite cookies
  scoped to `/api/v1/auth` and are rotated on every refresh. Reuse of an old
  refresh token revokes the whole session family.
- State-changing cookie-authenticated requests (`refresh`, `logout`,
  `logout-all`) require the header `X-Requested-With: PredictIQ` as a CSRF
  signal, in addition to SameSite cookies.
- Authorization is enforced per record. Resources owned by another user return
  404. Admin routes require the `admin` role.
- Rate limits apply per user or IP, plus login throttling and an hourly upload
  limit.
- Uploads are checked for size, extension, content, row and column limits,
  zip-bomb ratios in XLSX, and formula-like cells. Spreadsheet formulas in
  exports and downloads are neutralized.
- Model artifacts are signed with HMAC and verified before use. A changed or
  mismatched artifact returns `MODEL_INCOMPATIBLE`.
- A Content Security Policy limits scripts to the app origin and frames to
  none. Inline styles are allowed because Plotly injects style tags.
- Responses carry `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`
  and `Permissions-Policy` headers. HSTS is added on HTTPS requests.
- An audit log records security-relevant actions. The log never stores
  passwords, tokens or raw dataset values.

## Production checklist

- [ ] Set strong random values for `PREDICTIQ_SECRET_KEY` (and optionally the
      JWT, artifact HMAC and IP hash keys). The server does not stop with the
      development default in production. It only logs a warning, so check the
      logs after the first start.
- [ ] Set `PREDICTIQ_ENV=production`, serve behind HTTPS and set
      `PREDICTIQ_APP_URL` to the public URL.
- [ ] Restrict `PREDICTIQ_CORS_ORIGINS` to your real frontend origin(s).
- [ ] Protect the database file and storage folder with backups and file
      permissions. The container runs as a non-root user.
- [ ] Email delivery is not integrated. Verification and reset links are
      written to the server log in all environments. Tokens are returned in
      API responses only outside production. Add an email sender before a real
      public production launch.
- [ ] Review the admin accounts and the audit log regularly.

## Known limitations

- Rate limiting, login throttling and the background job queue are in process
  memory. Run one process per deployment.
- Email is logged, not sent. Verification and reset links appear in the
  server log (including container logs).
- See [docs/security.md](docs/security.md) and
  [docs/threat_model.md](docs/threat_model.md) for details.
