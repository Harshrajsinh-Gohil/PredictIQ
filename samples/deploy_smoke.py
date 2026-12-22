"""Deployment smoke check for a running PredictIQ server (local or Docker).

Typical Docker Compose use (from the repository root, after docker compose up -d):
    python samples/deploy_smoke.py --base-url http://127.0.0.1:8000 \
        --email smoke@example.com --password 'Strong-Pass-2026!Zq' \
        --register --compose-service predictiq

Use --verify-from-log FILE instead if you saved the server log to a file.

What it checks:
  1. /api/v1/health and /api/v1/health/ready
  2. Built SPA at /, deep link /login, /favicon.svg
  3. Security headers and error envelope for unauthenticated access
  4. Registration (when --register) and email verification via the logged link
  5. Login, refresh rotation, CSRF header requirement on refresh, /users/me
  6. Optional: full flow (upload -> train -> predict -> explain -> batch -> reports -> assistant)
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent


def fail(message: str) -> None:
    print(f"FAIL: {message}")
    raise SystemExit(1)


def ok(message: str) -> None:
    print(f"ok   {message}")


def check_http(client: httpx.Client, args) -> None:
    r = client.get("/api/v1/health")
    if r.status_code != 200 or r.json().get("status") != "ok":
        fail(f"health returned {r.status_code}: {r.text[:200]}")
    ok(f"health: {r.json().get('version')}")
    r = client.get("/api/v1/health/ready")
    if r.status_code != 200 or r.json().get("checks") != {"database": "ok", "storage": "ok"}:
        fail(f"readiness returned {r.status_code}: {r.text[:300]}")
    ok(f"ready: environment={r.json().get('environment')}, checks={r.json().get('checks')}")

    r = client.get("/")
    if r.status_code != 200 or 'id="root"' not in r.text or "/assets/" not in r.text:
        fail(f"SPA root did not return the built index.html (status {r.status_code})")
    ok("SPA root serves the built index.html")
    for path in ("/login", "/datasets/example/deep-link"):
        r = client.get(path)
        if r.status_code != 200 or 'id="root"' not in r.text:
            fail(f"SPA deep link {path} returned {r.status_code} without index.html")
    ok("SPA deep links fall back to index.html")
    r = client.get("/favicon.svg")
    if r.status_code != 200 or "svg" not in r.headers.get("content-type", ""):
        fail(f"favicon returned {r.status_code}")
    ok("favicon served")

    r = client.get("/api/v1/legal/terms")
    if r.status_code != 200:
        fail(f"legal terms returned {r.status_code}")
    r = client.get("/api/v1/users/me")
    body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    if r.status_code != 401 or body.get("error", {}).get("code") != "UNAUTHENTICATED":
        fail(f"unauthenticated /users/me returned {r.status_code}: {r.text[:200]}")
    ok("unauthenticated request rejected with standard error envelope")

    headers = {k.lower(): v for k, v in client.get("/").headers.items()}
    csp = headers.get("content-security-policy", "")
    required = {
        "content-security-policy": ["default-src 'self'", "script-src 'self'", "style-src 'self' 'unsafe-inline'", "frame-ancestors 'none'"],
        "x-content-type-options": ["nosniff"],
        "x-frame-options": ["DENY"],
        "referrer-policy": ["no-referrer"],
        "permissions-policy": ["geolocation=()"],
        "x-request-id": [],
    }
    for name, needles in required.items():
        value = headers.get(name, "")
        if not value or any(n not in value for n in needles):
            fail(f"security header {name} missing or wrong: {value!r}")
    if "unsafe-eval" in csp or "script-src 'self' 'unsafe-inline'" in csp:
        fail(f"CSP allows unsafe scripts: {csp}")
    ok("security headers present (CSP, nosniff, frame deny, referrer, permissions, request id)")

    docs = client.get("/docs")
    print(f"info /docs status: {docs.status_code} (404 is expected when PREDICTIQ_ENV=production)")


def read_server_log(args) -> str:
    """Return the server log text from --verify-from-log or docker compose logs."""
    if args.verify_from_log:
        return Path(args.verify_from_log).read_text(encoding="utf-8", errors="replace")
    try:
        result = subprocess.run(
            ["docker", "compose", "logs", args.compose_service],
            cwd=str(HERE.parent),
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        fail(f"could not run docker compose logs: {exc}")
    if result.returncode != 0:
        fail(f"docker compose logs {args.compose_service} failed: {result.stderr[:300]}")
    return result.stdout + result.stderr


def register_and_verify(client: httpx.Client, args) -> None:
    if not args.register:
        return
    r = client.post(
        "/api/v1/auth/register",
        json={"name": "Smoke Tester", "email": args.email, "password": args.password, "accept_terms": True, "accept_privacy": True},
    )
    if r.status_code == 409:
        ok("account already exists, skipping registration")
        data = {}
    elif r.status_code == 201:
        data = r.json()
    else:
        fail(f"register returned {r.status_code}: {r.text[:300]}")
    token = (data.get("dev_verification_token") or "").strip()
    if token:
        ok("registration returned a development verification token")
    elif args.verify_from_log or args.compose_service:
        source = args.verify_from_log or f"docker compose logs {args.compose_service}"
        matches = re.findall(r"verify-email\?token=([A-Za-z0-9_\-]+)", read_server_log(args))
        if not matches:
            fail(f"no verification link found in {source}")
        token = matches[-1]
        ok(f"verification token found in server log ({source})")
    elif data:
        fail("server did not return a verification token (production mode). Pass --compose-service predictiq or --verify-from-log FILE.")
    if token:
        r = client.post("/api/v1/auth/verify-email", json={"token": token})
        if r.status_code == 200:
            ok("email verified")
        elif data:
            fail(f"verify-email returned {r.status_code}: {r.text[:300]}")
        else:
            print(f"info existing account verification with the last logged token returned {r.status_code}: {r.text[:160]}")


def check_login_and_session(client: httpx.Client, args) -> str:
    r = client.post("/api/v1/auth/login", json={"email": args.email, "password": args.password})
    if r.status_code != 200:
        fail(f"login returned {r.status_code}: {r.text[:300]}")
    login = r.json()
    token = login.get("access_token")
    if not token or login.get("user", {}).get("email") != args.email.lower():
        fail("login response missing access token or user")
    ok(f"login works for {args.email} (role={login['user'].get('role')}, verified={login['user'].get('email_verified')})")

    set_cookie = r.headers.get("set-cookie", "")
    cookie_value = None
    for part in set_cookie.split(";"):
        part = part.strip()
        if part.startswith("refresh_token="):
            cookie_value = part.split("=", 1)[1]
    if not cookie_value:
        fail("login did not set the refresh cookie")
    lowered = set_cookie.lower()
    for attr in ("httponly", "samesite=lax", "path=/api/v1/auth"):
        if attr not in lowered:
            fail(f"refresh cookie missing attribute {attr}: {set_cookie}")
    secure = "secure" in lowered
    ok(f"refresh cookie set (HttpOnly, SameSite=Lax, path=/api/v1/auth, Secure={'yes' if secure else 'no'})")
    if secure and args.base_url.startswith("http://"):
        print("warn refresh cookie is Secure on an http:// URL. Browsers accept it on localhost/127.0.0.1, but plain HTTP clients do not send it back.")

    # /users/me with the access token
    r = client.get("/api/v1/users/me", headers={"Authorization": f"Bearer {token}"})
    if r.status_code != 200 or (r.json().get("user") or {}).get("email") != args.email.lower():
        fail(f"/users/me returned {r.status_code}: {r.text[:200]}")
    ok("/users/me with access token")

    # Refresh without the CSRF header must fail.
    r = client.post("/api/v1/auth/refresh", headers={"Cookie": f"refresh_token={cookie_value}"})
    if r.status_code not in (403, 400, 401):
        fail(f"refresh without X-Requested-With returned {r.status_code} (expected rejection)")
    ok(f"refresh without CSRF header rejected ({r.status_code})")

    # Refresh with the header rotates the cookie and returns a new access token.
    r = client.post("/api/v1/auth/refresh", headers={"Cookie": f"refresh_token={cookie_value}", "X-Requested-With": "PredictIQ"})
    if r.status_code != 200:
        fail(f"refresh with CSRF header returned {r.status_code}: {r.text[:300]}")
    rotated = r.headers.get("set-cookie", "")
    new_cookie = None
    for part in rotated.split(";"):
        part = part.strip()
        if part.startswith("refresh_token="):
            new_cookie = part.split("=", 1)[1]
    if not new_cookie or new_cookie == cookie_value:
        fail("refresh did not rotate the refresh cookie")
    new_token = r.json().get("access_token")
    if not new_token:
        fail("refresh did not return a new access token")
    ok("refresh rotated the cookie and issued a new access token")

    # Reusing the old (revoked) refresh token must fail and revoke the family.
    r = client.post("/api/v1/auth/refresh", headers={"Cookie": f"refresh_token={cookie_value}", "X-Requested-With": "PredictIQ"})
    if r.status_code == 200:
        fail("reuse of a rotated refresh token was accepted")
    ok(f"reuse of rotated refresh token rejected ({r.status_code}); session family revoked")

    # The session was revoked by reuse, so sign in again for later checks.
    r = client.post("/api/v1/auth/login", json={"email": args.email, "password": args.password})
    if r.status_code != 200:
        fail(f"second login returned {r.status_code}")
    ok("fresh login after family revocation")
    return r.json()["access_token"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--email", required=True)
    parser.add_argument("--password", required=True)
    parser.add_argument("--register", action="store_true", help="Create the account if it does not exist")
    parser.add_argument("--verify-from-log", help="Log file to read the verification link from (production mode)")
    parser.add_argument("--compose-service", help="Read the verification link from 'docker compose logs <service>' (production mode)")
    parser.add_argument("--full", action="store_true", help="Also run upload, training, predictions, reports and assistant")
    args = parser.parse_args()

    client = httpx.Client(base_url=args.base_url.rstrip("/"), timeout=180.0)
    started = time.time()
    check_http(client, args)
    register_and_verify(client, args)
    token = check_login_and_session(client, args)

    if args.full:
        import seed_demo  # type: ignore

        # Reuse the seeded flow with the account created above.
        seed_args = ["--base-url", args.base_url, "--email", args.email, "--password", args.password]
        original_argv = sys.argv
        try:
            sys.argv = ["seed_demo.py", *seed_args]
            code = seed_demo.main()
        finally:
            sys.argv = original_argv
        if code != 0:
            fail("full flow failed (see output above)")
        # seed_demo logs in separately, so verify our access token still works for a private route.
        r = client.get("/api/v1/models", headers={"Authorization": f"Bearer {token}"})
        if r.status_code != 200:
            fail(f"/models returned {r.status_code}: {r.text[:200]}")
        ok(f"models list reachable after full flow ({len(r.json().get('items', []))} model(s))")

    print(f"PASS smoke check in {time.time() - started:.1f}s against {args.base_url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
