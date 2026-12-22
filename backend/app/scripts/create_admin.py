"""Create or promote an administrator account.

Usage (from the backend folder):
    python -m app.scripts.create_admin admin@example.com "A-strong-passphrase-123" [Name]
"""
from __future__ import annotations

import sys

from ..core.security import hash_password, validate_password
from ..database import SessionLocal, init_db, utcnow
from ..models.orm import ConsentRecord, User
from ..config import PRIVACY_VERSION, TERMS_VERSION


def main() -> int:
    if len(sys.argv) < 3:
        print("Usage: python -m app.scripts.create_admin <email> <password> [name]")
        return 2
    email = sys.argv[1].strip().lower()
    password = sys.argv[2]
    name = sys.argv[3].strip() if len(sys.argv) > 3 else "Administrator"
    issues = validate_password(password, email=email, name=name)
    if issues:
        print("Password rejected: " + " ".join(issues))
        return 1
    init_db()
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.email == email).first()
        if user is None:
            user = User(
                name=name,
                email=email,
                password_hash=hash_password(password),
                role="admin",
                status="active",
                email_verified_at=utcnow(),
                terms_version_accepted=TERMS_VERSION,
                privacy_version_accepted=PRIVACY_VERSION,
                settings_json={"theme": "light", "llm_assisted": False, "disable_ai_summaries": False, "ood_policy": "warn", "default_preset": "balanced"},
            )
            db.add(user)
            db.flush()
            db.add(ConsentRecord(user_id=user.id, document="terms", version=TERMS_VERSION))
            db.add(ConsentRecord(user_id=user.id, document="privacy", version=PRIVACY_VERSION))
            print(f"Created admin account: {email}")
        else:
            user.role = "admin"
            user.status = "active"
            user.password_hash = hash_password(password)
            user.email_verified_at = user.email_verified_at or utcnow()
            print(f"Promoted existing account to admin: {email}")
        db.commit()
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
