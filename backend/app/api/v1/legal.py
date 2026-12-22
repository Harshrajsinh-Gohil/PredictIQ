"""Legal document routes. These are working drafts for a local prototype and
must be reviewed by a qualified professional before any public launch."""
from __future__ import annotations

from fastapi import APIRouter

from ...config import PRIVACY_VERSION, TERMS_VERSION

router = APIRouter(prefix="/legal", tags=["legal"])

EFFECTIVE_DATE = "2026-12-22"

TERMS_TEXT = f"""PredictIQ Terms of Use (version {TERMS_VERSION}, effective {EFFECTIVE_DATE})

1. Service. PredictIQ is a self-service platform that helps you upload tabular datasets, train machine-learning models, review their measured performance on held-out data, generate predictions with uncertainty information, and download reports.

2. No guarantees. Machine-learning predictions are estimates. No model can guarantee 100% accuracy. Metrics shown in PredictIQ come from a specific data split of the dataset you uploaded and may not reflect future performance or other populations.

3. Not professional advice. PredictIQ does not provide medical, legal, financial, investment or other professional advice. Do not use it to make automated decisions about people's rights, employment, credit, housing, education or healthcare without qualified human review and compliance with applicable law.

4. Acceptable use. You agree not to upload data you are not authorized to use; not to upload malware or attempt to break the isolation of the service; not to use the service for discriminatory decisions, surveillance, gambling inducement or illegal activity; and not to use it to build models intended to harm others.

5. Your data. You keep ownership of the datasets you upload. You are responsible for having a lawful basis and the required permissions to process them. PredictIQ processes uploaded data only to provide the service to you. Uploaded datasets are not used to train shared models or for advertising.

6. Sensitive data. PredictIQ flags columns that may contain personal or sensitive information. You should not upload health, financial, government-identity or children's data unless you are authorized and have completed any required impact assessment.

7. AI-assisted narratives. Report narratives use deterministic templates by default. Optional AI-assisted text uses only structured, stored results (never raw dataset rows) and every number is checked against those results. You can disable AI-assisted narratives in Settings.

8. Quotas and availability. Usage limits (upload size, rows, storage, training time and rate limits) apply. The service is provided on an "as is" and "as available" basis for the prototype; features may change.

9. Termination. You may delete your account and data at any time in Settings. We may disable accounts that abuse the service or breach these terms.

10. Changes. We will record the version of these terms you accepted. Material changes require your acceptance before continued use.

This document is a prototype draft and is not legal advice. Have a qualified professional review it before public launch.
"""

PRIVACY_TEXT = f"""PredictIQ Privacy Policy (version {PRIVACY_VERSION}, effective {EFFECTIVE_DATE})

1. Who we are. For account data, PredictIQ acts as a data controller. For datasets you upload, PredictIQ acts as a data processor acting on your instructions.

2. Data we collect. Account data (name, email, hashed password, preferences, consent records), service data (datasets you upload, dataset profiles, trained model artifacts, predictions, reports, audit logs with hashed IP addresses and request IDs), and optional AI-assistant requests (question text, not stored in logs beyond intent and method).

3. Why we use it. Only to provide the service you requested: authentication, dataset analysis, model training, predictions, explanations, reports, security (rate limiting, abuse prevention) and legal compliance. We do not sell your data, use it for advertising, or use your datasets to train shared models.

4. Storage and retention. Uploaded datasets, models, predictions and reports are kept until you delete them, or up to 365 days after last activity with advance notice. Audit logs are kept for 12 months. In the local prototype, files are stored in a protected private folder on this machine; production deployment uses private object storage and a managed database.

5. Your rights. You can access and export your data (Settings > Export data), correct your profile, delete individual datasets, models, predictions and reports, and delete your whole account. Deletion removes primary copies immediately. In production, backups expire within 35 days.

6. Security. Passwords are hashed with Argon2id. Access tokens are short-lived JWTs; refresh tokens are rotated and stored hashed. Every resource access is checked against ownership. Uploaded files are validated and parsed as untrusted input. Model artifacts are hash-checked and HMAC-signed before loading. Exported spreadsheets are protected against formula injection.

7. Third parties. In the local prototype, no external LLM is configured and no external email provider is used (verification and reset links are logged locally). If you enable the optional AI-assisted narrative feature with a configured provider, only structured facts about the selected model (metrics, settings, feature names) are sent; raw dataset rows are never sent. Production uses sub-processors for hosting, email and optionally the LLM provider, under data processing agreements.

8. Legal frameworks. The design maps to India's Digital Personal Data Protection Act, 2023 and the EU/UK GDPR: purpose limitation, data minimisation, consent records, export and deletion rights, breach notification procedures and deletion windows.

9. Breach handling. In production we will detect, contain, notify affected users and regulators within legally required timelines, recover and review incidents.

10. Contact and changes. A grievance contact is published in production. We record the version of this policy you accepted. Material changes require your acceptance.

This document is a prototype draft and is not legal advice. Have a qualified professional review it before public launch.
"""


@router.get("/terms")
def get_terms():
    return {"document": "terms", "version": TERMS_VERSION, "effective_date": EFFECTIVE_DATE, "content": TERMS_TEXT}


@router.get("/privacy")
def get_privacy():
    return {"document": "privacy", "version": PRIVACY_VERSION, "effective_date": EFFECTIVE_DATE, "content": PRIVACY_TEXT}
