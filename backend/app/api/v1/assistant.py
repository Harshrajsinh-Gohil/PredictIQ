"""Generative AI assistant routes (structured facts only; optional LLM)."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ...config import get_settings
from ...core.deps import get_current_user
from ...database import get_db
from ...models.orm import User
from ...schemas.schemas import AssistantChatRequest
from ...services.audit import audit
from ...services.narrative import assistant_chat, user_llm_opted_in

router = APIRouter(prefix="/assistant", tags=["assistant"])


@router.get("/status")
def assistant_status(user: User = Depends(get_current_user)):
    settings = get_settings()
    return {
        "llm_configured": settings.llm_configured,
        "llm_model": settings.llm_model if settings.llm_configured else None,
        "llm_enabled_for_user": user_llm_opted_in(user),
        "default_mode": "template",
        "note": "Deterministic templates are the default. An LLM is used only when you opt in and a provider is configured. Only structured stored facts are sent; never raw dataset rows.",
    }


@router.post("/chat")
def chat(payload: AssistantChatRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if payload.model_id and payload.dataset_id:
        from ...core.errors import AppError

        raise AppError("VALIDATION_ERROR", "Provide either model_id or dataset_id, not both.", 422)
    result = assistant_chat(db, user, payload.message, model_id=payload.model_id, dataset_id=payload.dataset_id)
    audit(
        db,
        "assistant.chat",
        actor_user_id=user.id,
        resource_type="assistant",
        resource_id=(payload.model_id or payload.dataset_id),
        metadata={"intent": result.get("intent"), "method": result.get("method"), "ai_assisted": result.get("ai_assisted")},
        commit=True,
    )
    return result
