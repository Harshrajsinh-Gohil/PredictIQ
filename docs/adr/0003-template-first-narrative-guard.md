# ADR 0003: Template-first narratives and an optional guarded LLM

- Status: Accepted
- Date: 2026-12-22

## Context

Summaries and assistant answers must explain stored results without inventing
numbers. The app must work with no external AI provider. Some deployments may
want an LLM for smoother wording.

## Decision

- Deterministic templates are the default for report summaries and assistant
  answers. They read structured facts only: metrics, split sizes, metric names,
  target and feature names, warnings and limitations.
- An OpenAI-compatible provider can be configured on the server
  (`PREDICTIQ_LLM_API_KEY`, `PREDICTIQ_LLM_BASE_URL`, `PREDICTIQ_LLM_MODEL`).
  No provider-specific SDK is used.
- The LLM is used only when the provider is configured, the user opted in, the
  `disable_ai_summaries` flag is off and the request asks for LLM mode.
- Only structured facts and the user question are sent. Raw dataset rows,
  prediction inputs and personal account data are never sent.
- A number guard compares numeric values in the LLM answer with the stored
  facts. If a number does not match, the template answer is returned instead.
- Assistant questions are classified by local intent rules. Questions that
  need raw rows are refused.
- Failures or timeouts fall back to the template answer.

## Consequences

- The app is fully useful without an LLM.
- LLM answers may be plainer or rejected when they are inaccurate, by design.
- Adding a new fact to reports requires updating the facts builder and the
  guard's allowed numbers.

## Alternatives considered

- LLM-first summaries: rejected, risks invented numbers and external
  dependencies.
- No LLM support at all: rejected, the blueprint allows an optional provider
  behind an opt-in.
