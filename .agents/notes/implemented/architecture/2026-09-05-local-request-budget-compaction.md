# Agent Note: Local request budgets before provider dispatch

Status: implemented

English | [中文](2026-09-05-local-request-budget-compaction.zh.md)

## Problem

Token pressure cannot guarantee that an encoded request fits a transport's byte or message-count limit. Newly admitted input or tool results can cross that limit after the pre-step check. Summarization can itself exceed the same limit, so blindly retrying or requesting a maximal summary does not recover a long conversation.

## Decision

The LLM adapter owns a synchronous, I/O-free `requestBudget()` measurement returning a dimension, actual size, and limit only when exceeded. Prepared calls capture that measurement with their adapter generation and expose repeatable checks without consuming dispatch. The final adapter boundary checks after defaults and image/replay projection, before creating a stream or iterator. It normalizes an honest local `LOCAL_REQUEST_BUDGET_EXCEEDED` failure through the existing terminal-finish path; it does not pretend the provider returned context overflow.

Compaction-basic consumes that code through the existing `agent/request-error` waterfall. `maxRequestBudgetCompactions` defaults to one and supports exact-model overrides; `auto: false` disables automatic recovery. Only a successful durable summary replacement authorizes `{ kind: 'retry' }`, after which the original loop derives the request again. This path does not prune, and failed or cancelled summaries preserve the original failure and surface. Ordinary provider overflow and token-pressure policies keep their separate behavior and budgets.

The existing locked compaction transaction measures the actual summary envelope and tries shorter head-anchored prefixes at balanced tool-call/result boundaries. Asynchronous checks revalidate surface stability before proceeding. Fixed-envelope overflow and an indivisible over-budget unit fail without summary dispatch. Results identify the range actually replaced. `summarizationRequestBudget()` accompanies the existing `summarize()` override: custom model-backed summarizers share one option builder between both methods; model-free templates report no model budget.

The retry executor delegates this local failure before either normal or always policy. Explicitly adding the code to a retry list does not authorize unchanged replay, and a failed downstream recovery cannot activate always-mode fallback.

## Alternatives considered

**Raise the transport limits or disguise local refusal as provider overflow.** Both hide the actual contract; token limits and encoded-frame limits are different facts.

**Add another agent loop or compaction store.** The existing recovery waterfall, durable derivation, balanced selection, and replacement transaction already own the required lifecycle.

**Measure a generic summary then send a custom one.** Different instructions, system prompts, tools, and escaping can change the budget. Selection must measure what the summarizer actually sends.

## Consequences

An over-budget request does not reach the provider, while successful recovery costs a real summary call and replaces only a balanced historical prefix. This does not promise that every task can fit: the fixed prompt, tools, newest indivisible input, or an unsuccessful summary can still stop the turn. No API fallback, provider failover, new durable event schema, or automatic replay of an externally started request is introduced.

The [routed-model policy](2026-07-20-routed-model-context-and-compaction-policy.md) and [request-error action](../simplification/2026-07-27-request-error-retry-action.md) remain authoritative for ownership and repair delegation. The [pressure/overflow decision](2026-07-10-after-call-compaction-pressure-and-overflow-recovery.md) remains active for its independent token and provider-overflow behavior; only its single-summarizer-hook assumption is extended here. No existing note is fully superseded.

## Testing

Package tests cover same-generation measurement, final middleware changes, one-shot dispatch, absent hooks, bounded recovery, legal prefix selection, tool pairing, cancellation, failed summaries, and unchanged provider-overflow behavior. Retry tests include a real Loader composition. Product integration separately verifies exact web-protocol limits and durable continuation; package tests alone are not a real-browser acceptance claim.

The keyless `snapshots/session/local-request-budget-recovery` scenario boots the real shipped headless CLI profile, reads its own fixture, and records local refusal, balanced summary replacement, and completion in the same turn. Replay's optional per-model `maxMessages` invokes the real budget hook without consuming a replay entry on refusal. The explicit replay script contains only the three dispatched calls; the persisted local refusal remains in the expected session log. This tests Harness recovery, not DeepSeek website behavior.
