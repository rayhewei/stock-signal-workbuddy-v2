# Agent Organisation

This system is not a chat between agents. It is a **supervised blackboard**: agents
exchange versioned JSON artifacts through the repository, and a deterministic core
owns every action that touches money-adjacent output. That choice is deliberate and
is the main reason the system stays honest as it scales.

## Why this topology

Three patterns were candidates:

| Pattern | Fits here? | Why |
|---|---|---|
| Free-form multi-agent chat | No | Non-reproducible. A backtest that differs per run cannot be audited. |
| Flat swarm (all agents see all state) | No | Correlated blind spots. Everyone converges on the same wrong idea. |
| **Supervised blackboard + adversarial pair** | **Yes** | Artifacts are auditable, roles are separable, and review is genuinely independent. |

The blackboard is the repository itself. `research_latest.json`, `strategy_registry.json`
and the signal log are the message bus. Every handoff has a schema, so a failure is a
failed contract rather than a vague disagreement.

## The organisation

```
                        ┌──────────────────────────────┐
                        │   Human (you)                │
                        │   approves scope + secrets   │
                        └───────────────┬──────────────┘
                                        │
        ┌───────────────────────────────▼───────────────────────────────┐
        │                  Evolution Controller                         │
        │                  claude-opus    (weekly)                      │
        │        audit live results → demote decay → request re-research│
        └───────┬───────────────────────────────────────────┬───────────┘
                │ demotion / promotion requests             │ research requests
                ▼                                           ▼
   ┌────────────────────────┐                  ┌────────────────────────┐
   │ Risk & Promotion       │                  │ Scout                  │
   │ Gatekeeper             │◄──── verdicts ───│ gemini-3-pro  (weekly) │
   │ claude-opus            │                  │ screen candidate pool  │
   └───────┬────────────────┘                  └───────────┬────────────┘
           │ registry (active/watch)                       │ shortlist
           ▼                                               ▼
   ┌────────────────────────┐                  ┌────────────────────────┐
   │ Signal Publisher       │                  │ Red-Team Validator     │
   │ claude-haiku (2×/day)  │                  │ gpt-5.1  (adversarial) │
   └───────┬────────────────┘                  └───────────▲────────────┘
           │                                               │ attacks
           ▼                                               │
      Slack digest                            ┌────────────────────────┐
                                              │ Quant Researcher       │
                                              │ claude-opus            │
                                              └───────────▲────────────┘
                                                          │ clean features
                                              ┌───────────┴────────────┐
                                              │ Data Quality Auditor   │
                                              │ claude-sonnet          │
                                              └───────────▲────────────┘
                                                          │ verified data
                                              ┌───────────┴────────────┐
                                              │ Data Engineer          │
                                              │ no LLM - deterministic │
                                              └────────────────────────┘
```

## Per-agent model assignment and rationale

| Agent | Model | Why this model specifically |
|---|---|---|
| Data Engineer | none (Python) | Ingestion must be byte-identical every run. An LLM here would make the dataset non-reproducible for zero benefit. |
| Data Quality Auditor | Claude Sonnet | Best cost/quality balance for classifying tabular anomalies — separating a real 60% microcap move from a split artifact. |
| Quant Researcher | Claude Opus | Hypothesis generation over a large, weakly-structured space rewards the strongest long-context reasoning. |
| Red-Team Validator | **GPT-5.1** | Different vendor *on purpose*. Same-vendor review reproduces the researcher's priors, which is how bad strategies get approved. |
| Risk Gatekeeper | Claude Opus | Consequential, calibration-heavy judgement. Conservative by temperament and by prompt. |
| Signal Publisher | Claude Haiku | Template-bound phrasing that must not drift. Small, fast, cheap; constrained to copy numbers verbatim. |
| Scout | Gemini 3 Pro | Breadth screening over many long documents. A third vendor adds a genuinely different prior. |
| Evolution Controller | Claude Opus | Judging decay vs normal variance is a hard, asymmetric call that compounds over time. |

**The rule that matters most:** the agent that proposes a strategy never certifies it,
and never shares a vendor with the agent that does. Model diversity is functioning as a
control, the same way a second pair of eyes is a control in an audit.

## Authority and vetoes

| Agent | Can propose | Can veto | Can publish |
|---|---|---|---|
| Data Engineer | — | — | writes data only |
| Data QA Auditor | — | ✅ corrupt data blocks research | — |
| Quant Researcher | ✅ strategies | — | — |
| Red-Team Validator | — | ✅ demonstrated leakage | — |
| Risk Gatekeeper | ✅ promotion | ✅ fails gate stack | — |
| Signal Publisher | — | — | ✅ Slack |
| Scout | ✅ candidates | — | — |
| Evolution Controller | ✅ demotion | ✅ benches strategy | — |

No agent can override the numeric gate stack by assertion. A model that "believes" a
strategy is good cannot promote it; only measured out-of-sample evidence can.

## Why no LLM in the daily signal path

The signal runs twice a day on a schedule. If an LLM generated the signal, then:

1. The same input could produce different output on two runs — untestable.
2. Latency and cost would scale with the universe.
3. A prompt change would silently alter trading behaviour.

So the signal path is deterministic: `strategy registry → signal function → alert object`.
The LLM only *words* the message, from a payload it cannot alter.

## Separation of "research" and "production"

| | Research loop | Production loop |
|---|---|---|
| Cadence | weekly / on demand | twice daily |
| Decides | which rules are trustworthy | what to report today |
| Uses LLM | yes, for judgement | only for phrasing |
| Failure mode | bad rule rejected at the gate | stale price, clearly labelled |
| Reversible | yes, re-run | no — message already sent |

This asymmetry is why the gates live in the research loop. It is cheap to be wrong
there and expensive to be wrong in a notification.

## Running the LLM layer

`config/agents.yaml` is the machine-readable contract. Each entry carries `id`, `llm`,
`responsibility`, `inputs`, `outputs`, and `guardrails`. An orchestration adapter can
read it directly to instantiate agents; the deterministic core runs with or without it.

The system is designed so that **deleting every LLM still leaves a working, honest
monitor** — it just stops generating new hypotheses. That is a deliberate floor, not an
afterthought.
