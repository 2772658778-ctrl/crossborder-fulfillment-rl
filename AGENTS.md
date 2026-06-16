# AGENTS.md

## Project Purpose

CrossBorder-Fulfillment-RL: a stateful multi-order cross-border fulfillment replanning benchmark for LLM RL.
Domain: multi-order batch replanning under disruption, evaluated by end-state business outcomes.
Spec: `docs/superpowers/specs/2026-06-12-crossborder-fulfillment-rl-design.md`
Plan: `docs/superpowers/plans/2026-06-12-crossborder-fulfillment-rl-implementation-plan.md`

## Startup Workflow

Before writing code:

1. **Confirm working directory** with `pwd` — must be the repo root.
2. **Read this file** completely.
3. **Read `feature_list.json`** to see current feature state and pick one feature.
4. **Read `progress.md`** for session continuity.
5. **Run `./init.sh`** (Linux/macOS) or `.\init.ps1` (Windows PowerShell) to verify environment health.
6. **Review recent commits** with `git log --oneline -5`.

If baseline verification is failing, repair that first before adding new scope.

## One Feature at a Time

- Pick exactly one `not-started` or `in-progress` feature from `feature_list.json`.
- Complete it before starting another.
- Update status and evidence in `feature_list.json` when done.

## Verification Required

- Do not claim a feature is done without running verification.
- Primary command: `python scripts/verify_repo.py` (runs compile check + pytest).
- Record pass/fail evidence in `feature_list.json` or `progress.md`.

## Definition of Done

A feature is done only when ALL of the following are true:

- [ ] Target behavior is implemented
- [ ] `python scripts/verify_repo.py` passes
- [ ] Evidence recorded in `feature_list.json`
- [ ] Repository remains restartable from `./init.sh`

## End of Session

Before ending a session:

1. Update `progress.md` with current state.
2. Update `feature_list.json` with feature status and evidence.
3. Record any unresolved risks or blockers in `progress.md`.
4. Commit with a descriptive message.
5. Leave repo clean enough for next session to run `./init.sh` immediately.

## Project Docs (Details)

- Spec and design: `docs/superpowers/specs/2026-06-12-crossborder-fulfillment-rl-design.md`
- Implementation plan: `docs/superpowers/plans/2026-06-12-crossborder-fulfillment-rl-implementation-plan.md`

## Escalation

- Architecture decisions: consult the spec and plan docs, then ask user if ambiguous.
- Repeated test failures: update progress, flag for human review.
- Scope ambiguity: re-read `feature_list.json` for current feature definition of done.
