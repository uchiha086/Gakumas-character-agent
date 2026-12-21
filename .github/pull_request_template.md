## Change Tier
- [ ] **L1** — Micro fix / single gate rule / config tweak (1 regression case or test + gate green)
- [ ] **L2** — Standard feature / RAG tweak / adapter / small refactor (inline 10-15 line plan w/ Non-Goals + gate green)
- [ ] **L3** — Skeleton change (4-layer contract / state transition / bounded loop termination — fill Micro-Spec below)

## Summary
- 

## L3 Micro-Spec (required only for L3)
- **Goal**: 
- **Non-Goals**: 
- **Layer Schema / Interface Delta**: 
- **Invariants** (max steps, hard gate path, cache layout, single-writer ownership): 

## Verification Checklist
- [ ] `python scripts/gate.py` passed locally
- [ ] If fixing OOC / language drift / RAG miss / gate bug: regression case added via `scripts/add_regression.py`
- [ ] No hardcoded character logic introduced into `backend/engine/`
- [ ] No concrete I/O SDK imports introduced into `backend/engine/`
