---
title: Ontology v2 + Consistency Layer
description: Upgrade #1 — from a flat hazard taxonomy to a relational theory with a domain-general consistency checker
---

# Ontology v2 + Consistency Layer (Upgrade #1)

## Why

`ontology/hazard_ontology.json` was an ontology in name only: a flat map of
`category -> [subtype strings]`. It carried **no relations and no axioms**, so
gap logic had to be hand-coded in Python (`ecrb/gap_checker.py`), and every new
domain meant new rule code.

Upgrade #1 moves the knowledge into the ontology as **axioms**, and checks them
with **one generic engine**. Detecting gaps becomes *consistency checking over a
theory* rather than *running an enumerated rule list*.

## What changed

- `ontology/hazard_ontology_v2.json` — hazards are now entities carrying axioms:
  - `requires` — safety measures that must be declared if the hazard is present
  - `propagates_to` — directed causal edges that must terminate in an identified
    or explicitly addressed hazard
  - `subclass_of` — taxonomic parents
  - plus `domains` (with `core_categories`) and `incompatible_measures` (mutex)
- `consistency_check.py` — a deterministic, stdlib-only, **no-LLM** engine that
  reports axiom violations with stable ids, severity, and recommended actions.
- The old flat file is kept unchanged for `run.py` backward compatibility.

## Axioms checked

| axiom | meaning | severity |
|-------|---------|----------|
| `missing_required_measure` | a present hazard's `requires` is not declared | from hazard severity |
| `unhandled_propagation` | a `propagates_to` target is neither present nor addressed | from target severity |
| `mutex_violation` | two `incompatible_measures` both declared | Blocking |
| `uncovered_core_category` | a domain core category has zero hazards | Advisory |
| `unknown_hazard_reference` | declared hazard/measure absent from ontology | Blocking / Advisory |

Severity gate: `Critical`/`High` → Blocking, else Advisory. Completeness score
uses the same formula as the ECRB brief (`100 − min(20·blocking,80) −
min(5·advisory,20)`), so the two layers report consistently.

## The payoff: new domains are data-only

The semiconductor / circuit domain was added **without touching engine code** —
only ontology data (new categories, safety measures, and hazards with axioms).
The identical checker serves both:

```bash
python3 consistency_check.py --model examples/semiconductor_pmic/safety_model.json
python3 consistency_check.py --model examples/robot_pickplace/safety_model.json
```

## Cross-domain propagation (why one ontology matters)

Semiconductor and Physical AI are not separate silos. The ontology encodes a
chain that crosses the boundary:

```
Metastability (chip timing) → StateDesync (shared software) →
UnsafeRecovery (control) → Collision → HumanInjury
```

So a purely digital timing hazard can, through the propagation axioms, reach a
physical-safety endpoint. The checker flags the leak the moment `StateDesync` is
dropped from a semiconductor analysis — a gap the old per-domain rule code could
not see.

## Tests

`tests/test_consistency_offline.py` — 11 offline tests (no LLM): ontology
integrity (every axiom reference resolves; no self-loops), engine determinism,
and per-axiom behaviour across both domains.

```bash
python3 -m unittest tests.test_consistency_offline -v
```

## Scope / limits (unchanged safety posture)

This layer verifies **internal consistency** of a safety model (does it
contradict its own axioms / drop a modelled chain / miss a core category). It
does **not** verify **external completeness** (did we find every real hazard) —
that remains a qualified-engineer responsibility. Outputs are draft artifacts,
not compliance certification.

## Integration with the ECRB brief (one gap list)

`consistency_check.py --gaps out.json` renders every violation as a
`schemas/review_gap.schema.json` object (the shared ReviewGap type, extended
with consistency gap types). The output is drop-in compatible with the ECRB gap
checker's `review_gaps.json`, so the two layers concatenate into a single brief.

```bash
python3 consistency_check.py --model examples/semiconductor_pmic/safety_model.json \
    --gaps examples/semiconductor_pmic/review_gaps.json
```

## Reasoning (`--reason`)

`--reason` turns on offline inference over the modelled axioms:

- **inherited `requires`** — a hazard inherits its `subclass_of` ancestors'
  required measures (e.g. `ESD_Damage` inherits `SM-EOS-DERATING` from `EOS`).
- **transitive propagation closure** — instead of only direct edges, the whole
  reachable causal frontier is flagged. A single chip-level `Metastability`
  hazard is shown to reach the physical endpoint:

  ```
  Metastability -> StateDesync -> UnsafeRecovery -> Collision -> HumanInjury
  ```

  That completeness is exactly what the flat taxonomy could never provide.

## OWL export

`ontology_to_owl.py` emits `ontology/hazard_ontology_v2.ttl` — standard OWL 2
(Turtle), loadable into Protege / owlready2+HermiT. `requires` and
`propagates_to` become existential `SubClassOf` restrictions; `propagatesTo` is a
`TransitiveProperty`, so an external DL reasoner reproduces the same closure the
native `--reason` computes. Incompatible measures are exported as
`owl:AllDisjointClasses`.

> Note: a full external reasoner (HermiT) is not bundled; the native `--reason`
> pass provides the equivalent closure/inheritance offline, and the `.ttl` is
> provided so the ontology can be reasoned over with standard OWL tooling.

## Next steps

- Feed the merged gap list into `ecrb/runner.py` so one command emits both.
- Add measure *effectiveness* weights to move the score beyond pass/fail.
- Import an external DL reasoner in CI to cross-check the native closure.
