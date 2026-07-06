#!/usr/bin/env python3
"""Ontology-driven consistency checker for Synthetic Danger (#1 upgrade).

This is the compiler's *consistency layer*: it replaces hand-enumerated Python
gap rules with checks against axioms carried by the ontology itself
(hazard_ontology_v2.json). The same engine works for any domain
(physical_ai, semiconductor, ...) - adding a domain is DATA-ONLY.

Design invariants (inherited from gap_checker.py):
  - Deterministic. Same input -> same output. No LLM. Stdlib only.
  - Every violation has a stable id, an axiom type, a severity, and a
    recommended action (auditable, routable).

Axioms checked (semantics defined in the ontology meta):
  missing_required_measure  - present hazard's `requires` not in declared_measures
  unhandled_propagation     - present hazard `propagates_to` a target that is
                              neither present nor explicitly addressed
  mutex_violation           - two `incompatible_measures` both declared
  uncovered_core_category   - a domain core category has zero present hazards
  unknown_hazard_reference  - a declared hazard/measure is not in the ontology

Usage:
  python3 consistency_check.py --ontology ontology/hazard_ontology_v2.json \
      --model examples/semiconductor_pmic/safety_model.json [--out out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List


_SEV_RANK = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
_BLOCKING_SEVERITIES = {"Critical", "High"}


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _severity_to_gate(severity: str) -> str:
    return "Blocking" if severity in _BLOCKING_SEVERITIES else "Advisory"


# ── Reasoner primitives (offline inference over the modelled axioms) ───────────

def inherited_requires(hazards: Dict[str, Any], h: str) -> List[str]:
    """`requires` of h plus those inherited from all subclass_of ancestors.

    Mirrors what a DL reasoner derives from `Hazard subClassOf Parent` +
    `Parent subClassOf (requiresMeasure some M)`.
    """
    seen_cls: set = set()
    reqs: List[str] = []

    def walk(name: str) -> None:
        if name in seen_cls or name not in hazards:
            return
        seen_cls.add(name)
        for r in hazards[name].get("requires", []):
            if r not in reqs:
                reqs.append(r)
        for parent in hazards[name].get("subclass_of", []):
            walk(parent)

    walk(h)
    return reqs


def reachable_hazards(hazards: Dict[str, Any], present: set) -> Dict[str, List[str]]:
    """Transitive closure of `propagates_to` from the present set.

    Returns {reachable_hazard: shortest_path_from_a_present_hazard}. Excludes the
    present hazards themselves. This is the derived causal frontier a direct-edge
    check cannot see.
    """
    from collections import deque
    paths: Dict[str, List[str]] = {}
    dq = deque((h, [h]) for h in sorted(present))
    while dq:
        node, path = dq.popleft()
        for tgt in hazards.get(node, {}).get("propagates_to", []):
            if tgt not in paths and tgt not in present:
                paths[tgt] = path + [tgt]
                dq.append((tgt, path + [tgt]))
    return paths


def check(ontology: Dict[str, Any], model: Dict[str, Any],
          reason: bool = False) -> Dict[str, Any]:
    hazards: Dict[str, Any] = ontology.get("hazards", {})
    measures: Dict[str, Any] = ontology.get("safety_measures", {})
    domains: Dict[str, Any] = ontology.get("domains", {})
    incompatible: List[Dict[str, Any]] = ontology.get("incompatible_measures", [])

    system = model.get("system", {})
    present: List[str] = list(model.get("present_hazards", []))
    declared: List[str] = list(model.get("declared_measures", []))
    addressed = set(model.get("addressed_hazards", []))
    sys_domains: List[str] = list(system.get("domains", []))

    present_set = set(present)
    declared_set = set(declared)
    covered_or_addressed = present_set | addressed

    violations: List[Dict[str, Any]] = []

    def emit(axiom: str, severity_gate: str, subject: str, message: str, action: str,
             related: List[str]) -> None:
        violations.append({
            "axiom": axiom,
            "severity": severity_gate,
            "subject": subject,
            "message": message,
            "recommended_action": action,
            "related": sorted(related),
        })

    # ── Structural: unknown references (ontology integrity) ────────────────
    for h in sorted(present_set):
        if h not in hazards:
            emit("unknown_hazard_reference", "Blocking", h,
                 f"Declared hazard '{h}' is not defined in the ontology.",
                 f"Add '{h}' to hazard_ontology_v2.json or correct the safety model.",
                 [h])
    for m in sorted(declared_set):
        if m not in measures:
            emit("unknown_hazard_reference", "Advisory", m,
                 f"Declared measure '{m}' is not defined in the ontology.",
                 f"Add '{m}' to safety_measures or correct the safety model.",
                 [m])

    # ── Axiom: missing_required_measure ────────────────────────────────────
    # In --reason mode, `requires` is inherited from subclass_of ancestors.
    for h in sorted(present_set):
        spec = hazards.get(h)
        if not spec:
            continue
        req_list = inherited_requires(hazards, h) if reason else spec.get("requires", [])
        for req in req_list:
            if req not in declared_set:
                emit("missing_required_measure", _severity_to_gate(spec.get("severity", "Medium")),
                     h,
                     f"Hazard '{h}' ({spec.get('severity')}) requires measure "
                     f"'{req}' ({measures.get(req, {}).get('label', '?')}), which is not declared.",
                     f"Declare and implement '{req}', or justify its omission with a rationale.",
                     [h, req])

    # ── Axiom: (derived_)unhandled_propagation ─────────────────────────────
    if reason:
        # Completeness over the modelled axioms: flag the WHOLE reachable causal
        # frontier (multi-hop), not just direct edges.
        frontier = reachable_hazards(hazards, present_set)
        for tgt in sorted(frontier):
            if tgt in addressed:
                continue
            tgt_sev = hazards.get(tgt, {}).get("severity", "Medium")
            path = frontier[tgt]
            emit("derived_unhandled_propagation", _severity_to_gate(tgt_sev), tgt,
                 f"Reachable hazard '{tgt}' ({tgt_sev}) is derived via chain "
                 f"{' -> '.join(path)} but is neither identified nor addressed.",
                 f"Address the chain to '{tgt}', or add it to present/addressed hazards.",
                 path)
    else:
        for h in sorted(present_set):
            spec = hazards.get(h)
            if not spec:
                continue
            for tgt in spec.get("propagates_to", []):
                if tgt not in covered_or_addressed:
                    tgt_sev = hazards.get(tgt, {}).get("severity", "Medium")
                    emit("unhandled_propagation", _severity_to_gate(tgt_sev), h,
                         f"Hazard '{h}' propagates to '{tgt}' ({tgt_sev}), which is neither "
                         f"identified nor addressed. The causal chain is dropped.",
                         f"Add '{tgt}' to the analysis (present_hazards) or list it in "
                         f"addressed_hazards with its mitigation.",
                         [h, tgt])

    # ── Axiom: mutex_violation (incompatible measures) ─────────────────────
    for rule in incompatible:
        a, b = rule.get("pair", [None, None])
        if a in declared_set and b in declared_set:
            emit("mutex_violation", "Blocking", f"{a}+{b}",
                 f"Incompatible measures '{a}' and '{b}' are both declared. "
                 f"{rule.get('reason', '')}",
                 "Resolve the conflict or record an explicit engineering tradeoff justification.",
                 [a, b])

    # ── Axiom: uncovered_core_category ─────────────────────────────────────
    present_categories = {hazards.get(h, {}).get("category") for h in present_set}
    for dom in sys_domains:
        for cat in domains.get(dom, {}).get("core_categories", []):
            if cat not in present_categories:
                emit("uncovered_core_category", "Advisory", f"{dom}/{cat}",
                     f"Domain '{dom}' core category '{cat}' has zero identified hazards.",
                     f"Confirm '{cat}' is genuinely out of scope, or add its hazards.",
                     [dom, cat])

    # ── Deterministic ordering ─────────────────────────────────────────────
    _order = {"Blocking": 0, "Advisory": 1}
    violations.sort(key=lambda v: (_order[v["severity"]], v["axiom"], v["subject"], v["related"]))

    blocking = sum(1 for v in violations if v["severity"] == "Blocking")
    advisory = sum(1 for v in violations if v["severity"] == "Advisory")
    score = 100 - min(blocking * 20, 80) - min(advisory * 5, 20)
    verdict = ("HOLD - blocking consistency violations must be resolved"
               if blocking else "CONSISTENT - no blocking violations")

    return {
        "system": system,
        "ontology_version": ontology.get("version"),
        "counts": {
            "present_hazards": len(present_set),
            "declared_measures": len(declared_set),
            "violations": len(violations),
            "blocking": blocking,
            "advisory": advisory,
        },
        "completeness_score": score,
        "verdict": verdict,
        "violations": violations,
    }


# ── Integration: emit as ECRB-compatible ReviewGap[] ──────────────────────────

# Maps each consistency axiom to the shared ReviewGap taxonomy so the ECRB brief
# and the consistency layer can be concatenated into ONE gap list.
_AXIOM_TO_GAP_TYPE = {
    "missing_required_measure": ("MissingRequiredMeasure", "Safety"),
    "unhandled_propagation": ("UnhandledPropagation", "Safety"),
    "derived_unhandled_propagation": ("UnhandledPropagation", "Safety"),
    "mutex_violation": ("MutexViolation", "General"),
    "uncovered_core_category": ("UncoveredCoreCategory", "General"),
    "unknown_hazard_reference": ("UnknownOntologyReference", "General"),
}


def to_review_gaps(report: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Render the consistency report as schemas/review_gap.schema.json objects.

    The output is drop-in compatible with the ECRB gap checker's review_gaps.json,
    so both layers feed a single review brief.
    """
    gaps: List[Dict[str, Any]] = []
    for i, v in enumerate(report["violations"], 1):
        gap_type, impact_category = _AXIOM_TO_GAP_TYPE.get(
            v["axiom"], ("UncoveredImpactCategory", "General"))
        gaps.append({
            "gap_id": f"GAP-{i:03d}",
            "gap_type": gap_type,
            "impact_category": impact_category,
            "severity": v["severity"],
            "description": v["message"],
            "recommended_action": v["recommended_action"],
            "related_finding_ids": v["related"],
        })
    return gaps


def _print_summary(report: Dict[str, Any]) -> None:
    c = report["counts"]
    print("=" * 64)
    print(f"  Consistency check - {report['system'].get('name', '(unnamed)')}")
    print(f"  domains={report['system'].get('domains', [])}  ontology v{report['ontology_version']}")
    print("=" * 64)
    print(f"  present hazards: {c['present_hazards']}   declared measures: {c['declared_measures']}")
    print(f"  violations: {c['violations']}  (blocking={c['blocking']}, advisory={c['advisory']})")
    print(f"  completeness score: {report['completeness_score']}/100")
    print(f"  verdict: {report['verdict']}")
    print("-" * 64)
    for i, v in enumerate(report["violations"], 1):
        print(f"  [{v['severity']:8}] {v['axiom']}  <{v['subject']}>")
        print(f"             {v['message']}")
        print(f"             -> {v['recommended_action']}")
    if not report["violations"]:
        print("  (no violations)")
    print("=" * 64)


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ontology-driven consistency checker")
    ap.add_argument("--ontology", default="ontology/hazard_ontology_v2.json")
    ap.add_argument("--model", required=True, help="safety model JSON")
    ap.add_argument("--out", default=None, help="write full report JSON to this path")
    ap.add_argument("--gaps", default=None,
                    help="write ECRB-compatible review_gaps.json to this path")
    ap.add_argument("--reason", action="store_true",
                    help="enable inference: inherit requires via subclass_of and "
                         "flag the full transitive propagation closure")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    ontology = load_json(args.ontology)
    model = load_json(args.model)
    report = check(ontology, model, reason=args.reason)
    report["reasoning"] = bool(args.reason)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
    if args.gaps:
        with open(args.gaps, "w", encoding="utf-8") as fh:
            json.dump(to_review_gaps(report), fh, indent=2, ensure_ascii=False)
    if not args.quiet:
        _print_summary(report)

    # Non-zero exit if blocking, so it can gate a workflow (like a compiler).
    return 1 if report["counts"]["blocking"] else 0


if __name__ == "__main__":
    sys.exit(main())
