#!/usr/bin/env python3
"""Export hazard_ontology_v2.json to OWL 2 (Turtle) - stdlib only, deterministic.

The result (ontology/hazard_ontology_v2.ttl) is standard OWL that loads into
Protege / owlready2+HermiT / any DL reasoner. Modelling:

  sd:Hazard, sd:SafetyMeasure               owl:Class
  <hazard>  rdfs:subClassOf sd:Hazard        (+ subclass_of parents)
  requires  -> SubClassOf (requiresMeasure some <Measure>)   existential restriction
  propagates_to -> SubClassOf (propagatesTo some <Target>)   existential restriction
  sd:propagatesTo is a TransitiveProperty, so a reasoner derives the causal
  closure that consistency_check.py --reason computes natively.

Usage:  python3 ontology_to_owl.py [--ontology PATH] [--out PATH]
"""

from __future__ import annotations

import argparse
import json

BASE = "https://knowgic.tech/synthetic-danger/ontology#"

HEADER = """@prefix owl:  <http://www.w3.org/2002/07/owl#> .
@prefix rdf:  <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd:  <http://www.w3.org/2001/XMLSchema#> .
@prefix sd:   <{base}> .

<{ont}> a owl:Ontology ;
    rdfs:comment "Synthetic Danger relational hazard ontology (auto-generated from hazard_ontology_v2.json)." .

sd:Hazard        a owl:Class .
sd:SafetyMeasure a owl:Class .
sd:requiresMeasure a owl:ObjectProperty ; rdfs:domain sd:Hazard ; rdfs:range sd:SafetyMeasure .
sd:propagatesTo    a owl:ObjectProperty , owl:TransitiveProperty ; rdfs:domain sd:Hazard ; rdfs:range sd:Hazard .
sd:severity        a owl:DatatypeProperty ; rdfs:domain sd:Hazard ; rdfs:range xsd:string .
sd:inDomain        a owl:AnnotationProperty .
""".format(base=BASE, ont=BASE.rstrip("#"))


def iri(name: str) -> str:
    return "sd:" + name.replace("-", "_")


def lit(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def export(ontology: dict) -> str:
    out = [HEADER]

    out.append("\n# ── Safety measures ──")
    for m in sorted(ontology["safety_measures"]):
        spec = ontology["safety_measures"][m]
        out.append(
            f"{iri(m)} a owl:Class ; rdfs:subClassOf sd:SafetyMeasure ; "
            f"rdfs:label {lit(spec.get('label', m))} ; sd:inDomain {lit(spec.get('domain', ''))} ."
        )

    out.append("\n# ── Hazards ──")
    for h in sorted(ontology["hazards"]):
        spec = ontology["hazards"][h]
        parts = ["sd:Hazard"]
        for parent in spec.get("subclass_of", []):
            parts.append(iri(parent))
        for req in spec.get("requires", []):
            parts.append(
                f"[ a owl:Restriction ; owl:onProperty sd:requiresMeasure ; "
                f"owl:someValuesFrom {iri(req)} ]"
            )
        for tgt in spec.get("propagates_to", []):
            parts.append(
                f"[ a owl:Restriction ; owl:onProperty sd:propagatesTo ; "
                f"owl:someValuesFrom {iri(tgt)} ]"
            )
        subclass_of = " ,\n        ".join(parts)
        out.append(
            f"{iri(h)} a owl:Class ;\n"
            f"    rdfs:subClassOf {subclass_of} ;\n"
            f"    rdfs:label {lit(spec.get('label', h))} ; "
            f"sd:severity {lit(spec.get('severity', 'Medium'))} ; "
            f"sd:inDomain {lit(spec.get('domain', ''))} ."
        )

    # Disjointness: the two incompatible measures cannot co-apply.
    out.append("\n# ── Incompatible measures (disjoint) ──")
    for rule in ontology.get("incompatible_measures", []):
        a, b = rule["pair"]
        out.append(f"[ a owl:AllDisjointClasses ; owl:members ( {iri(a)} {iri(b)} ) ] .")

    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ontology", default="ontology/hazard_ontology_v2.json")
    ap.add_argument("--out", default="ontology/hazard_ontology_v2.ttl")
    args = ap.parse_args()
    with open(args.ontology, "r", encoding="utf-8") as fh:
        ontology = json.load(fh)
    ttl = export(ontology)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(ttl)
    n_cls = ttl.count("a owl:Class")
    print(f"[owl] wrote {args.out}  ({n_cls} classes, "
          f"{len(ontology['hazards'])} hazards, {len(ontology['safety_measures'])} measures)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
