"""Offline tests for the ontology-driven consistency checker (#1 upgrade).

No LLM, no network, stdlib only. Run:
    python3 -m unittest tests/test_consistency_offline.py -v
"""

import json
import os
import unittest

# Make the repo root importable so `import consistency_check` works from anywhere.
import sys
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import consistency_check as cc  # noqa: E402

_ONTOLOGY_PATH = os.path.join(_ROOT, "ontology", "hazard_ontology_v2.json")


def _load(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


class TestOntologyIntegrity(unittest.TestCase):
    """The ontology is now a theory - it must be internally well-formed."""

    @classmethod
    def setUpClass(cls):
        cls.o = _load(_ONTOLOGY_PATH)

    def test_requires_reference_known_measures(self):
        measures = set(self.o["safety_measures"])
        for name, spec in self.o["hazards"].items():
            for req in spec.get("requires", []):
                self.assertIn(req, measures, f"{name} requires unknown measure {req}")

    def test_propagation_targets_are_known_hazards(self):
        hazards = set(self.o["hazards"])
        for name, spec in self.o["hazards"].items():
            for tgt in spec.get("propagates_to", []):
                self.assertIn(tgt, hazards, f"{name} propagates to unknown hazard {tgt}")

    def test_hazard_category_in_taxonomy(self):
        cats = set(self.o["categories"])
        for name, spec in self.o["hazards"].items():
            self.assertIn(spec["category"], cats, f"{name} has unknown category {spec['category']}")

    def test_domain_core_categories_exist(self):
        cats = set(self.o["categories"])
        for dom, spec in self.o["domains"].items():
            for cat in spec.get("core_categories", []):
                self.assertIn(cat, cats, f"domain {dom} core category {cat} missing")

    def test_no_propagation_self_loop(self):
        for name, spec in self.o["hazards"].items():
            self.assertNotIn(name, spec.get("propagates_to", []), f"{name} propagates to itself")

    def test_every_hazard_listed_in_its_category(self):
        for name, spec in self.o["hazards"].items():
            cat = spec["category"]
            self.assertIn(name, self.o["categories"][cat],
                          f"{name} not listed under its category {cat}")

    def test_every_subtype_has_axiom_entity(self):
        hazards = set(self.o["hazards"])
        for cat, subtypes in self.o["categories"].items():
            for st in subtypes:
                self.assertIn(st, hazards, f"taxonomy subtype {cat}/{st} has no hazard entity")

    def test_subclass_parents_known(self):
        hazards = set(self.o["hazards"])
        for name, spec in self.o["hazards"].items():
            for parent in spec.get("subclass_of", []):
                self.assertIn(parent, hazards, f"{name} subclass_of unknown {parent}")

    def test_measures_referenced_at_least_once(self):
        used = set()
        for spec in self.o["hazards"].values():
            used.update(spec.get("requires", []))
        for rule in self.o.get("incompatible_measures", []):
            used.update(rule.get("pair", []))
        unused = set(self.o["safety_measures"]) - used
        self.assertEqual(unused, set(), f"safety measures defined but never referenced: {sorted(unused)}")


class TestConsistencyEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.o = _load(_ONTOLOGY_PATH)

    def test_determinism(self):
        model = _load(os.path.join(_ROOT, "examples", "semiconductor_pmic", "safety_model.json"))
        r1 = cc.check(self.o, model)
        r2 = cc.check(self.o, model)
        self.assertEqual(json.dumps(r1, sort_keys=True), json.dumps(r2, sort_keys=True))

    def test_clean_model_has_no_blocking(self):
        # ESD_Damage needs SM-ESD-PROT; its propagation target GateOxideBreakdown
        # is explicitly addressed. Fully satisfied -> zero blocking.
        model = {
            "system": {"name": "clean", "domains": []},
            "present_hazards": ["ESD_Damage"],
            "declared_measures": ["SM-ESD-PROT"],
            "addressed_hazards": ["GateOxideBreakdown"],
        }
        r = cc.check(self.o, model)
        self.assertEqual(r["counts"]["blocking"], 0, r["violations"])

    def test_missing_required_measure_is_blocking(self):
        model = {
            "system": {"name": "x", "domains": []},
            "present_hazards": ["LatchUp"],       # requires guard ring + power seq
            "declared_measures": ["SM-GUARD-RING"],
            "addressed_hazards": ["ThermalRunaway"],
        }
        r = cc.check(self.o, model)
        axioms = {v["axiom"] for v in r["violations"]}
        self.assertIn("missing_required_measure", axioms)
        self.assertTrue(any("SM-POWER-SEQ" in v["related"] for v in r["violations"]))

    def test_mutex_violation_detected(self):
        model = {
            "system": {"name": "x", "domains": []},
            "present_hazards": [],
            "declared_measures": ["SM-ESD-PROT", "SM-HS-IO-LOWCAP"],
            "addressed_hazards": [],
        }
        r = cc.check(self.o, model)
        self.assertTrue(any(v["axiom"] == "mutex_violation" for v in r["violations"]))

    def test_cross_domain_propagation_leak(self):
        # A chip-level timing hazard whose downstream (shared software) hazard is
        # not carried into the analysis must be flagged.
        model = {
            "system": {"name": "x", "domains": ["semiconductor"]},
            "present_hazards": ["Metastability"],
            "declared_measures": ["SM-CDC-SYNC"],
            "addressed_hazards": [],
        }
        r = cc.check(self.o, model)
        self.assertTrue(any(
            v["axiom"] == "unhandled_propagation" and "StateDesync" in v["related"]
            for v in r["violations"]
        ))

    def test_same_engine_serves_physical_ai(self):
        model = _load(os.path.join(_ROOT, "examples", "robot_pickplace", "safety_model.json"))
        r = cc.check(self.o, model)  # identical function, different domain
        self.assertGreater(r["counts"]["violations"], 0)
        self.assertTrue(any(v["subject"] == "Collision" for v in r["violations"]))


class TestReviewGapEmission(unittest.TestCase):
    """Consistency violations must render as schema-valid ReviewGap objects so
    they concatenate with the ECRB gap list into one brief."""

    @classmethod
    def setUpClass(cls):
        import re
        cls.re = re
        cls.o = _load(_ONTOLOGY_PATH)
        cls.schema = _load(os.path.join(_ROOT, "schemas", "review_gap.schema.json"))
        model = _load(os.path.join(_ROOT, "examples", "semiconductor_pmic", "safety_model.json"))
        cls.gaps = cc.to_review_gaps(cc.check(cls.o, model))

    def test_nonempty(self):
        self.assertGreater(len(self.gaps), 0)

    def test_conforms_to_review_gap_schema(self):
        props = self.schema["properties"]
        required = self.schema["required"]
        gap_type_enum = set(props["gap_type"]["enum"])
        severity_enum = set(props["severity"]["enum"])
        impact_enum = set(props["impact_category"]["enum"])
        id_pat = props["gap_id"]["pattern"]
        for g in self.gaps:
            for key in required:
                self.assertIn(key, g, f"missing required key {key}")
            self.assertRegex(g["gap_id"], id_pat)
            self.assertIn(g["gap_type"], gap_type_enum, g["gap_type"])
            self.assertIn(g["severity"], severity_enum)
            self.assertIn(g["impact_category"], impact_enum)
            self.assertGreaterEqual(len(g["description"]), props["description"]["minLength"])
            self.assertGreaterEqual(len(g["recommended_action"]), props["recommended_action"]["minLength"])
            # no unexpected keys (schema is additionalProperties:false)
            for key in g:
                self.assertIn(key, props, f"unexpected key {key}")

    def test_gap_ids_unique_and_sequential(self):
        ids = [g["gap_id"] for g in self.gaps]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(ids[0], "GAP-001")


class TestReasoner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.o = _load(_ONTOLOGY_PATH)

    def test_inherited_requires_from_subclass(self):
        reqs = cc.inherited_requires(self.o["hazards"], "ESD_Damage")
        self.assertIn("SM-ESD-PROT", reqs)            # own
        self.assertIn("SM-EOS-DERATING", reqs)        # inherited from EOS parent

    def test_reason_flags_inherited_missing_measure(self):
        model = {
            "system": {"name": "x", "domains": []},
            "present_hazards": ["ESD_Damage"],
            "declared_measures": ["SM-ESD-PROT"],       # missing the inherited EOS measure
            "addressed_hazards": ["GateOxideBreakdown"],
        }
        plain = cc.check(self.o, model, reason=False)
        reasoned = cc.check(self.o, model, reason=True)
        self.assertNotIn("SM-EOS-DERATING",
                         {r for v in plain["violations"] for r in v["related"]})
        self.assertIn("SM-EOS-DERATING",
                      {r for v in reasoned["violations"] for r in v["related"]})

    def test_transitive_closure_reaches_human_injury(self):
        # A pure chip-timing hazard must, by closure, reach the physical endpoint.
        reach = cc.reachable_hazards(self.o["hazards"], {"Metastability"})
        self.assertIn("StateDesync", reach)
        self.assertIn("HumanInjury", reach)
        # path is Metastability -> ... -> HumanInjury
        self.assertEqual(reach["HumanInjury"][0], "Metastability")
        self.assertEqual(reach["HumanInjury"][-1], "HumanInjury")

    def test_reason_mode_reports_full_frontier(self):
        model = {
            "system": {"name": "x", "domains": []},
            "present_hazards": ["Metastability"],
            "declared_measures": ["SM-CDC-SYNC"],
            "addressed_hazards": [],
        }
        r = cc.check(self.o, model, reason=True)
        subjects = {v["subject"] for v in r["violations"] if v["axiom"] == "derived_unhandled_propagation"}
        self.assertIn("HumanInjury", subjects)


class TestOwlExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import importlib.util
        path = os.path.join(_ROOT, "ontology_to_owl.py")
        spec = importlib.util.spec_from_file_location("ontology_to_owl", path)
        cls.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.mod)
        cls.ttl = cls.mod.export(_load(_ONTOLOGY_PATH))

    def test_has_ontology_and_transitive_property(self):
        self.assertIn("owl:Ontology", self.ttl)
        self.assertIn("owl:TransitiveProperty", self.ttl)

    def test_hazard_and_restriction_present(self):
        self.assertIn("sd:Collision", self.ttl)
        self.assertIn("owl:someValuesFrom sd:HumanInjury", self.ttl)
        self.assertIn("owl:onProperty sd:requiresMeasure", self.ttl)

    def test_disjoint_incompatible_measures(self):
        self.assertIn("owl:AllDisjointClasses", self.ttl)


if __name__ == "__main__":
    unittest.main(verbosity=2)
