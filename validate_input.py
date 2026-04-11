import os
import sys
import json
import argparse
from typing import Any, Dict, List, Tuple

from dotenv import load_dotenv

try:
    import yaml  # type: ignore
except Exception:
    yaml = None  # type: ignore

try:
    from jsonschema import Draft202012Validator  # type: ignore
except Exception:
    Draft202012Validator = None  # type: ignore


DEFAULT_YAML_PATH = "templates/system_input.yaml"

# Resolve schema path relative to this file so it works regardless of cwd
_HERE = os.path.dirname(os.path.abspath(__file__))
_SCHEMA_PATH = os.path.join(_HERE, "schemas", "system_input.schema.json")


def read_yaml(path: str) -> Any:
    if yaml is None:
        raise RuntimeError(
            "PyYAML is not installed. Install with: pip install pyyaml\n"
            "(YAML can be .yaml or .yml)"
        )
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def is_nonempty_str(x: Any) -> bool:
    return isinstance(x, str) and x.strip() != ""


def _load_schema() -> Dict[str, Any]:
    with open(_SCHEMA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _schema_errors(doc: Any) -> List[str]:
    """Run JSON Schema structural validation. Returns error strings."""
    if Draft202012Validator is None:
        return [
            "jsonschema is not installed; schema validation skipped. "
            "Install with: pip install jsonschema"
        ]
    try:
        schema = _load_schema()
    except (OSError, json.JSONDecodeError) as exc:
        return [f"Could not load system input schema ({_SCHEMA_PATH}): {exc}"]

    validator = Draft202012Validator(schema)
    errors = []
    for error in sorted(validator.iter_errors(doc), key=lambda e: list(e.path)):
        path = ".".join(str(p) for p in error.path) if error.path else "(root)"
        errors.append(f"{path}: {error.message}")
    return errors


def validate_system_input(doc: Any) -> Tuple[List[str], List[str]]:
    """
    Validate a parsed YAML system-input document.

    Returns: (errors, warnings)
      errors   — block execution
      warnings — advisory, allow execution
    """
    errors: List[str] = []
    warnings: List[str] = []

    # Guard: schema validator expects a dict; bail early with a clear message.
    if not isinstance(doc, dict):
        return ["YAML root must be a mapping/dict (key-value object)."], []

    # ------------------------------------------------------------------
    # 1. JSON Schema — structural validation (types, required fields,
    #    minLength, minItems).  This replaces the manual type/required
    #    checks that were previously scattered through this function.
    # ------------------------------------------------------------------
    errors.extend(_schema_errors(doc))

    # ------------------------------------------------------------------
    # 2. Semantic checks — value-level rules that JSON Schema cannot
    #    easily express.  Use .get() defensively in case schema already
    #    flagged a structural problem above.
    # ------------------------------------------------------------------

    # system_overview.operating_mode whitelist
    ov = doc.get("system_overview") or {}
    if isinstance(ov, dict):
        operating_mode = ov.get("operating_mode")
        if is_nonempty_str(operating_mode):
            allowed_modes = {"manual", "semi-auto", "auto", "autonomous"}
            if operating_mode.strip().lower() not in allowed_modes:
                warnings.append(
                    f"system_overview.operating_mode='{operating_mode}' is not in recommended set "
                    f"{sorted(allowed_modes)}. (This is a warning, not an error.)"
                )

    # components: recommended keys and non-string value types
    comps = doc.get("components") or {}
    if isinstance(comps, dict):
        recommended = ["robot", "end_effector", "perception", "control"]
        missing = [k for k in recommended if not is_nonempty_str(comps.get(k))]
        if missing:
            warnings.append(
                f"components is missing recommended keys or values: {missing} (warning)."
            )
        for k, v in comps.items():
            if isinstance(v, (dict, list)):
                warnings.append(
                    f"components.{k} is {type(v).__name__}; currently best as a string (warning)."
                )

    # tasks: duplicates and forbidden placeholder values
    tasks = doc.get("tasks") or []
    if isinstance(tasks, list):
        normalized = [t.strip() for t in tasks if is_nonempty_str(t)]
        if len(set(normalized)) != len(normalized):
            warnings.append(
                "tasks contains duplicates (warning). Consider de-duplicating for stability."
            )
        forbidden = {"any", "n/a", "na", "unknown", ""}
        placeholders = [t for t in normalized if t.lower() in forbidden]
        if placeholders:
            errors.append(f"tasks contains forbidden placeholder(s): {placeholders}")

    # environment: advisory if absent
    if doc.get("environment") is None:
        warnings.append("environment is not provided (warning).")

    # assumptions: advisory if absent
    if doc.get("assumptions") is None:
        warnings.append("assumptions not provided (warning).")

    # Unknown top-level keys — likely typos
    known_top = {"system_overview", "components", "tasks", "environment", "assumptions"}
    extra = [k for k in doc if k not in known_top]
    if extra:
        warnings.append(
            f"Unknown top-level keys present: {extra} (warning). Possible typos?"
        )

    return errors, warnings


def main():
    load_dotenv()

    ap = argparse.ArgumentParser(description="Validate YAML system input for synthetic-danger")
    ap.add_argument("--yaml", default=os.getenv("SYSTEM_YAML_PATH", DEFAULT_YAML_PATH))
    args = ap.parse_args()

    path = args.yaml
    abs_path = os.path.abspath(path)

    if not os.path.exists(abs_path):
        print(f"[err] YAML not found: {abs_path}")
        sys.exit(2)

    doc = read_yaml(abs_path)
    errors, warnings = validate_system_input(doc)

    print("=== VALIDATE INPUT ===")
    print(f"yaml: {abs_path}")

    if warnings:
        print("\n[warn] warnings:")
        for w in warnings:
            print(f"  - {w}")

    if errors:
        print("\n[err] errors:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)

    print("\n[ok] input is valid.")
    sys.exit(0)


if __name__ == "__main__":
    main()
