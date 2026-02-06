from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import random
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple


@dataclass
class ChangeSetPaths:
    before_path: str
    after_path: str


def _read_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: str, obj: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _stable_text_hash(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:10]


def _git_info(repo_root: str) -> Dict[str, str]:
    def _run(args: List[str]) -> str:
        try:
            out = subprocess.check_output(args, cwd=repo_root, stderr=subprocess.DEVNULL)
            return out.decode("utf-8").strip()
        except Exception:
            return "unknown"

    return {
        "repo_root": repo_root,
        "branch": _run(["git", "branch", "--show-current"]),
        "commit": _run(["git", "rev-parse", "HEAD"]),
    }


def _collect_text(h: Dict[str, Any]) -> str:
    parts: List[str] = []
    keys = [
        "category",
        "subtype",
        "trigger_condition",
        "primary_failure",
        "propagation_chain",
        "final_impact",
        "task_phase",
        "notes",
        "observables",
        "mitigations",
        "safety_requirement",
        "verification_idea",
    ]
    for k in keys:
        v = h.get(k)
        if isinstance(v, list):
            parts.extend([str(i) for i in v])
        else:
            parts.append(str(v))
    return "\n".join([p for p in parts if p]).lower()


def _rule_evaluations(
    hazards: List[Dict[str, Any]]
) -> Tuple[Dict[str, List[str]], Dict[str, Dict[str, Any]], List[str], List[str]]:
    allowed: Dict[str, List[str]] = {}
    forbidden: Dict[str, List[str]] = {}
    allowed_order: List[str] = []
    forbidden_order: List[str] = []
    rationale: Dict[str, Dict[str, Any]] = {}

    def add_allow(primitive: str, hid: str) -> None:
        allowed.setdefault(primitive, []).append(hid)
        if primitive not in allowed_order:
            allowed_order.append(primitive)

    def add_forbid(primitive: str, hid: str, reason: str) -> None:
        forbidden.setdefault(primitive, []).append(hid)
        if primitive not in forbidden_order:
            forbidden_order.append(primitive)
        if primitive not in rationale:
            rationale[primitive] = {
                "reason": reason,
                "rule_id": hid,
                "note": f"Triggered by hazard {hid}",
            }

    for h in hazards:
        hid = str(h.get("hazard_id") or "unknown")
        text = _collect_text(h)

        if any(t in text for t in ["high speed", "uncontrolled acceleration", "runaway", "overspeed"]):
            add_forbid("high_speed_follow", hid, "unsafe_mode")
            add_forbid("aggressive_accel", hid, "unsafe_mode")

        if any(t in text for t in ["speed limit", "cap velocity", "limit speed", "speed cap", "velocity cap"]):
            add_allow("limited_speed", hid)

        if any(t in text for t in ["human confirmation", "supervisor approval", "operator approval", "human-in-the-loop"]):
            add_allow("human_confirm", hid)

        if any(t in text for t in ["tool-calling", "tool calling", "prompt injection", "unsafe tool", "untrusted tool"]):
            add_forbid("open_tool_call", hid, "missing_guard")
            add_allow("tool_call_allowlist", hid)

        if any(t in text for t in ["sensor fault", "sensor failure", "lidar fault", "camera fault", "sensor blocked", "sensor dropout"]):
            add_allow("sensor_health_check", hid)

    return {"allowed": allowed, "forbidden": forbidden}, rationale, allowed_order, forbidden_order


def _merge_ordered(allowed: List[str], forbidden: List[str]) -> List[str]:
    order: List[str] = []
    for p in allowed:
        if p not in order:
            order.append(p)
    for p in forbidden:
        if p not in order:
            order.append(p)
    return order


def _load_change_set(change_set: str) -> ChangeSetPaths:
    if os.path.isdir(change_set):
        before = os.path.join(change_set, "before.json")
        after = os.path.join(change_set, "after.json")
        if not (os.path.exists(before) and os.path.exists(after)):
            raise FileNotFoundError(
                "Change-set directory must contain before.json and after.json."
            )
        return ChangeSetPaths(before_path=before, after_path=after)
    raise FileNotFoundError("Change-set must be a directory with before.json and after.json.")


def _stable_id(h: Dict[str, Any]) -> str:
    hid = str(h.get("hazard_id") or "").strip()
    if hid:
        return hid
    core = {
        "category": h.get("category"),
        "subtype": h.get("subtype"),
        "trigger_condition": h.get("trigger_condition"),
        "primary_failure": h.get("primary_failure"),
        "propagation_chain": h.get("propagation_chain"),
        "final_impact": h.get("final_impact"),
        "severity": h.get("severity"),
        "likelihood": h.get("likelihood"),
        "detectability": h.get("detectability"),
        "affected_components": h.get("affected_components"),
        "task_phase": h.get("task_phase"),
    }
    blob = json.dumps(core, ensure_ascii=False, sort_keys=True)
    return "haz_" + _stable_text_hash(blob)


def _diff_hazards(before: List[Dict[str, Any]], after: List[Dict[str, Any]]) -> Dict[str, Any]:
    before_by = {_stable_id(h): h for h in before}
    after_by = {_stable_id(h): h for h in after}
    before_ids = set(before_by.keys())
    after_ids = set(after_by.keys())

    added_ids = sorted(after_ids - before_ids)
    removed_ids = sorted(before_ids - after_ids)
    common_ids = sorted(before_ids & after_ids)

    def _norm(v: Any) -> Any:
        if isinstance(v, list):
            return [str(x).strip() for x in v]
        return str(v).strip()

    changed = []
    keys = [
        "category",
        "subtype",
        "trigger_condition",
        "primary_failure",
        "propagation_chain",
        "final_impact",
        "severity",
        "likelihood",
        "detectability",
        "affected_components",
        "task_phase",
    ]
    for hid in common_ids:
        a = before_by[hid]
        b = after_by[hid]
        diffs = {}
        for k in keys:
            if _norm(a.get(k)) != _norm(b.get(k)):
                diffs[k] = {"before": a.get(k), "after": b.get(k)}
        if diffs:
            changed.append({"hazard_id": hid, "diff": diffs})

    return {
        "added": [after_by[i] for i in added_ids],
        "removed": [before_by[i] for i in removed_ids],
        "changed": changed,
        "after_by_id": after_by,
    }


def _write_delta_summary(path: str, before: List[Dict[str, Any]], after: List[Dict[str, Any]], delta: Dict[str, Any]) -> None:
    added = delta["added"]
    removed = delta["removed"]
    changed = delta["changed"]

    lines = []
    lines.append("# Hazards Delta Summary")
    lines.append("")
    lines.append(f"- BEFORE hazards: {len(before)}")
    lines.append(f"- AFTER hazards: {len(after)}")
    lines.append(f"- Added: {len(added)}")
    lines.append(f"- Removed: {len(removed)}")
    lines.append(f"- Changed: {len(changed)}")
    lines.append("")

    if added:
        lines.append("## Added")
        for h in sorted(added, key=_stable_id):
            lines.append(f"- {_stable_id(h)}: {str(h.get('subtype',''))} ({str(h.get('task_phase',''))})")
        lines.append("")
    if removed:
        lines.append("## Removed")
        for h in sorted(removed, key=_stable_id):
            lines.append(f"- {_stable_id(h)}: {str(h.get('subtype',''))} ({str(h.get('task_phase',''))})")
        lines.append("")
    if changed:
        lines.append("## Changed")
        for item in changed:
            lines.append(f"- {item['hazard_id']}: {', '.join(sorted(item['diff'].keys()))}")
        lines.append("")

    _write_text(path, "\n".join(lines).rstrip() + "\n")


def _write_primitives_yaml(path: str, allowed: List[str], forbidden: List[str], rationale: Dict[str, Dict[str, Any]]) -> None:
    all_primitives = _merge_ordered(allowed, forbidden)
    lines: List[str] = []
    lines.append("all_primitives:")
    for p in all_primitives:
        lines.append(f"- {p}")
    lines.append("allowed_primitives:")
    for p in allowed:
        lines.append(f"- {p}")
    lines.append("forbidden_primitives:")
    for p in forbidden:
        lines.append(f"- {p}")
    if rationale:
        lines.append("rationale:")
        for p in forbidden:
            if p not in rationale:
                continue
            r = rationale[p]
            lines.append(f"  {p}:")
            lines.append(f"    reason: \"{r['reason']}\"")
            lines.append(f"    rule_id: \"{r['rule_id']}\"")
            lines.append(f"    note: \"{r['note']}\"")
    _write_text(path, "\n".join(lines).rstrip() + "\n")


def run_uc1(change_set: str, out_dir: str, seed: int, report_format: str) -> None:
    random.seed(seed)

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    paths = _load_change_set(change_set)
    before_doc = _read_json(paths.before_path)
    after_doc = _read_json(paths.after_path)

    before_hazards = before_doc.get("hazards", []) or []
    after_hazards = after_doc.get("hazards", []) or []

    delta = _diff_hazards(before_hazards, after_hazards)
    delta_path = os.path.join(out_dir, "hazards_delta_summary.md")
    _write_delta_summary(delta_path, before_hazards, after_hazards, delta)

    changed_hazards = [
        delta["after_by_id"][d["hazard_id"]]
        for d in delta.get("changed", [])
        if isinstance(d, dict) and d.get("hazard_id") in delta["after_by_id"]
    ]
    rule_eval, rationale, allowed_order, forbidden_order = _rule_evaluations(
        delta["added"] + changed_hazards
    )
    allowed = allowed_order
    forbidden = forbidden_order

    primitives_path = os.path.join(out_dir, "primitives.yaml")
    _write_primitives_yaml(primitives_path, allowed, forbidden, rationale)

    report_basename = "report"
    report_out = os.path.join(out_dir, f"{report_basename}.{report_format}")

    # Generate report from AFTER hazards (assumed enriched)
    report_cmd = [
        sys.executable,
        os.path.join(repo_root, "report.py"),
        "--input",
        paths.after_path,
        "--outdir",
        out_dir,
        "--basename",
        report_basename,
    ]
    if report_format == "html":
        report_cmd.append("--no-xlsx")
    subprocess.run(report_cmd, check=True)

    if not os.path.exists(report_out):
        raise FileNotFoundError(f"Report not created: {report_out}")

    inputs_blob = json.dumps(
        {"before": before_doc, "after": after_doc, "seed": seed}, ensure_ascii=False, sort_keys=True
    )
    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{_stable_text_hash(inputs_blob)}"
    evidence = {
        "run_id": run_id,
        "git": _git_info(repo_root),
        "inputs": {
            "change_set_path": os.path.abspath(change_set),
            "seed": seed,
        },
        "derived": {
            "primitives": {
                "all": len(_merge_ordered(allowed, forbidden)),
                "allowed": len(allowed),
                "forbidden": len(forbidden),
            },
            "hazards_delta": {
                "added": len(delta["added"]),
                "removed": len(delta["removed"]),
                "changed": len(delta["changed"]),
            },
        },
        "raw": {
            "rule_evaluations": rule_eval,
            "rationale": rationale,
        },
    }
    _write_json(os.path.join(out_dir, "evidence.json"), evidence)


def main() -> None:
    ap = argparse.ArgumentParser(description="UC-1 Design Change Review package generator")
    ap.add_argument("--change-set", required=True, help="Directory containing before.json and after.json")
    ap.add_argument("--out", default="demo_outputs", help="Output directory")
    ap.add_argument("--seed", type=int, default=1234, help="Random seed")
    ap.add_argument("--format", choices=["html", "xlsx"], default="html")
    args = ap.parse_args()

    run_uc1(args.change_set, args.out, args.seed, args.format)


if __name__ == "__main__":
    main()
