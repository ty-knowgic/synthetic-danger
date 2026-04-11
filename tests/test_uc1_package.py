import json
import os
import subprocess
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT_DIR / "tests" / "fixtures" / "uc1"


def _run_uc1(out_dir: Path) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT_DIR / "src")
    cmd = [
        sys.executable,
        "-m",
        "synthetic_danger.cli",
        "uc1",
        "--change-set",
        str(FIXTURE_DIR),
        "--out",
        str(out_dir),
        "--seed",
        "1234",
        "--format",
        "html",
    ]
    subprocess.run(cmd, check=True, env=env, cwd=str(ROOT_DIR))


def _read_yaml_lists(path: Path) -> dict:
    out = {"all_primitives": [], "allowed_primitives": [], "forbidden_primitives": []}
    section = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("all_primitives:"):
            section = "all_primitives"
            continue
        if line.startswith("allowed_primitives:"):
            section = "allowed_primitives"
            continue
        if line.startswith("forbidden_primitives:"):
            section = "forbidden_primitives"
            continue
        if line.startswith("- ") and section:
            out[section].append(line[2:].strip())
    return out


def test_uc1_package_determinism(tmp_path: Path) -> None:
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    _run_uc1(out1)
    _run_uc1(out2)

    # Required artifacts
    for out in [out1, out2]:
        assert (out / "primitives.yaml").exists()
        assert (out / "hazards_delta_summary.md").exists()
        assert (out / "report.html").exists()
        assert (out / "evidence.json").exists()

    # primitives.yaml schema + disjointness
    prim = _read_yaml_lists(out1 / "primitives.yaml")
    assert prim["all_primitives"]
    assert prim["allowed_primitives"]
    assert prim["forbidden_primitives"]
    assert set(prim["allowed_primitives"]).isdisjoint(set(prim["forbidden_primitives"]))
    assert set(prim["all_primitives"]) == set(prim["allowed_primitives"]) | set(prim["forbidden_primitives"])

    # hazards_delta_summary.md non-empty and deterministic
    h1 = (out1 / "hazards_delta_summary.md").read_text(encoding="utf-8")
    h2 = (out2 / "hazards_delta_summary.md").read_text(encoding="utf-8")
    assert h1.strip()
    assert h1 == h2

    # primitives.yaml deterministic
    p1 = (out1 / "primitives.yaml").read_text(encoding="utf-8")
    p2 = (out2 / "primitives.yaml").read_text(encoding="utf-8")
    assert p1 == p2

    # evidence.json keys and deterministic (ignore run_id)
    e1 = json.loads((out1 / "evidence.json").read_text(encoding="utf-8"))
    e2 = json.loads((out2 / "evidence.json").read_text(encoding="utf-8"))
    for e in (e1, e2):
        assert "run_id" in e
        assert "inputs" in e and "derived" in e
    e1.pop("run_id", None)
    e2.pop("run_id", None)
    assert e1 == e2
