"""Print the registered endpoint checkpoint of a run: it20, or it40 when the positive-control decision
(<model_root>/dev/positive_<arm>.json, analysis/h200_gates.py positive) extended that arm.
usage: endpoint.py <model_root> <arm> <seed>"""
import json
from pathlib import Path
import sys

root, arm, seed = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
decision = root / "dev" / f"positive_{arm}.json"
it = json.loads(decision.read_text())["endpoint_iteration"] if decision.exists() else 20
path = root / "runs" / f"{arm}_s{seed}" / "checkpoints" / f"it{it:04d}"
if not path.exists():
    sys.exit(f"missing endpoint checkpoint {path}")
print(path)
