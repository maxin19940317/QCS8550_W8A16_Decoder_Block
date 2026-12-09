"""Write synthetic fixed-route images for the service and simulator tests. usage: fixed_images.py DIRECTORY"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools" / d) for d in ("common", "dynamic", "fixed")]
sys.path.insert(0, str(ROOT / "tests"))
import prepare_fixed_inputs as fixed
from run_qnn_reference import CONTRACT
from fixed.unit.test_fixed_route import RunnableEvidence

contract = json.loads(CONTRACT.read_text())
images = fixed.build(RunnableEvidence(contract), contract)
for name in ("fixed_weights.bin", "fixed_c512.bin", "fixed_c4096.bin"):
    (Path(sys.argv[1]) / name).write_bytes(images[name])
