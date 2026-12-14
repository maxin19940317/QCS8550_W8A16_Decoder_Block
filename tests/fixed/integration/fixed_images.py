"""Write synthetic fixed-route images for the service and simulator tests. usage: fixed_images.py DIRECTORY"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools" / d) for d in ("common", "dynamic", "fixed")]
sys.path.insert(0, str(ROOT / "tests"))
import prepare_fixed_inputs as fixed
import prepare_fixed_t512 as fixed_t512
from run_qnn_reference import CONTRACT
from fixed.unit.test_fixed_route import RunnableEvidence

contract = json.loads(CONTRACT.read_text())
images = fixed.build(RunnableEvidence(contract), contract)
for name in ("fixed_weights.bin", "fixed_c512.bin", "fixed_c4096.bin"):
    (Path(sys.argv[1]) / name).write_bytes(images[name])

# A self-contained graph0+graph2 profile for transaction tests. Numeric exactness is covered by the
# manifest-bound Task 3-5 fixtures; this image exercises parsing, dispatch and commit boundaries.
decode = fixed.read_profile(images["fixed_c4096.bin"])
prefill = {name: (entry["scale"], entry["offset"])
           for name, entry in contract["activation_encodings"]["long_stateful"]["tensors"].items()}
g3 = json.loads((ROOT / "tests/fixed/source/fixed-t512-g3-contract.json").read_text())["encodings"]
for name in ("attention_scale", "mask_nfc"):
    prefill[name] = (g3[name]["scale"], g3[name]["offset"])
for name in ("k_out", "v_out", "k_kv8", "v_kv8"):
    prefill[name] = decode["encodings"][0, name]
rope = bytes(fixed_t512.ROPE_ROWS * fixed_t512.HEAD_DIM * 2)
t512 = fixed_t512.pack_combined_profile(decode, prefill, (rope, rope))
fixed_t512.validate_profile(t512)
(Path(sys.argv[1]) / "fixed_t512.bin").write_bytes(t512)
bad_t512 = bytearray(t512)
header = fixed.HEADER.unpack_from(bad_t512)
for index in range(header[5]):
    offset = fixed.HEADER.size + index * fixed.ENCODING.size
    _, _, _, graph = fixed.ENCODING.unpack_from(bad_t512, offset)
    if graph == fixed_t512.PREFILL_GRAPH:
        bad_t512[offset + 44:offset + 48] = (1).to_bytes(4, "little")
        break
(Path(sys.argv[1]) / "fixed_t512_graph1_and_2.bin").write_bytes(bad_t512)
