#!/usr/bin/env python3
import json
import sys


def validate(expected, actual_lines, serial_hash):
    if len(actual_lines) != 4:
        raise ValueError("device identity must contain soc, product, fingerprint and arch")
    soc, product, fingerprint, arch = actual_lines
    if soc != "QCS8550":
        raise ValueError("unexpected SoC model: " + soc)
    if (product, fingerprint, arch) != tuple(
        expected[key] for key in ("product", "fingerprint", "arch")
    ):
        raise ValueError("device product/fingerprint/architecture do not match acceptance identity")
    if serial_hash != expected["serial_sha256"]:
        raise ValueError("device serial hash does not match acceptance identity")


def main(argv):
    if len(argv) != 4:
        raise SystemExit("usage: verify_device_identity.py acceptance.json device.txt serial.sha256")
    with open(argv[1]) as f:
        expected = json.load(f)["device"]
    with open(argv[2]) as f:
        actual_lines = f.read().splitlines()
    with open(argv[3]) as f:
        serial_hash = f.read().strip()
    validate(expected, actual_lines, serial_hash)


if __name__ == "__main__":
    main(sys.argv)
