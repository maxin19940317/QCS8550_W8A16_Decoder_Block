import unittest

from verify_device_identity import validate


EXPECTED = {
    "product": "kalama",
    "fingerprint": "qti/kalama/kalama:13/TKQ1.231222.001/328:userdebug/test-keys",
    "arch": "aarch64",
    "serial_sha256": "serial-hash",
}
IDENTITY = [
    "QCS8550",
    EXPECTED["product"],
    EXPECTED["fingerprint"],
    EXPECTED["arch"],
]


class DeviceIdentityTest(unittest.TestCase):
    def test_accepts_bound_device_identity(self):
        validate(EXPECTED, IDENTITY, EXPECTED["serial_sha256"])

    def test_rejects_soc_mismatch(self):
        actual = list(IDENTITY)
        actual[0] = "OTHER_SOC"
        with self.assertRaisesRegex(ValueError, "SoC"):
            validate(EXPECTED, actual, EXPECTED["serial_sha256"])

    def test_rejects_product_fingerprint_or_arch_mismatch(self):
        for index in (1, 2, 3):
            actual = list(IDENTITY)
            actual[index] = "unexpected"
            with self.subTest(field=index), self.assertRaisesRegex(ValueError, "product/fingerprint"):
                validate(EXPECTED, actual, EXPECTED["serial_sha256"])

    def test_rejects_serial_mismatch(self):
        with self.assertRaisesRegex(ValueError, "serial hash"):
            validate(EXPECTED, IDENTITY, "wrong-hash")

    def test_rejects_incomplete_identity(self):
        with self.assertRaisesRegex(ValueError, "must contain"):
            validate(EXPECTED, IDENTITY[:3], EXPECTED["serial_sha256"])


if __name__ == "__main__":
    unittest.main()
