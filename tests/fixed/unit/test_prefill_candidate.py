import math
import unittest

try:
    import numpy as np
except ModuleNotFoundError as error:
    if error.name != "numpy":
        raise
    np = None

if np is not None:
    from run_qnn_prefill_candidate import CAPACITY, DIM, HEADS, HIDDEN, ROWS, htp_product, mix_add, reference


@unittest.skipIf(np is None, "offline prefill reference requires NumPy")
class PrefillReferenceTest(unittest.TestCase):
    def test_product_recovers_integer_blocks_and_offsets_per_row(self):
        input_channels = np.array([[0, 256, 65535], [255, 257, 12345]], np.uint16)
        weights = np.array([[-127, 1], [9, -63], [-11, 112]], np.float64)
        input_enc, output_enc = (0.01, -1234), (0.02, -2048)
        scales = np.array([0.05, 0.125])
        expected = []
        for row in input_channels.tolist():
            result = []
            for column, scale in zip(weights.astype(int).T.tolist(), scales):
                dot = sum(a * b for a, b in zip(row, column))
                blocks = dot // 256 + (input_enc[1] * sum(column) + 127) // 256
                grid = math.floor(blocks * 256 * (scale * input_enc[0] / output_enc[0]) * 256 + 0.5)
                result.append(math.floor(grid / 256 + 0.5) - output_enc[1])
            expected.append(result)
        np.testing.assert_array_equal(htp_product(input_channels, input_enc, weights, scales, output_enc), expected)

    def test_add_broadcast_preserves_half_up_correction(self):
        x = np.array([[5, 4], [1, 2]], dtype=np.uint16)
        bias = np.array([1, 2], dtype=np.uint16)
        np.testing.assert_array_equal(mix_add(x, (0.5, -3), bias, (1.0, -2), (1.0, -4)), [[4, 5], [2, 4]])

    def test_causal_batch_and_next_consume_the_same_unsigned_kv(self):
        probe = self
        keys = np.arange(ROWS * HEADS * DIM, dtype=np.uint16).reshape(ROWS, HEADS, DIM)
        values = np.uint16(65535) - keys

        class Prefill:
            def run(self, feed):
                np.testing.assert_array_equal(feed["mask"][0], np.triu(np.full((ROWS, ROWS), -100.0), 1))
                return {"k_out": keys, "v_out": values}

            def enc(self, name):
                return (0.5, -9) if name == "k_out" else (0.25, -71)

        class Decode:
            tensors = {"past_k": {"dims": [HEADS, DIM, CAPACITY]}, "past_v": {"dims": [HEADS, CAPACITY, DIM]},
                       "mask": {"dims": [1, CAPACITY + 1, 1]}}

            def enc(self, name):
                return (0.5, -9) if name == "past_k" else (0.25, -71)

            def run(self, feed, encoded):
                probe.assertEqual(set(encoded), {"past_k", "past_v"})
                np.testing.assert_array_equal(feed["past_k"][:, :, :ROWS].transpose(2, 0, 1), keys)
                np.testing.assert_array_equal(feed["past_v"][:, :ROWS, :].transpose(1, 0, 2), values)
                probe.assertTrue(np.all(feed["past_k"][:, :, ROWS:] == 9) and np.all(feed["past_v"][:, ROWS:, :] == 71))
                mask = feed["mask"].ravel()
                probe.assertTrue(np.all(mask[:ROWS] == 0) and np.all(mask[ROWS:CAPACITY] == -100) and mask[CAPACITY] == 0)
                return {"hidden_out": np.zeros((1, HIDDEN), dtype=np.uint16)}

        _, after = reference(Prefill(), Decode(), np.zeros((ROWS, HIDDEN)), np.zeros((1, HIDDEN)))
        self.assertEqual(after["hidden_out"].shape, (1, HIDDEN))


if __name__ == "__main__":
    unittest.main()
