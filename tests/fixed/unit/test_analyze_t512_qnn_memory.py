import unittest

from analyze_t512_qnn_memory import COUNTERS, analyze


class TraceInventoryTest(unittest.TestCase):
    def test_duplicates_and_half_open_peak_coincidence(self):
        events = [
            {"ph": "M", "name": "process_name", "pid": 7, "args": {"name": "QNN::av"}},
            {"ph": "X", "name": "one", "pid": 7, "tid": 1, "ts": 10, "dur": 5},
            {"ph": "X", "name": "one", "pid": 0, "tid": 1, "ts": 10, "dur": 5},
            {"ph": "X", "name": "two", "pid": 7, "tid": 2, "ts": 15, "dur": 5},
        ]
        for name in COUNTERS:
            events.extend([
                {"ph": "C", "name": name, "pid": 0, "tid": 0, "ts": 12, "args": {"": 2}},
                {"ph": "C", "name": name, "pid": 0, "tid": 0, "ts": 15, "args": {"": 4}},
            ])
        result = analyze(events)
        self.assertEqual(result["node_operations"]["QNN::av"], {"one": 1, "two": 1})
        peak = result["counter_peaks"]["VTCM read"]
        self.assertEqual((peak["records"], peak["maximum"], peak["first_peak_relative_timestamp"]), (2, 4, 5))
        self.assertEqual([event["operation"] for event in peak["active_events"]], ["two"])

    def test_missing_counter_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing counter"):
            analyze([
                {"ph": "M", "name": "process_name", "pid": 1, "args": {"name": "QNN::q"}},
                {"ph": "X", "name": "op", "pid": 1, "tid": 1, "ts": 1, "dur": 1},
            ])


if __name__ == "__main__":
    unittest.main()
