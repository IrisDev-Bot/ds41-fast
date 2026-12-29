"""Offline synthetic tests. Run with python3 -B tools/test_bench_stream_pauses.py."""
import io
import json
import types
import unittest
from unittest.mock import patch

import bench_stream_pauses as schedule


args = types.SimpleNamespace(port=1, model="test")
empty = {"emitted_tokens_total": 0, "slots_total": 16}


class Response(io.BytesIO):
    status = 200


class Checks(unittest.TestCase):
    def setUp(self):
        mock = patch("http.client.HTTPConnection")
        self.conn = mock.start().return_value
        self.addCleanup(mock.stop)

    @staticmethod
    def row(*marks):
        return dict(start=0, end=5, marks=marks, prompt=12345, cached=0, text="test", tokens=10)

    def test_crossing_gaps(self):
        result = schedule.summarize([self.row(0, 1, 1.5, 3, 4)], [self.row(2.5)], 1.25)
        self.assertEqual((result["gaps"], result["p95_ms"], result["max_ms"]), (2, 1500, 1500))
        self.assertFalse(result["truncated"])
        self.assertEqual(result["tokens_per_s"], 4)

    def test_nearest_rank(self):
        result = schedule.summarize([self.row(*range(20), 23)], [self.row(22)], 0)
        self.assertEqual((result["p95_ms"], result["max_ms"]), (1000, 4000))

    def test_eight_stream_trial(self):
        def fake_stream(_, messages, cap, ready=None):
            if ready is not None:
                ready.set()
                row = self.row(0, 0.6, 1.1, 2)
                row["tokens"] = cap
            else:
                row = self.row(1.5)
                row["text"] = messages[0]["content"].split(" is ")[1].split(".")[0]
            return row

        totals = [empty, {"emitted_tokens_total": 8 * 384 + 2 * 10}]
        with patch.object(schedule, "metrics", side_effect=totals), patch.object(schedule, "stream", fake_stream):
            with patch.object(schedule.time, "monotonic", return_value=0.5):
                row = schedule.run(args, "B", 8, [3900, 3900], 0)
        self.assertEqual((row["streams"], row["gaps"], row["truncated"]), (8, 24, False))

    def test_slots(self):
        with patch.object(schedule, "metrics", return_value={"slots_total": 8}):
            with self.assertRaisesRegex(RuntimeError, "slots"):
                schedule.run(args, "B", 8, [3900, 3900], 0)

    def test_read_usage(self):
        self.conn.getresponse.return_value = Response(
            b'data: {"choices":[{"delta":{"content":"test"}}]}\n'
            b'data: {"usage":{"completion_tokens":1,"prompt_tokens":21,'
            b'"prompt_tokens_details":{"cached_tokens":20}}}\ndata: [DONE]\n')
        row = schedule.stream(args, [], 1)
        self.assertEqual((row["text"], row["prompt"], row["cached"]), ("test", 21, 20))

    def test_reject_truncated_sse(self):
        self.conn.getresponse.return_value = Response(b'data: {"choices":[]}\n')
        with self.assertRaisesRegex(RuntimeError, "without"):
            schedule.stream(args, [], 1)

    def test_reject_busy(self):
        self.conn.getresponse.return_value = Response(b"ds41_active_slots 1\nds41_queue_depth 0\n")
        with self.assertRaisesRegex(RuntimeError, "busy"):
            schedule.metrics(1)

    def test_short_window(self):
        result = schedule.summarize([self.row(0, 1, 2)], [self.row(3)], 1)
        self.assertTrue(result["truncated"])
        with self.assertRaisesRegex(RuntimeError, "overlap"):
            schedule.summarize([self.row(0, 1)], [self.row(2)], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
