import unittest

from policy.screening import phase_check, screen_plan


class ScreeningTests(unittest.TestCase):
    def rows(self, boundary):
        return [dict(request_id=i, ttft_ms=100, success=True, input_prefix_sha256="old" if i < boundary else "new")
                for i in range(100)]

    def test_split_is_inferred_from_request_order_not_wall_clock_or_filename(self):
        for split in (23, 42, 75):
            rows = self.rows(split)
            self.assertEqual(screen_plan(rows[::-1], 100), dict(requests=100, split=split))
        self.assertIsNone(screen_plan(self.rows(100), 100)["split"])

    def test_incomplete_fingerprints_or_unmatched_phase_are_not_evidence(self):
        rows = self.rows(50)
        plan = screen_plan(rows, 100)
        other = [dict(r, ttft_ms=105) for r in rows]
        self.assertEqual(phase_check(rows, other, plan), (None, [-5, -5]))
        other[40].pop("input_prefix_sha256")
        self.assertIsNone(screen_plan(other, 100)["split"])
        self.assertEqual(phase_check(rows, other, plan)[0], "phase_evidence_missing")
        self.assertEqual(phase_check(rows, rows[:-1], plan)[0], "phase_evidence_missing")
