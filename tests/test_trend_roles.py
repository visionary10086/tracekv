import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from app.decisions import build_recent_trend


class TrendRoles(unittest.TestCase):
    def test_history_uses_task_roles_and_refreshes_result(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = "opt-one"
            path = root / ".optimizations" / task / "history.json"
            path.parent.mkdir(parents=True)
            roles = ["initial", "baseline", "candidate", "candidate", "diagnostic_pressure"]
            members = [dict(run_id=str(i), round=1, role=role, repeat=1) for i, role in enumerate(roles)]
            step = dict(round=1, outcome="running", pairs=[
                {"candidate": {"run_id": "3"}}, {"candidate": {"run_id": "2"}}])
            state = dict(optimization_id=task, runs=members, rounds=[step])
            for i in range(7):
                folder = root / str(i)
                folder.mkdir()
                m = dict(run_id=str(i), status="completed", config={}, optimization_id=task if i < 6 else None)
                (folder / "manifest.json").write_text(json.dumps(m))
                (folder / "request_summary.json").write_text('{"client_ttft_ms_p95": 20}')
                (folder / "decision_record.json").write_text('{"final_decision":{"label":"single"}}')

            def rows():
                path.write_text(json.dumps(state))
                return build_recent_trend(root)["items"]

            self.assertEqual([r["decision_label"] for r in rows()],
                             ["初始基线", "基线对照", "候选验证中", "候选验证中", "压力诊断", "single", "single"])
            step.update(outcome="accept", paired_ttft_p95_gain_pct=[11, 18])
            self.assertFalse(build_recent_trend(root, optimization_id="opt-different")["items"])
            self.assertEqual(len(build_recent_trend(root, optimization_id=task)["items"]), 6)
            candidate = rows()[2]
            self.assertEqual(candidate["decision_label"], "已采纳")
            self.assertEqual(candidate["optimization"]["gain_pct"], 18)
            for outcome, label in (("rollback", "已回退"), ("inconclusive", "证据不足"),
                                   ("provisional_accept", "探索通过，待复验"), ("paused", "验证暂停")):
                step["outcome"] = outcome
                self.assertEqual(rows()[2]["decision_label"], label)
            state["optimization_id"] = "opt-other"
            self.assertEqual(rows()[2]["decision_label"], "single")
            path.write_text("{")
            self.assertEqual(build_recent_trend(root)["items"][2]["decision_label"], "single")
