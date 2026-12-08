import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from ice_climb_rank.crag_wal_store import CragWalStore
from ice_climb_rank.icefall_rank_log import GENESIS_HASH, IcefallRankLogService


class TestIcefallRankLog(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "journal.sqlite"
        self.store = CragWalStore(self.db_path)
        self.svc = IcefallRankLogService(store=self.store, config_hash="cfg-v1")

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def test_empty_chain_verifies_with_genesis_hash(self) -> None:
        rep = self.svc.verify_chain()
        self.assertTrue(rep.valid)
        self.assertEqual(rep.total_entries, 0)
        self.assertEqual(rep.reason_code, "EMPTY_CHAIN")
        self.assertEqual(rep.head_hash, GENESIS_HASH)

    def test_hash_chain_links_consecutive_entries(self) -> None:
        e1 = self.svc.append_decision("G1", 1, "cfg-v1", ["P1", "P2"], ["P3"])
        e2 = self.svc.append_decision("G2", 1, "cfg-v1", ["P4"], [])
        self.assertEqual(e1.prev_hash, GENESIS_HASH)
        self.assertEqual(e2.prev_hash, e1.entry_hash)
        rep = self.svc.verify_chain()
        self.assertTrue(rep.valid)
        self.assertEqual(rep.total_entries, 2)
        self.assertEqual(rep.head_hash, e2.entry_hash)

    def test_payload_tampering_detected_by_verify_chain(self) -> None:
        self.svc.append_decision("G1", 1, "cfg-v1", ["P1"], [])
        self.svc.append_decision("G2", 1, "cfg-v1", ["P2"], [])
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "UPDATE icefall_journal_entries SET payload_json = ? WHERE seq_no = 1",
                (json.dumps({"guide_id": "TAMPERED"}),),
            )
            conn.commit()
        rep = self.svc.verify_chain()
        self.assertFalse(rep.valid)
        self.assertEqual(rep.broken_seq, 1)
        self.assertEqual(rep.reason_code, "JOURNAL_PAYLOAD_TAMPERED")

    def test_prev_hash_break_detected_by_verify_chain(self) -> None:
        self.svc.append_decision("G1", 1, "cfg-v1", ["P1"], [])
        self.svc.append_decision("G2", 1, "cfg-v1", ["P2"], [])
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "UPDATE icefall_journal_entries SET prev_hash = ? WHERE seq_no = 2",
                ("f" * 64,),
            )
            conn.commit()
        rep = self.svc.verify_chain()
        self.assertFalse(rep.valid)
        self.assertEqual(rep.broken_seq, 2)
        self.assertEqual(rep.reason_code, "JOURNAL_CHAIN_BROKEN")

    def test_atomic_json_export_succeeds_and_blocker_file_degrades(self) -> None:
        self.svc.append_decision("G1", 1, "cfg-v1", ["SQG-DRAGON-P1"], ["SQG-SUNWARD-P1"])
        dest = Path(self.tmp.name) / "exports" / "journal_snapshot.json"
        res = self.svc.export_snapshot(dest)
        self.assertTrue(res.exported)
        self.assertTrue(dest.is_file())
        parsed = json.loads(dest.read_text(encoding="utf-8"))
        self.assertEqual(len(parsed["entries"]), 1)
        self.assertTrue(parsed["verification"]["valid"])

        blocker = Path(self.tmp.name) / "blocker"
        blocker.write_text("file blocking export dir", encoding="utf-8")
        fail_res = self.svc.export_snapshot(blocker / "nested.json")
        self.assertFalse(fail_res.exported)
        self.assertTrue(fail_res.degraded)
        self.assertEqual(fail_res.error_code, "EXPORT_PATH_UNWRITABLE")

    def test_config_hash_query_cache_invalidation(self) -> None:
        self.svc.append_decision("G1", 1, "cfg-v1", ["P1"], [])
        self.svc.list_entries(limit=10)
        self.assertEqual(self.svc.cache_stats()["entries"], 1)
        cleared = self.svc.invalidate_cache("cfg-v2")
        self.assertEqual(cleared, 1)
        self.assertEqual(self.svc.config_hash, "cfg-v2")
        self.assertEqual(self.svc.cache_stats()["entries"], 0)


if __name__ == "__main__":
    unittest.main()
