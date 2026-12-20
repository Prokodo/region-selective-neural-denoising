import unittest
from datetime import datetime

from src.research_pipeline.publication.reproduction import PACKET
from tests.support import read_csv_rows, read_json
from src.research_pipeline.publication.paths import resolve_packet_path
from src.research_pipeline.scheduling.round_robin.round_robin_policy import RoundRobinCursor


class RoundRobinRecordTests(unittest.TestCase):
    def test_round_robin_records_have_the_expected_units(self):
        manifest = read_json(PACKET / "manifest.json")
        cohort = manifest["cohort"]

        self.assertEqual(cohort["scenes"], 12)
        self.assertEqual(cohort["trajectories"], 24)
        self.assertEqual(cohort["frame_states"], 384)
        timing = resolve_packet_path("round_robin/tables/round_robin_timing_process_medians.csv", packet_root = PACKET)
        _, timing_rows = read_csv_rows(timing)

        self.assertEqual(len(timing_rows), 240)

    def test_saved_timing_order_is_blocked_by_trajectory_and_repetition(self):
        order = resolve_packet_path("backend_timing/tables/execution_order.csv", packet_root = PACKET)
        _, rows = read_csv_rows(order)

        self.assertEqual(len(rows), 960)
        self.assertTrue(all(row["status"] == "VALIDATED" for row in rows))
        # Check the chronology recorded in the saved CSV.
        starts = [datetime.fromisoformat(row["started_utc"]) for row in rows]
        self.assertEqual(starts, sorted(starts))

        methods = {
            "AgeMotion_K4_H48_HIGH",
            "FeaturePredictor_K4_H48_HIGH",
            "FullRUN_HIGH",
            "RoundRobinK4",
        }
        block_keys = []
        observed_orders = set()
        block_size = len(methods)

        # Each block holds the trajectory and repetition fixed while method order varies across blocks.
        for start in range(0, len(rows), block_size):
            block = rows[start:start + block_size]
            first = block[0]

            with self.subTest(block = start // block_size + 1, trajectory = first["trajectory_id"], repetition = first["process_repetition"]):
                identities = {(row["scene_id"], row["trajectory_id"], row["process_repetition"]) for row in block}

                self.assertEqual(len(identities), 1)
                self.assertEqual({row["configuration_id"] for row in block}, methods)
                self.assertTrue(all(row["report_frames"] == "33;34;37;39" for row in block))

            block_keys.append((first["trajectory_id"], first["process_repetition"]))
            observed_orders.add(tuple(row["configuration_id"] for row in block))

        self.assertEqual(len(set(block_keys)), 240)
        self.assertGreater(len(observed_orders), 1)

    def test_round_robin_schedule_and_cursor(self):
        cursor = RoundRobinCursor(tuple(range(24)))
        groups = [cursor.choose() for _ in range(7)]

        for index, group in enumerate(groups, start = 1):
            with self.subTest(group = index):
                self.assertEqual(len(group), 4)
                self.assertEqual(len(set(group)), 4)

        # Six selections cover the 24 regions; the seventh starts the next cycle.
        self.assertEqual({region for group in groups[:6] for region in group}, set(range(24)))
        self.assertEqual(groups[6], groups[0])


if __name__ == "__main__":
    unittest.main()
