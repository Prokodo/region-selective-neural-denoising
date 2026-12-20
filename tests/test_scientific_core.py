import unittest

import numpy as np

from src.research_pipeline.denoising.cache import RegionalCache
from src.research_pipeline.data.geometry import (
    Rect,
    Region,
    candidate_coverage_regions,
    fixed_core_grid_coverage_regions,
    region_from_crop,
    validate_regions,
)
from src.research_pipeline.analysis.metrics import image_metrics, regional_gain, squared_error_map
from src.research_pipeline.scheduling.oracle import fixed_cardinality_oracle
from src.research_pipeline.scheduling.region_selection import RegionObservation, select_regions
from tests.support import REPO_ROOT, read_csv_rows


class CoreAlgorithmTests(unittest.TestCase):
    def test_region_crop_at_top_left_preserves_input_and_halo_core(self):
        region = region_from_crop(7, Rect(0, 0, 8, 8), halo = 2, frame_width = 10, frame_height = 10)

        self.assertEqual(region.input_rect, Rect(0, 0, 8, 8))
        self.assertEqual(region.core_rect, Rect(2, 2, 4, 4))
        self.assertEqual(region.input_pixels, 64)
        self.assertEqual(region.core_pixels, 16)

    def test_region_crop_at_bottom_right_preserves_input_and_halo_core(self):
        region = region_from_crop(7, Rect(2, 2, 8, 8), halo = 2, frame_width = 10, frame_height = 10)

        self.assertEqual(region.input_rect, Rect(2, 2, 8, 8))
        self.assertEqual(region.core_rect, Rect(4, 4, 4, 4))
        self.assertEqual(region.input_pixels, 64)
        self.assertEqual(region.core_pixels, 16)

    def test_candidate_coverage_supports_are_nested_and_cover_clipped_frame(self):
        original = [region_from_crop(0, Rect(0, 0, 6, 5), 1, 8, 6)]

        supports = candidate_coverage_regions(8, 6, 6, 5, 1, 1, original)

        self.assertEqual({name: sum(region.core_pixels for region in regions) for name, regions in supports.items()}, {"original": 12, "target_50": 24, "full_grid": 48})
        original_ids = {region.region_id for region in supports["original"]}
        target_ids = {region.region_id for region in supports["target_50"]}
        full_ids = {region.region_id for region in supports["full_grid"]}

        self.assertLessEqual(original_ids, target_ids)
        self.assertLessEqual(target_ids, full_ids)
        for regions in supports.values():
            validate_regions(regions, 8, 6, alignment = 1)

    def test_fixed_core_grid_has_unique_clipped_cores_and_nested_supports(self):
        original = [Region(100, Rect(0, 0, 5, 4), Rect(0, 0, 4, 3))]
        supports = fixed_core_grid_coverage_regions(9, 7, 4, 3, 1, 1, original)

        self.assertEqual({name: sum(region.core_pixels for region in regions)  for name, regions in supports.items()}, {"original": 12, "target_50": 27, "full_grid": 63})
        self.assertEqual([region.region_id for region in supports["full_grid"]], list(range(9)))
        self.assertEqual(supports["full_grid"][2].core_rect, Rect(8, 0, 1, 3))
        self.assertEqual(supports["full_grid"][8].core_rect, Rect(8, 6, 1, 1))

        for regions in supports.values():
            validate_regions(regions, 9, 7, alignment = 1)

    def test_cache_update_copies_only_core_and_resets_its_age(self):
        source = np.zeros((4, 4, 1), dtype = np.float32)
        cache = RegionalCache.initialized(source, [3], frame_index = 2)

        # Mutating the source must not change the cached image.
        source.fill(5)
        self.assertEqual(cache.age(3, frame_index = 5), 3)

        region = Region(3, Rect(0, 0, 4, 4), Rect(1, 1, 2, 2))
        cache.update(region, np.full((4, 4, 1), 9, dtype = np.float32), frame_index = 8)

        # Only the core is copied from the denoised crop.
        expected = np.zeros((4, 4, 1), dtype = np.float32)
        expected[1:3, 1:3, :] = 9

        np.testing.assert_array_equal(cache.image, expected)
        self.assertEqual(cache.age(3, frame_index = 10), 2)

    def test_age_scheduler_breaks_ties_by_region_id_at_budget_boundary(self):
        observations = [
            RegionObservation(region_id = 10, age = 3, motion = 0.5),
            RegionObservation(region_id = 2, age = 1, motion = 0.9),
            RegionObservation(region_id = 4, age = 3, motion = 0.1),
        ]

        # Supply the RNG argument of the shared scheduler interface.
        selected = select_regions("Age", observations, budget = 1, rng = np.random.default_rng(42))
        self.assertEqual(selected, [4])

        # When both tied regions fit the budget, the smaller ID comes first.
        selected = select_regions("Age", observations, budget = 2, rng = np.random.default_rng(42))
        self.assertEqual(selected, [4, 10])

    def test_age_motion_change_uses_three_monotone_ordinal_ranks(self):
        observations = [
            RegionObservation(0, age = -3, motion = 0, input_change = 0),
            RegionObservation(1, age = 0, motion = 1, input_change = 1),
            RegionObservation(2, age = 3, motion = 2, input_change = 2),
            RegionObservation(3, age = 6, motion = 3, input_change = 3),
        ]

        details = []
        selected = select_regions("AgeMotionChange", observations, 1, np.random.default_rng(42),
            details_out = details)

        self.assertEqual(selected, [3])
        self.assertEqual([row["score"] for row in details], [0.0, 1.0, 2.0, 3.0])
        self.assertEqual([row["selection_rank"] for row in details], [4, 3, 2, 1])

    def test_third_feature_can_change_the_age_motion_choice(self):
        observations = [
            RegionObservation(0, age = 3, motion = 0, input_change = 0),
            RegionObservation(1, age = 2, motion = 1, input_change = 1),
            RegionObservation(2, age = 1, motion = 2, input_change = 2),
            RegionObservation(3, age = 0, motion = 3, input_change = 3),
        ]

        rng = np.random.default_rng(42)
        self.assertEqual(select_regions("AgeMotion", observations, 1, rng), [0])
        self.assertEqual(select_regions("AgeMotionChange", observations, 1, rng), [3])

    def test_constant_change_feature_reproduces_age_motion_selection(self):
        observations = [
            RegionObservation(0, age = 1, motion = 2, input_change = -5),
            RegionObservation(1, age = 3, motion = 0, input_change = -5),
            RegionObservation(2, age = 0, motion = 1, input_change = -5),
            RegionObservation(3, age = 2, motion = 3, input_change = -5),
        ]

        rng = np.random.default_rng(42)
        self.assertEqual(select_regions("AgeMotionChange", observations, 2, rng),
            select_regions("AgeMotion", observations, 2, rng))

    def test_constant_features_and_final_score_ties_use_ascending_region_id(self):
        observations = [
            RegionObservation(9, age = 0, motion = 0, input_change = 0),
            RegionObservation(2, age = 0, motion = 0, input_change = 0),
            RegionObservation(5, age = 0, motion = 0, input_change = 0),
        ]

        self.assertEqual(select_regions("AgeMotionChange", observations, 2, np.random.default_rng(42)), [2, 5])
        tied = [
            RegionObservation(9, age = 0, motion = 2, input_change = 0),
            RegionObservation(2, age = 1, motion = 1, input_change = 0),
            RegionObservation(5, age = 2, motion = 0, input_change = 0),
        ]

        details = []
        self.assertEqual(select_regions("AgeMotionChange", tied, 2, np.random.default_rng(42), details_out = details), [2, 5])
        self.assertEqual({row["score"] for row in details}, {1.0})

    def test_rank_ties_are_stable_in_candidate_order(self):
        observations = [
            RegionObservation(8, age = 4, motion = -1, input_change = 0),
            RegionObservation(3, age = 4, motion = -1, input_change = 0),
            RegionObservation(7, age = 9, motion = -1, input_change = 0),
            RegionObservation(1, age = 4, motion = -1, input_change = 0),
        ]

        details = []
        select_regions("AgeMotionChange", observations, 4, np.random.default_rng(42), details_out = details)
        ranks = {row["region_id"]: row["age_rank01"] for row in details}
        self.assertEqual(ranks, {8: 0.0, 3: 1 / 3, 7: 1.0, 1: 2 / 3})

    def test_clipped_core_size_does_not_weight_amc_rank_score(self):
        observations = [
            RegionObservation(0, age = 0, motion = 0, input_change = 0),
            RegionObservation(1, age = 1, motion = 1, input_change = 1),
            RegionObservation(2, age = 2, motion = 2, input_change = 2),
            RegionObservation(3, age = 3, motion = 3, input_change = 3),
        ]
        clipped_pixels = {0: 160 * 160, 1: 160 * 160, 2: 160 * 160, 3: 160 * 100}

        details = []
        selected = select_regions("AgeMotionChange", observations, 1, np.random.default_rng(42), details_out = details)

        self.assertEqual(clipped_pixels[3], 16000)
        self.assertEqual({row["region_id"]: row["score"] for row in details}, {0: 0.0, 1: 1.0, 2: 2.0, 3: 3.0})
        self.assertEqual(selected, [3])

        area_weighted_winner = max(details, key = lambda row: row["score"] * clipped_pixels[row["region_id"]])
        self.assertEqual(area_weighted_winner["region_id"], 2)

    def test_predictor_and_amc_receive_identical_three_feature_arrays(self):
        observations = [
            RegionObservation(0, age = -1, motion = 0.25, input_change = 0.0),
            RegionObservation(1, age = 0, motion = 0.5, input_change = 0.25),
            RegionObservation(2, age = 1, motion = 0.75, input_change = 0.5),
            RegionObservation(3, age = 2, motion = 1.0, input_change = 0.75),
        ]

        class RecordingPredictor:
            feature_names = ("age", "motion", "input_change")
            def predict(self, values):
                self.values = np.array(values, copy = True)
                return np.zeros(values.shape[0])

        predictor = RecordingPredictor()

        amc_details = []
        select_regions("AgeMotionChange", observations, 2, np.random.default_rng(42), details_out = amc_details)
        select_regions("FeaturePredictor", observations, 2, np.random.default_rng(42), predictor = predictor)
        amc_features = np.asarray([[row["age"], row["motion"], row["input_change"]] for row in amc_details])
        np.testing.assert_array_equal(predictor.values, amc_features)

    def test_predictor_and_amc_features_match_on_archived_predecision_state(self):
        action_root = REPO_ROOT / "results/streaming/tables/actions"
        paths = {
            "AgeMotion": action_root / "arcade__arcade_camera_cut_independent_128spp__AgeMotion_K4_H48_HIGH.csv",
            "FeaturePredictor": action_root / "arcade__arcade_camera_cut_independent_128spp__FeaturePredictor_K4_H48_HIGH.csv",
        }

        def saved_features(path):
            _, rows = read_csv_rows(path)
            row = next(item for item in rows if int(item["frame"]) == 25)
            def column(name):
                return {int(pair.split(":", 1)[0]): float(pair.split(":", 1)[1])
                        for pair in row[name].split(";")}

            ages = column("candidate_ages")
            motion = column("candidate_motion")
            input_change = column("candidate_input_change")

            ids = sorted(ages)
            self.assertEqual(ids, sorted(motion))
            self.assertEqual(ids, sorted(input_change))
            return row, np.asarray([[ages[i], motion[i], input_change[i]] for i in ids]), ids

        am_row, am_features, ids = saved_features(paths["AgeMotion"])
        fp_row, fp_features, fp_ids = saved_features(paths["FeaturePredictor"])
        self.assertEqual(ids, fp_ids)
        np.testing.assert_array_equal(am_features, fp_features)

        self.assertEqual(am_row["reference_used_for_policy"], "False")
        self.assertEqual(fp_row["reference_used_for_policy"], "False")
        self.assertEqual(am_row["future_frames_used_for_policy"], "False")
        self.assertEqual(fp_row["future_frames_used_for_policy"], "False")

        observations = [RegionObservation(i, *am_features[index]) for index, i in enumerate(ids)]
        class RecordingPredictor:
            feature_names = ("age", "motion", "input_change")
            def predict(self, values):
                self.values = np.array(values, copy = True)
                return np.zeros(values.shape[0])

        predictor = RecordingPredictor()

        amc_details = []
        select_regions("AgeMotionChange", observations, 4, np.random.default_rng(42), details_out = amc_details)
        select_regions("FeaturePredictor", observations, 4, np.random.default_rng(42), predictor = predictor)
        amc_features = np.asarray([[row["age"], row["motion"], row["input_change"]] for row in amc_details])
        np.testing.assert_array_equal(predictor.values, amc_features)

    def test_candidate_budget_and_nonfinite_validation_follow_existing_contract(self):
        observations = [RegionObservation(i, i, -i, i - 2) for i in range(4)]

        self.assertEqual(len(select_regions("AgeMotionChange", observations, 4, np.random.default_rng(1))), 4)
        with self.assertRaises(ValueError):
            select_regions("AgeMotionChange", observations[:3], 4, np.random.default_rng(1))

        for field in ("age", "motion", "input_change"):
            for bad in (float("nan"), float("inf")):
                invalid = RegionObservation(4,
                    age = bad if field == "age" else 0,
                    motion = bad if field == "motion" else 0,
                    input_change = bad if field == "input_change" else 0
                )
                with self.assertRaises(ValueError):
                    select_regions("AgeMotionChange", observations + [invalid], 4, np.random.default_rng(1))

        self.assertEqual(select_regions("AgeMotionChange", [], 0, np.random.default_rng(1)), [])
        with self.assertRaises(ValueError):
            select_regions("AgeMotionChange", observations, -1, np.random.default_rng(1))

    def test_mse_and_rmse_match_hand_computed_two_by_two_example(self):
        image = np.array([[[1.0], [2.0]], [[3.0], [4.0]]])
        reference = np.zeros((2, 2, 1), dtype = np.float64)
        metrics = image_metrics(image, reference)

        self.assertEqual(metrics["mse"], 7.5)
        self.assertAlmostEqual(metrics["rmse"], np.sqrt(7.5), places = 12)
        self.assertEqual(metrics["mae"], 2.5)
        np.testing.assert_array_equal(
            squared_error_map(image, reference),
            np.array([[1.0, 4.0], [9.0, 16.0]]),
        )

    def test_regional_gain_is_reuse_mse_minus_replacement_mse(self):
        reference = np.zeros((2, 2, 1), dtype = np.float32)
        reuse = np.full_like(reference, 2.0)
        replacement = np.full_like(reference, 1.0)
        core = Rect(0, 0, 1, 2)

        self.assertEqual(regional_gain(reuse, replacement, reference, core), 3.0)
        self.assertEqual(regional_gain(replacement, reuse, reference, core), -3.0)

    def test_oracle_selects_exactly_the_requested_budget(self):
        gains = {8: 0.4, 3: 0.4, 5: -0.2}
        self.assertEqual(fixed_cardinality_oracle(gains, budget = 2), [3, 8])
        # A fixed cardinality requires selecting a negative gain if necessary.
        self.assertCountEqual(fixed_cardinality_oracle(gains, budget = 3), [3, 5, 8])

    def test_oracle_ranks_by_gain_times_weight(self):
        weights = {1: 1.0, 2: 2.0}

        # Multiplication favors region 2: 0.5 * 2.0 > 0.8 * 1.0.
        gains = {1: 0.8, 2: 0.5}
        self.assertEqual(fixed_cardinality_oracle(gains, budget = 1, weights = weights), [2])

        # A larger weight alone is not sufficient: 0.3 * 2.0 < 0.8 * 1.0.
        gains = {1: 0.8, 2: 0.3}
        self.assertEqual(fixed_cardinality_oracle(gains, budget = 1, weights = weights), [1])


if __name__ == "__main__":
    unittest.main()
