import unittest
import os
import tempfile
import torch

import numpy as np

from pipeline_validation import (
    audio_array_error,
    flatten_single_output_batch,
    load_torch_checkpoint,
    processed_cache_matches,
    sample_weighted_mean_loss,
    training_input_error,
    validate_chunk_size,
    validate_sample_rate,
)


def training_samples(labels, ids=None):
    if ids is None:
        ids = [f"train-{i}" for i in range(len(labels))]
    return [
        {"id": sample_id, "target": target}
        for sample_id, target in zip(ids, labels)
    ]


class AudioArrayTests(unittest.TestCase):
    def test_accepts_finite_mono_and_multichannel_arrays(self):
        self.assertIsNone(audio_array_error(np.zeros(8, dtype=np.float32)))
        self.assertIsNone(audio_array_error(np.zeros((2, 8), dtype=np.float32)))

    def test_rejects_empty_malformed_or_nonfinite_arrays(self):
        for waveform, message in (
            (np.array([]), "samples in a 1D or 2D"),
            (np.array([1.0, np.nan]), "only finite values"),
            (np.array([1.0, np.inf]), "only finite values"),
            (np.array([1.0 + 2.0j]), "real numeric values"),
            (np.array(["audio"]), "real numeric values"),
            (np.zeros((1, 1, 1)), "samples in a 1D or 2D"),
        ):
            with self.subTest(waveform=waveform):
                self.assertIn(message, audio_array_error(waveform))


class ProcessedCacheTests(unittest.TestCase):
    def setUp(self):
        self.signature = {
            "dataset_id": "example/audio",
            "train_fingerprint": "train-v1",
            "test_fingerprint": "test-v1",
            "sample_rate": 16000,
            "max_duration_seconds": 3,
            "feature_pipeline_version": 1,
        }
        self.cache = {
            "train_data": [],
            "train_targets": [],
            "test_data": [],
            "cache_signature": self.signature.copy(),
        }

    def test_accepts_matching_cache(self):
        self.assertTrue(processed_cache_matches(self.cache, self.signature))

    def test_rejects_old_incomplete_or_changed_cache(self):
        self.assertFalse(processed_cache_matches({}, self.signature))
        self.assertFalse(processed_cache_matches({"cache_signature": self.signature}, self.signature))
        changed = self.signature | {"feature_pipeline_version": 2}
        self.assertFalse(processed_cache_matches(self.cache, changed))

    def test_rejects_unfingerprinted_dataset(self):
        changed = self.signature | {"train_fingerprint": None}
        self.assertFalse(processed_cache_matches(self.cache, changed))

    def test_restricted_loader_accepts_tensor_cache(self):
        cache = self.cache | {"train_data": [{"features": torch.tensor([1.0])}]}
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "processed_data.pth")
            torch.save(cache, path)
            loaded = load_torch_checkpoint(path)
        self.assertTrue(processed_cache_matches(loaded, self.signature))
        torch.testing.assert_close(loaded["train_data"][0]["features"], torch.tensor([1.0]))

    def test_restricted_loader_rejects_executable_pickle(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "processed_data.pth")
            marker = os.path.join(directory, "executed")

            class Payload:
                def __reduce__(self):
                    return os.system, (f"touch {marker}",)

            torch.save({"payload": Payload()}, path)
            with self.assertRaises(Exception):
                load_torch_checkpoint(path)
            self.assertFalse(os.path.exists(marker))

    def test_restricted_loader_accepts_model_state_dict(self):
        weights = {"layer.weight": torch.tensor([[1.0, 2.0]])}
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "best_model.pth")
            torch.save(weights, path)
            loaded = load_torch_checkpoint(path, map_location="cpu")
        torch.testing.assert_close(loaded["layer.weight"], weights["layer.weight"])


class ChunkSizeTests(unittest.TestCase):
    def test_accepts_positive_integer(self):
        self.assertIsNone(validate_chunk_size(1))

    def test_rejects_nonpositive_or_noninteger_values(self):
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "positive integer"):
                validate_chunk_size(value)


class SampleRateTests(unittest.TestCase):
    def test_accepts_positive_integer(self):
        self.assertIsNone(validate_sample_rate(16000))

    def test_rejects_nonpositive_or_noninteger_values(self):
        for value in (0, -1, True, 16000.5, "16000"):
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "positive integer"
            ):
                validate_sample_rate(value)


class MetricBatchShapeTests(unittest.TestCase):
    def test_flattens_scalar_predictions_and_targets_across_batches(self):
        batches = [np.array([[0.2], [0.8]]), np.array([[0.9]])]
        values = [
            score
            for batch in batches
            for score in flatten_single_output_batch(batch)
        ]

        self.assertEqual(np.asarray(values).shape, (3,))
        np.testing.assert_allclose(values, [0.2, 0.8, 0.9])

    def test_rejects_multiple_outputs_per_sample(self):
        with self.assertRaisesRegex(ValueError, r"\(batch, 1\)"):
            flatten_single_output_batch(np.zeros((2, 2)))

    def test_weights_partial_batch_loss_by_its_sample_count(self):
        self.assertAlmostEqual(sample_weighted_mean_loss([(1.0, 2), (4.0, 1)]), 2.0)

    def test_rejects_empty_or_invalid_batch_loss_weights(self):
        with self.assertRaisesRegex(ValueError, "at least one batch"):
            sample_weighted_mean_loss([])
        with self.assertRaisesRegex(ValueError, "positive integers"):
            sample_weighted_mean_loss([(1.0, 0)])


class TrainingInputTests(unittest.TestCase):
    def test_accepts_two_classes_with_enough_examples_and_nonempty_test(self):
        labels = [0, 0, 0, 1, 1, 1]
        train = training_samples(labels)
        test = [{"id": "test-0"}]
        self.assertIsNone(training_input_error(train, labels, test, 3))

    def test_reports_empty_or_misaligned_data(self):
        self.assertEqual(
            training_input_error([], [], [{"id": "test-0"}], 2), "training dataset is empty"
        )
        self.assertEqual(
            training_input_error(training_samples([0]), [], [{"id": "test-0"}], 2),
            "training sample and label counts do not match",
        )
        self.assertEqual(
            training_input_error(
                [{"id": "train-0"}, {"id": "train-1"}], [0, 1], [], 2
            ),
            "test dataset is empty",
        )

    def test_rejects_missing_or_duplicate_sample_ids(self):
        labels = [0, 0, 0, 1, 1, 1]
        train = training_samples(labels)
        test = [{"id": "test-0"}]
        self.assertEqual(
            training_input_error(
                train, labels, [{"id": "test-0"}, {"id": "test-0"}], 3
            ),
            "test sample ids must be unique",
        )
        duplicate_train = train[:-1] + [{"id": train[0]["id"], "target": labels[-1]}]
        self.assertEqual(
            training_input_error(duplicate_train, labels, test, 3),
            "training sample ids must be unique",
        )
        self.assertEqual(
            training_input_error(train, [0, 0, 0, 1, 1, 1], [{"id": ""}], 3),
            "test sample 0 must have a non-empty string or integer id",
        )
        self.assertIsNone(
            training_input_error(train, [0, 0, 0, 1, 1, 1], [{"id": 42}], 3)
        )

    def test_rejects_sample_ids_shared_between_splits(self):
        labels = [0, 0, 0, 1, 1, 1]
        train = training_samples(labels)
        test = [{"id": " train-0 "}]

        self.assertEqual(
            training_input_error(train, labels, test, 3),
            "training and test sample ids must be disjoint",
        )

    def test_duplicate_ids_are_compared_after_string_normalization(self):
        labels = [0, 0, 0, 1, 1, 1]
        train = training_samples(labels, ids=[1, "1", *[f"train-{i}" for i in range(2, 6)]])
        test = [{"id": "test-0"}]

        self.assertEqual(
            training_input_error(train, labels, test, 3),
            "training sample ids must be unique",
        )

    def test_reports_unusable_stratification(self):
        self.assertEqual(
            training_input_error(
                training_samples([0, 0, 0, 1]),
                [0, 0, 0, 1],
                [{"id": "test-0"}],
                2,
            ),
            "each training class needs at least 2 samples for stratified cross-validation",
        )
        self.assertEqual(
            training_input_error(
                training_samples([1, 1, 1, 1]),
                [1, 1, 1, 1],
                [{"id": "test-0"}],
                2,
            ),
            "training data must contain at least two classes",
        )

    def test_rejects_targets_outside_binary_cross_entropy_range(self):
        samples = training_samples([0, 0, 0, 1, 1, 1])
        test = [{"id": "test-0"}]
        for labels in (
            [0, 0, 0, 2, 2, 2],
            ["real", "real", "real", "fake", "fake", "fake"],
            [0, 0, 0, float("nan"), 1, 1],
            [0, 0, 0, 10**400, 1, 1],
            [0, 0, 0, [1], 1, 1],
        ):
            with self.subTest(labels=labels):
                self.assertEqual(
                    training_input_error(samples, labels, test, 2),
                    "training labels must contain only numeric binary values 0 and 1",
                )

    def test_rejects_cached_sample_target_that_disagrees_with_split_label(self):
        samples = training_samples([0, 0, 0, 1, 1, 1])
        samples[0]["target"] = 1

        self.assertEqual(
            training_input_error(samples, [0, 0, 0, 1, 1, 1], [{"id": "test-0"}], 2),
            "training sample 0 target must match its training label",
        )


if __name__ == "__main__":
    unittest.main()
