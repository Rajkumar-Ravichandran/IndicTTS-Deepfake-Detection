import unittest

from pipeline_validation import training_input_error, validate_chunk_size


class ChunkSizeTests(unittest.TestCase):
    def test_accepts_positive_integer(self):
        self.assertIsNone(validate_chunk_size(1))

    def test_rejects_nonpositive_or_noninteger_values(self):
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "positive integer"):
                validate_chunk_size(value)


class TrainingInputTests(unittest.TestCase):
    def test_accepts_two_classes_with_enough_examples_and_nonempty_test(self):
        self.assertIsNone(training_input_error(list(range(6)), [0, 0, 0, 1, 1, 1], ["x"], 3))

    def test_reports_empty_or_misaligned_data(self):
        self.assertEqual(training_input_error([], [], ["x"], 2), "training dataset is empty")
        self.assertEqual(
            training_input_error(["a"], [], ["x"], 2),
            "training sample and label counts do not match",
        )
        self.assertEqual(training_input_error(["a", "b"], [0, 1], [], 2), "test dataset is empty")

    def test_reports_unusable_stratification(self):
        self.assertEqual(
            training_input_error(list(range(4)), [0, 0, 0, 1], ["x"], 2),
            "each training class needs at least 2 samples for stratified cross-validation",
        )
        self.assertEqual(
            training_input_error(list(range(4)), [1, 1, 1, 1], ["x"], 2),
            "training data must contain at least two classes",
        )


if __name__ == "__main__":
    unittest.main()
