"""Input checks for the cross-validation pipeline."""

from collections import Counter
from math import isfinite
from numbers import Integral, Real

import numpy as np


def audio_array_error(audio_array) -> str | None:
    """Return a validation message for empty, malformed, or non-finite audio arrays."""
    try:
        waveform = np.asarray(audio_array)
    except (TypeError, ValueError):
        return "audio waveform must be a numeric array"
    if waveform.ndim not in (1, 2) or waveform.size == 0:
        return "audio waveform must have samples in a 1D or 2D array"
    if not np.issubdtype(waveform.dtype, np.number) or np.issubdtype(
        waveform.dtype, np.complexfloating
    ):
        return "audio waveform must contain real numeric values"
    if not np.isfinite(waveform).all():
        return "audio waveform must contain only finite values"
    return None


def processed_cache_matches(saved_data, expected_signature: dict) -> bool:
    """Only reuse processed features when their dataset and feature provenance matches."""
    if not isinstance(saved_data, dict) or not isinstance(expected_signature, dict):
        return False
    if not {"train_data", "train_targets", "test_data"}.issubset(saved_data):
        return False
    fingerprint_keys = ("train_fingerprint", "test_fingerprint")
    if not all(expected_signature.get(key) for key in fingerprint_keys):
        return False
    return saved_data.get("cache_signature") == expected_signature


def load_torch_checkpoint(path, map_location="cpu"):
    """Load PyTorch checkpoints with the restricted, weights-only unpickler."""
    import torch

    return torch.load(path, map_location=map_location, weights_only=True)


def validate_chunk_size(chunk_size: int) -> None:
    """Reject chunk sizes that cannot be used as a range step."""
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")


def validate_sample_rate(sample_rate: int) -> None:
    """Reject invalid audio rates before they reach a resampling transform."""
    if (
        not isinstance(sample_rate, Integral)
        or isinstance(sample_rate, bool)
        or sample_rate <= 0
    ):
        raise ValueError("sample_rate must be a positive integer")


def flatten_single_output_batch(values) -> np.ndarray:
    """Convert a batch of scalar model outputs to the 1D shape sklearn expects."""
    batch = np.asarray(values)
    if batch.ndim == 1:
        return batch
    if batch.ndim == 2 and batch.shape[1] == 1:
        return batch[:, 0]
    raise ValueError("batch values must have shape (batch,) or (batch, 1)")


def sample_weighted_mean_loss(batch_losses) -> float:
    """Average batch-mean losses by their sample counts, including a partial batch."""
    weighted_total = 0.0
    sample_total = 0
    for batch_mean, sample_count in batch_losses:
        if not isinstance(sample_count, Integral) or isinstance(sample_count, bool) or sample_count <= 0:
            raise ValueError("batch sample counts must be positive integers")
        weighted_total += float(batch_mean) * sample_count
        sample_total += sample_count
    if sample_total == 0:
        raise ValueError("at least one batch loss is required")
    return weighted_total / sample_total


def _sample_id_error(samples, split_name: str) -> str | None:
    ids = []
    for index, sample in enumerate(samples):
        sample_id = sample.get("id") if isinstance(sample, dict) else None
        valid_string = isinstance(sample_id, str) and bool(sample_id.strip())
        valid_integer = isinstance(sample_id, Integral) and not isinstance(sample_id, bool)
        if not (valid_string or valid_integer):
            return f"{split_name} sample {index} must have a non-empty string or integer id"
        ids.append(str(sample_id).strip())
    if len(ids) != len(set(ids)):
        return f"{split_name} sample ids must be unique"
    return None


def training_input_error(train_data, train_targets, test_data, n_folds: int) -> str | None:
    """Return a readable reason when datasets cannot support stratified evaluation."""
    if not isinstance(n_folds, int) or isinstance(n_folds, bool) or n_folds < 2:
        return "n_folds must be an integer of at least 2"
    if not train_data:
        return "training dataset is empty"
    if len(train_data) != len(train_targets):
        return "training sample and label counts do not match"
    if not test_data:
        return "test dataset is empty"
    numeric_targets = []
    for target in train_targets:
        if isinstance(target, bool) or not isinstance(target, Real):
            return "training labels must contain only numeric binary values 0 and 1"
        try:
            numeric_target = float(target)
        except (OverflowError, TypeError, ValueError):
            return "training labels must contain only numeric binary values 0 and 1"
        if not isfinite(numeric_target) or numeric_target not in (0.0, 1.0):
            return "training labels must contain only numeric binary values 0 and 1"
        numeric_targets.append(numeric_target)
    class_counts = Counter(numeric_targets)
    if len(class_counts) < 2:
        return "training data must contain at least two classes"
    for index, (sample, target) in enumerate(zip(train_data, numeric_targets)):
        try:
            sample_target = float(sample["target"])
        except (KeyError, TypeError, ValueError, OverflowError, RuntimeError):
            return f"training sample {index} target must match its training label"
        if not isfinite(sample_target) or sample_target != target:
            return f"training sample {index} target must match its training label"
    for data, name in ((train_data, "training"), (test_data, "test")):
        error = _sample_id_error(data, name)
        if error:
            return error
    train_ids = {str(sample["id"]).strip() for sample in train_data}
    test_ids = {str(sample["id"]).strip() for sample in test_data}
    if train_ids & test_ids:
        return "training and test sample ids must be disjoint"

    if min(class_counts.values()) < n_folds:
        return f"each training class needs at least {n_folds} samples for stratified cross-validation"
    return None
