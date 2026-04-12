"""Tests for experiment manifest persistence and validation."""

from __future__ import annotations

import pytest

from src.experiment.hashing import HashMismatchError
from src.experiment.manifest import (
    DataStageRecord,
    EvaluationStageRecord,
    ExperimentManifest,
    TrainingStageRecord,
    new_manifest,
    now_utc_iso,
)


def _make_data(hash_: str = "a" * 64) -> DataStageRecord:
    return DataStageRecord(
        config_path="configs/data/d.yaml",
        config_hash="d" * 64,
        seed=42,
        output_path="data/",
        dataset_hash=hash_,
        n_samples=1000,
        created_at=now_utc_iso(),
    )


def _make_training(dataset_hash: str = "a" * 64) -> TrainingStageRecord:
    return TrainingStageRecord(
        config_path="configs/training/t.yaml",
        config_hash="t" * 64,
        seed=42,
        dataset_hash=dataset_hash,
        model_path="model/",
        final_train_loss=0.05,
        final_eval_loss=0.12,
        deterministic=True,
        created_at=now_utc_iso(),
    )


def test_new_manifest_sets_header() -> None:
    m = new_manifest(
        experiment_id="exp_017",
        rules_hash="r" * 64,
        rules_path="rules.snapshot.yaml",
    )
    assert m.experiment_id == "exp_017"
    assert m.rules_hash == "r" * 64
    assert m.created_at != ""


def test_save_and_load_roundtrip(tmp_path) -> None:
    m = new_manifest("exp_017", "r" * 64, "rules.snapshot.yaml")
    m.data = _make_data()
    m.training = _make_training()
    m.evaluations.append(EvaluationStageRecord(
        eval_type="standard",
        dataset_hash="a" * 64,
        model_path="model/",
        results_path="eval/standard.json",
        seeds_evaluated=[42],
        created_at=now_utc_iso(),
    ))
    path = tmp_path / "manifest.json"
    m.save(path)
    loaded = ExperimentManifest.load(path)
    assert loaded.experiment_id == m.experiment_id
    assert loaded.data.dataset_hash == "a" * 64
    assert loaded.training.dataset_hash == "a" * 64
    assert loaded.evaluations[0].eval_type == "standard"


def test_validate_passes_when_consistent() -> None:
    m = new_manifest("exp_017", "r" * 64, "rules.snapshot.yaml")
    m.data = _make_data("a" * 64)
    m.training = _make_training("a" * 64)
    m.evaluations.append(EvaluationStageRecord(
        eval_type="standard",
        dataset_hash="a" * 64,
        model_path="model/",
        results_path="eval/standard.json",
        seeds_evaluated=[42],
        created_at=now_utc_iso(),
    ))
    m.validate()


def test_validate_rejects_training_dataset_mismatch() -> None:
    m = new_manifest("exp_017", "r" * 64, "rules.snapshot.yaml")
    m.data = _make_data("a" * 64)
    m.training = _make_training("b" * 64)
    with pytest.raises(HashMismatchError):
        m.validate()


def test_validate_rejects_eval_with_unknown_dataset() -> None:
    m = new_manifest("exp_017", "r" * 64, "rules.snapshot.yaml")
    m.data = _make_data("a" * 64)
    m.training = _make_training("a" * 64)
    m.evaluations.append(EvaluationStageRecord(
        eval_type="standard",
        dataset_hash="zzz" * 16 + "z" * 16,
        model_path="model/",
        results_path="eval/x.json",
        seeds_evaluated=[42],
        created_at=now_utc_iso(),
    ))
    with pytest.raises(HashMismatchError):
        m.validate()


def test_validate_requires_rules_hash() -> None:
    m = ExperimentManifest(
        experiment_id="e",
        git_sha="",
        rules_hash="",
        rules_path="r.yaml",
    )
    with pytest.raises(ValueError):
        m.validate()


def test_validate_training_without_data_stage_fails() -> None:
    m = new_manifest("exp_017", "r" * 64, "rules.snapshot.yaml")
    m.training = _make_training("a" * 64)
    with pytest.raises(ValueError):
        m.validate()
