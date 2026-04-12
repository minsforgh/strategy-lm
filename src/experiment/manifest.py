"""Experiment manifest: canonical binding between pipeline stages.

A manifest is the single source of truth for an experiment. Each stage
(data -> train -> eval) reads its upstream manifest, verifies hash
consistency, and writes its own stage record. Mismatches hard-fail.

This prevents the pre-canonical pattern where rules.yaml could be edited
between data generation and training without invalidating the dataset.

Manifest location convention:
    experiments/<exp_id>/manifest.json

The manifest is committed to git (unlike the heavy artifacts it points
at); it acts as the durable, reviewable record of what was run.

Reference:
    MLflow Tracking, Weights & Biases Runs, DVC: all use a
    manifest-plus-content-addressed-artifact pattern. This module is a
    minimal project-local version of that pattern.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.experiment.hashing import HashMismatchError

MANIFEST_SCHEMA_VERSION = 1


@dataclass
class DataStageRecord:
    """Record for the data generation stage.

    Attributes:
        config_path: Relative path to the data generation config used.
        config_hash: SHA256 of the config content.
        seed: RNG seed (data generation).
        output_path: Relative path to the generated dataset directory.
        dataset_hash: SHA256 over dataset metadata (not individual rows).
        n_samples: Total sample count.
        created_at: ISO-8601 UTC timestamp.
    """

    config_path: str
    config_hash: str
    seed: int
    output_path: str
    dataset_hash: str
    n_samples: int
    created_at: str


@dataclass
class TrainingStageRecord:
    """Record for the training stage."""

    config_path: str
    config_hash: str
    seed: int
    dataset_hash: str  # must match data stage's dataset_hash
    model_path: str
    final_train_loss: float | None
    final_eval_loss: float | None
    deterministic: bool
    created_at: str


@dataclass
class EvaluationStageRecord:
    """Record for an evaluation stage.

    Multiple evaluations can be attached to one manifest (standard eval,
    adaptation eval, MLP baseline comparison).
    """

    eval_type: str  # "standard" | "adaptation" | "mlp_baseline"
    dataset_hash: str  # which dataset was used
    model_path: str  # which model was evaluated (may be empty for baselines)
    results_path: str
    seeds_evaluated: list[int]
    created_at: str


@dataclass
class ExperimentManifest:
    """Canonical manifest for a single experiment.

    Invariants enforced by ``validate``:
        - rules_hash is set.
        - if training is set, training.dataset_hash == data.dataset_hash.
        - if any evaluation is set, its dataset_hash matches training or
          data stage (explicit choice).
    """

    experiment_id: str
    git_sha: str
    rules_hash: str
    rules_path: str  # snapshot path relative to experiment dir
    schema_version: int = MANIFEST_SCHEMA_VERSION
    created_at: str = ""

    data: DataStageRecord | None = None
    training: TrainingStageRecord | None = None
    evaluations: list[EvaluationStageRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to plain dict (for JSON dump)."""
        return asdict(self)

    def save(self, path: str | Path) -> None:
        """Write manifest as pretty-printed JSON.

        Args:
            path: Destination path.
        """
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path) -> ExperimentManifest:
        """Load a manifest from disk.

        Args:
            path: Manifest JSON path.

        Returns:
            Parsed manifest.

        Raises:
            FileNotFoundError: If path missing.
            ValueError: If schema version mismatch.
        """
        p = Path(path)
        with p.open(encoding="utf-8") as f:
            raw = json.load(f)
        version = raw.get("schema_version", 0)
        if version != MANIFEST_SCHEMA_VERSION:
            raise ValueError(
                f"Manifest schema version {version} != "
                f"expected {MANIFEST_SCHEMA_VERSION}",
            )
        data = (
            DataStageRecord(**raw["data"])
            if raw.get("data") is not None
            else None
        )
        training = (
            TrainingStageRecord(**raw["training"])
            if raw.get("training") is not None
            else None
        )
        evaluations = [
            EvaluationStageRecord(**ev)
            for ev in raw.get("evaluations", [])
        ]
        return cls(
            experiment_id=raw["experiment_id"],
            git_sha=raw["git_sha"],
            rules_hash=raw["rules_hash"],
            rules_path=raw["rules_path"],
            schema_version=version,
            created_at=raw.get("created_at", ""),
            data=data,
            training=training,
            evaluations=evaluations,
        )

    def validate(self) -> None:
        """Check cross-stage hash consistency.

        Raises:
            HashMismatchError: On any cross-stage inconsistency.
            ValueError: On missing required fields.
        """
        if not self.rules_hash:
            raise ValueError("rules_hash must be set on every manifest")

        if self.training is not None:
            if self.data is None:
                raise ValueError(
                    "training stage set but data stage missing — "
                    "cannot verify dataset_hash",
                )
            if self.training.dataset_hash != self.data.dataset_hash:
                raise HashMismatchError(
                    f"training.dataset_hash ({self.training.dataset_hash}) "
                    f"!= data.dataset_hash ({self.data.dataset_hash})",
                )

        for ev in self.evaluations:
            candidates = []
            if self.data is not None:
                candidates.append(self.data.dataset_hash)
            if self.training is not None:
                candidates.append(self.training.dataset_hash)
            if candidates and ev.dataset_hash not in candidates:
                raise HashMismatchError(
                    f"evaluation ({ev.eval_type}) dataset_hash "
                    f"{ev.dataset_hash} matches neither data nor training "
                    f"hash on this manifest",
                )


def now_utc_iso() -> str:
    """Return current UTC time as ISO-8601 (seconds precision)."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def current_git_sha() -> str:
    """Return current HEAD git SHA (short form). Empty string if unavailable.

    Captures working-tree state indicator: appends ``-dirty`` if there
    are uncommitted changes, to prevent claims of clean reproducibility
    on ad-hoc runs.
    """
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = subprocess.call(
            ["git", "diff", "--quiet", "HEAD"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if dirty != 0:
            sha += "-dirty"
        return sha
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def new_manifest(
    experiment_id: str,
    rules_hash: str,
    rules_path: str,
) -> ExperimentManifest:
    """Create a fresh manifest with timestamp and git SHA captured.

    Args:
        experiment_id: Human-readable experiment identifier.
        rules_hash: SHA256 of the rules YAML.
        rules_path: Relative path to the rules snapshot within the
            experiment directory.

    Returns:
        Manifest with header filled, stages empty.
    """
    return ExperimentManifest(
        experiment_id=experiment_id,
        git_sha=current_git_sha(),
        rules_hash=rules_hash,
        rules_path=rules_path,
        created_at=now_utc_iso(),
    )
