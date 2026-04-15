"""Canonical experiment runner — single entry point for data/train/eval.

The runner is the **only** path that creates and maintains a manifest.
Any experiment launched via this runner has a verifiable chain of
hashes from ``rules.yaml`` through dataset and model to evaluation
outputs. Legacy CLIs continue to function but do not produce manifests
and therefore do not constitute canonical results.

Directory layout created per experiment::

    experiments/<exp_id>/
        manifest.json
        rules.snapshot.yaml
        data/                   (dataset files)
        model/                  (adapter + training log)
        eval/                   (evaluation result JSONs)
        logs/                   (stdout redirected here)

CLI::

    python -m src.experiment.runner \\
        --config configs/experiment/exp_017.yaml \\
        [--stages data,train,eval]   # subset; default all

Experiment config (YAML) schema::

    experiment_id: exp_017
    rules_path: configs/rules/unit_rules.yaml

    data:
      count: 12000
      seed: 42
      difficulty: balanced
      train_ratio: 0.75
      multi_turn: true
      prompt_diversity: true
      num_workers: 12
      # budget_gold_range and budget_mana_range optional

    training:
      config_path: configs/training/train_config_multiturn.yaml
      seed: 42
      deterministic: false

    evaluations:
      - type: standard
        seed: 42
        num_scenarios: 2000
      - type: adaptation
        seed: 42
        num_pairs: 500
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from src.experiment.hashing import (
    HashMismatchError,
    sha256_dict,
    sha256_file,
    verify_file_hash,
)
from src.experiment.manifest import (
    ExperimentManifest,
    new_manifest,
)
from src.experiment.pipeline import (
    build_data_record,
    build_evaluation_record,
    build_training_record,
    compute_dataset_hash,
    snapshot_rules,
    write_json,
)


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


class ExperimentRunner:
    """Orchestrates data/train/eval stages and maintains the manifest.

    Attributes:
        config: Parsed experiment configuration.
        exp_dir: Root directory for this experiment.
        manifest: Current manifest state (in-memory).
    """

    def __init__(self, config_path: str | Path):
        self.config_path = Path(config_path)
        self.config = _load_yaml(self.config_path)
        self.experiment_id: str = self.config["experiment_id"]
        self.rules_path = Path(self.config["rules_path"])
        self.exp_dir = Path("experiments") / self.experiment_id
        self.manifest: ExperimentManifest | None = None

    # --- setup -----------------------------------------------------------

    def prepare(self) -> None:
        """Create the experiment directory and initialize the manifest.

        Idempotent: if manifest already exists, loads it (allows
        resuming). Hard-fails if an existing manifest has a
        rules_hash that no longer matches the current rules file.
        """
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("data", "model", "eval", "logs"):
            (self.exp_dir / sub).mkdir(exist_ok=True)

        manifest_path = self.exp_dir / "manifest.json"
        rules_snapshot = self.exp_dir / "rules.snapshot.yaml"

        if manifest_path.exists():
            existing = ExperimentManifest.load(manifest_path)
            # Verify the snapshot still matches what the manifest claims
            verify_file_hash(rules_snapshot, existing.rules_hash)
            # Verify current rules.yaml matches the snapshot
            current_hash = sha256_file(self.rules_path)
            if current_hash != existing.rules_hash:
                raise HashMismatchError(
                    f"Current {self.rules_path} hash differs from manifest "
                    f"rules_hash. To run with new rules, create a new "
                    f"experiment_id.\n"
                    f"  manifest: {existing.rules_hash}\n"
                    f"  current:  {current_hash}",
                )
            self.manifest = existing
            print(f"Resumed manifest: {manifest_path}")
            return

        rules_hash = snapshot_rules(self.rules_path, rules_snapshot)
        self.manifest = new_manifest(
            experiment_id=self.experiment_id,
            rules_hash=rules_hash,
            rules_path=str(rules_snapshot.relative_to(self.exp_dir)),
        )
        self._save()
        print(f"Initialized experiment: {self.exp_dir}")
        print(f"  rules_hash: {rules_hash[:12]}...")

    def _save(self) -> None:
        assert self.manifest is not None
        self.manifest.save(self.exp_dir / "manifest.json")

    # --- stage: data ----------------------------------------------------

    def run_data_stage(self) -> None:
        """Generate the dataset and record the data stage in the manifest."""
        assert self.manifest is not None
        data_cfg = self.config["data"]
        seed = int(data_cfg["seed"])
        output_dir = self.exp_dir / "data"

        # Late import to keep manifest-only operations lightweight.
        from src.datagen.prompt_variations import validate_no_overlap
        from src.datagen.rules import load_rules
        from src.datagen.generator import generate_dataset

        # D-305: enforce train/eval textual disjointness for prompt diversity.
        if data_cfg.get("prompt_diversity"):
            if not validate_no_overlap():
                raise RuntimeError(
                    "prompt_variations: train and eval sets overlap. "
                    "Fix EVAL_UNSEEN_SETS or AGGRESSIVE_DESCRIPTIONS etc.",
                )

        rules = load_rules(self.rules_path)
        budget_gold_range = (
            tuple(data_cfg["budget_gold_range"])
            if data_cfg.get("budget_gold_range") else None
        )
        budget_mana_range = (
            tuple(data_cfg["budget_mana_range"])
            if data_cfg.get("budget_mana_range") else None
        )

        summary = generate_dataset(
            rules=rules,
            count=int(data_cfg["count"]),
            seed=seed,
            difficulty=data_cfg.get("difficulty", "balanced"),
            train_ratio=float(data_cfg.get("train_ratio", 0.75)),
            output_dir=output_dir,
            budget_gold_range=budget_gold_range,
            budget_mana_range=budget_mana_range,
            dispositions=data_cfg.get("dispositions"),
            disposition_threshold=float(
                data_cfg.get("disposition_threshold", 0.7),
            ),
            prompt_diversity=bool(data_cfg.get("prompt_diversity", False)),
            multi_turn=bool(data_cfg.get("multi_turn", False)),
            num_workers=int(data_cfg.get("num_workers", 1)),
            rules_path=str(self.rules_path),
        )

        # Enrich and persist metadata.json — the stable hashing target.
        metadata = {
            "experiment_id": self.experiment_id,
            "rules_hash": self.manifest.rules_hash,
            "data_config": data_cfg,
            "config_hash": sha256_dict(data_cfg),
            "summary": summary,
        }
        write_json(output_dir / "metadata.json", metadata)

        dataset_hash = compute_dataset_hash(output_dir)
        n_samples = int(summary.get("total_rows", summary.get("total", 0)))

        self.manifest.data = build_data_record(
            config_path=str(self.config_path),
            config=data_cfg,
            seed=seed,
            output_path=str(output_dir.relative_to(self.exp_dir)),
            dataset_hash=dataset_hash,
            n_samples=n_samples,
        )
        self._save()
        print(f"  data stage complete. dataset_hash={dataset_hash[:12]}... "
              f"n_samples={n_samples}")

    # --- stage: training -------------------------------------------------

    def run_training_stage(self) -> None:
        """Train the model. Requires data stage complete."""
        assert self.manifest is not None
        if self.manifest.data is None:
            raise RuntimeError(
                "training stage requires data stage to be complete first",
            )

        train_cfg_path = self.config["training"]["config_path"]
        train_cfg = _load_yaml(train_cfg_path)
        # Inject data paths from the experiment dir
        data_dir = self.exp_dir / self.manifest.data.output_path
        train_cfg.setdefault("data", {})
        train_cfg["data"]["train_path"] = str(data_dir / "train.jsonl")
        train_cfg["data"]["eval_path"] = str(data_dir / "eval.jsonl")
        # Redirect training output into the experiment model dir
        train_cfg.setdefault("output", {})
        train_cfg["output"]["dir"] = str(self.exp_dir / "model")
        train_cfg.setdefault("training", {})
        train_cfg["training"]["seed"] = int(self.config["training"]["seed"])

        # D-109: opt-in CUDA determinism before any CUDA work happens.
        deterministic = bool(self.config["training"].get("deterministic", False))
        if deterministic:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            import torch
            torch.use_deterministic_algorithms(True, warn_only=False)
            print("  CUDA determinism: ENABLED (D-109)")

        # C3 mitigation: PyTorch expandable-segments allocator prevents the
        # post-eval memory-reservation explosion (27 GB -> 40 GB observed in
        # exp_c3_scale_fixed_001 step 120). The default caching allocator
        # cannot re-serve eval-released memory to post-eval training steps
        # whose footprint differs, so it requests new OS-level segments
        # and leaves old ones pinned. expandable_segments avoids this by
        # growing existing segments instead of allocating new ones.
        # Ref: https://pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf
        if self.config["training"].get("expandable_segments", True):
            existing = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
            if "expandable_segments" not in existing:
                val = "expandable_segments:True"
                os.environ["PYTORCH_CUDA_ALLOC_CONF"] = (
                    f"{existing},{val}" if existing else val
                )
                print(f"  PYTORCH_CUDA_ALLOC_CONF={os.environ['PYTORCH_CUDA_ALLOC_CONF']}")

        from src.training.train import train

        log_data = train(
            config=train_cfg,
            config_path=train_cfg_path,
            resume_from=None,
        )

        # train() creates models/<exp_dir>/exp_XXX/ under output.dir
        # Find the adapter it produced.
        model_exp_id = log_data.get("experiment_id", "")
        model_path = self.exp_dir / "model" / model_exp_id / "adapter"

        self.manifest.training = build_training_record(
            config_path=train_cfg_path,
            config=train_cfg,
            seed=int(self.config["training"]["seed"]),
            dataset_hash=self.manifest.data.dataset_hash,
            model_path=str(model_path.relative_to(self.exp_dir)),
            final_train_loss=log_data.get("train_loss"),
            final_eval_loss=log_data.get("eval_loss"),
            deterministic=deterministic,
        )
        self._save()
        print(f"  training stage complete. model={model_path.name}")

    # --- stage: evaluation ----------------------------------------------

    def run_evaluation_stage(self) -> None:
        """Run each configured evaluation.

        Either an internal training stage must be complete OR the config
        must provide an ``external_model`` block (adapter + eval data
        from a different experiment, e.g. legacy exp_016 reuse).
        """
        assert self.manifest is not None
        external = self.config.get("external_model")

        if external is not None:
            model_abs_path = Path(external["adapter_path"]).resolve()
            dataset_hash = sha256_file(Path(external["eval_data_path"]))
        else:
            if self.manifest.training is None:
                raise RuntimeError(
                    "evaluation stage requires training stage to be "
                    "complete or `external_model` to be configured",
                )
            model_abs_path = self.exp_dir / self.manifest.training.model_path
            dataset_hash = self.manifest.training.dataset_hash

        for ev_cfg in self.config.get("evaluations", []):
            eval_type = ev_cfg["type"]
            seed = int(ev_cfg.get("seed", 42))
            if eval_type == "standard":
                self._run_standard_eval(ev_cfg, model_abs_path, dataset_hash,
                                        seed)
            elif eval_type == "adaptation":
                self._run_adaptation_eval(ev_cfg, model_abs_path,
                                          dataset_hash, seed)
            elif eval_type == "directability":
                self._run_directability_eval(ev_cfg, model_abs_path,
                                             dataset_hash, seed)
            else:
                raise ValueError(f"Unknown evaluation type: {eval_type}")

        self._save()

    def _run_standard_eval(
        self,
        ev_cfg: dict[str, Any],
        model_path: Path,
        dataset_hash: str,
        seed: int,
    ) -> None:
        from src.datagen.rules import load_rules
        from src.eval.evaluate import (
            load_eval_data,
            load_model,
            run_evaluation,
        )

        rules = load_rules(self.rules_path)
        eval_data_path = (
            self.exp_dir / self.manifest.data.output_path / "eval.jsonl"
        )
        scenarios = load_eval_data(eval_data_path)
        n = int(ev_cfg.get("num_scenarios", len(scenarios)))
        if n < len(scenarios):
            scenarios = scenarios[:n]
        model, tokenizer = load_model(str(model_path))
        out_path = self.exp_dir / "eval" / "standard.json"
        run_evaluation(
            model=model,
            tokenizer=tokenizer,
            scenarios=scenarios,
            rules=rules,
            output_path=str(out_path),
            batch_size=int(ev_cfg.get("batch_size", 16)),
            verbose=False,
        )
        self.manifest.evaluations.append(build_evaluation_record(
            eval_type="standard",
            dataset_hash=dataset_hash,
            model_path=str(model_path.relative_to(self.exp_dir)),
            results_path=str(out_path.relative_to(self.exp_dir)),
            seeds_evaluated=[seed],
        ))

    def _run_adaptation_eval(
        self,
        ev_cfg: dict[str, Any],
        model_path: Path,
        dataset_hash: str,
        seed: int,
    ) -> None:
        from src.eval.adaptation import run_adaptation_eval

        out_path = self.exp_dir / "eval" / "adaptation.json"
        run_adaptation_eval(
            model_path=str(model_path),
            rules_path=str(self.rules_path),
            output_path=str(out_path),
            num_pairs=int(ev_cfg.get("num_pairs", 500)),
            seed=seed,
            batch_size=int(ev_cfg.get("batch_size", 16)),
            disposition=ev_cfg.get("disposition", "balanced"),
        )
        self.manifest.evaluations.append(build_evaluation_record(
            eval_type="adaptation",
            dataset_hash=dataset_hash,
            model_path=str(model_path.relative_to(self.exp_dir)),
            results_path=str(out_path.relative_to(self.exp_dir)),
            seeds_evaluated=[seed],
        ))

    def _run_directability_eval(
        self,
        ev_cfg: dict[str, Any],
        model_path: Path,
        dataset_hash: str,
        seed: int,
    ) -> None:
        from src.datagen.rules import load_rules
        from src.eval.directability import (
            load_novel_instructions,
            run_directability,
            write_directability_json,
        )
        from src.eval.evaluate import load_eval_data, load_model

        rules = load_rules(self.rules_path)
        external = self.config.get("external_model")
        if external is not None:
            eval_data_path = Path(external["eval_data_path"])
        else:
            eval_data_path = (
                self.exp_dir / self.manifest.data.output_path / "eval.jsonl"
            )
        scenarios = load_eval_data(eval_data_path)
        novel_path = ev_cfg["novel_instructions_path"]
        novel = load_novel_instructions(novel_path)

        if external is not None and external.get("base_model_id"):
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            base_id = external["base_model_id"]
            tokenizer = AutoTokenizer.from_pretrained(base_id)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(
                base_id,
                torch_dtype=torch.bfloat16,
                device_map="auto",
            )
            model.eval()
            print(f"Loaded BASE model (no adapter): {base_id}")
        else:
            model, tokenizer = load_model(str(model_path))
        report = run_directability(
            model=model,
            tokenizer=tokenizer,
            rules=rules,
            eval_scenarios=scenarios,
            novel_instructions=novel,
            seed=seed,
            a1_scenarios=int(ev_cfg.get("a1_scenarios", 3)),
            a2_scenarios=int(ev_cfg.get("a2_scenarios", 100)),
            a3_scenarios=int(ev_cfg.get("a3_scenarios", 100)),
            a4_scenarios=int(ev_cfg.get("a4_scenarios", 3)),
            batch_size=int(ev_cfg.get("batch_size", 16)),
            max_new_tokens=int(ev_cfg.get("max_new_tokens", 64)),
        )
        out_path = self.exp_dir / "eval" / "directability.json"
        write_directability_json(report, out_path)

        # Use a relative path when adapter is inside exp_dir; otherwise
        # store the absolute path (external_model case).
        try:
            stored_model_path = str(model_path.relative_to(self.exp_dir))
        except ValueError:
            stored_model_path = str(model_path)
        self.manifest.evaluations.append(build_evaluation_record(
            eval_type="directability",
            dataset_hash=dataset_hash,
            model_path=stored_model_path,
            results_path=str(out_path.relative_to(self.exp_dir)),
            seeds_evaluated=[seed],
        ))


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Canonical experiment runner. Maintains a manifest binding "
            "rules, dataset, model, and evaluation results."
        ),
    )
    parser.add_argument("--config", required=True, type=str,
                        help="Path to experiment YAML.")
    parser.add_argument("--stages", type=str, default="data,train,eval",
                        help="Comma-separated stages to run.")
    args = parser.parse_args()

    stages = {s.strip() for s in args.stages.split(",") if s.strip()}
    runner = ExperimentRunner(args.config)
    runner.prepare()

    if "data" in stages:
        print("== data stage ==")
        runner.run_data_stage()
    if "train" in stages:
        print("== training stage ==")
        runner.run_training_stage()
    if "eval" in stages:
        print("== evaluation stage ==")
        runner.run_evaluation_stage()

    print(f"\nDone. Manifest: {runner.exp_dir}/manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
