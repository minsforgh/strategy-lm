"""MLP baseline for strategy game unit production.

Trains a simple MLP on the same data as the LLM to serve as a
structural baseline. The MLP receives numeric features (enemy comp,
budget, terrain one-hot, disposition one-hot) and predicts unit counts.

Usage:
    python -m src.eval.mlp_baseline \
        --train data/generated/train.jsonl \
        --eval data/generated/eval.jsonl \
        --rules configs/rules/unit_rules.yaml \
        --seed 42 \
        --output results/mlp_baseline/
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy import stats

from src.datagen.engine import (
    Composition,
    comp_stat_sums,
    enumerate_compositions,
    fix_budget_overflow,
    score_all_compositions,
    score_combat,
    score_combat_detailed,
)
from src.datagen.rules import GameRules, load_rules

UNIT_NAMES: list[str] = []
TERRAIN_NAMES: list[str] = []
DISPOSITION_NAMES = ["aggressive", "balanced", "defensive"]


def _init_names(rules: GameRules) -> None:
    """Initialize global sorted name lists from rules."""
    global UNIT_NAMES, TERRAIN_NAMES
    UNIT_NAMES = sorted(rules.units.keys())
    TERRAIN_NAMES = sorted(rules.terrains.keys()) if rules.terrains else []


def _extract_features(meta: dict[str, Any]) -> np.ndarray:
    """Extract numeric feature vector from scenario metadata.

    Feature layout (16-dim for Phase 2):
        [0:7]   enemy_comp counts (sorted unit order)
        [7]     budget_gold
        [8]     budget_mana
        [9:13]  terrain one-hot (4 terrains)
        [13:16] disposition one-hot (3 dispositions)

    Args:
        meta: Scenario metadata dict.

    Returns:
        1-D numpy array of features.
    """
    enemy = meta["enemy_comp"]
    enemy_vec = [enemy.get(n, 0) for n in UNIT_NAMES]

    budget_vec = [meta["budget"], meta.get("budget_mana", 0)]

    terrain_oh = [0.0] * len(TERRAIN_NAMES)
    terrain = meta.get("terrain")
    if terrain and terrain in TERRAIN_NAMES:
        terrain_oh[TERRAIN_NAMES.index(terrain)] = 1.0

    disp_oh = [0.0] * len(DISPOSITION_NAMES)
    disp = meta.get("disposition", "balanced")
    if disp in DISPOSITION_NAMES:
        disp_oh[DISPOSITION_NAMES.index(disp)] = 1.0

    return np.array(enemy_vec + budget_vec + terrain_oh + disp_oh, dtype=np.float32)


def _extract_target(meta: dict[str, Any]) -> np.ndarray:
    """Extract target unit counts from disposition comp.

    Args:
        meta: Scenario metadata dict.

    Returns:
        1-D numpy array of unit counts (sorted unit order).
    """
    comp = meta["disposition_comp"]
    return np.array([comp.get(n, 0) for n in UNIT_NAMES], dtype=np.float32)


def load_dataset(
    path: str | Path,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Load JSONL and extract features/targets.

    Args:
        path: Path to JSONL file.

    Returns:
        Tuple of (features, targets, raw_metadata_list).
    """
    features_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    metas: list[dict[str, Any]] = []

    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            meta = row["metadata"]
            features_list.append(_extract_features(meta))
            targets_list.append(_extract_target(meta))
            metas.append(meta)

    return np.stack(features_list), np.stack(targets_list), metas


class StandardScaler:
    """Standardize numeric features, leaving one-hot columns untouched.

    Attributes:
        numeric_dims: Number of leading dimensions to scale.
        mean: Fitted mean for numeric dims.
        std: Fitted std for numeric dims.
    """

    def __init__(self, numeric_dims: int) -> None:
        self.numeric_dims = numeric_dims
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> StandardScaler:
        """Compute mean and std from training data.

        Args:
            X: Feature matrix (n_samples, n_features).

        Returns:
            self.
        """
        self.mean = X[:, :self.numeric_dims].mean(axis=0)
        self.std = X[:, :self.numeric_dims].std(axis=0)
        self.std[self.std < 1e-8] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply standardization.

        Args:
            X: Feature matrix.

        Returns:
            Scaled copy of X.
        """
        X_out = X.copy()
        X_out[:, :self.numeric_dims] = (
            (X_out[:, :self.numeric_dims] - self.mean) / self.std
        )
        return X_out


class MLPBaseline(nn.Module):
    """2-hidden-layer MLP for unit production prediction.

    Args:
        input_dim: Number of input features.
        hidden_dim: Hidden layer size.
        output_dim: Number of unit types.
    """

    def __init__(
        self, input_dim: int, hidden_dim: int = 128, output_dim: int = 7,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor (batch, input_dim).

        Returns:
            Output tensor (batch, output_dim).
        """
        return self.net(x)


def postprocess_output(
    raw_output: np.ndarray,
    rules: GameRules,
    budget_gold: int,
    budget_mana: int,
) -> Composition:
    """Convert MLP output to valid composition within budget.

    Steps: round -> clip(min=0) -> fix_budget_overflow.

    Args:
        raw_output: Raw MLP output (n_units,).
        rules: Game rules.
        budget_gold: Gold budget.
        budget_mana: Mana budget.

    Returns:
        Valid unit composition dict.
    """
    counts = np.clip(np.round(raw_output), 0, None).astype(int)
    comp = {UNIT_NAMES[i]: int(counts[i]) for i in range(len(UNIT_NAMES))}
    fixed, _ = fix_budget_overflow(comp, rules, budget_gold, budget_mana)
    return fixed


def train_mlp(
    train_X: np.ndarray,
    train_y: np.ndarray,
    eval_X: np.ndarray,
    eval_y: np.ndarray,
    seed: int = 42,
    max_epochs: int = 200,
    patience: int = 10,
    batch_size: int = 256,
    lr: float = 1e-3,
    hidden_dim: int = 128,
) -> MLPBaseline:
    """Train MLP with early stopping on eval loss.

    Args:
        train_X: Training features.
        train_y: Training targets.
        eval_X: Eval features.
        eval_y: Eval targets.
        seed: Random seed.
        max_epochs: Maximum training epochs.
        patience: Early stopping patience.
        batch_size: Mini-batch size.
        lr: Learning rate.
        hidden_dim: Hidden layer dimension.

    Returns:
        Tuple of (trained_model, training_log).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_dim = train_X.shape[1]
    output_dim = train_y.shape[1]

    model = MLPBaseline(input_dim, hidden_dim, output_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    train_X_t = torch.from_numpy(train_X).to(device)
    train_y_t = torch.from_numpy(train_y).to(device)
    eval_X_t = torch.from_numpy(eval_X).to(device)
    eval_y_t = torch.from_numpy(eval_y).to(device)

    best_eval_loss = float("inf")
    best_state = None
    best_epoch = 0
    epochs_no_improve = 0
    training_log: list[dict[str, Any]] = []

    n_train = len(train_X_t)
    indices = list(range(n_train))

    for epoch in range(max_epochs):
        model.train()
        random.shuffle(indices)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, n_train, batch_size):
            batch_idx = indices[start:start + batch_size]
            X_batch = train_X_t[batch_idx]
            y_batch = train_y_t[batch_idx]

            optimizer.zero_grad()
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        # Eval
        model.eval()
        with torch.no_grad():
            eval_pred = model(eval_X_t)
            eval_loss = criterion(eval_pred, eval_y_t).item()

        is_best = eval_loss < best_eval_loss
        if is_best:
            best_eval_loss = eval_loss
            best_epoch = epoch + 1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        avg_train_loss = epoch_loss / n_batches
        training_log.append({
            "epoch": epoch + 1,
            "train_loss": round(avg_train_loss, 6),
            "eval_loss": round(eval_loss, 6),
            "is_best": is_best,
        })

        if (epoch + 1) % 20 == 0 or is_best:
            print(f"  Epoch {epoch + 1:3d}: "
                  f"train_loss={avg_train_loss:.6f}, "
                  f"eval_loss={eval_loss:.6f}"
                  f"{' *' if is_best else ''}")

        if epochs_no_improve >= patience:
            print(f"  Early stopping at epoch {epoch + 1} "
                  f"(best eval_loss={best_eval_loss:.6f})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)
    return model, {
        "epochs": training_log,
        "best_epoch": best_epoch,
        "best_eval_loss": round(best_eval_loss, 6),
    }


def evaluate_mlp(
    model: MLPBaseline,
    eval_X: np.ndarray,
    eval_metas: list[dict[str, Any]],
    scaler: StandardScaler,
    rules: GameRules,
) -> dict[str, Any]:
    """Evaluate MLP predictions: optimality gap and disposition separation.

    Args:
        model: Trained MLP model.
        eval_X: Scaled eval features.
        eval_metas: Eval metadata list.
        scaler: Fitted scaler (for reference).
        rules: Game rules.

    Returns:
        Evaluation results dict.
    """
    device = next(model.parameters()).device
    model.eval()

    X_t = torch.from_numpy(eval_X).to(device)
    with torch.no_grad():
        raw_preds = model(X_t).cpu().numpy()

    # Per-row evaluation
    gaps: dict[str, list[float]] = defaultdict(list)
    rounds_lists: dict[str, list[int]] = defaultdict(list)
    hprem_lists: dict[str, list[float]] = defaultdict(list)

    for i, meta in enumerate(eval_metas):
        disp = meta["disposition"]
        budget_gold = meta["budget"]
        budget_mana = meta.get("budget_mana", 0)
        terrain_name = meta.get("terrain")
        terrain = rules.terrains.get(terrain_name) if terrain_name else None
        enemy = meta["enemy_comp"]

        comp = postprocess_output(raw_preds[i], rules, budget_gold, budget_mana)

        # Optimality gap + simulation-based metrics
        model_score, rounds, hp_remaining = score_combat_detailed(
            comp, enemy, rules, terrain=terrain,
        )
        optimal_score = meta.get("score_ratio", 1.0)
        if optimal_score > 0:
            gap = max(0.0, (optimal_score - model_score) / optimal_score)
        else:
            gap = 0.0
        gaps[disp].append(gap)

        rounds_lists[disp].append(rounds)
        hprem_lists[disp].append(hp_remaining)

    # Aggregate gaps
    gap_results = {}
    for disp in DISPOSITION_NAMES:
        if gaps[disp]:
            g = gaps[disp]
            gap_results[disp] = {
                "mean": round(np.mean(g), 4),
                "median": round(np.median(g), 4),
                "p95": round(np.percentile(g, 95), 4),
                "count": len(g),
            }

    # Disposition separation (paired t-test, simulation-based axes)
    separation = {}
    pairs = [
        ("aggressive", "balanced", "rounds"),
        ("defensive", "balanced", "hprem"),
        ("aggressive", "defensive", "rounds"),
    ]
    for disp_a, disp_b, metric in pairs:
        if metric == "rounds":
            vals_a = rounds_lists[disp_a]
            vals_b = rounds_lists[disp_b]
        else:
            vals_a = hprem_lists[disp_a]
            vals_b = hprem_lists[disp_b]

        n = min(len(vals_a), len(vals_b))
        if n > 1:
            t_stat, p_val = stats.ttest_rel(vals_a[:n], vals_b[:n])
            separation[f"{disp_a}_vs_{disp_b}_{metric}"] = {
                "t_stat": round(float(t_stat), 2),
                "p_value": float(p_val),
                "significant": bool(p_val < 0.0167),
                "n": n,
            }

    return {
        "optimality_gap": gap_results,
        "separation": separation,
    }


def main() -> None:
    """CLI entry point for MLP baseline training and evaluation."""
    parser = argparse.ArgumentParser(
        description="MLP baseline for strategy game unit production",
    )
    parser.add_argument("--train", type=str, required=True, help="Train JSONL")
    parser.add_argument("--eval", type=str, required=True, help="Eval JSONL")
    parser.add_argument("--rules", type=str, required=True, help="Rules YAML")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--output", type=str, default="results/mlp_baseline/")
    args = parser.parse_args()

    rules = load_rules(args.rules)
    _init_names(rules)

    print("=== MLP Baseline ===")
    print(f"Units: {UNIT_NAMES}")
    print(f"Terrains: {TERRAIN_NAMES}")

    # Load data
    print(f"\nLoading train: {args.train}")
    train_X, train_y, train_metas = load_dataset(args.train)
    print(f"  {len(train_X)} rows, {train_X.shape[1]} features")

    print(f"Loading eval: {args.eval}")
    eval_X, eval_y, eval_metas = load_dataset(args.eval)
    print(f"  {len(eval_X)} rows, {eval_X.shape[1]} features")

    # Scale numeric features (enemy 7 + budget 2 = 9)
    numeric_dims = len(UNIT_NAMES) + 2
    scaler = StandardScaler(numeric_dims).fit(train_X)
    train_X_scaled = scaler.transform(train_X)
    eval_X_scaled = scaler.transform(eval_X)

    # Train
    print(f"\nTraining MLP (hidden={args.hidden_dim}, "
          f"max_epochs={args.max_epochs}, patience={args.patience})")
    model, train_log = train_mlp(
        train_X_scaled, train_y,
        eval_X_scaled, eval_y,
        seed=args.seed,
        max_epochs=args.max_epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
    )

    # Evaluate
    print("\nEvaluating...")
    results = evaluate_mlp(model, eval_X_scaled, eval_metas, scaler, rules)

    # Print results
    print("\n=== Optimality Gap ===")
    for disp, gap in results["optimality_gap"].items():
        print(f"  {disp}: mean={gap['mean']}, median={gap['median']}, "
              f"p95={gap['p95']}, n={gap['count']}")

    print("\n=== Disposition Separation ===")
    for pair, sep in results["separation"].items():
        sig = "YES" if sep["significant"] else "no"
        print(f"  {pair}: t={sep['t_stat']}, p={sep['p_value']:.6f}, "
              f"significant={sig}")

    # Save results
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "mlp_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {results_path}")

    # Save training log
    log_path = output_dir / "mlp_training_log.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(train_log, f, indent=2, ensure_ascii=False)
    print(f"Training log saved to {log_path}")

    # Save model
    model_path = output_dir / "mlp_model.pt"
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    main()
