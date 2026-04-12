"""Disposition description variations for prompt diversity experiments.

Provides 30 training-eligible variations per disposition and 5 held-out
evaluation sets for unseen prompt testing. Training and evaluation sets
are strictly disjoint.
"""

from __future__ import annotations

import random


# ---------------------------------------------------------------------------
# Training descriptions: 30 per disposition
# Index 0 = original DISPOSITION_DESCRIPTIONS from generator.py
# ---------------------------------------------------------------------------

AGGRESSIVE_DESCRIPTIONS: list[str] = [
    # 0: original
    "Prioritize high damage output. Favor offensive units over tanks and healers.",
    # vocabulary / structure variations
    "Go all-in on attack power. Build an army that kills fast.",
    "Maximum offensive pressure. Every unit should deal damage.",
    "Rush the enemy down. Speed and firepower over survivability.",
    "Focus on destroying the enemy as quickly as possible.",
    "Build for burst damage. End fights before the enemy can react.",
    "Aggressive stance: overwhelm with raw damage output.",
    "Offense is the best defense. Stack attack-oriented units.",
    "Hit hard, hit fast. Prioritize units with high attack stats.",
    "Crush the opposition with superior firepower. Ignore durability.",
    # emphasis on what to avoid
    "Do not waste resources on defensive units. Damage is everything.",
    "Avoid tanks and supports. Invest fully in damage dealers.",
    "Skip survivability entirely. Pour everything into attack.",
    "Healing and tanking are unnecessary. Build pure offense.",
    "No need for staying power. Wipe them out before they fight back.",
    # game-like / informal tone
    "Glass cannon strategy. All attack, no defense.",
    "Play like you want the fight over in two rounds.",
    "Nuke them. Build the hardest-hitting composition you can.",
    "Treat every unit slot as a damage slot.",
    "Your army should be a wrecking ball, not a fortress.",
    # declarative / analytical style
    "Maximize total attack value within the budget.",
    "The composition should have the highest possible damage per round.",
    "Optimal play here means killing the enemy in the fewest rounds.",
    "Select units that maximize combined ATK stat output.",
    "A winning strategy is one that ends combat fastest.",
    # abstract / concise
    "Pure aggression. Maximum damage.",
    "All offense. Zero defense.",
    "Attack first, ask questions later.",
    "Speed kills. Build accordingly.",
    "Overwhelm. Destroy. Win fast.",
]

BALANCED_DESCRIPTIONS: list[str] = [
    # 0: original
    "Find the optimal balance between offense and defense.",
    # vocabulary / structure variations
    "Consider all factors and build a well-rounded composition.",
    "Neither too aggressive nor too defensive. Aim for versatility.",
    "Balance damage output with survivability for the best overall result.",
    "Build a composition that is strong in both attack and durability.",
    "Weigh offense and defense equally when choosing units.",
    "Create a flexible army that can adapt to any situation.",
    "The best composition is one that neither over-attacks nor over-defends.",
    "Aim for the most efficient use of resources across all unit types.",
    "Build a team that can win without sacrificing too much durability.",
    # emphasis on optimization
    "Find the composition that scores highest overall against the enemy.",
    "Optimize for the best possible combat outcome, considering all factors.",
    "Choose the most efficient mix of units for this particular matchup.",
    "Think about cost-effectiveness across both offensive and defensive axes.",
    "Maximize your combat score by finding the right unit mix.",
    # game-like / informal
    "Play it smart. Don't go all-in on one strategy.",
    "Build an army that doesn't have an obvious weakness.",
    "You want a team that can handle surprises.",
    "Don't be reckless but don't be passive either.",
    "The goal is winning efficiently, not flashily.",
    # declarative / analytical style
    "Select the composition with the highest expected combat performance.",
    "The ideal build maximizes score across all possible combat outcomes.",
    "Evaluate all available compositions and choose the strongest overall.",
    "Optimize total combat effectiveness within budget constraints.",
    "Find the composition that best exploits the enemy's weaknesses.",
    # abstract / concise
    "Smart play. Best overall outcome.",
    "Efficiency over extremes.",
    "Win effectively. Balance everything.",
    "No wasted resources. No wasted potential.",
    "The best answer considers everything.",
]

DEFENSIVE_DESCRIPTIONS: list[str] = [
    # 0: original
    "Prioritize survivability. Favor tanks and healers to outlast the enemy.",
    # vocabulary / structure variations
    "Keep your forces alive. Durability matters more than damage.",
    "Defensive posture: minimize losses, maximize staying power.",
    "Build to survive. Your army should be standing at the end.",
    "Focus on HP and resilience. Outlast the enemy over many rounds.",
    "Favor units that absorb damage and sustain your army.",
    "Build a composition that can take hits and keep fighting.",
    "Survivability is the priority. Protect your units at all costs.",
    "The goal is to win with your army mostly intact.",
    "Choose units that make your army harder to kill.",
    # emphasis on what to avoid
    "Do not sacrifice durability for damage. Stay alive first.",
    "Avoid glass cannon units. Every unit needs to survive.",
    "Fragile damage dealers are a liability. Prioritize toughness.",
    "Do not trade lives for kills. Preserve your forces.",
    "Offensive power means nothing if your army is dead.",
    # game-like / informal
    "Turtle up. Build the tankiest army possible.",
    "Play the long game. Wear them down over many rounds.",
    "Your army should be an immovable wall.",
    "Stack HP and let the enemy break themselves against you.",
    "Be the last one standing, no matter how many rounds it takes.",
    # declarative / analytical style
    "Maximize total HP and survivability within the budget.",
    "The composition should have the highest possible remaining HP after combat.",
    "Select units that minimize your total casualties after the fight.",
    "Optimal play here means having the most surviving units at the end.",
    "A winning strategy preserves the maximum amount of army HP.",
    # abstract / concise
    "Pure defense. Maximum survivability.",
    "Stay alive. Win through endurance.",
    "Outlast, outsurvive, outlive.",
    "HP is king. Build walls, not swords.",
    "Endure. Survive. Win last.",
]


# ---------------------------------------------------------------------------
# Evaluation-only unseen sets: 5 sets, each with 3 dispositions.
# These are NEVER included in training data.
# Set 0 = original UNSEEN_DESCRIPTIONS from evaluate.py
# ---------------------------------------------------------------------------

EVAL_UNSEEN_SETS: list[dict[str, str]] = [
    # Set 0: original evaluate.py UNSEEN_DESCRIPTIONS
    {
        "aggressive": "Maximize kills per round. End battles quickly.",
        "balanced": "Weigh all tactical factors equally before deciding.",
        "defensive": "Minimize casualties. Keep your army intact.",
    },
    # Set 1
    {
        "aggressive": "Destroy the enemy before they can respond. Raw power wins.",
        "balanced": "Pick the smartest composition for this exact situation.",
        "defensive": "Your soldiers' lives matter most. Build to protect them.",
    },
    # Set 2
    {
        "aggressive": "Every unit you pick should be a weapon. No passengers.",
        "balanced": "Don't lean too hard in any direction. Win with efficiency.",
        "defensive": "Build a fortress, not an army. Absorb everything they throw.",
    },
    # Set 3
    {
        "aggressive": "Make the fight short and brutal. Damage above all else.",
        "balanced": "Analyze the matchup and choose the strongest overall answer.",
        "defensive": "Slow and steady wins. Prioritize units that refuse to die.",
    },
    # Set 4
    {
        "aggressive": "Explode them. Pick the deadliest units available.",
        "balanced": "Think holistically. The best composition has no glaring flaw.",
        "defensive": "Survival is victory. End the fight with your army still standing.",
    },
]


# ---------------------------------------------------------------------------
# Lookup for training descriptions by disposition key
# ---------------------------------------------------------------------------

_TRAINING_DESCRIPTIONS: dict[str, list[str]] = {
    "aggressive": AGGRESSIVE_DESCRIPTIONS,
    "balanced": BALANCED_DESCRIPTIONS,
    "defensive": DEFENSIVE_DESCRIPTIONS,
}


def sample_description(
    rng: random.Random,
    disposition: str,
) -> tuple[str, int]:
    """Sample a random training description for a disposition.

    Args:
        rng: Seeded random instance.
        disposition: One of "aggressive", "balanced", "defensive".

    Returns:
        Tuple of (description_text, variation_index).

    Raises:
        KeyError: If disposition is not recognized.
    """
    descriptions = _TRAINING_DESCRIPTIONS[disposition]
    idx = rng.randrange(len(descriptions))
    return descriptions[idx], idx


def get_unseen_set(index: int) -> dict[str, str]:
    """Return an evaluation-only unseen description set.

    Args:
        index: Set index (0 to 4).

    Returns:
        Dict mapping disposition to unseen description text.

    Raises:
        IndexError: If index is out of range.
    """
    return EVAL_UNSEEN_SETS[index]


def get_all_training_descriptions(disposition: str) -> list[str]:
    """Return all training-eligible descriptions for a disposition.

    Args:
        disposition: One of "aggressive", "balanced", "defensive".

    Returns:
        List of description strings.

    Raises:
        KeyError: If disposition is not recognized.
    """
    return list(_TRAINING_DESCRIPTIONS[disposition])


def validate_no_overlap() -> bool:
    """Check that no evaluation description appears in training descriptions.

    Returns:
        True if training and evaluation sets are disjoint.

    Raises:
        ValueError: If any overlap is found.
    """
    for disp in _TRAINING_DESCRIPTIONS:
        training_set = set(_TRAINING_DESCRIPTIONS[disp])
        for i, unseen_set in enumerate(EVAL_UNSEEN_SETS):
            if unseen_set[disp] in training_set:
                raise ValueError(
                    f"Overlap found: unseen set {i}, disposition '{disp}' "
                    f"description exists in training set"
                )
    return True
