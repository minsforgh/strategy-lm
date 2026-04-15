"""Intent vector schema, parsing, validation, and constraint matching.

Used by Option D pipeline (SPEC-015):
    - Anchor / training data validation
    - LLM output parsing (JSON -> IntentVector)
    - Constraint range checking (does output fall within anchor's range?)
    - Simulator scoring input
"""

from src.intent.schema import (
    Intent,
    IntentConstraints,
    UNIT_NAMES,
    SYNERGY_NAMES,
    parse_intent_json,
    validate_intent_dict,
    intent_satisfies_constraints,
    sample_intent_in_constraints,
    constraints_from_dict,
)

__all__ = [
    "Intent",
    "IntentConstraints",
    "UNIT_NAMES",
    "SYNERGY_NAMES",
    "parse_intent_json",
    "validate_intent_dict",
    "intent_satisfies_constraints",
    "sample_intent_in_constraints",
    "constraints_from_dict",
]
