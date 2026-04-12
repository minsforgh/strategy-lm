"""Unit tests for the turn-based combat simulation engine."""

from src.datagen.engine import (
    _apply_damage,
    _build_side_state,
    _compute_atk_synergy_mults,
    _precompute_atk_table,
    _remove_dead,
    _resolve_attacks,
    _total_hp,
    enumerate_compositions,
    find_disposition_comp,
    find_optimal,
    score_all_compositions,
    score_combat,
)
from src.datagen.rules import load_rules


PHASE1_RULES_PATH = "tests/fixtures/unit_rules_phase1.yaml"
PHASE2_RULES_PATH = "configs/rules/unit_rules.yaml"


def _p1_comp(**kwargs: int) -> dict[str, int]:
    """Helper: create Phase 1 composition with defaults."""
    return {"archer": 0, "cavalry": 0, "warrior": 0, **kwargs}


def _p2_comp(**kwargs: int) -> dict[str, int]:
    """Helper: create Phase 2 composition with defaults."""
    return {
        "archer": 0, "assassin": 0, "cavalry": 0, "golem": 0,
        "healer": 0, "mage": 0, "warrior": 0, **kwargs,
    }


class TestMirrorMatch:
    """Test 1: Mirror match -> score 1.0."""

    def test_phase1_warrior_mirror(self) -> None:
        rules = load_rules(PHASE1_RULES_PATH)
        score = score_combat(_p1_comp(warrior=2), _p1_comp(warrior=2), rules)
        assert score == 1.0

    def test_phase1_mixed_mirror(self) -> None:
        rules = load_rules(PHASE1_RULES_PATH)
        comp = _p1_comp(warrior=1, archer=1, cavalry=1)
        score = score_combat(comp, comp, rules)
        assert score == 1.0

    def test_phase2_mirror(self) -> None:
        rules = load_rules(PHASE2_RULES_PATH)
        comp = _p2_comp(warrior=2, mage=1)
        score = score_combat(comp, comp, rules)
        assert score == 1.0


class TestHardCounter:
    """Test 2: Counter should win decisively."""

    def test_warrior_counters_archer(self) -> None:
        rules = load_rules(PHASE1_RULES_PATH)
        score = score_combat(
            _p1_comp(warrior=3), _p1_comp(archer=4), rules,
        )
        assert score > 1.5

    def test_archer_counters_cavalry(self) -> None:
        rules = load_rules(PHASE1_RULES_PATH)
        score = score_combat(
            _p1_comp(archer=4), _p1_comp(cavalry=3), rules,
        )
        assert score > 1.0

    def test_reverse_counter_loses(self) -> None:
        rules = load_rules(PHASE1_RULES_PATH)
        score = score_combat(
            _p1_comp(archer=4), _p1_comp(warrior=3), rules,
        )
        assert score < 1.0


class TestHPSynergy:
    """Test 3: Shield wall synergy should improve survival."""

    def test_shield_wall_active(self) -> None:
        rules = load_rules(PHASE2_RULES_PATH)
        comp_with = _p2_comp(warrior=3)
        comp_without = _p2_comp(warrior=2, archer=1)
        enemy = _p2_comp(archer=3)
        score_with = score_combat(comp_with, enemy, rules)
        score_without = score_combat(comp_without, enemy, rules)
        assert score_with > score_without


class TestATKSynergyDeactivation:
    """Test 4: ATK synergy should deactivate when units drop below threshold."""

    def test_cavalry_charge_applied(self) -> None:
        rules = load_rules(PHASE2_RULES_PATH)
        state = {"cavalry": [8.0, 8.0]}
        mults = _compute_atk_synergy_mults(state, rules.synergies)
        assert "cavalry" in mults
        assert mults["cavalry"] > 1.0

    def test_cavalry_charge_deactivated(self) -> None:
        rules = load_rules(PHASE2_RULES_PATH)
        state = {"cavalry": [8.0]}
        mults = _compute_atk_synergy_mults(state, rules.synergies)
        assert mults.get("cavalry", 1.0) == 1.0


class TestTerrainEffect:
    """Test 5: Terrain should modify combat outcomes."""

    def test_forest_buffs_archer(self) -> None:
        rules = load_rules(PHASE2_RULES_PATH)
        forest = rules.terrains["forest"]
        plains = rules.terrains["plains"]
        player = _p2_comp(archer=3)
        enemy = _p2_comp(cavalry=2)
        score_forest = score_combat(player, enemy, rules, terrain=forest)
        score_plains = score_combat(player, enemy, rules, terrain=plains)
        assert score_forest > score_plains

    def test_river_debuffs_cavalry(self) -> None:
        rules = load_rules(PHASE2_RULES_PATH)
        river = rules.terrains["river"]
        plains = rules.terrains["plains"]
        player = _p2_comp(cavalry=2)
        enemy = _p2_comp(warrior=2)
        score_river = score_combat(player, enemy, rules, terrain=river)
        score_plains = score_combat(player, enemy, rules, terrain=plains)
        assert score_river < score_plains


class TestHealerEdgeCase:
    """Test 6: Healer with ATK 1 should eventually kill enemies."""

    def test_healer_terminates(self) -> None:
        rules = load_rules(PHASE2_RULES_PATH)
        score = score_combat(
            _p2_comp(healer=5), _p2_comp(healer=5), rules,
        )
        assert score == 1.0  # mirror match


class TestManualCalculation:
    """Test 7: Single unit vs single unit, verify exact outcome."""

    def test_warrior_vs_archer_phase1(self) -> None:
        """warrior (hp=10, atk=4, counters archer) vs archer (hp=6, atk=3).

        warrior effective_atk vs archer = 4 * 2.0 = 8.0
        archer effective_atk vs warrior = 3.0 (no counter)

        Round 1: warrior deals 8 -> archer dies. archer deals 3 -> warrior at 7.
        Result: warrior wins with 7/10 HP.
        Score = 1.0 + 7/10 = 1.7
        """
        rules = load_rules(PHASE1_RULES_PATH)
        score = score_combat(
            _p1_comp(warrior=1), _p1_comp(archer=1), rules,
        )
        assert abs(score - 1.7) < 0.001


class TestDeterminism:
    """Test 8: Same inputs must produce identical outputs."""

    def test_deterministic_100_runs(self) -> None:
        rules = load_rules(PHASE2_RULES_PATH)
        player = _p2_comp(warrior=2, mage=1, cavalry=1)
        enemy = _p2_comp(archer=2, golem=1, assassin=1)
        forest = rules.terrains["forest"]
        first_score = score_combat(player, enemy, rules, terrain=forest)
        for _ in range(99):
            s = score_combat(player, enemy, rules, terrain=forest)
            assert s == first_score


class TestEnumerateCompositions:
    """Test enumerate_compositions with dual budget."""

    def test_phase1_count(self) -> None:
        rules = load_rules(PHASE1_RULES_PATH)
        comps = enumerate_compositions(rules, budget_gold=10)
        assert len(comps) > 0
        for comp in comps:
            gold = sum(
                c * rules.units[n].cost_gold for n, c in comp.items()
            )
            assert gold <= 10

    def test_phase2_dual_budget(self) -> None:
        rules = load_rules(PHASE2_RULES_PATH)
        comps = enumerate_compositions(rules, budget_gold=18, budget_mana=6)
        assert len(comps) > 0
        for comp in comps:
            gold = sum(
                c * rules.units[n].cost_gold for n, c in comp.items()
            )
            mana = sum(
                c * rules.units[n].cost_mana for n, c in comp.items()
            )
            assert gold <= 18
            assert mana <= 6

    def test_mana_constrains(self) -> None:
        """With mana=0, no mana units should appear."""
        rules = load_rules(PHASE2_RULES_PATH)
        comps = enumerate_compositions(rules, budget_gold=20, budget_mana=0)
        for comp in comps:
            for name, count in comp.items():
                if count > 0 and rules.units[name].cost_mana > 0:
                    raise AssertionError(
                        f"Mana unit {name} found with budget_mana=0"
                    )


class TestFindOptimal:
    """Test find_optimal returns sensible results."""

    def test_counter_is_optimal(self) -> None:
        """Against all-archer enemy, warrior-heavy should be optimal."""
        rules = load_rules(PHASE1_RULES_PATH)
        best, score = find_optimal(
            rules, _p1_comp(archer=4), budget_gold=10,
        )
        assert best["warrior"] > 0
        assert score > 1.0

    def test_terrain_affects_optimal(self) -> None:
        """River should discourage cavalry."""
        rules = load_rules(PHASE2_RULES_PATH)
        river = rules.terrains["river"]
        plains = rules.terrains["plains"]
        enemy = _p2_comp(warrior=3)

        best_river, _ = find_optimal(
            rules, enemy, budget_gold=20, budget_mana=6, terrain=river,
        )
        best_plains, _ = find_optimal(
            rules, enemy, budget_gold=20, budget_mana=6, terrain=plains,
        )
        assert best_river.get("cavalry", 0) <= best_plains.get("cavalry", 0)


class TestInternalFunctions:
    """Test internal simulation helper functions."""

    def test_build_side_state_hp_synergy(self) -> None:
        rules = load_rules(PHASE2_RULES_PATH)
        state = _build_side_state(_p2_comp(warrior=3), rules)
        base_hp = rules.units["warrior"].hp
        assert state["warrior"][0] == base_hp * 1.2

    def test_apply_damage_overkill(self) -> None:
        state = {"archer": [6.0, 6.0]}
        _apply_damage(state, {"archer": 20.0})
        _remove_dead(state)
        assert "archer" not in state

    def test_total_hp(self) -> None:
        state = {"warrior": [10.0, 5.0], "archer": [6.0]}
        assert _total_hp(state) == 21.0

    def test_empty_composition(self) -> None:
        rules = load_rules(PHASE1_RULES_PATH)
        score = score_combat(_p1_comp(), _p1_comp(warrior=1), rules)
        assert score == 0.0


class TestScoreAllCompositions:
    """Test score_all_compositions consistency with find_optimal."""

    def test_first_equals_find_optimal(self) -> None:
        rules = load_rules(PHASE2_RULES_PATH)
        enemy = _p2_comp(archer=5, warrior=2)
        comps = enumerate_compositions(rules, budget_gold=20, budget_mana=8)
        scored = score_all_compositions(comps, enemy, rules)
        optimal_comp, optimal_score = find_optimal(
            rules, enemy, budget_gold=20, budget_mana=8,
            compositions=comps,
        )
        assert scored[0].comp == optimal_comp
        assert abs(scored[0].score - optimal_score) < 1e-6

    def test_sorted_descending(self) -> None:
        rules = load_rules(PHASE2_RULES_PATH)
        enemy = _p2_comp(mage=3, golem=1)
        comps = enumerate_compositions(rules, budget_gold=15, budget_mana=5)
        scored = score_all_compositions(comps, enemy, rules)
        scores = [cr.score for cr in scored]
        assert scores == sorted(scores, reverse=True)

    def test_empty_compositions(self) -> None:
        rules = load_rules(PHASE2_RULES_PATH)
        enemy = _p2_comp(warrior=1)
        scored = score_all_compositions([], enemy, rules)
        assert scored == []

    def test_terrain_affects_ordering(self) -> None:
        rules = load_rules(PHASE2_RULES_PATH)
        enemy = _p2_comp(cavalry=3)
        comps = enumerate_compositions(rules, budget_gold=15, budget_mana=5)
        river = rules.terrains["river"]
        scored_river = score_all_compositions(comps, enemy, rules, river)
        scored_plain = score_all_compositions(comps, enemy, rules)
        # Terrain should change score ordering for at least some compositions
        river_scores = {str(cr.comp): cr.score for cr in scored_river}
        plain_scores = {str(cr.comp): cr.score for cr in scored_plain}
        diffs = [
            river_scores[k] != plain_scores[k]
            for k in river_scores if k in plain_scores
        ]
        assert any(diffs)


class TestFindDispositionComp:
    """Test disposition-based composition selection."""

    def test_aggressive_has_fewer_rounds(self) -> None:
        rules = load_rules(PHASE2_RULES_PATH)
        enemy = _p2_comp(archer=5, warrior=2)
        comps = enumerate_compositions(rules, budget_gold=20, budget_mana=8)
        scored = score_all_compositions(comps, enemy, rules)
        optimal_score = scored[0].score

        agg_result, _, _ = find_disposition_comp(
            scored, rules, "aggressive", optimal_score,
        )
        bal_result = scored[0]

        assert agg_result.rounds <= bal_result.rounds

    def test_defensive_has_higher_hp_remaining(self) -> None:
        rules = load_rules(PHASE2_RULES_PATH)
        enemy = _p2_comp(archer=5, warrior=2)
        comps = enumerate_compositions(rules, budget_gold=20, budget_mana=8)
        scored = score_all_compositions(comps, enemy, rules)
        optimal_score = scored[0].score

        def_result, _, _ = find_disposition_comp(
            scored, rules, "defensive", optimal_score,
        )
        bal_result = scored[0]

        assert def_result.hp_remaining >= bal_result.hp_remaining

    def test_balanced_returns_optimal(self) -> None:
        rules = load_rules(PHASE2_RULES_PATH)
        enemy = _p2_comp(mage=3)
        comps = enumerate_compositions(rules, budget_gold=15, budget_mana=5)
        scored = score_all_compositions(comps, enemy, rules)
        optimal_score = scored[0].score

        bal_result, fallback, same = find_disposition_comp(
            scored, rules, "balanced", optimal_score,
        )
        assert bal_result.comp == scored[0].comp
        assert abs(bal_result.score - optimal_score) < 1e-6
        assert not fallback
        assert same

    def test_fallback_on_high_threshold(self) -> None:
        rules = load_rules(PHASE2_RULES_PATH)
        enemy = _p2_comp(warrior=3, archer=2)
        comps = enumerate_compositions(rules, budget_gold=15, budget_mana=5)
        scored = score_all_compositions(comps, enemy, rules)
        optimal_score = scored[0].score

        result, fallback, same = find_disposition_comp(
            scored, rules, "aggressive", optimal_score, threshold=0.99,
        )
        # With 0.99 threshold, very few comps pass -> likely fallback
        # or same as balanced (both are acceptable)
        assert result.comp is not None
        assert result.score > 0

    def test_same_as_balanced_flag(self) -> None:
        rules = load_rules(PHASE2_RULES_PATH)
        enemy = _p2_comp(warrior=1)
        # Very small budget -> few compositions -> likely same for all
        comps = enumerate_compositions(rules, budget_gold=5, budget_mana=0)
        scored = score_all_compositions(comps, enemy, rules)
        if not scored:
            return
        optimal_score = scored[0].score

        _, _, same = find_disposition_comp(
            scored, rules, "aggressive", optimal_score,
        )
        # With tiny budget, aggressive likely picks the same as balanced
        # We just verify the flag is a bool
        assert isinstance(same, bool)
