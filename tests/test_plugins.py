"""Tests for plugin system (Issue #21)."""

import pytest

from bayesian_engine.plugins import (
    DecayStrategy,
    UpdateStrategy,
    register_decay_strategy,
    register_update_strategy,
    get_decay_strategy,
    get_update_strategy,
    list_decay_strategies,
    list_update_strategies,
    ExponentialDecayStrategy,
    LinearDecayStrategy,
    NoDecayStrategy,
    AggressiveDecayStrategy,
    BayesianUpdateStrategy,
    ConservativeUpdateStrategy,
)
from bayesian_engine.config import DECAY_HALF_LIFE_DAYS, DECAY_MINIMUM


class TestDecayStrategies:
    """Test decay strategy implementations."""
    
    def test_list_decay_strategies(self):
        """Should list all registered decay strategies."""
        strategies = list_decay_strategies()
        
        assert "exponential" in strategies
        assert "linear" in strategies
        assert "none" in strategies
        assert "aggressive" in strategies
    
    def test_get_decay_strategy_by_name(self):
        """Should retrieve strategy by name."""
        exp = get_decay_strategy("exponential")
        assert exp.name == "exponential"
        
        lin = get_decay_strategy("linear")
        assert lin.name == "linear"
    
    def test_unknown_decay_strategy_raises(self):
        """Should raise for unknown strategy."""
        with pytest.raises(ValueError, match="Unknown decay strategy"):
            get_decay_strategy("nonexistent")
    
    def test_exponential_no_decay(self):
        """Exponential decay with 0 elapsed days = no change."""
        strategy = ExponentialDecayStrategy()
        
        result = strategy.apply(0.8, elapsed_days=0)
        assert result == pytest.approx(0.8)
    
    def test_exponential_half_life(self):
        """After one half-life, should be halfway to floor."""
        strategy = ExponentialDecayStrategy()
        
        # Start at 0.8, floor at 0.0, half-life 30 days
        # After 30 days, should be at 0.4 (halfway to floor)
        result = strategy.apply(0.8, elapsed_days=30, half_life_days=30, min_reliability=0.0)
        assert result == pytest.approx(0.4, rel=0.01)
    
    def test_exponential_hits_floor(self):
        """Should not go below floor."""
        strategy = ExponentialDecayStrategy()
        
        # Very long elapsed time
        result = strategy.apply(0.8, elapsed_days=1000, min_reliability=0.1)
        assert result == pytest.approx(0.1)  # Hits floor
    
    def test_linear_no_decay(self):
        """Linear decay with 0 elapsed = no change."""
        strategy = LinearDecayStrategy()
        
        result = strategy.apply(0.8, elapsed_days=0)
        assert result == pytest.approx(0.8)
    
    def test_linear_half_life(self):
        """Linear decay reaches floor after half-life period."""
        strategy = LinearDecayStrategy()
        
        # Linear decay: after half_life_days, reaches the floor
        # Start at 0.8, floor at 0.2, half-life 30 days
        # After 30 days, should be at floor (0.2)
        result = strategy.apply(0.8, elapsed_days=30, half_life_days=30, min_reliability=0.2)
        assert result == pytest.approx(0.2, rel=0.01)
        
        # After half of half-life (15 days), should be halfway
        result_half = strategy.apply(0.8, elapsed_days=15, half_life_days=30, min_reliability=0.2)
        assert result_half == pytest.approx(0.5, rel=0.01)
    
    def test_linear_hits_floor(self):
        """Should not go below floor."""
        strategy = LinearDecayStrategy()
        
        # After 2x half-life, should hit floor
        result = strategy.apply(0.8, elapsed_days=60, half_life_days=30, min_reliability=0.1)
        assert result == pytest.approx(0.1)
    
    def test_none_strategy(self):
        """No decay strategy should return unchanged."""
        strategy = NoDecayStrategy()
        
        result = strategy.apply(0.8, elapsed_days=1000)
        assert result == pytest.approx(0.8)
    
    def test_aggressive_faster_decay(self):
        """Aggressive should decay faster than exponential."""
        aggressive = AggressiveDecayStrategy()
        exponential = ExponentialDecayStrategy()
        
        # After 30 days with aggressive
        agg_result = aggressive.apply(0.8, elapsed_days=30)
        exp_result = exponential.apply(0.8, elapsed_days=30)
        
        # Aggressive should be lower (more decay)
        assert agg_result < exp_result
    
    def test_custom_strategy_registration(self):
        """Should be able to register custom strategy."""
        
        @register_decay_strategy("test_custom")
        class CustomDecay:
            name = "test_custom"
            description = "Test custom strategy"
            
            def apply(self, reliability, elapsed_days, **kwargs):
                return reliability * 0.5
        
        strategy = get_decay_strategy("test_custom")
        result = strategy.apply(0.8, elapsed_days=10)
        
        assert result == pytest.approx(0.4)


class TestUpdateStrategies:
    """Test update strategy implementations."""
    
    def test_list_update_strategies(self):
        """Should list all registered update strategies."""
        strategies = list_update_strategies()
        
        assert "bayesian" in strategies
        assert "conservative" in strategies
    
    def test_get_update_strategy_by_name(self):
        """Should retrieve strategy by name."""
        bayes = get_update_strategy("bayesian")
        assert bayes.name == "bayesian"
        
        cons = get_update_strategy("conservative")
        assert cons.name == "conservative"
    
    def test_unknown_update_strategy_raises(self):
        """Should raise for unknown strategy."""
        with pytest.raises(ValueError, match="Unknown update strategy"):
            get_update_strategy("nonexistent")
    
    def test_bayesian_correct_increases(self):
        """Correct outcome should increase reliability."""
        strategy = BayesianUpdateStrategy()
        
        result = strategy.apply(0.5, outcome_correct=True)
        assert result > 0.5
    
    def test_bayesian_wrong_decreases(self):
        """Wrong outcome should decrease reliability."""
        strategy = BayesianUpdateStrategy()
        
        result = strategy.apply(0.5, outcome_correct=False)
        assert result < 0.5
    
    def test_bayesian_respects_max_step(self):
        """Should not exceed max update step."""
        strategy = BayesianUpdateStrategy()
        
        result = strategy.apply(0.5, outcome_correct=True, max_update_step=0.05)
        assert result <= 0.55  # 0.5 + 0.05
    
    def test_bayesian_clamps_to_range(self):
        """Should stay in [0, 1] range."""
        strategy = BayesianUpdateStrategy()
        
        # Test upper bound
        result = strategy.apply(0.99, outcome_correct=True)
        assert result <= 1.0
        
        # Test lower bound
        result = strategy.apply(0.01, outcome_correct=False)
        assert result >= 0.0
    
    def test_conservative_smaller_steps(self):
        """Conservative should use smaller steps than bayesian."""
        bayes = BayesianUpdateStrategy()
        cons = ConservativeUpdateStrategy()
        
        bayes_result = bayes.apply(0.5, outcome_correct=True)
        cons_result = cons.apply(0.5, outcome_correct=True)
        
        # Conservative should change less
        assert cons_result < bayes_result
    
    def test_custom_update_strategy_registration(self):
        """Should be able to register custom update strategy."""
        
        @register_update_strategy("test_update")
        class CustomUpdate:
            name = "test_update"
            description = "Test custom update"
            
            def apply(self, reliability, outcome_correct, **kwargs):
                return 0.5  # Always reset to 0.5
        
        strategy = get_update_strategy("test_update")
        result = strategy.apply(0.8, outcome_correct=True)
        
        assert result == pytest.approx(0.5)


class TestStrategyComparison:
    """Compare decay strategies side by side."""
    
    def test_decay_comparison_after_30_days(self):
        """Compare all decay strategies after 30 days."""
        start = 0.8
        elapsed = 30
        floor = 0.1  # Use same floor for fair comparison
        
        results = {
            "none": get_decay_strategy("none").apply(start, elapsed, min_reliability=floor),
            "exponential": get_decay_strategy("exponential").apply(start, elapsed, min_reliability=floor),
            "linear": get_decay_strategy("linear").apply(start, elapsed, min_reliability=floor),
            "aggressive": get_decay_strategy("aggressive").apply(start, elapsed, min_reliability=floor),
        }
        
        # Order from least to most decay
        assert results["none"] == pytest.approx(0.8)
        assert results["exponential"] > results["aggressive"]
        # Linear reaches floor after half-life, exponential doesn't
        assert results["exponential"] > results["linear"]
    
    def test_decay_comparison_at_floor(self):
        """All strategies should respect floor."""
        start = 0.8
        elapsed = 1000  # Very long time
        floor = 0.1
        
        for name in list_decay_strategies():
            if name == "none":
                continue  # Skip no-decay
            
            strategy = get_decay_strategy(name)
            result = strategy.apply(start, elapsed, min_reliability=floor)
            assert result >= floor, f"{name} went below floor"
