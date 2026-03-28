"""Plugin system for update/decay strategies.

This module provides a plugin architecture for implementing custom
reliability update and decay strategies via a strategy registry.

Implements Issue #21: Plugin System for Update/Decay Strategies

Usage:
    from bayesian_engine.plugins import (
        DecayStrategy,
        register_decay_strategy,
        get_decay_strategy,
        list_decay_strategies,
    )
    
    # Use built-in strategies
    strategy = get_decay_strategy("exponential")
    decayed = strategy.apply(0.8, elapsed_days=30)
    
    # Register custom strategy
    @register_decay_strategy("my_custom")
    class MyCustomDecay(DecayStrategy):
        def apply(self, reliability: float, elapsed_days: float, **kwargs) -> float:
            return reliability * 0.99  # Simple 1% decay per call
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Protocol, Type, runtime_checkable

from bayesian_engine.config import DECAY_HALF_LIFE_DAYS, DECAY_MINIMUM


@runtime_checkable
class DecayStrategy(Protocol):
    """Protocol for decay strategies.
    
    Implement this protocol to create custom decay strategies.
    The strategy must implement the apply() method.
    """
    
    name: str
    description: str
    
    def apply(
        self,
        reliability: float,
        elapsed_days: float,
        half_life_days: float = DECAY_HALF_LIFE_DAYS,
        min_reliability: float = DECAY_MINIMUM,
    ) -> float:
        """Apply decay to a reliability score.
        
        Args:
            reliability: Current reliability score [0, 1]
            elapsed_days: Days since last update
            half_life_days: Half-life for exponential decay (default from config)
            min_reliability: Floor reliability never drops below
            
        Returns:
            Decayed reliability score
        """
        ...


# Strategy registry
_decay_strategies: dict[str, Type[DecayStrategy]] = {}
_decay_strategy_instances: dict[str, DecayStrategy] = {}


def register_decay_strategy(name: str) -> Callable[[Type[DecayStrategy]], Type[DecayStrategy]]:
    """Decorator to register a decay strategy.
    
    Usage:
        @register_decay_strategy("linear")
        class LinearDecay:
            name = "linear"
            description = "Linear decay over time"
            ...
    """
    def decorator(cls: Type[DecayStrategy]) -> Type[DecayStrategy]:
        _decay_strategies[name] = cls
        return cls
    return decorator


def get_decay_strategy(name: str) -> DecayStrategy:
    """Get a decay strategy by name.
    
    Args:
        name: Strategy name (e.g., "exponential", "linear")
        
    Returns:
        DecayStrategy instance
        
    Raises:
        ValueError: If strategy not found
    """
    if name in _decay_strategy_instances:
        return _decay_strategy_instances[name]
    
    if name in _decay_strategies:
        instance = _decay_strategies[name]()
        _decay_strategy_instances[name] = instance
        return instance
    
    raise ValueError(
        f"Unknown decay strategy: '{name}'. "
        f"Available: {list_decay_strategies()}"
    )


def list_decay_strategies() -> list[str]:
    """List all registered decay strategies."""
    return sorted(_decay_strategies.keys())


# ---------------------------------------------------------------------------
# Built-in Strategies
# ---------------------------------------------------------------------------

@register_decay_strategy("exponential")
class ExponentialDecayStrategy:
    """Exponential decay (default, v0.1 behavior).
    
    Decay follows half-life formula:
        decayed = floor + (current - floor) * 2^(-elapsed / half_life)
    
    This means reliability decays halfway to the floor every half-life period.
    """
    
    name = "exponential"
    description = "Exponential decay with configurable half-life (v0.1 default)"
    
    def apply(
        self,
        reliability: float,
        elapsed_days: float,
        half_life_days: float = DECAY_HALF_LIFE_DAYS,
        min_reliability: float = DECAY_MINIMUM,
    ) -> float:
        if elapsed_days <= 0:
            return reliability
        
        # Compute decay factor: 2^(-t/half_life)
        exponent = -elapsed_days / half_life_days
        decay_factor = 2.0 ** exponent
        
        # Apply decay toward floor
        decayed = min_reliability + (reliability - min_reliability) * decay_factor
        
        return max(min_reliability, min(1.0, decayed))


@register_decay_strategy("linear")
class LinearDecayStrategy:
    """Linear decay over time.
    
    Reliability decays linearly toward the floor at a rate determined
    by the half-life. After one half-life, reliability reaches the midpoint
    between current and floor.
    
    Formula:
        decayed = current - (current - floor) * (elapsed / half_life)
    """
    
    name = "linear"
    description = "Linear decay toward floor over half-life period"
    
    def apply(
        self,
        reliability: float,
        elapsed_days: float,
        half_life_days: float = DECAY_HALF_LIFE_DAYS,
        min_reliability: float = DECAY_MINIMUM,
    ) -> float:
        if elapsed_days <= 0:
            return reliability
        
        # Linear interpolation toward floor
        # After half_life_days, we're at the midpoint
        ratio = min(1.0, elapsed_days / half_life_days)
        decayed = reliability - (reliability - min_reliability) * ratio
        
        return max(min_reliability, min(1.0, decayed))


@register_decay_strategy("none")
class NoDecayStrategy:
    """No decay - reliability never changes over time.
    
    Useful for markets where historical performance remains relevant
    regardless of age.
    """
    
    name = "none"
    description = "No decay - reliability stays constant over time"
    
    def apply(
        self,
        reliability: float,
        elapsed_days: float,
        half_life_days: float = DECAY_HALF_LIFE_DAYS,
        min_reliability: float = DECAY_MINIMUM,
    ) -> float:
        return reliability


@register_decay_strategy("aggressive")
class AggressiveDecayStrategy:
    """Aggressive exponential decay (faster than default).
    
    Uses a quarter-life instead of half-life, causing reliability
    to decay 4x faster than the default exponential strategy.
    
    Useful for highly volatile markets where old data quickly becomes
    irrelevant.
    """
    
    name = "aggressive"
    description = "Aggressive decay (4x faster than exponential)"
    
    def apply(
        self,
        reliability: float,
        elapsed_days: float,
        half_life_days: float = DECAY_HALF_LIFE_DAYS,
        min_reliability: float = DECAY_MINIMUM,
    ) -> float:
        if elapsed_days <= 0:
            return reliability
        
        # Use quarter-life (4x faster decay)
        quarter_life = half_life_days / 4.0
        exponent = -elapsed_days / quarter_life
        decay_factor = 2.0 ** exponent
        
        decayed = min_reliability + (reliability - min_reliability) * decay_factor
        
        return max(min_reliability, min(1.0, decayed))


# ---------------------------------------------------------------------------
# Update Strategy Protocol (for future expansion)
# ---------------------------------------------------------------------------

@runtime_checkable
class UpdateStrategy(Protocol):
    """Protocol for reliability update strategies.
    
    Implement this to customize how reliability is updated after outcomes.
    """
    
    name: str
    description: str
    
    def apply(
        self,
        current_reliability: float,
        outcome_correct: bool,
        max_update_step: float = 0.10,
    ) -> float:
        """Apply update based on outcome.
        
        Args:
            current_reliability: Current reliability score
            outcome_correct: Whether the prediction was correct
            max_update_step: Maximum change per update
            
        Returns:
            Updated reliability score
        """
        ...


_update_strategies: dict[str, Type[UpdateStrategy]] = {}
_update_strategy_instances: dict[str, UpdateStrategy] = {}


def register_update_strategy(name: str) -> Callable[[Type[UpdateStrategy]], Type[UpdateStrategy]]:
    """Decorator to register an update strategy."""
    def decorator(cls: Type[UpdateStrategy]) -> Type[UpdateStrategy]:
        _update_strategies[name] = cls
        return cls
    return decorator


def get_update_strategy(name: str) -> UpdateStrategy:
    """Get an update strategy by name."""
    if name in _update_strategy_instances:
        return _update_strategy_instances[name]
    
    if name in _update_strategies:
        instance = _update_strategies[name]()
        _update_strategy_instances[name] = instance
        return instance
    
    raise ValueError(
        f"Unknown update strategy: '{name}'. "
        f"Available: {list_update_strategies()}"
    )


def list_update_strategies() -> list[str]:
    """List all registered update strategies."""
    return sorted(_update_strategies.keys())


@register_update_strategy("bayesian")
class BayesianUpdateStrategy:
    """Bayesian-style update (default, v0.1 behavior).
    
    Updates move reliability up or down based on outcome correctness,
    with a maximum step size to prevent wild swings.
    """
    
    name = "bayesian"
    description = "Bayesian-style update with capped step size (v0.1 default)"
    
    # Learning rate applied before capping
    BASE_LEARNING_RATE: float = 0.15
    
    def apply(
        self,
        current_reliability: float,
        outcome_correct: bool,
        max_update_step: float = 0.10,
    ) -> float:
        direction = 1.0 if outcome_correct else -1.0
        raw_delta = self.BASE_LEARNING_RATE * direction
        
        # Cap the absolute step
        capped_delta = max(-max_update_step, min(max_update_step, raw_delta))
        
        new_reliability = current_reliability + capped_delta
        
        return max(0.0, min(1.0, new_reliability))


@register_update_strategy("conservative")
class ConservativeUpdateStrategy:
    """Conservative update with smaller steps.
    
    Uses half the learning rate of the default Bayesian strategy,
    making reliability change more slowly.
    """
    
    name = "conservative"
    description = "Conservative update with smaller step sizes"
    
    BASE_LEARNING_RATE: float = 0.075  # Half of default
    
    def apply(
        self,
        current_reliability: float,
        outcome_correct: bool,
        max_update_step: float = 0.05,  # Smaller cap
    ) -> float:
        direction = 1.0 if outcome_correct else -1.0
        raw_delta = self.BASE_LEARNING_RATE * direction
        
        capped_delta = max(-max_update_step, min(max_update_step, raw_delta))
        
        new_reliability = current_reliability + capped_delta
        
        return max(0.0, min(1.0, new_reliability))


# Initialize default strategies at import time
def _init_defaults() -> None:
    """Ensure default strategies are registered."""
    # Trigger class decorators by referencing them
    _ = ExponentialDecayStrategy
    _ = LinearDecayStrategy
    _ = NoDecayStrategy
    _ = AggressiveDecayStrategy
    _ = BayesianUpdateStrategy
    _ = ConservativeUpdateStrategy


_init_defaults()
