"""Strategy archetypes.  Importing this package registers the built-in strategies."""

from tradesys.strategies import mean_reversion, session_breakout, trend_following
from tradesys.strategies.base import PositionView, Strategy, StrategyContext, StrategyParams
from tradesys.strategies.registry import available, create_strategy, register

__all__ = [
    "PositionView",
    "Strategy",
    "StrategyContext",
    "StrategyParams",
    "available",
    "create_strategy",
    "mean_reversion",
    "register",
    "session_breakout",
    "trend_following",
]
