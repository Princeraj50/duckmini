"""Simulation and reinforcement-learning components."""

from typing import TYPE_CHECKING, Any

from .duckmini_env import DuckMiniEnv

__all__ = ["DuckMiniEnv", "train_duckmini"]

if TYPE_CHECKING:
    from .train import train_duckmini


def __getattr__(name: str) -> Any:
    if name == "train_duckmini":
        from .train import train_duckmini

        return train_duckmini
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
