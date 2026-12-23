"""Feature-family solver adapters."""

from .headland import solve_headland
from .island_headland import solve_island_headland
from .island_chain import solve_island_chain
from .special_headland import solve_special_headland

__all__ = [
    "solve_headland",
    "solve_special_headland",
    "solve_island_headland",
    "solve_island_chain",
]
