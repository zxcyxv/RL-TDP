"""Local stand-in for the withheld in-game pause policy.

The organizer's package blocks each game's pause keys and strips pause handling
from a Reader. That module is not in the participant dataset, so locally the
reader is used as-is and no pause script is installed.
"""
from __future__ import annotations

from ..state import Reader


def without_pause(reader: Reader) -> Reader:
    return reader


def pause_input_script(game_id: str) -> str | None:
    return None
