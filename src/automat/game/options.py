"""Simple options over buttons, for stage 2 (no pathfinding yet).

walk_<dir>: press a direction until the position stops changing (the first press may only turn),
text appears or a battle starts (at most `max_steps` presses). step_<dir>: one tile, used by
the frontier planner. a, b: one press. fight (in a
battle only): back out of submenus, move the cursor to FIGHT, pick the move under the cursor,
read the text. run (in a battle only): the same, on RUN.
Each option returns the steps it took.
"""

from __future__ import annotations

from collections.abc import Callable

from automat.game.state import GameState

OPTIONS = ("walk_up", "walk_down", "walk_left", "walk_right", "a", "b", "fight", "run")
BATTLE_ONLY = ("fight", "run")
RAW = ("up", "down", "left", "right", "a", "b", "start")  # the deep end: one press each
# Back out of any submenu, put the battle menu's cursor on FIGHT (top left; it otherwise stays
# where it was, so A could reopen the party menu), choose the move under the cursor, read the text.
FIGHT = ("b", "b", "up", "left", "a", "a", "a", "a", "a", "a")
# RUN is the bottom right of the battle menu. Against a trainer the game refuses and says so.
RUN = ("b", "b", "down", "right", "a", "a", "a", "a")


def available(s: GameState) -> tuple[str, ...]:
    """fight and run are offered only in a battle."""
    return OPTIONS if s.in_battle else tuple(o for o in OPTIONS if o not in BATTLE_ONLY)


Act = Callable[[str], GameState]


def first_action(option: str) -> str:
    if option in BATTLE_ONLY:
        return "a"
    if option.startswith("step_"):
        return option[5:]
    return option[5:] if option.startswith("walk_") else option


def run_option(
    option: str, prev: GameState, act: Act, max_steps: int = 6
) -> list[tuple[str, GameState]]:
    if option in BATTLE_ONLY:
        steps = []
        for button in FIGHT if option == "fight" else RUN:
            nxt = act(button)
            steps.append((button, nxt))
            if not nxt.in_battle:
                break
        return steps
    if option.startswith("step_"):  # one tile: a second press only if the first just turned
        button = option[5:]
        nxt = act(button)
        steps = [(button, nxt)]
        if (nxt.map_id, nxt.x, nxt.y) == (prev.map_id, prev.x, prev.y) and not nxt.text:
            steps.append((button, act(button)))
        return steps
    if not option.startswith("walk_"):
        return [(option, act(option))]
    button = option[5:]
    steps: list[tuple[str, GameState]] = []
    cur = prev
    for i in range(max_steps):
        nxt = act(button)
        steps.append((button, nxt))
        moved = (nxt.map_id, nxt.x, nxt.y) != (cur.map_id, cur.x, cur.y)
        turned_only = i == 0 and not moved  # the first press may only turn to face that way
        if (not moved and not turned_only) or nxt.text or nxt.in_battle != cur.in_battle:
            break
        cur = nxt
    return steps
