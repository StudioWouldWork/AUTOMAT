"""Map names for the map IDs a run passes through most.

From pret/pokered constants/map_constants.asm, as recalled: towns 0 to 10, routes 1 to 25 at
12 to 36, and a few early indoor maps. To check against a live ROM; other IDs read "map N".
"""

from __future__ import annotations

_TOWNS = [
    "Pallet Town",
    "Viridian City",
    "Pewter City",
    "Cerulean City",
    "Lavender Town",
    "Vermilion City",
    "Celadon City",
    "Fuchsia City",
    "Cinnabar Island",
    "Indigo Plateau",
    "Saffron City",
]

MAP_NAMES: dict[int, str] = {i: name for i, name in enumerate(_TOWNS)}
MAP_NAMES.update({11 + n: f"Route {n}" for n in range(1, 26)})
MAP_NAMES.update(
    {
        37: "Red's house 1F",
        38: "Red's house 2F",
        39: "Blue's house",
        40: "Oak's lab",
        41: "Viridian Pokémon Center",
        42: "Viridian Mart",
        51: "Viridian Forest",
        54: "Pewter Gym",
        59: "Mt. Moon 1F",
    }
)


def map_name(map_id: int) -> str:
    return MAP_NAMES.get(map_id, f"map {map_id}")
