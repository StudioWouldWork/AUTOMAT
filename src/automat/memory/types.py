# Ported from automat-memory (2026-12-05); see automat/memory/__init__.py.
"""Core data types. Plain dataclasses with raw numbers; formatting happens at the edges."""

from __future__ import annotations

from dataclasses import dataclass, field

ROOM = "ROOM"  # the room slot: audience laughter, or co-host laughter in a podcast
SELF = "AUTOMAT"  # AUTOMAT's own slot. Watching a recording it is a listener: present, but its actions reach no one


@dataclass
class Utterance:
    session: str
    t: float  # seconds from session start
    speaker: str  # slot name of whoever spoke
    text: str
    laugh: bool = False  # room (or co-host) laughter right after this utterance
    reaction: str | None = None  # any shared reaction: laughter, applause, singing along

    @property
    def landed(self) -> bool:
        """The room shared a reaction. Laughter is one kind; applause and singing along count too."""
        return self.laugh or self.reaction is not None

    # filled in by the pipeline
    surprisal: float = (
        0.0  # mean bits/token under the content model (AUTOMAT's surprise about this speaker)
    )
    z: float = 0.0  # surprisal relative to what was expected for this slot (precision-weighted)
    room_surprisal: float = 0.0  # bits: how unexpected the laugh / no-laugh outcome was
    room_z: float = 0.0
    resolution: float = 0.0  # fall in smoothed surprise plus laughter: a resolution stroke
    tension: float = 0.0  # rise in smoothed surprise
    reacted_by: list[str] = field(
        default_factory=list
    )  # speakers whose next turn shows a surprise cue (crude)


@dataclass
class Episode:
    id: str
    session: str
    t_start: float
    t_end: float
    boundary_reason: (
        str  # why the episode before this one closed: session | gap | topic | surprise:<slot>
    )
    main: list[str]  # spoke in the episode (CAST: main characters)
    supporting: list[str]  # mentioned but did not speak (CAST: supporting characters)
    gist: str  # extractive gist: the most central lines
    gist_vec: list[float]
    details: list[str]  # least predictable lines (Spens & Burgess: surprising details)
    text: str  # full text; raw data stays on the robot
    shape: list[float]  # valence curve resampled to 8 points (Vonnegut-style shape)
    surprise_profile: dict[str, float]  # max z per slot
    laughs: int
    resolved: bool  # surprise resolved for the room within the episode
    surprise_debt: float  # tension minus resolution; > 0 is a care flag
    hooks: list[str] = field(default_factory=list)
    writes: list[dict] = field(
        default_factory=list
    )  # four-square memory writes made at this boundary
    retrieved: int = 0  # times this episode was brought into working memory
    credit: float = 0.0  # bits per token it saved while in working memory, summed over retrievals

    @property
    def usefulness(self) -> float:
        """Average bits per token saved each time it was retrieved. The test of whether to keep it."""
        return self.credit / self.retrieved if self.retrieved else 0.0


@dataclass
class Sheet:
    """Readable source of truth for one slot. 'who' is AUTOMAT's model of them; 'knows' is their model, as tracked."""

    name: str
    kind: str = "person"  # person | room | self | hook
    named: bool = True  # persisted across sessions only if named (guests end with the night)
    # who they are (corrected by AUTOMAT's surprise about them)
    utterances: int = 0
    mean_surprisal: float = 0.0
    style_vec: list[float] | None = None  # running average of what they say
    updates: int = 0
    # what they know (updated when their surprise resolves)
    present_for: list[dict] = field(default_factory=list)  # [{episode, role}] (CAST profile)
    knows_episodes: list[str] = field(default_factory=list)
    knows_hooks: list[str] = field(default_factory=list)


@dataclass
class Hook:
    phrase: str
    episodes: list[str] = field(default_factory=list)
    landed: list[bool] = field(default_factory=list)  # drew a shared reaction
    is_slot: bool = False  # promoted to a shared-object slot after enough recurrences

    @property
    def wear(self) -> float:
        """Share of the last three uses that drew no shared reaction. Rises as a hook wears out."""
        recent = self.landed[-3:]
        return 1.0 - (sum(recent) / len(recent)) if recent else 0.0
