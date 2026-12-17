"""Two chat models talk to each other; each one's surprise at the other is measured every turn.

`loop` runs the conversation with any two agents, `analysis` names the equilibrium it reaches, and
`hf` wraps Hugging Face chat models (needs the `gpu` extra). See docs/dialogue.md.
"""

from automat.dialogue.analysis import Verdict, analyse
from automat.dialogue.loop import Agent, Msg, Turn, run_dialogue

__all__ = ["Agent", "Msg", "Turn", "Verdict", "analyse", "run_dialogue"]
