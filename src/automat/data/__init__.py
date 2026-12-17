"""One common format for every source: stand-up, podcasts and anything else.

Every reader turns its source into `Session`s of `Line`s. The bench and memory only ever see this
format, so comparing genres is a filter on `Session.genre`, not separate code.
"""

from automat.data.corpus import Genre, Line, Session, Word, read_sessions, write_sessions
from automat.data.splits import Split, split_by_show

__all__ = [
    "Genre",
    "Line",
    "Session",
    "Split",
    "Word",
    "read_sessions",
    "split_by_show",
    "write_sessions",
]
