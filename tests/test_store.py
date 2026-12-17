from automat.bench.film import Word
from automat.bench.store import (
    Item,
    Store,
    lines_of,
    mention_items,
    name_of,
    rebuild,
    recurring_names,
    render,
    retag,
)


def ws(text: str, t0: float = 0.0) -> list[Word]:
    return [Word(w, t0 + i, t0 + i + 0.5) for i, w in enumerate(text.split())]


def test_name_of() -> None:
    assert name_of("Hildy's,") == "Hildy"
    assert name_of("I'm") == "" and name_of("walter") == "" and name_of("Oh,") == ""


def test_lines_and_names() -> None:
    lines = lines_of(ws("Where is Walter? Ask Hildy, she knows. Fine."))
    assert [ln.text for ln in lines] == ["Where is Walter?", "Ask Hildy, she knows.", "Fine."]
    assert lines[0].names == ("Walter",)
    assert lines[1].names == ("Hildy",)  # "Ask" starts the sentence, so it is not a name
    assert lines_of(ws("Hildy knows."))[0].names == ()  # a name that starts a line is missed...
    assert retag(lines_of(ws("Hildy knows.")), {"Hildy"})[0].names == ("Hildy",)  # ...till known


def test_recurring_and_mentions() -> None:
    lines = lines_of(ws("See Walter. See Walter. Call Bruce. See Walter."))
    names = recurring_names(lines, [0, 0, 1, 1], min_count=3)
    assert names == {"Walter": {0, 1}}
    items = mention_items(lines, session=1, scene_at=["office"] * 4)
    assert items[0].text == "See Walter. See Walter." and items[0].scene == "office"


def item(t: float, text: str, names=(), surprise=0.0, rand=0.0, session=0) -> Item:
    return Item(session, t, t + 1, text, tuple(names), "", surprise, rand=rand)


def test_rebuild_policies() -> None:
    eps = [item(0, "a b c", surprise=1, rand=0.9), item(5, "d e f", surprise=3, rand=0.1)]
    s = rebuild(Store("surprise", 3), eps, [], [], {})
    assert [it.text for it in s.items] == ["d e f"]
    s = rebuild(Store("random", 3), eps, [], [], {})
    assert [it.text for it in s.items] == ["a b c"]
    s = rebuild(Store("recent", 2), [], [], ["x", "y", "z"], {})
    assert render(s) == "y z"


def test_entity_keeps_first_and_latest_mentions_of_top_names() -> None:
    m = [
        item(0, "meet Walter", ["Walter"]),
        item(10, "Walter again", ["Walter"]),
        item(20, "Walter now", ["Walter"]),
        item(30, "and Bruce", ["Bruce"]),
    ]
    names = {"Walter": {0, 1, 2}, "Bruce": {2}}
    s = rebuild(Store("entity", 9), [], m, [], names)  # each item costs 2 words + 1 label
    assert [it.text for it in s.items] == ["meet Walter", "Walter now", "and Bruce"]
    assert render(s).startswith("Walter: meet Walter Walter now")
