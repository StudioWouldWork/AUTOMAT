# Events, in plain words

Every event has the same envelope: a unique `id` (so a replayed log is harmless), a `seq` number from
whoever wrote it, a time `t` in seconds, the `source` that wrote it, its `type` and a `payload`.
The payload holds raw numbers and names, never formatted text. Audio and video are never in events.

The units match the datasets. A **session** is one recording or one night: a podcast episode, a
stand-up special or a live show. Its **show** is the series or comedian, the unit that splits hold
out whole. A **set** is one performer's turn inside a session. A special is one set, and a
showcase night has many.

## Shows and people

| Event | Written when |
| --- | --- |
| `SessionStarted`, `SessionEnded` | A recording or night begins or ends |
| `SetStarted`, `SetEnded` | A performer's turn begins or ends |
| `RosterUpdated` | The list of named people for tonight changes (from the web app) |
| `CheckedIn` | A person checks in to a session |
| `ConsentChanged` | A person grants or withdraws consent to be recorded, released or remembered |
| `ClipReleased` | A consented clip is released to the web app |

## What the robot senses

| Event | Written when |
| --- | --- |
| `Utterance` | Someone says a line: speaker, text, times, and whether a laugh followed |
| `RoomLaugh` | The room laughs: start, end and how loud |
| `SharedEvent` | Something the room does together beyond laughing: applause, singing along, a gasp |
| `TrackStarted`, `TrackUpdated`, `TrackEnded` | A person is seen, moves (position and pose, 10 to 20 times a second) and leaves |
| `PtzState` | A camera or the head reports where it points |

## What the robot thinks and does

| Event | Written when |
| --- | --- |
| `SlotSurprise` | A surprise model reports how surprised it is about one slot (a person, the room, AUTOMAT, a running bit) |
| `ActionTaken` | AUTOMAT does something, with the probability it chose it with (for testing choices offline) |

## Memory (written by automat-memory)

| Event | Written when |
| --- | --- |
| `SurprisePeak` | Surprise about a slot spikes beyond what was expected |
| `EpisodeClosed` | An episode ends and is stored, with why it ended |
| `SlotCreated`, `SlotUpdated`, `SlotDeleted` | A person's or bit's sheet is made, corrected, or removed ("forget me") |
| `HookPromoted` | A recurring phrase that keeps landing (a laugh, applause, singing along) becomes a slot of its own, once |
| `MemoryRetrieved` | Past episodes are brought into working memory |
| `CallbackDetected` | A later line uses a hook that was already promoted, each time |

Memory payloads keep their fields open until the memory port settles them.
