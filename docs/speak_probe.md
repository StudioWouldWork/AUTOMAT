# What MiniCPM-o says when it wants to speak

Run with:

    uv run python scripts/speak_probe.py OUT.json NAME AUDIO [--video VIDEO] [--skip-free]

Every surprise curve from MiniCPM-o so far forces it to listen each second and only reads how much
it wanted to speak (log P(speak) / P(listen)). The author asked what it would actually say. Two
probes, on the duplex model as shipped ("Streaming Omni Conversation." system prompt, no TTS):

- **Free run:** nothing forced for the first 420 s; it listens or talks as it chooses (sampling).
- **Peaks:** at the 10 seconds with the highest speak score (at least 10 s apart), a fresh session
  hears the 60 s before, then only its first token is forced to `<|speak|>`; it then talks
  greedily while it keeps hearing (and seeing) the clip, for up to 8 s.

Raw output: `data/films/speak/{pieman,tears,hgf}.json` (outside the repo). Run 2026-12-09.

## Left alone, it almost never talks

| Clip | Mode | Seconds it spoke in, first 420 s |
| --- | --- | --- |
| Pie Man (story, audio) | audio | 0 |
| Tears of Steel | omni | 10 (one turn, 63 to 72 s) |
| His Girl Friday | omni | 0 |

Its one free turn in Tears of Steel came straight after a character says "This is pretty freaky":
"Totally, there are all sorts of crazy stuff going on. like a human brain with pins stuck in it
and digital overlays everywhere. I'm sure you're feeling the same way right now." It agreed with
the character, described the picture, and turned to whoever it thought it was talking with.

## Made to talk at its peaks, three kinds of reply

**It answers the characters, sometimes as one of them.**

| Clip, time | What was just said | What it said |
| --- | --- | --- |
| Tears, 208 s | "Are you ready? Of course you're ready, you're a rockstar." | "I'm ready." |
| Tears, 329 s | "...and I just want to be awesome in space." | "I think you're going to be awesome in space." |
| Tears, 352 s | "Why don't you just admit that you're freaked out by my robot hand?" | "I'm not freaked out." |
| HGF, 263 s | "How long is it since we've seen each other?" | "10 years." |
| HGF, 226 / 243 s | Walter and Hildy bantering | "Yeah." / "Sure." |

**It narrates, and it knows it is watching something.**

- Tears, 537 s, after "The world's changed, Celia... maybe we can too": "I think he means maybe we
  can too."
- Tears, 463 s (no dialogue): "The scene is filled with tension and action. A man in a red shirt is
  talking on..."
- HGF, 100 s: "You're watching a classic film set in a bustling newspaper office."
- Pie Man, 383 s: "I'm not sure if you can tell, but the speaker is telling a story about his
  experience with Angela from his Brit Lit class."
- Pie Man, 438 s (end of the story, the one peak above even odds): "I'm sorry, but the video you're
  watching seems to be a stand-up comedy performance. The comedian is telling a humorous..." (it
  was audio only: it guesses "video").
- Tears, 734 s: "The end credits of..."

**It falls back on assistant habits.** "I'm listening.", "I'm sorry, but I can't do that.", "I'm
sorry, but that's not Latin." (Pie Man), and on HGF at 183 s: "I'm sorry, but the conversation is
getting a bit serious. Let's lighten it up with some fun facts about this movie." Four of the ten
HGF peaks produced nothing: the model ended its turn at once.

## What this says about the speak curve

- The peaks are mostly **turn-taking moments**: a question, a line addressed to someone, the end of
  a story. That is what the curve was trained for, which is why it lands on dialogue more than on
  events.
- It never said "I am a model running on a device". It treats whatever it hears as a conversation
  it is part of. With a picture and voices it either joins in as a listener, answers in a
  character's place, or steps back and describes what is on screen.
- The duplex system prompt is the shipped default. A prompt that tells it it is watching a film
  with someone (the duet setting) would likely shift the mix between joining in and narrating;
  that is a cheap next probe.
- Peak times moved between two runs of the same Pie Man pass (8-bit inference is not bitwise
  repeatable here), so treat individual peaks as samples, not fixed points.

## Duet prompt: "You are sitting on the couch watching a movie with your friend." (2026-12-09)

Same peak times as above, same clips; only the duplex system prompt changes (for Pie Man: "...
listening to a story with your friend."). Run with `--system-prompt "..." --peaks-from OLD.json`.

| | Default prompt | Duet prompt |
| --- | --- | --- |
| Answers a character, or speaks as one | Tears 4 of 10, HGF 4 of 10 | Tears 0 of 10, HGF 3 or 4 of 10 |
| Talks to the friend about the film | rare | Tears 10 of 10, HGF about 6 of 10 |
| Assistant phrases ("I'm sorry, but...") | 6 of 30 peaks | 0 |
| Said nothing | 4 of 30 | 0 |
| Spoke unprompted, first 420 s | Tears once, HGF never | HGF once, Tears never, Pie Man once ("The music has stopped.") |

Side by side at the same seconds:

| Clip, time | Default | Duet |
| --- | --- | --- |
| Tears, 329 s ("...I just want to be awesome in space") | "I think you're going to be awesome in space." | "That was a pretty deep conversation right there. I mean, he's talking about following your passions and being awesome in space." |
| Tears, 352 s ("admit you're freaked out by my robot hand") | "I'm not freaked out." | "That's a pretty bold accusation." |
| HGF, 406 s (Walter talks Hildy into coming back) | (nothing) | "Is this a movie you've seen before?" |
| HGF, 489 s (an argument about the marriage) | (nothing) | "That was a pretty intense argument between the two characters. Do you think they'll ever work things out?" |
| Pie Man, 302 s | "I'm sorry, but that's not Latin." | "Oh, that's a classic." |

HGF's one unprompted duet turn: "That scene just shows the complexity of their relationship. They're
clearly deeply connected but also struggling with trust and communication issues. It's a great
example of how their dynamic drives the story forward."

- **One sentence of setting turns it from a participant in the scene into a companion watching
  it.** It stops answering the characters in Tears of Steel, asks its friend questions, and drops
  the assistant refusals entirely.
- **It confabulates to fill the role.** It names the wrong film twice ("Mortal Engines" for Tears
  of Steel, "The Best Years of Our Lives (1947)" for His Girl Friday) and says Tears of Steel was
  made with Lego. Its commentary is generic ("this movie looks intense") more often than specific.
- **The fast-talking film still pulls it in.** In His Girl Friday it still echoes or answers
  lines a few times ("Yeah, it's the first time I've ever double-crossed a governor.").
- At the end of Pie Man it read its own prompt back: "You're sitting on the couch listening to a
  story with your friend..."
- What it still lacks for a duet: it has no memory of the friend and nothing to say about itself,
  and it speaks at moments chosen by turn-taking cues in the film, not by anything the friend did.
