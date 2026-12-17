# Storyboards for the explainer animations

For a Manim render, in the style of the existing scenes in `automat-animations/` (dark ground
`#0b1418`, teal `#4cc3b5` for the learner and kept things, orange `#f09a5a` for surprise and partners,
warm brown `#3a2a1c` for "the ground"). Each scene is 15 to 30 seconds, silent-readable, with at most
one line of on-screen text at a time. Numbers on screen must match the paper.

Two rules for every scene: draw only original shapes (no Pokémon or other game art; the game appears
as a plain grid of tiles), and keep any number on screen labelled with what it is.

---

## 1. The pool party (opening, ~25 s)

- **0 to 5 s.** A top-down pool, a rounded rectangle of blue. Small circles (guests) drift around it.
  Title fades in: "The world is a pool party."
- **5 to 15 s.** Guests keep arriving from the edge of the frame at random. Each time one splashes in,
  an orange ring expands from the splash: a surprise.
- **15 to 25 s.** One teal circle (the learner) is near a splash. Its ring is big, then shrinks as it
  "gets it". A small counter beside it ticks up: "fun". Caption: "Fun is the moment it makes sense."

## 2. The surprise party (~25 s)

- **0 to 6 s.** Dark frame. Lights snap on; a spike rises on a surprise-over-time plot.
- **6 to 14 s.** The spike falls smoothly to a floor line. The area under the curve, above the floor,
  fills teal and is labelled "fun".
- **14 to 25 s.** Split screen, right side: a TV of static. Its surprise line jitters around the floor.
  First, a counter that adds every downward tick keeps climbing ("counting only the drops pays for
  static"). Then the floor is subtracted and the line is smoothed; the counter stops. Caption:
  "Subtract the floor first."

## 3. The guest list (~25 s)

- **0 to 8 s.** A list of name tags. Each tag has a bar of "uses × saving" growing as it gets used,
  and a fixed grey bar for "upkeep".
- **8 to 18 s.** Tags whose bar passes the upkeep bar turn teal and lock in place, freezing like
  ice crystals. Tags that don't fade out.
- **18 to 25 s.** One tag is relabelled from "a memory" to "a friend's stories". Same switch, same
  bars. Caption: "Keeping a memory and trusting a friend are the same switch."

## 4. Shutting the door (~30 s)

- **0 to 8 s.** Side view: the pool party on the ground floor, a quiet bedroom upstairs. The learner
  walks upstairs. A "surprise" meter drops, and a "fun paid" counter ticks up even though nothing was
  learned. Caption: "Less surprise isn't learning."
- **8 to 20 s.** A bar labelled "what's left to learn" appears beside the learner. Deposits drop into
  it from the party below (new guest, new game). The door closes; deposits stop.
- **20 to 30 s.** The bar drains to empty and the learner greys out. Caption: "The party didn't run out.
  The learner left it."

## 5. Alive or dead (~30 s)

- **0 to 10 s.** A ring of guests passes an orange ball (surprise) around. Each pass, a guest learns a
  little (the ball shrinks) and stirs up some new surprise (the ball grows by "gain" times what was
  learned).
- **10 to 20 s.** A slider labelled "gain" sits at 0.6. The ball shrinks pass by pass and the room
  dims. Add guests to the ring: the ball still shrinks. Caption: "More people don't save it."
- **20 to 30 s.** Two ways back to life, side by side: the slider moves to 1.0 and the ball holds its
  size; or new guests keep arriving, each bringing a fresh ball. Caption: "Gain of one, or new guests."

## 6. The deep end (~30 s)

- **0 to 8 s.** A swimmer with floaties labelled "map", "planner", "text reader" in the shallow end.
  Three attempts toward a flag labelled "Route 1"; results: 0 to 2 of 3.
- **8 to 16 s.** The floaties come off. The swimmer drops into the deep end; the screen behind it is a
  plain grid of tiles (pixels in, buttons out). 9 of 9 attempts reach the flag.
- **16 to 30 s.** Bar chart, steps to Route 1 (lower is faster): alone about 66,000; random partner
  about 44,000; English-speaking partner about 61,000. Small label: "3 runs each". A splashing
  partner swims next to the fastest bar. Caption: "Being poked helped. Being told didn't."

## 7. The imitation game (~30 s)

- **0 to 10 s.** A judge between two curtains. Text bubbles come from each. A needle labelled "judge's
  belief: person or machine?" sits at the middle and never moves as the machine's bubbles match the
  person's. Caption: "Passing teaches the judge nothing."
- **10 to 18 s.** Two chatbot bubbles alternate "You're absolutely right" / "I completely agree", fading
  to grey. Caption: "Two guests agreeing until the party's over."
- **18 to 30 s.** The judge now sees two senses: lips and voice. The person's always match; the
  machine's drift apart. The needle swings. Caption: "Check something new and the game goes on."

## 8. The demon at the door (~30 s)

- **0 to 10 s.** A doorway with a small figure (the doorman). Claims arrive as cards. Some get a tick
  from the world (a check); a few are checked at random, shown with a die.
- **10 to 22 s.** Population view: coloured shares of "grounded", "mimic", "made up". With the doorman,
  the ungrounded shares shrink toward zero over generations. Caption: "With a doorman, made-up talk
  dies out."
- **22 to 30 s.** Same population, no doorman: the mimic share grows. Caption: "Reality is what
  survives checks."

## 9. Vibes (~25 s)

- **0 to 10 s.** An audience as dots. One laugh (a flash) makes neighbours more likely to flash next.
  Caption: "The best predictor of the next laugh is the last one."
- **10 to 25 s.** Two pendulum-like oscillators, teal and orange. Loosely coupled, they drift; coupled,
  they lock, either together or in turns. As tempo rises, the turn-taking lock snaps to together
  (the HKB transition). Caption: "Friends fall into a rhythm." End on the words dropping away from a
  speech bubble between them.

## 10. One tree (closing, ~25 s)

- **0 to 8 s.** Brown ground fills the bottom: "You can't learn more than the world gives."
- **8 to 16 s.** A teal root and trunk grow from it: "Keep what pays." Two branches split: "The
  threshold" (memory, words, trust, checks) and "The ledger" (the dark room, teachers, alive or dead).
- **16 to 25 s.** Small orange coins fall onto the tree: "Checks are the currency." Final card: "Can
  partners keep each other learning forever?"
