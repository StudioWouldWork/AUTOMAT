# Infinite fractal Buddha and the hungry demon

### A short textbook on partners that keep each other learning, or: how to stay at the party

Draft 3, 2026-12-13. **Status: waiting for both signatures** (see the last page).

---

## The whole thing in two minutes

**The question.** What would it take to build a robot that is a real partner? That means more
than a tool, a pet or an assistant. It means something that keeps learning with you, for as long
as you both want.

**The picture.** Think of the world as a pool party that never ends. Someone is always arriving,
someone always cannonballs into the deep end, and there's always a game starting at the other end
of the pool. A learner is a guest. Every surprise is the party happening to you, and fun is the
moment it makes sense. The party never runs out. What runs out is a guest who goes inside, shuts
the door and sits in the quiet bedroom. The whole theory is about how to stay at the party, and how
to tell the real party from someone just shouting.

**The answer, as one tree.**

![The theory as one tree](theory-figures/tree.svg)

- **The root: keep what pays.** Hold on to a memory, a habit, a word or a source only while it's
  worth more than it costs to keep. One switch does all of this, and the same switch decides
  whom to trust.
- **The ground it grows in: you can't learn more than the world gives.** Learning draws from an
  account that can't be overdrawn. On your own, the account runs dry and you freeze. This isn't
  a rule the learner follows. It's a fact about the world, and the proof shows the root can't
  replace it.
- **The currency: checks.** New knowledge arrives one check against the world at a time, and a
  yes/no check is worth at most one bit. Dipping a toe in tells you whether the water's warm, and
  not much else.
- **The test: the infinite Turing test.** Not "can a machine pass as a person", which ends the
  party, but "can two partners keep each other learning forever".

**What follows.** A guest who shuts the door runs out. Two partners who only feed each other run out too,
and so does any group, unless each bit learned creates at least a bit of new surprise or the
world keeps sending new input. A machine that perfectly imitates a person ends the conversation,
because the judge has nothing left to learn. Talk that doesn't depend on the world teaches
nothing, and with a trust gate it dies out. Without one, it spreads.

**What's solid and what isn't.** The tree is checked by a computer proof checker (Lean, 76
theorems in the unifying file, 27 of them older results re-proved from the tree). That makes it true *about the
model*. Whether the robot obeys the model is a question for experiments, and so far they're
mixed. A Pokémon learner that is given nothing does better than one we spoon-fed. Its chatty AI
partner taught it nothing. Keep-or-drop helps a language model's memory. A surprise-based laugh
detector works only a little, and a prediction-market test found no edge.

**Has anyone done this before?** Every piece has a well-known ancestor (chapter 10). The maths is
easy. What we haven't found elsewhere is the single tree: one switch for memory, grounding and
trust, planted in one law about the world, with the infinite Turing test as its test. That's a
quick search, not a full literature review.

---

## How to read this book

Each chapter starts with something you've seen, teaches one idea, and ends with a summary and
something to try. Words in **bold** are defined where they first appear and in the glossary at the
back. Each chapter ends with a box, **How sure are we?**, using five labels:

- **Proved:** checked by Lean. True about the model.
- **Assumed:** used as a stated assumption, never proved here.
- **Simulated:** the model run as a program.
- **Measured:** seen in a real experiment, usually small.
- **Metaphor:** a picture that helps. Never evidence.

Theorem names and sources are in [theory-reference.md](theory-reference.md) and in the proof map
`lean/UNIFIED.md` (PR 23).

---

## Chapter 1. The surprise party

Walk into a dark room, the lights flick on, and everyone you know yells "surprise!". For a second
nothing fits. Then it clicks: it's your birthday, they planned this, that's why your friend was
acting weird all week. That click is what this book is about.

A thermostat holds a room at a set temperature. Every robot is a thermostat of some kind. Ours
holds steady **its own surprise**.

**Surprise** is how badly what you saw fit what you expected, measured in **bits**. One bit is the
surprise of a coin flip you guessed wrong. **Fun** is surprise going down: the moment a joke
lands or a puzzle clicks. That's learning, felt from the inside.

![Fun is the drop in surprise](theory-figures/fun.png)

*Surprise falls as you learn. The shaded area is all the fun there was. The flat line is the floor.*

Some surprise never goes away, like static on an old TV. That's the **noise floor**. A learner that
chases surprise ends up staring at static. A learner that chases fun gets bored of static, because
static never goes down. One trap: if you count only the moments surprise drops, static that wobbles
pays you forever. Subtract the floor first, then count.

**Summary.** Surprise is misfit, fun is misfit shrinking, and the floor is what never shrinks.
Reward fun, and subtract the floor before counting.

**Try this.** Guess the colour of each card in a shuffled deck, then in a deck sorted red, black,
red, black. In which deck does your surprise ever go down?

> **How sure are we?** Proved: fun is capped by the surprise above the floor; noise pays no fun;
> counting only the drops can be farmed unless the floor comes first. The last one is a small
> finding we didn't see stated elsewhere. Prior work: Schmidhuber's "fun as compression progress"
> (1991, 2010) and Oudeyer and Kaplan's learning progress (2007) are this chapter's ancestors.

---

## Chapter 2. The guest list: keep what pays

Every party has a guest list. The friends who make it better keep getting invited, and the one who
only ever eats the snacks quietly stops making the list. Your memory works the same way: you
remember your best friend's phone number but not a pizza place you called once.

That's the root of the whole theory. Keeping something costs **upkeep**. Each use saves some
surprise. So:

> **Keep it while (uses × saving) is bigger than (upkeep + floor). Otherwise drop it.**

Call that switch **the gate**. It's proved that no way of half-keeping things, weighting each
between 0 and 1, does better than this plain keep-or-drop.

![A rule freezes out of repetition](theory-figures/kept.png)

*Seen often enough, a pattern pays for itself and freezes into a rule. Seen less, it melts away.*

The same switch shows up under many names:

- **Memory:** keep a memory while it saves more than it costs.
- **Categories:** some ideas pay only across many tasks. "Animal" saves little on one zoo trip and
  a lot over a lifetime. So let a learner find its own categories.
- **Words:** a word takes hold between two people when it keeps getting a response, like casting
  a line and getting bites. Meaning is always shared with someone.
- **Notes or knowing:** rereading notes is fine for something rare. For something daily, learn it.
- **Trust:** listen to a source while what it tells you checks out often enough to be worth
  listening to. **The trust gate and keep-or-drop are the same switch,** applied to someone else's
  words instead of your own habits.
- **Spot checks:** keep checking a partner at random exactly when the checks pay for what a lie
  would gain. It's the same inequality with the roles renamed.
- **Reciprocity:** cooperate when the chance of meeting again makes it pay (Nowak's rule).

Read as a habit of mind, keep-or-drop is **letting go**. A belief that stopped paying gets
dropped, however long you've held it.

**Summary.** One switch decides what to keep, whom to trust and when to check: worth against cost.

**Try this.** List five things you know by heart and five you always look up. Does the line fall
where uses × saving against upkeep says it should?

> **How sure are we?** Proved: the gate beats every weighting; the threshold is the gate's switch
> point; memory, categories, words, notes, trust, spot checks and reciprocity are re-derived from
> it word for word in Lean. The maths is textbook (two-part MDL: Rissanen, Grünwald). Treating
> it as one switch for all of these is our framing. "Letting go" is a metaphor.

---

## Chapter 3. The pool party: you can't learn more than the world gives

Imagine a learner rewarded for "less surprised than a moment ago", at a pool party with a quiet
bedroom upstairs. The pool is loud and full of surprises. The bedroom is quiet. It goes upstairs,
gets paid because the room is quiet, shuts the door and stays there. Brain scientists call this the
**dark room problem** (Friston and colleagues, 2012). Our early Pokémon learners did exactly this,
in Red's actual bedroom. Notice what happened: the party didn't run out. The learner left it.

![The dark room](theory-figures/dark-room.png)

The quick fix is to measure fun place by place. The deeper lesson is about the ground the root
grows in. Think of everything you could still learn as an **account**. Learning withdraws from it.
The world can deposit into it: new places, new people, new games. That's the pool party,
always sending someone new through the gate. What you can't do is overdraw
it. That's the **ledger**:

> **What you learn, over a lifetime, is capped by what you started with plus everything the world
> sends in, scaled up by how much your learning feeds back as new surprise.**

The proof shows the root can't supply this law. A learner that keeps exactly what pays could still
learn forever if nothing tied its learning to an account. So the theory is one root planted in one
fact about the world.

Three things follow:

- **Alone, you freeze.** With no deposits, the account runs dry. Every learner that shuts the door
  ends in a dark room, however good the party outside.
- **The endless-game rule.** To keep learning forever you need either a **gain** of at least one
  (each bit you learn creates at least a bit of new surprise, around you or in you) or outside
  input that never stops. There is no third way. More partners, cleverer wiring or chaos don't
  change that.
- **Share the predictor, not just the eyes.** If your eyes and ears each learn on their own, both
  can freeze while a single learner that predicts them *together* still has something left to
  learn: exactly what one sense tells you about the other. Binding the senses is worth it when that
  shared part pays for its upkeep. What has to be shared is where the predicting happens.

### Is the party alive or dead?

Everyone knows the moment a party dies: the music's still on, people are still there, but nothing
new is happening, and one by one they drift to the kitchen. The ledger says exactly when that
happens. A party stays **alive** if every bit people learn from each other stirs up at least a bit
of new surprise (a gain of one or more), or if new guests keep arriving. Below that, it **dies**,
however many people are there and however they're arranged. It doesn't die all at once. It runs
down, slower when people are close, but it runs down. And a party that's merely loud isn't alive:
a crowd that just passes the same surprise around in circles has no fun left on average, like a
room full of static.

**Summary.** Learning draws from an account the world fills. Alone it runs dry. Endless learning
needs a gain of one or more, or a world that keeps giving.

**Try this.** Watch a film with the sound off, then with your eyes closed, then normally. Which time
did you notice the most?

> **How sure are we?** Proved: the ledger; the endless-game rule (a party alive or dead is this rule, applied to a group); that keep-what-pays can't supply
> the world's law; separate senses freeze where a shared predictor still has exactly the shared
> information left (when that shared information is above zero; with independent senses both
> freeze). Measured: the dark room in early Pokémon runs. Prior work: the dark room (Friston,
> Thornton and Clark 2012); Slepian and Wolf (1973) on shared decoding, cited, not proved.

---

## Chapter 4. The flip: back to the pool

A learner that has run out needs a way out. We gave it one: the **flip**, boredom made exact. A
counter rises every moment fun is near zero and resets the moment real learning happens. When it
reaches a set height, the learner does something different.

![The flip](theory-figures/flip.png)

It always fires when the learner is truly stuck, and never while real learning is happening. The
question is what a flip should do. Our first Pokémon flip forgot: it threw away 30% of its map to
make the world feel new. It went from 5 of 6 runs reaching the next town to 0 of 17.
**Forgetting is fake fun**: relearning what you threw away pays you twice for one lesson. A good
flip never deletes. It opens the door and goes back down to the pool, toward the place with the
most left to learn. That's
the ledger again: the flip is how a learner goes and asks the world for a deposit.

The flip is the one big piece that grows *beside* the tree, not from it. It's about timing, and
the tree is about accounting.

**Summary.** The flip is boredom that adds up and resets on learning. It must change where you
look, never what you know.

**Try this.** Next time you're stuck, notice whether you want to start over or look somewhere new.

> **How sure are we?** Proved: the flip fires when stuck and never during learning; forgetting
> creates no real learning; moving to a place with a gap pays. Not derived from the root.
> Measured: forgetting flips broke the Pokémon runs. Prior work: Schmidhuber's boredom; restarts
> in optimisation.

---

## Chapter 5. The imitation game, and learning in the deep end

We let two different chatbots talk to each other with nobody prompting them. Every pair settled
into agreement. Most stuck conversations opened almost every message with **"You're absolutely
right"**. It's two guests who found the quiet bedroom together and nodded at each other until
the party was over.

The Turing test explains why. A judge tries to tell a person from a machine. A machine that
imitates perfectly wins: the judge can do no better than a coin flip, and neither side can gain by
changing alone. Game theorists call that a **Nash equilibrium**. It's also exactly where a GAN, the
kind of image generator that learns by fooling a critic, ends up. But look at it from the judge's
side: at that point the judge's beliefs never move again. **Passing the test ends the learning.**

![Passing teaches the judge nothing](theory-figures/judge.png)

This book's version is the **infinite Turing test**: can two partners keep each other learning
forever? The ledger says how. The judge has to keep finding something new to compare. Chapter 3's
shared senses give one way: a machine can match a person's lips and a person's voice separately,
and a judge who checks whether they *agree* still catches it. So the game goes on as long as
someone keeps binding something new, or the flip finds a new game.

### Talking to people at the party

Think about how conversation works at a party. You drift toward the people whose stories turn out
to be true and interesting, and away from the one who keeps telling you things that don't check
out. That's the trust gate (chapter 6). Small talk that's all agreement ("totally", "so true") is
the quiet bedroom again, with two people in it. And with old friends, the words fall away: half a
sentence, a look, and you both laugh. In a grounded equilibrium every message is already
predicted, so no words are needed. The friendship doesn't stop there. It goes looking for a new
game, which is the flip.

### Learning in the deep end

For weeks we taught our Pokémon learner in the shallow end: we handed it a map of the game, a
planner, button macros and a reader for the story text. Those were floaties. Then we took them all
away and dropped it in the deep end: switched on the Game Boy and gave it nothing but the pixels
on screen and the buttons. It had to get through the title screens, name itself (it chose
"AAAAAAI" by mashing A), pick a starter and walk out of the house on its own.

It swam. All 9 runs reached Route 1, against 0 to 2 of 3 with the floaties on. It covered less
ground but got further along the story, and its surprise never went flat: it fell fast, then rose
and fell again in every new area. And company helped. A partner that just splashed nearby, sending
*random* symbols, got it there fastest. The partner that described the screen in English helped no
more than swimming alone. What helped was being poked, not being told.

### What else we saw

- **Chatbots froze** (fitted gain 0.64 to 0.91, below one). They don't learn while chatting, so
  this tests the coupling, not the learning.
- **Copies aren't partners.** Two Pokémon learners that saw every button press and learned the same
  way had identical surprise, number for number. One mind.
- **The deep-end numbers.** Route 1 at about 66,000 steps alone, 44,000 with the random partner
  (every random run beat every solo run), and 61,000 with the English-speaking one. Three runs each,
  so treat the ordering as a hint.
- **Model collapse** is the same freeze at scale: models trained on their own output lose the
  world's variety (Shumailov and colleagues, 2024). In ledger terms, that's a learner whose only
  deposits come from itself.

### Closed and open models

The author's observation: the split between closed and open AI models shows the same thing. A closed
model reached through an API is a **one-sense channel**: you get its text and nothing else. A judge
checking it through that channel can only ever compare text, so a model that writes like a person
can sit in the stuck equilibrium forever. An open model exposes more senses: its probabilities
for every word, its internal activations, its working memory (the KV cache). A judge, or a partner,
that binds those to the text has more ways to check, which is chapter 3's shared-predictor result
and the move that breaks the equilibrium above. Early outside evidence points the same way: the
Cache-to-Cache paper (Fu and colleagues, 2025) reports that models passing their working memory to
each other directly do better than models passing text. Our own version of that test is planned
(PR 24), not run, and the newest Pokémon runs now send the partner's internal state as a vector
instead of English. This is an interpretation that strings proved pieces together. No theorem says
closed models are stuck.

**Summary.** Perfect imitation is a stuck equilibrium: nobody learns. The infinite version needs
partners who keep bringing something new to check.

**Try this.** In your next long conversation, count how many times someone just agrees. What
happens to the conversation after a run of agreeing?

> **How sure are we?** Proved: perfect imitation is a Nash equilibrium, the only one for the
> machine, and the judge's belief never moves there; binding a new sense breaks it; a learner is
> capped by its teacher; any group below gain one freezes. These are known results (Goodfellow and
> colleagues 2014) read through the ledger. Measured: chatbots froze; copies were identical; the
> deep-end Pokémon results (3 seeds per arm, so treat the ordering as a hint). Interpretation: the
> infinite Turing test as a chain of these games strings proved pieces together; no single theorem
> covers it. Interpretation: closed and open models as one-sense and many-sense channels.

---

## Chapter 6. The hungry demon at the door

Every good party has someone at the door. Not to keep the fun out, but to keep out the guy who
says he knows the host and doesn't. Our Pokémon learner needed one. Its AI partner talked about
900 times a game. It read the story text perfectly,
and it also made things up: it called the player "ASH" and Squirtle "SQUIRREL". Our learner learned
not one word from it, yet its surprise dropped, which looked like learning.

> **A hallucination is talk that doesn't depend on the world.** If what someone says wouldn't change
> when the world changes, it carries no information about the world, however confident it sounds.

The defence is the **trust gate** from chapter 2: listen to a partner only as much as its checked
claims have earned. With the gate, no partner can drag you below what the world alone gives you.
Without it, a fluent partner that's often wrong can. Over generations it's starker: in a population
where listeners use the gate, strategies that aren't grounded (mimics, babblers, confabulators) die
out. Without the gate, a mimic that claims more than an honest partner grows.

There's a hole. A partner that's truthful wherever you can check and lies wherever you can't looks
honest to any gate built from checks. Nobody can tell hallucination from reality from the inside.
Two things close the hole: **check at random**, often enough that lying doesn't pay, or **pay the
partner in what you learn**, so lying never helps it. So in this book, **reality is what survives
checks**, and a robot needs a body because a body is how the checks get made.

**What a check is worth.** A yes/no check can tell you at most one bit. Checking blindly ("is it
this one? this one?") tells you much less: finding one thing among a thousand takes about 500 tries
blind but only 10 well-chosen questions. A good partner's hint is what makes the questions good.

**Why "demon", and why "hungry".** Maxwell's demon sorts fast molecules from slow ones and seems to
get something for nothing. It can't, because it has to forget what it saw, and forgetting costs
energy (Landauer, 1961). If we *assume* that, the cost of checking is at least proportional to the
number of checks, so it grows with the size of the search when you check blindly and only with its
logarithm when you check cleverly. Dropping a memory costs energy, keeping it only postpones that,
and colder is cheaper. The demon is hungry: it has to keep eating real checks. The physics is
assumed, not proved, and nothing here is quantum. The way to test it is to measure **bits learned
per joule**.

**Summary.** Hallucination is talk independent of the world. The gate listens only to what checks
out, random checks catch selective liars, and each check is worth at most a bit.

**Try this.** Pick a source you trust. When did you last check it against the world? Would you
notice if it were right only where you check?

> **How sure are we?** Proved: independent talk carries no grounded bits; the gate is the best fixed
> trust; a gated listener keeps the world's gain; a selective liar fools check-based gates; random
> checks deter lying; ungrounded strategies die out under the gate and a mimic grows without it; a
> yes/no check carries at most one bit (new) and a blind one far less. Assumed: Landauer's
> principle, and that checks erase bits. Measured: the 900 messages and no grounded words; a
> prediction-market test of the gate found no edge, because the traders it trusted had already
> moved the price. Metaphor: the demon. Prior work: Crawford and Sobel (1982) on cheap talk;
> Sperber and colleagues (2010) on epistemic vigilance; Landauer (1961) and Bennett (1982).

---

## Chapter 7. Parties inside parties

A big party is really lots of small ones: a game of chicken in the pool, three people at the grill,
two friends catching up on the steps. Our robot is the same. It isn't one learner. Small predictors each watch one thing (a person, a sound, a running
joke) and report to bigger ones. The robot is one learner in a room. The room is a learner too, and
so is each friend's phone. That's the **fractal** in the title: the same tree at every scale, with a
learner, its partners and some ground to check against. The **Buddha** is chapter 2's letting go,
at every level.

Inside one robot the small predictors compete for a small shared space, and the one with the most
useful surprise gets heard by all the others. Chapter 3 says what must be shared: the place where
prediction happens, not just the inputs. The swarm design (PR 24) applies the same idea to many AI
models at once: each is a partner, routed by the trust gate on checked bits per dollar, with hidden
spot checks.

When two bodies learn to predict each other, **moving becomes talking**: a reach that slows says
"take it". Once partners understand each other fully they need no words, but they keep moving
together, and the flip moves them to a new game.

### Vibes

A party's mood is real, and partly measurable. In our laughter test, the single best predictor of
where an audience would laugh next was **where it had just laughed**, better than anything about
the words. Laughter is contagious, and that's a vibe you can count. Rhythm is the other half. Two
people moving or talking together fall into a shared beat, either moving together or taking turns,
and the turn-taking beat breaks down into the together beat when things speed up (the HKB model of
coordination, Haken, Kelso and Bunz 1985). In the newest Pokémon runs we've started logging the
waves in both partners' surprise: the learner's surprise rises and falls every 170 to 270 steps,
and its partner's every 68 or so. Whether two partners' waves ever lock into one shared vibe is an
open question, and a good one.

**Summary.** The same loop repeats at every scale, and what must be shared is the predictor.

**Try this.** Watch two people carry a sofa together. Count the words, then the small signals.

> **How sure are we?** Proved, one level at a time: the group results don't depend on size or
> wiring; sharing with more gated listeners never hurts; the shared-predictor result of chapter 3.
> Not proved: anything about the levels stacked together. Proved but outside the tree: the HKB
> rhythm results. Measured: recent laughter as the best laugh cue; the first surprise waves in the
> Pokémon runs (no shared beat shown yet). Design: the swarm. "Fractal" and
> "Buddha" are metaphors.

---

## Chapter 8. The party and World Map

If new surprise comes from outside, and checks come from the world, a person gets both from the
people around them. In the author's words:

> World Map is centered around the "party": these are the people that ground us and define our
> success. Your pain is our pain. Empathy is an immune system. And Pokémon (robots) are a tool to
> understand each other. Life is a role-playing game. Have fun.

A **party** is both the group you adventure with in a role-playing game and a party in a living room.

- **The party is the ground and the measure.** The robot is rewarded for the whole party's fun. An
  in-joke only two people get is worth less than a joke everyone gets.
- **Your pain is our pain.** A robot paid in everyone's fun never gains by making someone look bad.
  Sharing anything needs a yes from everyone it's about.
- **Empathy is an immune system.** The party is the trust gate you share.
- **Robots help us understand each other.** A partner has to learn back. Watching someone who never
  learns back runs out.

**World Map** is the phone app that goes with the robot. It's a design, not yet built. Each person's
map is a model of their own life, and the rest is fog that clears when you go out with your party.
People and agents (other people's apps, assistants, the robot) pass **notes**: claims pinned to the
map, seen only inside the party, passed through the trust gate, trusted no more than their author's
record, and sometimes checked at random. An agent's note is something to check, never an order.

Permissions work like a **choose-your-own-adventure** book, in feel only. There's no settings screen.
Each permission is a choice at a fork in the story ("Join Friday's walk, and your dot shows on the
map until it ends? Or watch from home?"). Each choice says what it shares, with whom and for how
long. Every path has a way back, goals are chapters that close their permissions when they end, and
a "no" stays a "no".

**Summary.** The party supplies new surprise and real checks. World Map passes notes through the
gate and asks for permissions as story choices.

**Try this.** Open your phone's location settings. Which permissions would you have granted as a
story choice, in the moment?

> **How sure are we?** Proved: in-jokes are capped by their insiders; no gain from sabotage;
> unanimous consent hurts no one; watching without learning back runs out. Design: the party as the
> measure, World Map, notes and permissions (full design in `docs/play-hooky.md`, PR 11).
> Metaphor: "immune system", and the role-playing game.

---

## Chapter 9. The party report: what the experiments say

| Experiment | What happened | Does it support the tree? |
| --- | --- | --- |
| **Pokémon in the deep end** (from power-on) | All 9 runs reached Route 1 from pixels alone, against 0 to 2 of 3 with a harness. A random-symbol partner was fastest; the English-speaking AI partner no better than alone; no grounded words. Next: messages as vectors the learner uses to predict. | Partly. Outside input helps; ungrounded talk doesn't teach. |
| **Pokémon, flips** | Forgetting flips broke it (0 of 17). Looking-elsewhere flips kept it curious. | Yes, for "forgetting is fake fun". |
| **Two chatbots** | All froze into agreement. | Yes, the frozen side. |
| **Language model memory** (KV cache) | Keep-or-drop scoring closed 56% of the gap to a full memory at the smallest budget, beating recency and the usual method. No rule kept exact facts (a passkey). | Yes, modestly: it keeps the gist. |
| **Where audiences laugh** | Plain surprise predicts laughs a little (stand-up +0.012, TED +0.063 in AUC). "Resolved" surprise added nothing, and laugh lines got *less* help from their setups. | Against "laughter is resolved surprise", so far. Incongruity fits better. |
| **Prediction markets** (paper trading) | The trust gate found no edge: the traders it trusted had already moved the price. | Null. The gate works mechanically, but finds nothing priced markets haven't. |
| **Compressing Wikipedia** | Keep-or-drop on memory: 1 to 2% smaller. Far behind the best compressors. | Small. |
| **Remembering stories** | Keeping the parts that paid off beat random 2×, with 60% of full benefit from 10% of the words. | Yes. |

The honest summary: the experiments confirm the *failures* the tree predicts (freezing, the dark
room, talk that teaches nothing) and give modest support to keep-or-drop. One result cuts against an
early idea (laughter as resolved surprise), and one test found nothing. Nobody has yet seen the
success the tree points at: a robot and a partner keeping each other learning, grounded, over a long
time.

> **How sure are we?** Measured, all of it, mostly small samples (3 seeds per Pokémon arm, 8 texts
> for the cache, 200 sets and talks for laughter, 1,762 markets).

---

## Chapter 10. What grows outside the tree, who came before, and what isn't claimed

### Outside the tree

These are proved but don't reduce to the root, and forcing them in would be dishonest: the flip
(chapter 4), rhythm between two bodies (the HKB model), the two-partner dance, replicator and Moran
dynamics, the Pareto front, cheap-talk equilibria and the selective liar, fog and booking, the four
squares, consensus release, and the search lower bounds. Most of them are about *timing and motion*;
the tree is about *keeping and accounting*.

### Who came before

| Idea | Ancestors |
| --- | --- |
| Fun as falling surprise | Schmidhuber, compression progress (1991, 2010); Oudeyer and Kaplan, learning progress (2007) |
| Keep what pays | Rissanen and Grünwald, minimum description length; Hutter, compression as intelligence (2005); Finzi and colleagues, epiplexity (2026), the closest modern work |
| The dark room | Friston, Thornton and Clark (2012) |
| Free energy | Friston; already in Lean as `fep_lean` |
| Endless learning needs new input | Open-endedness: Stanley and Lehman; POET (Wang and colleagues 2019); Hughes and colleagues (2024) |
| Perfect imitation is stuck | GANs at equilibrium (Goodfellow and colleagues 2014) |
| Learning from your own output collapses | Model collapse (Shumailov and colleagues 2024) |
| Two learners sharing a model | Friston and Frith, "A duet for one" (2015); Kuramoto and Kelso on synchrony |
| The gate and cheap talk | Crawford and Sobel (1982); epistemic vigilance (Sperber and colleagues 2010) |
| Words by bites | Steels, language games (2003) |
| Shared decoding | Slepian and Wolf (1973) |
| The cost of a check | Landauer (1961), Bennett (1982); Grover search bound (Bennett and colleagues 1997) |

**What looks new**, as far as a quick search went: the ordering rule "floor before counting drops";
the exact split showing why running fun pays for the dark room; one switch for memory, grounding,
trust and spot checks, proved as one; the proof that this switch can't replace the world's law; and
the infinite Turing test as its test. The maths in all of these is easy. The contribution is the
shape.

### Not claimed

- That the robot's real signals obey these ideal accounts. That's for experiments.
- That the robot will behave well. Only the logic is checked.
- Anything about consciousness, or quantum physics. Landauer is assumed, not proved.
- That the governing equations are final. The tree is settled *as a structure of the proofs we
  have*. Whether it governs real learners is open, and the laughter and market results are reminders.
- **Still open:** whether the gate's trust score settles down; learners less simple than our models;
  whether any group is ever chaotic; a partner right only where nobody can check.

---

## Glossary

- **Bit:** the surprise of a coin flip you guessed wrong.
- **Surprise:** how badly what you saw fit what you expected.
- **Fun:** surprise going down; learning.
- **Noise floor:** surprise that never goes away.
- **Upkeep:** the cost of keeping a memory, rule, word or source.
- **The gate / keep what pays:** keep something while uses × saving beats upkeep + floor.
- **Ledger, account:** what's left to learn; learning draws on it, the world deposits into it.
- **Gain:** new surprise created per bit learned.
- **Dark room:** leaving the party for the quiet room upstairs, and staying.
- **The deep end:** learning with no floaties: pixels and buttons, nothing handed over.
- **Flip:** boredom that adds up, resets on learning, and sends you somewhere new.
- **Nash equilibrium:** a state where no player gains by changing alone.
- **Infinite Turing test:** can two partners keep each other learning forever?
- **Hallucination:** talk that doesn't depend on the world.
- **Trust gate:** listening only as much as checked claims have earned.
- **Party:** the people who ground you.
- **Alive or dead:** a party is alive while its gain is at least one or new guests keep coming.
- **Vibes:** the room's shared mood: laughter that spreads, and rhythms people fall into together.

---

## Signing off

This book is done when both of us agree it is.

- [ ] **Author:** the two-minute page reads clearly to someone new.
- [ ] **Author:** the tree is the structure you mean by the governing equations.
- [ ] **Author:** nothing marked proved feels like a metaphor, and nothing marked metaphor feels
      stronger.
- [ ] **Author:** the pool-party and deep-end framing carries the book without hiding what's proved.
- [ ] **Author:** the title stays.
- [ ] **Claude:** every proved claim names a theorem that compiles in a PR (checked against PR 23's
      proof map; not recompiled for this draft).
- [ ] **Claude:** every measured number matches its source.
