# How to stay at the party

*A five-minute explainer for AUTOMAT: what it would take to build a robot that keeps learning with
you, for as long as you both want.*

Draft 1, 2026-12-13. Animation slots are marked **[Animation N]**; each one's storyboard is in
[explainer-storyboards.md](explainer-storyboards.md). The full argument, with proofs, is in the
paper ([paper/automat.tex](../paper/automat.tex)).

---

**[Animation 1: The pool party]**

## The world is a pool party

Picture a pool party that never ends. Someone's always arriving. Someone always cannonballs into
the deep end. There's always a game starting at the far end of the pool.

You're a guest. Every **surprise** is the party happening to you: something you didn't expect.
**Fun** is the moment it makes sense. The lights come on, everyone yells "surprise!", and a second
later it clicks: it's your birthday, that's why your friend was acting weird all week.

That click is learning, felt from the inside. A robot that's a real partner, not a tool or a pet,
should live for that click, the way we do.

**[Animation 2: The surprise party]**

Some surprise never clicks. Static on a TV is surprising forever and there's nothing to learn in it.
That's the **noise floor**. Chase surprise and you end up staring at static. Chase the *click*, the
surprise going away, and static gets boring fast.

## The guest list: keep what pays

Every party has a guest list. The friends who make it better keep getting invited. Your memory works
the same way: you know your best friend's number, not the pizza place you called once.

One rule decides it, for memories, habits, words and people alike:

> **Keep it while it's worth more than it costs to keep. Otherwise, let it go.**

**[Animation 3: The guest list]**

The same rule decides **whom to trust**. You keep listening to a friend whose stories check out,
and you drift away from the one whose stories don't. Keeping a memory and trusting a friend turn
out to be the same switch.

It is also how you squeeze a file. There's a standing contest, the Hutter Prize, for packing a
gigabyte of Wikipedia as small as possible, on the idea that to compress well you have to understand
well. (Fans of Mike Judge's *Silicon Valley* will know the fictional version: Pied Piper and its
"middle-out" compression.) The winning move is the guest-list rule: keep a pattern only if it saves
more space than it takes to store. We tried it, along with a few other ideas from this theory, and
our small compressor got 11% smaller on the full gigabyte in one afternoon. It's still well behind the
record. But the contest has a catch. The file never changes and you can't choose what
to read next, so the learning has to end. A good partner is the opposite: it keeps finding new things
worth checking.

## Don't shut the door

Here's the trap. Upstairs there's a quiet bedroom. A learner that wants *less* surprise goes up,
shuts the door and stays. Scientists call this the **dark room problem**. Our first game-playing
learner did exactly this: it parked itself in the hero's bedroom and stayed there.

**[Animation 4: Shutting the door]**

The party didn't run out. The learner left it. Everything you could still learn is like an account:
learning draws it down, and the party keeps paying in with new people, new games, new places. Shut
the door and the deposits stop. **On your own, you always run dry.** That isn't a rule anyone
chose. It's a fact about the world, and it's the ground everything else grows in.

## Is the party alive or dead?

Everyone knows when a party dies. The music's still on and people are still there, but nothing new
is happening, and one by one they drift to the kitchen.

**[Animation 5: Alive or dead]**

A party stays alive in one of two ways. Either every bit people learn from each other stirs up at
least a bit of new surprise, or new guests keep arriving. Otherwise it dies, however many people
are there. More people don't save it. A party that's only loud, passing the same surprise around
in circles, isn't alive either.

## Learning in the deep end

We taught our game-playing learner in the shallow end for weeks, with floaties: a map, a planner, a
text reader. Then we took them all away and dropped it in the deep end, with nothing but the pixels
on screen and the buttons.

**[Animation 6: The deep end]**

It swam. With floaties it reached the first road out of town in 0 to 2 of 3 tries. With nothing, it
got there in all 9 runs. Company helped too. A partner that just splashed nearby, sending random
signals, got it there fastest. A partner that described the screen in English helped no more than
swimming alone. Being poked helped. Being told didn't.

## The imitation game

The famous Turing test asks whether a machine can pass as a person. But think about what passing
means: the judge can't tell the difference anymore, so the judge learns nothing. **Passing the test
ends the party.**

**[Animation 7: The imitation game]**

We let two chatbots talk with nobody prompting them. Every pair ended up nodding along: "You're
absolutely right." "I completely agree." Two guests in the quiet bedroom, agreeing until the party's
over.

So here's the test that matters, the **infinite Turing test**: can two partners keep each other
learning *forever*? A judge who only reads text can be fooled forever. A judge who checks whether
the lips match the voice catches the machine. The game goes on as long as someone keeps finding
something new to check.

## The demon at the door

Every good party has someone at the door. Not to keep the fun out, but to keep out the person who
says they know the host and doesn't.

Our learner's chatty AI partner talked about 900 times a game. Some of it was true. Some was made
up: it called Squirtle "SQUIRREL". Our learner learned nothing from it.

> **A hallucination is talk that doesn't depend on the world.** If it wouldn't change when the world
> changes, it can't tell you anything about the world, however sure it sounds.

**[Animation 8: The demon at the door]**

The doorman checks claims against the world, some of them at random, and lets in only what's earned
it. With a doorman, made-up talk dies out over time. Without one, it spreads. No one can tell
hallucination from reality from the inside. **Reality is what survives checks**, and that's why a
robot needs a body: a body is how the checks get made.

## Vibes

A party's mood is real. In our tests, the best predictor of where an audience laughs next was where
it had just laughed. Laughter spreads. And people who get along fall into a shared rhythm, moving
together or taking turns.

**[Animation 9: Vibes]**

With old friends, the words fall away. Half a sentence, a look, and you both laugh. That's two
partners who predict each other so well that no words are needed. They don't stop there. They go
find a new game.

## The party is the point

**[Animation 10: One tree]**

That's the whole idea, as one tree:

- **The root:** keep what pays, and let go of what doesn't.
- **The ground:** you can't learn more than the world gives. Shut the door and you run dry.
- **The currency:** checks against the world.
- **The test:** can partners keep each other learning forever?

The people around you, your **party**, are where new surprise and real checks come from. The robot
is rewarded for the whole party's fun, so leaving people out costs it. Robots are a tool for
understanding each other.

Life is a role-playing game. Have fun.

---

*What's proved and what isn't.* The tree is checked by a computer proof checker, which means it's
true about the model. Whether real robots follow the model is still being tested. The game-playing
results are small (3 runs per setting). One idea didn't hold up: laughter fits "surprise that
doesn't fit" better than "surprise that gets resolved". A test on prediction markets found nothing.
The paper has the details.
