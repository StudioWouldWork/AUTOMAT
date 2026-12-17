# World Map: design doc

**Final draft, 2026-12-12.** Status: proposal; nothing here is built yet. This draft is complete when the author and Claude both agree it is, the same consensus gate the doc describes. It consolidates the Play Hooky discussion of 2026-12-11 and 12: superseded ideas are removed, and the decisions are listed at the end.

## Guiding principle

In the author's words:

> World Map is centered around the "party": these are the people that ground us and define our success. Your pain is our pain. Empathy is an immune system. And Pokémon (robots) are a tool to understand each other. Life is a role-playing game. Have fun.

What that means for the design:

- **The party is the ground and the measure of success.** Not minutes in the app, not reach: whether the people in your party are better off. The partner law says the same thing formally: a pair is scored by its slower learner (Lean section 27).
- **Your pain is our pain.** Anything that hurts one member hurts the party, which is why release needs everyone's yes and anyone can veto a part about them (Lean section 30).
- **Empathy is an immune system.** The party's shared trust keeps out what would harm it. The agent gate (I.7) is that immune system for agents and their claims.
- **Robots are a tool to understand each other.** The robot is a partner that has to learn back, not a pet or a watcher. It is an original creature; "Pokémon" stands for the idea, not the brand.
- **Life is a role-playing game. Have fun.** In metaphor: it should feel like an adventure, with consent as a choose-your-own-adventure (I.2), but with no points, levels or XP. Fun, in the precise sense of the laws, is surprise resolved together.

## The idea in one paragraph

A partner needs to keep learning, and the laws say how: an infinite learner needs an infinite teacher (`learner_keeps_pace_with_teacher`). A robot that only learns from one person indoors runs out of world, and so do people. World Map is a phone app that gets people out, together. You make plans with your party, go out, and the map fills in with the places you've been together. Over time those places link into constellations, and the ones you keep returning to crystallise into the shape of your life with your people. Sharing happens only inside a party you were invited to and showed up at, and it ends when the party does. The joke name was "walk your friends", the way a dog gets its owner outside. The working name for the whole effort was Play Hooky.

This doc has three parts: **I. World Map** (the app), **II. The robot experiments**, and **III. The theorems** in `lean/AutomatCompanion.lean`. Lean sections 11 to 24 are in `AutomatGeneral.lean` (PR #8, and PR #10 for 23 and 24); this file's start at 25.

# Part I. World Map

## I.1 The core loop

**Make a plan, go out together, and the map fills in.**

- **The map starts dark,** like the fog of war in a game. A tile lights up when you're there with someone. Going alone lights it faintly, in your copy only.
- **Constellations** are places linked by what happened between them: a route walked together, a plan, the notes people tapped onto places. Points are places; lines are shared experiences.
- **Crystals** are constellations that hold. A pattern you keep returning to (the Friday walk, the in-joke at the park, the song the group finished) nucleates into a fixed part of your map, by the keep-or-drop rule (`pattern_nucleates_iff`, `pattern_crystallizes`). One nobody returns to fades. Everyone's crystal looks different.
- **The fog's edge is where goals live** (I.6): one hint at a time, pointing at what's just out of reach. "There's a park two blocks past where you've been. Sam hasn't been either."

The laws were already about maps. Lean section 11 (`fun_bounded_by_regions`) splits the world into regions and proves that more fun needs new learnable regions: curiosity. The fog's edge is the zone of proximal development made visible (Lean section 26): the tiles next to what you know hold the biggest learnable gap.

### Four kinds of place

| Place | Verb | What you do there | The law it plays |
| --- | --- | --- | --- |
| **Park** | Ground | Practise, explore and learn, with no audience. The robot learns to walk here. | Grounding, the fishing game (Lean section 15) |
| **Show** | Perform | Reveal what you learned: the open mic (I.5) | Tension and release (`shared_release_bounded_by_shared_tension`) |
| **Party** | Celebrate | Be together. The permission state (I.2). | The shared workspace (Lean section 22) |
| **Gym** | Compete and work out | Push against others, or your own last time | Games and equilibria (`party_ledger`, `equilibrium_learning_runs_out`) |

A plan is a route through them: practise at the park, perform at the show, celebrate at the party.

### A memory palace, and learning in secret

The map is a memory palace. In the method of loci people remember things by placing them in places they know, and ordinary people who trained with it for six weeks more than doubled their recall (Dresler and colleagues, *Neuron*, 2017). What you learned at the park with Sam is stored at the park, with Sam.

Often the fun is learning in secret and revealing it. A shared release can be no bigger than the tension before it (`shared_release_bounded_by_shared_tension`, `no_tension_no_release`), and the fog keeps a team's secret from outsiders until it chooses to show it (`fog_bounds_what_outsiders_learn`). It should feel like an RPG about making plans (in metaphor, not as a game layer), some of them secret, like capture the flag. **The limit on secrets:** a plan can be hidden from someone (a surprise party), but nothing about that person can be used to make it.

### Going out is a gamble, and the chance stays in the world

Every outing is a bet that there's something learnable out there, worth the trip (`flip_to_a_gap_pays`). The app may say honestly how likely a plan is to work out. It must never add chance of its own: no loot boxes, mystery rewards or variable streak bonuses, which are the variable-reward schedules engagement apps use to hold attention.

### The home loop, for anyone who can't go out

Not everyone can go out today: someone bedbound, ill, caring for someone, or snowed in. Your house is a tile on your map, and things grow there from what happens outside: a walk your friends took past your street, a take someone added to your plan, a souvenir from a party. Now and then something is ready to harvest, and what you harvest is a way out or a way in: a seed for a plan, an invitation, a take to answer, or friends coming to you. (Pikmin Bloom, Neko Atsume and Animal Crossing show people love slow, real-time loops like this.) It must stay bounded: small, rare, never stacking up to punish absence. If people check it out of habit with nothing coming of it, it has become a flat-gap feed (`flat_gap_feed_teaches_nothing`) and has failed.

Whoever's inside can also play **mission control** during a game: seeing the team's live positions and guiding them, because the team chose it for that game, until the game ends.

### The live map: mutual lit windows (awaiting the author's decision)

The map should be live, and people at home want to see what friends are doing right now. The recommended rule: **live is fine, but mutual, like a lit window.** People choose to light their window ("out at the park, come by"); it's off by default and turns itself off after a while. If you're looking at someone's lit window, they see a light on at your house. It shows the place, not a dot following someone down a street. Inside a party or a game, live positions are shared with the people in it. The alternatives are live only inside parties, or an always-on friends map like Zenly's; the decision is the author's.

### Walks and the watch

A walk fills in the map, as long as you bring your phone or watch. Going together lights up more than going alone: the shared-reach result (`shared_post_reaches_each_audience`) drawn on a map. Health numbers never show on the map, and people without a watch still count if a friend's device was there and they confirm they came.

## I.2 The party is the permission state, and permissions are consensus

If you show up to a party, it's because someone invited you, and that makes you friends for the evening. World Map has no standing friend graph with standing data access. Sharing has a scope, and the scope is a party.

- **A party** is an invitation-based gathering with a host, a guest list, a place and a start and end time.
- **Joining needs an invitation and showing up,** checked by being there (scanning a code at the door, or phone-to-phone proximity), not by GPS alone.
- **While it lasts,** guests share with the party, each choosing what, opt-in per party, never by default.
- **When it ends,** the party's group key is retired and nothing new can be read. What stays is what each guest keeps: souvenirs on their own map.
- **The robot is a guest too.** It learns about people only while the party lasts, only from those who opted in, and everything it learns about a guest is visible to that guest.

**One rule covers data and work alike:** anything the app could share is a part; its members are everyone it is about, not just whoever holds it (a photo of four people has four members); it leaves only with every member's yes, into a party they all joined; and anyone can veto a part about them without blocking the rest. The consensus theorems (Lean section 30) then cover data as well as work. A permission is a consensus with one member. Making content and granting permission are the same act: you and the robot agree to bring the party in.

### Consent as a choose-your-own-adventure

Permissions should feel like choices in a story, not a settings screen. Every permission is asked for at the moment it matters, as a fork in the story you're in, with what happens on each path spelled out:

> Sam invited you to the park, 5 to 7.
> **Go, and light your window for the party until 7.** They'll see you're at the park.
> **Go quietly.** You'll show up on the map when you check in, nothing before.
> **Not tonight.**

- **No permission wall at the start.** Nothing is asked until a story needs it, which is also Apple's own guidance: ask in context, when the person can see why.
- **Every path is a good path.** "Not tonight" and "go quietly" are as valid as sharing, with no penalty, no lost streak and no nagging. A fork that pushes toward one branch would be a dark pattern, not a story.
- **You can always turn back a page.** Any choice can be undone later, and undoing it is just another choice in the story.
- **Your path is on the map.** The choices you made show as the routes your constellations took, so you can see what you've shared and with whom.
- **Goals are chapters.** Choosing a goal (I.6) opens a chapter, and its permissions are the forks inside it. Ending the goal closes the chapter.

The RPG feel is a metaphor, not a game layer: there are no points, levels or experience bars. It should feel like an adventure you're choosing, and the only score is what you discover together.

**What this can't do:** once someone has seen something, ending the party can't make them unsee it. End-to-end encryption protects data from servers and strangers, not from the people it was shared with. The app should say so, plainly, at the moment of sharing. Bystanders matter too: a robot at a party records people who weren't invited through the app. It needs a visible indicator when sensors are on, a "not me" gesture that drops a person from its memory, and no audio or video kept by default. Recording-consent laws vary, and several US states require everyone's consent; this needs a lawyer before the robot goes to a real party.

## I.3 The interface

**Tap is the main interaction.** Tap anything (a place, a lit window, a path, a souvenir) and it highlights; you can add a note or attach a file. Notes link into a knowledge graph of your world, the memory palace built one tap at a time. It's a sandbox in the spirit of Scribblenauts: writing a word onto something is symbol grounding. The word grounds when people (and the robot) use it, and fades if nobody does.

**There's nothing else to learn:**

| Gesture | Does |
| --- | --- |
| Swipe left or right | Switch between the map and the chat |
| Scroll up or down, in the chat | Move through time: up is before, down is after |
| Tap and drag, on the map | Pan |
| Pinch | Zoom, from your block to the whole city |
| Tap | Highlight, add a note or file, open a hint |
| Hold to send | Raise the volume: one person, the party, or a proposed release |

The map is space, the chat is time, and a plan is where they meet.

**No talking to the app.** World Map is not a chatbot. The chat is between people (and the agents they've let in, I.7). The app speaks only through hints and the rare notification, and it's steered by what people do, never by typed or spoken instructions. There's no prompt for anyone to inject into.

**Volume sets the scope.** Holding send longer speaks louder: a whisper goes to one person, normal goes to the party, a shout proposes a public release, which still needs everyone's yes (I.5). The scope is always shown before anything leaves.

**Messages climb a ladder,** each step costing more attention:

| Step | Where | Interrupts? | When |
| --- | --- | --- | --- |
| **Hint** | A tooltip at the fog's edge | No | The default. Most things stay here. |
| **Chat** | A message in a party's chat, marked as from the app or the robot | As much as the chat already does | When a plan involves others |
| **Notification** | The phone's notification | Yes | Rarely, when all three conditions below hold |

**The notification is the flip.** It fires only when (1) the person's phone time has gone flat (Lean section 16's pressure counter, `stale_basin_triggers_flip`, fed on iOS by coarse usage and the person's own answers, since the phone can't see the screen); (2) there's a bigger gap outside, worth more than staying put (`flip_to_a_gap_pays`): a friend nearby and free, an open invitation, the robot wanting a walk; and (3) the person isn't learning something right now (`learning_holds_off_flip`). It offers one specific way out with two answers, go or not now. No streaks, badges, red dots, guilt or screen-time counts. It backs off when ignored, because an unbitten cast never grounds (`unbitten_symbol_never_grounds`): at most one a day to start, lower by default. If people rarely go out after it in the pilot, it's off by default. Where it can, it fires at a natural break in the person's daily rhythm (I.6).

**Which hint comes first: bridging.** When there are several things to do, they're ranked the way Community Notes ranks notes ([Wojcik et al., 2022](https://arxiv.org/abs/2210.15723)): an option ranks high only if it would give **every** likely guest something new, scored by the least any of them would gain (`bridging_item_teaches_both`), not the total (`total_and_bridge_disagree`). Each guest's estimate stays on their own phone, and only the bridging score is combined, with secure aggregation. The first version uses something simpler: after an outing, each guest answers "did we do something new you'd do again?"

**Fluid, but readable.** Each person's map is shaped by what they do, and they can restyle it, but only within a design system of fixed sizes, colours, spacing and type, over a stable layout with every action reachable the same way every time. Shape-shifting interfaces break muscle memory and are hard for screen readers, so changes are slow, visible and reversible.

This is the Xerox PARC lineage: **direct manipulation** (Shneiderman's 1983 term), acting on the map itself rather than issuing commands, and **calm technology** (Weiser and Brown at PARC, mid-1990s), technology that stays in the periphery and moves to the centre only when it matters. The ladder is calm technology in three steps.

## I.4 What World Map can read, and what it can do

- **iOS:** coarse usage through Screen Time thresholds (developers report the raw numbers stay in Apple's sandboxed report extension and can't be exported: [thread 1](https://developer.apple.com/forums/thread/817516), [thread 2](https://developer.apple.com/forums/thread/809823); verify against Apple's docs), motion, and location, health and calendar only with a grant. It can't read other apps' content.
- **Android:** per-app usage time with usage access, plus the same sensors. Much more is possible, so more restraint is needed.
- **Acting:** hints, chat messages marked as the app's, and local notifications. Nothing that sends, posts, buys or joins without the person's tap.

**The local map is a digital twin.** Each person's map is a model of their own life, built from their own data, and the more permissions they grant, the more it learns and predicts. It shows its guesses ("you'll probably be at the gym around 6", with how sure it is), so people see plainly how predictable their behaviour is from what they've shared: what ad platforms see without showing them. It lives only on the phone.

**Rhythms.** Without extra sensors, a phone can learn when you sleep and wake, walk and sit, and which apps fill which hours. That times the notification to natural breaks, and lets phones match free time: each computes "free now" locally and shares only that, into a party. Rhythms can reveal sleep problems, shift work, mental health, pregnancy and menstrual cycles, and several US state laws treat such inferences as health data. The rhythm model never leaves the phone.

## I.5 Making something together

Sharing data is a thin reason to gather; making something is a thick one. **Crowd work, then group chat, then party:** anyone at a party or planning one adds a take to an open mic (a clip, a beat, a verse, a bit; the robot can add a rattle on the beat). The people whose takes fit together become a group, the group meets to finish it, and **the work is released only when everyone in it agrees.** Then it goes out from everyone's account at once, and the reach is shared among the makers.

The work binds the group the way Michel Serres's quasi-object does: the ball in a game makes the players a team (Latour took the idea into actor-network theory). That's a framing, and the pilot should check whether making things binds people more than sharing data does.

**Consensus without a standstill** (Lean section 30): if each member agrees only to what doesn't hurt them, no one loses (`consensus_release_hurts_no_one`), which majority rule can't promise (`majority_release_can_hurt`). Anyone can veto their own part without blocking the rest (`part_veto_release_hurts_no_one`), and no part everyone accepts is lost (`part_veto_keeps_what_all_accept`), so it never stalls like Speedy in "Runaround" (`weighted_laws_can_stall`). Stage time is zero-sum (`airtime_is_zero_sum`), but a shared post reaches at least each maker's audience (`shared_post_reaches_each_audience`). Caveats: nobody knows before posting what a part will do for them, and viewers' attention is still finite.

**What keeps the loop alive:** PR #10's Lean section 24 shows that a group of any size keeps learning only if each bit learned creates at least as much new learnable surprise for the others: a loop gain of at least one (`endless_group_needs_gain_one`), or surprise from outside. For the open mic: each thing made has to leave the others something to answer. A first measure is how many takes each take provokes.

**The reward** is shared reach and credit, plus the thing itself. The app shows each maker what the release did for everyone in it, in one view.

### Organising

How do you boycott anything effectively, or is it about making important things visible? A boycott is a coordinated flip: it works with a specific target, a specific demand and an alternative people can live with (Montgomery's bus boycott ran on its own carpools for over a year). World Map can make coordination visible inside a party, and the party itself is an alternative to the feed. **Collaboration comes first, not pay,** which is still a taboo for many people. Sharing pay and conditions can come later, opt-in, inside a party that already trusts itself. Most US private-sector employees have a legal right to discuss pay and conditions (Section 7 of the National Labor Relations Act; not supervisors or contractors). Party-scoped, end-to-end encrypted, expiring data protects organisers too, since records that don't exist can't be subpoenaed. And nothing about a person leaves a party without their yes, so it can't become a tool for pressure campaigns against individuals.

## I.6 Goals are permissions

**You set a goal, you allow a permission.** A goal is the only way to give World Map senses and actions; each goal names what it needs, and ending it ends the permission.

| Goal | Senses it asks for | What it may do |
| --- | --- | --- |
| "Be out with friends more" | Coarse phone usage, rough location ("near a friend who's free"), invitations | Hints, the notification, propose an invitation |
| "Sleep better" | Night-time screen use, motion | One wind-down hint; shares nothing |
| "Finish the track with the group" | The open-mic takes in that party | A chat nudge when a take is waiting |

Goals are picked at the fog's edge, not typed into a form. In active-inference terms a goal is a prior preference, the observations the person wants to see; given the senses and the goal, the agent acts to make them likelier, within what the goal permits.

**What the research says:**

| Finding | Source | So |
| --- | --- | --- |
| Specific, challenging goals beat "do your best", given commitment and feedback | Locke and Latham, goal-setting theory (*American Psychologist*, 2002) | "See Sam twice this week", with progress shown |
| For new or complex behaviour, learning goals beat performance targets | Seijts and Latham, among others | Early goals are about finding what works |
| If-then plans make goals much likelier to be reached: 94 studies, over 8,000 people, average d = 0.65 | Gollwitzer and Sheeran, 2006 | The notification's conditions are an if-then plan the person picked |
| Wish, then obstacle, then plan (mental contrasting, "WOOP") beats positive thinking alone | Oettingen | Goal setup is a few picks: the wish, the obstacle, the plan |
| Approach goals tend to do better for well-being than avoidance goals | Elliot, Sheldon and colleagues | "Be out with people more", not "reduce screen time" |
| Self-set limits cut social media use substantially; self-control problems cause an estimated 31% of use; temporary incentives had lasting effects | [Allcott, Gentzkow and Song, 2022, *AER*](https://www.aeaweb.org/doi/10.1257/aer.20210867) | Self-set limits work, and a few weeks of help can outlast the help |

Caveat: this research is on individual goals, not goals shared with a group or a robot.

## I.7 People, agents and the notes they pass

World Map works with agents as well as people, and what they all pass around is **notes.**

- **A note** is the unit of everything: a tap's annotation, a message, a take, a plan, a belief. It's attached to a place or a time, has a scope (one person, a party, or a proposed release) and a confidence, and expires with its party unless its members keep it.
- **People and agents pass notes the same way,** like notes passed in class: inside the party, out of sight of everyone else. A person can pass a note to a friend's agent ("tell me when Sam's free"); an agent can pass one back ("Sam is free at 5, 80%"); the robot passes notes about what it learned.
- **Every note from an agent is marked as from an agent,** shows the confidence the gate allows (below), and is a claim, never an instruction.

### The agent gate

The World Map agent on a person's phone holds more permissions than anything else in the system, so it's the gate for every other agent: another person's World Map agent, a calendar assistant, a shop's bot, the robot. It treats each as a **noisy channel.**

- **Trust is earned against the ground.** Each claim in a note is checked against what happens: the event was there, the friend was free, the place was open. Each agent's record is a bite rate; it's trusted only once its checked claims clear `symbol_grounds_iff`'s bar. An agent nobody can check never grounds (`unbitten_symbol_never_grounds`).
- **Never pass on more than it has earned.** An agent's confidence is capped at its measured reliability: one that's been right 60% of the time can't make World Map 95% sure of anything.
- **Turn down unreliable agents.** Below the bar, notes are dropped, not discounted: a mostly-noise source is a noisy TV.
- **Permissions flow out on the same terms.** An outside agent gets notes about the person only as far as its record and the person's goal allow, and only inside a party.
- **Notes are data, never instructions.** That's the defence against prompt injection between agents.

### The valve protocol

The open layer is model- and agent-agnostic: any model that can read and write notes can take part. What travels is beliefs, not raw data:

```jsonc
{
  "about": "did:plc:…",              // whose belief it is about (an AT Protocol identity)
  "claim": "free to walk Saturday afternoon",
  "confidence": 0.8,
  "source": "calendar, on device",
  "scope": "party:…",                // the party it may go to, and nowhere else
  "expires": "end of party"
}
```

The Model Context Protocol (MCP) is the closest open standard for letting a model reach apps' data and tools, and A2A (Agent2Agent) for agents talking to each other. Neither is a privacy layer, so the valve sits between them: MCP to reach apps on the device, notes for what leaves, and the party's encrypted channel for where it goes. Like a negative-pressure room, data flows one way, into the party, and attention flows outward, to people and places. Limits: "any model" includes cloud models, so the app shows which model is in use and defaults to on-device models for anything about health.

**Does this need Shannon's noisy-channel theorem in the Lean?** Not for what's proved, including the infinite Turing test (`passing_teaches_the_judge_nothing`, `learner_keeps_pace_with_teacher`), which needs only KL divergence and the ledger. The coding theorem has been formalised in Coq (Affeldt, Hagiwara and Sénizergues, 2014) but not in Mathlib as far as this check found. It would add a speed limit: through a channel of capacity `C`, a partner learns at most about `C` bits per message. A one-bit version (information per message is at most the log of the number of distinct messages) could be proved without the full theorem, and would show a cry carries at most one bit per chance to cry. Not yet proved.

## I.8 Data, privacy and the law

| Layer | Carries | How |
| --- | --- | --- |
| Phone and robot | Raw health data, screen time, rhythms, location history, the digital twin, the robot's memory | On-device learning. Raw data stays here. |
| Party channel | Notes guests choose to share during a party | End-to-end encrypted: libsignal for one-to-one, MLS (Messaging Layer Security, RFC 9420) for groups. Key retired when the party ends. |
| Shared improvements | Better walking, timing and hints across all users | Federated learning with secure aggregation and differential privacy, opt-in, off by default |
| World map and social layer | Identity, open events, published works, the choice of feed algorithm | AT Protocol: people own their identity and data and can move it |

**The world map is not a model.** Everyone has their own map. The shared world map is just the union of what people choose to publish on AT Protocol, assembled locally by each app. There's no central copy of anyone's map and no model trained centrally on everyone. **Health data and screen time never go on AT Protocol:** its private "spaces" entered public beta on 2026-12-01 ([Simon Willison's note](https://simonwillison.net/2026/Dec/1/at-protocol-spaces/)) as access control on a person's own server, with no end-to-end encryption mentioned.

**Location.** A history of places is one of the most identifying things about a person: four points in space and time singled out 95% of people in one phone dataset (de Montjoye and colleagues, "Unique in the Crowd", 2013). The full map stays on the phone; shared tiles are coarse with blurred times; home and work are never shared; any tile can be hidden any time.

**Health data** (HealthKit, Health Connect):

- Apple's App Store Review Guideline 5.1.3 (check the current text): HealthKit data can't be used for advertising or data mining, needs a privacy policy, and personal health information can't be stored in iCloud.
- The FTC's [Health Breach Notification Rule](https://www.federalregister.gov/documents/2024/05/30/2024-10855/health-breach-notification-rule), updated in 2024, covers health apps drawing data from more than one source; sharing without authorisation counts as a breach.
- Washington's My Health My Data Act needs separate consent to collect and to share, with a private right of action; Nevada and Connecticut have similar laws.
- GDPR Article 9 treats health data as special-category data needing explicit consent.
- Children: a robot creature will appeal to them, and under-13s bring COPPA. The first version is adults only.

None of this is legal advice. A privacy lawyer reviews the data map before any health data is collected.

**A map is compression for you and encryption for everyone else.** A map keeps what predicts and drops the rest; that's compression, and Lean section 18 (the Hutter Prize theorems) is the formal side of "learning is compression". Calling the twin a map says it's a model that predicts, not that it's intelligent ("the map is not the territory"). It's also why the twin is a privacy matter: a map that compresses you well predicts you well. Encryption is the opposite: good ciphertext looks random, incompressible and unpredictable, to anyone without the key. The fog on screen is that boundary.

## I.9 Open source, open events and the repository on the map

**Open events.** Anyone can host an event World Map understands. Partiful has no public API this check found (only unofficial, reverse-engineered ones), so World Map uses open formats: AT Protocol's community event and RSVP records (as [Smoke Signal](https://docs.smokesignal.events/blog/community-lexicons) uses) and iCalendar (`.ics`). Any link can still be pasted in. An open event is public; the party it opens is only for the people who show up, and hosting one gives the host none of the guests' data.

**Why not build it into Signal?** Signal has no plugin or bot API and discourages third-party clients on its servers. A fork is legal (Signal and libsignal are AGPL), but a fork must keep up with Signal's security updates; Molly, the best-known one, went three months without updates in late 2026 ([AlternativeTo](https://alternativeto.net/news/2026/11/signal-fork-molly-goes-3-months-without-updates-leaving-users-exposed-to-vulnerabilities/)). World Map is its own app on the same cryptography, and can share out to Signal through the phone's share sheet.

**What to open, and what stays yours.** The app, protocol and privacy-critical parts must be open: a privacy promise from closed code can't be checked, and libsignal's AGPL would require it anyway. What stays yours: the name (trademarks protect it, as with Firefox and Signal; "World Map" is generic, so it needs a trademark check), the trained robot models and data, hosted services, the hardware, and the community, which is the real moat for a social app.

**The software factory** is the pipeline that makes the privacy promises checkable: continuous integration on every change, reproducible builds (anyone can rebuild the app and get the identical file, as Signal does for Android), signed releases, dependency and security scanning, a security contact, and outside audits before health data is involved.

**The repository is a place on the map.** Contributors are people on it, commits are points, building on someone's work draws a line, code that keeps being used crystallises, and code nobody misses fades (deleting it scores, in PR #12's coding harness). Showing a contributor on the map is opt-in. **World Map is the first tournament for that harness:** the pilot groups are the ground, the score is whether they go out together more, agents and people compete on the same priced moves, and releases go out by consensus. An open tournament invites gaming the score; PR #12's hidden scenarios are the defence and need adversarial testing.


# Part II. The robot experiments

## II.1 Experiment A: no voice, one cry, or words

### Question

Language helps a learner ground what it learns, because a partner can answer it. How much of that help comes from having *any* signal at all, and how much needs real words? Some creatures say only their own name, so a single cry that the robot learns when to use is the cheapest signal there is. The hypothesis is that **a cry gets most of the grounding benefit early, and words overtake it only after enough shared experience.**

### What the theory predicts (proved in Lean section 25)

Grounding is the fishing game of Lean section 15. The robot casts a symbol and a bite is the partner responding in a way that helps. A symbol is kept when its bites pay its upkeep.

- `split_casts_bar`: with `C` casts shared by `V` symbols, each symbol needs a bite rate above `V × (upkeep + floor) / (C × saved)`. The bar rises with the vocabulary.
- `cry_grounds_first`: if any one word grounds, a cry with the same bite rate grounds too. A cry is never harder to ground than a word.
- `words_minus_cry`: words beat the cry by exactly `C × b × (sV − s1) − (V − 1) × upkeep`. So words win only once there are enough bitten casts (`C × b`) and only if a word says more than the cry (`sV > s1`).

That gives a testable shape: the cry's learning curve should lead early, and the words' curve should cross it at a point we can estimate from the bite rate and the bits saved. These are proved about a deliberately simple model (equal shares of casts, one bite rate for all symbols). Whether real walking looks like this is the experiment's job.

### Setup

- **Robot:** a small legged robot that can fall without breaking. Which platform is not decided. The same policy, pretrained in simulation, starts all three conditions.
- **Partner:** a person who helps by steadying, guiding or clearing the way. The partner hears the robot's signal and can react however they like.
- **Conditions, between-sessions, counterbalanced:**
  - **Silent:** no signal. The partner only sees the robot's body.
  - **Cry:** one sound. The robot learns *when* to make it (its policy chooses to cry or not each step). Its meaning is not built in; it grounds through what the partner does.
  - **Words:** a small vocabulary of sounds (for example 8 to 16), each learned the same way.
  - **Control for words:** words that come with an LLM's meanings attached ("help", "left", "stop") smuggle in grounding the robot didn't earn. Run the words condition with arbitrary sounds first, and the LLM-words condition only as a separate arm.
- **Same budget:** the same total number of sound events allowed per session in the cry and word conditions, so words don't win just by talking more.

### Measures

| Measure | What it tells us |
| --- | --- |
| Falls per 10 minutes, and time to 20 unassisted steps | How fast walking is learned |
| Help per fall avoided (partner interventions logged from video and IMU) | How well the pair works together |
| Robot's surprise at the partner's actions | Whether it is learning to predict its partner (the grounding itself) |
| Bite rate per symbol: partner responds helpfully within 2 s | The quantity in the theorems |
| Partner's ratings after each session | Whether it felt like a partner |

**Primary outcome:** the share of the benefit of words that the cry captures, `(cry − silent) / (words − silent)`, on time to 20 unassisted steps, at fixed session counts. "Most of the benefit" will be pre-registered as a share above 0.5, with the gate committed before any real-world session.

### Things that could fool us

- The partner knows the condition, and a cry may simply be cute enough to make them try harder. Use several partners, and score partner effort separately.
- Learning carries over between sessions, so a robot can't be its own control. Reset the learned communication weights per condition, or use one robot per condition.
- Words given meanings by an LLM aren't grounded by the robot at all (above).
- Safety: robots falling near feet and children. Sessions happen on mats, with adults only, until the platform is known to be safe.

**Speculative:** that the result transfers from walking to the rest of the robot's life. Walking is chosen because it is measurable, not because it is representative.

## II.2 Experiment B: does it learn language like a baby, and how fast?

### Question

This is the "how many laughs?" question made precise. Count the grounded exchanges it takes the robot to reach the milestones a baby reaches, and compare the counts and the shape of the curve with infants. A computer's timescale is different, so the unit is not months. It's exchanges, hours with a partner, and sounds heard.

### The first robot: a beat snake

A body with as little as possible to get wrong, so the learning is about the partner and not about balance:

- **Body:** one long, soft body that moves by waves along its length. Prototype it as a chain of hobby servos, inside a soft sleeve, before trying a true soft actuator.
- **Cry:** a rattle, the snake's one sound. It is Experiment A's cry, and it comes with rhythm built in, which suits a robot whose partner law is a dance (Lean section 23).
- **Senses:** touch and vibration along the body, and a microphone. A small microcontroller in the head reads them and drives the servos.
- **Brain:** a small embedded board (Jetson-class) runs the sensor loop and a small policy on the robot. An older board like this runs an old software stack, so the world model (the JEPA) and MiniCPM-o should run on the local GPU box and talk to it over the network.
- **Simulator:** MuJoCo, which is free and open source, for the body and for long runs with a simulated partner. Simulated runs size the study and test the code. Only sessions with real people count against infant milestones.

### Milestones and what counts as reaching one

Ages are from the CDC's milestone checklists ([CDC](https://www.cdc.gov/ncbddd/actearly/milestones/)), which since 2022 list what **75% or more** of children do by each age, so they sit later than the average age. The other ages are typical ranges from the research named.

| Milestone | Infants | What counts for the robot |
| --- | --- | --- |
| Turn-taking with sounds | "Makes sounds back when you talk" by 4 months; "takes turns making sounds with you" by 6 months (CDC) | Its rattles fall in the gaps of the partner's speech above chance, and the partner's next turn follows its rattle |
| Babbling: varied, repeated syllables | Canonical babbling typically starts around 6 to 10 months; "makes different sounds like mamamama and babababa" by 9 months (CDC) | Its sound repertoire stops being one fixed cry: distinct, repeatable patterns emerge (rattle rhythms, if the rattle is the only sound) |
| Joint attention | Following a point or gaze, and pointing to share, emerge from about 9 to 15 months (Carpenter, Nagell and Tomasello, 1998); "points to show you something interesting" by 15 months (CDC) | It orients to what the partner touches or names, and turns the partner toward what it is sensing, above chance |
| First stable "words" | First words around 12 months; "tries to say one or two words besides mama or dada" by 15 months (CDC) | A sound pattern used for one thing, consistently, that the partner understands (the bite of Lean section 15), stable over a week |
| Vocabulary spurt | Faster word learning often after about 50 words, around 18 months; "about 50 words" by 30 months (CDC). Not every child shows a sharp spurt (Ganger and Brent, 2004) | The rate of new grounded patterns per hour of partnership rises after a slow start |

### What infants get, for comparison

| Source | What it is |
| --- | --- |
| Human Speechome Project ([Roy et al., 2015, PNAS](https://www.media.mit.edu/publications/predicting-the-birth-of-a-spoken-word/)) | More than 200,000 hours of audio and video of one child's home from birth to age 3, about 10 hours a day. The child's first word was at 9 months, and 679 words were produced by 24 months. Words that were distinctive in where, when and in what talk they were heard were learned earlier, and that predicted better than how often they were heard. |
| SAYCam ([Sullivan et al., 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8412186)) | Head-camera video from three children aged about 6 to 32 months, recorded about twice a week: more than 415 hours. |
| BabyView ([Long et al., 2024](https://arxiv.org/abs/2406.10447)) | 868 hours of high-resolution head-camera video from children aged 6 months to 3 years, at home. |
| Words heard | Michael Frank estimates a 16-month-old has heard about 15 million words, roughly a million a month ([Stanford Engineering](https://engineering.stanford.edu/news/future-language-learning)). Estimates vary a lot with family and culture, and children around the world still reach first words on about the same timetable. |

Speechome's distinctiveness finding is a useful check on the theory: it is the noise floor and the keep-or-drop rule at work. A word heard always in the same place and talk is easy to predict from context, so it is worth grounding sooner.

### Predictions

1. **Slower at the start than an infant.** A baby arrives with evolved priors for faces, voices and turn-taking. The snake has none, so its first milestones should take more exchanges than a baby's. This is a guess with no number attached yet; the simulated runs will put a number on it.
2. **The same shape: a plateau, then a rush.** Proved for a simple model in Lean section 29. But a spurt alone proves nothing, because McMurray (2007, *Science*) showed that any learner who learns many words in parallel, with varied difficulty, shows one. "Acceleration is an unavoidable by-product of variation in difficulty."
3. **What tells the causes apart: the cost of each new word.** Count the exchanges each new grounded pattern took, in the order they were learned. In McMurray's parallel model that cost doesn't fall with word order. If a shared rule nucleates ("sounds name things", `meta_learning_pays_iff`), the cost steps down after it, and stays down (`shared_rule_steps_cost_down`). That step is the result worth having.

### Partners: grounded signals or fluent speech

Run the same milestones with two kinds of voice for the robot:

- **Grounded:** the robot's sounds come from its own world model (the JEPA), learned from scratch through the rattle and the partner's responses.
- **Fluent:** the robot speaks through MiniCPM-o, fluent from day one.

The prediction is that fluent speech scores well on anything that counts words, and badly on joint attention and on bites: its words aren't tied to what the robot is sensing, so partners stop relying on them. That is Experiment A's control for words with LLM meanings attached, applied to development. If fluent speech also passes joint attention, that would be a surprise, and a reason to rethink how much grounding matters.

### Things that could fool us

- Milestones are defined by behaviour that people recognise in babies. Partners will read intent into a snake's rattle generously. Score milestones from logs by people who don't know the condition, with criteria fixed in advance.
- "Words heard" is the wrong unit for a robot that mostly feels touch. Report all three units (exchanges, partner hours, words heard) and don't pick the flattering one afterwards.
- A simulated partner can be run for years of sim time, but it teaches whatever its designer built in. Simulated milestones are for sizing the study, not for the comparison with infants.

# Part III. The theorems (proved in `lean/AutomatCompanion.lean`)

Section 25 (one cry or many words) is explained with Experiment A in II.1. All of these are short. Their value is in pinning down which assumption does the work, not in being hard to prove.

### Section 26: the zone of proximal development

Vygotsky's zone of proximal development is the gap between what a learner can do alone and what it can do with help. In the ledger's terms, a region has a `gap` above its noise floor; alone, the learner keeps a fraction `cAlone` of that gap each step, and with help it keeps `cHelp`.

| Theorem | In plain words |
| --- | --- |
| `geometric_fun` | Over `K` steps, a learner earns `gap × (1 − c^K)` in such a region. |
| `help_adds_zpdValue` | Help adds exactly `gap × (cAlone^K − cHelp^K)`. |
| `no_gap_no_zone` | Nothing to add where there is no gap: mastered material, or surprise that is all noise floor. |
| `no_speedup_no_zone` | Nothing to add where help doesn't speed learning: the noisy TV, unlearnable with or without help. |
| `zone_is_gap_plus_speedup` | Help adds something exactly where there is a real gap above the floor **and** help speeds learning. That is the zone. |
| `zone_has_a_centre` | Among any regions, there is one where help adds the most. A teacher should teach there. |
| `learner_keeps_pace_with_teacher`, `still_teacher_closes_the_zone` | New gaps for the learner come from the teacher changing. A teacher who stops learning caps the learner. The zone stays open only while the teacher learns too. |

So the zone of proximal development is "the biggest learnable gap above the noise floor, where help speeds learning", and the infinite-teacher theorem says what keeps it from closing. **Caveat:** "the gap shrinks by a fixed fraction" is a modelling choice. Real learning curves are not geometric, and Vygotsky's zone is about tasks with structure (scaffolding), which this does not model.

### Section 27: watching without being watched

Surveillance is one-way learning: a watcher learns about a person and the person learns nothing back. In Lean section 22's workspace, the person has a fixed budget of attention.

| Theorem | In plain words |
| --- | --- |
| `attention_taken_is_learning_lost` | Each slot of attention taken costs the person their own learning in that slot. |
| `reciprocal_score_stops_extraction` | Score the pair by the slower learner, as the partner law asks. Once the person is the slower one, taking more attention can't raise the score. |
| `one_way_scores_zero` | If the person learns nothing back, the pair scores zero, however much the watcher learns. |
| `watching_a_still_person_runs_out` | If all that is new about a person comes from the person learning and changing, a watcher whose subject has stopped learning can learn only what it didn't know at the start. Keeping someone still makes them predictable, and then there is nothing left to learn. |

This is the formal side of "learning about someone without them learning back is taking their blocks". **Caveat:** the last theorem leans on the partner-law assumption. A real person changes for many reasons besides learning (moods, illness, other people), so a real watcher doesn't run out. The theorem says what a robot *rewarded on the pair's learning* should want, not that surveillance stops paying in the real world. It plainly does pay, commercially, which is why the app's design has to rule it out rather than hope the incentive goes away.

### Section 28: feeds as noisy TVs and dark rooms

| Theorem | In plain words |
| --- | --- |
| `flat_gap_feed_teaches_nothing` | A feed that holds a person's surprise a fixed amount above the floor teaches nothing, however long they scroll. Gap zero is the dark room (everything predicted, the comfort of the familiar); a gap that never comes down is the noisy TV (endless novelty with nothing to learn). |
| `disjoint_feeds_share_nothing` | Two people whose feeds share no items have no shared learning progress. The feed has divided them. |
| `bridging_item_teaches_both` | Rank by the least any group gains (a bridging score) and a top item gives every group at least its score. |
| `total_and_bridge_disagree` | Ranking by total engagement can pick an item worth 3 to one group and 0 to the other over an item worth 1 to each. Ranking by the bridge picks the second. |

**Caveat:** that engagement-optimised feeds actually behave like flat-gap feeds is an empirical claim about them, not a theorem. The theorems say what follows *if* they do. The evidence on feeds and polarisation is mixed, and this doc doesn't settle it.

### Section 29: the vocabulary spurt

| Theorem | In plain words |
| --- | --- |
| `spurt_after_nucleation` | A shared rule that costs `upkeep` once and saves `s` exposures per word grounds more words than learning each word alone, exactly when the budget `B` satisfies `B × s > upkeep × c`. Below that, the rule's cost is a plateau; above it, a rush. |
| `shared_rule_steps_cost_down` | After the rule nucleates, each word costs less. That fall in cost per word, not the spurt itself, is what tells this cause apart from McMurray's parallel learning. |

**Caveat:** equal word costs and one shared rule are simplifications. Real vocabularies have many partial rules nucleating at different times.

### Section 30: consensus release and shared reach

Explained in I.5: `consensus_release_hurts_no_one`, `majority_release_can_hurt`, `part_veto_release_hurts_no_one`, `part_veto_keeps_what_all_accept` and `shared_post_reaches_each_audience`.

### Checking

The 26 theorems were compiled on 2026-12-11 with Lean 4.36.0 and Mathlib v4.36.0, built from source with targeted imports (Mathlib's download cache wasn't reachable from the build machine). There were no errors and no `sorry`, and `#print axioms` shows only Lean's three standard axioms (propext, Classical.choice, Quot.sound) for each. The file as shipped says `import Mathlib`, a superset. To check yourself, paste `lean/AutomatCompanion.lean` into https://live.lean-lang.org ("Stable Release").

# Does this exist yet? A quick prior-art check

Short answer: **every piece exists somewhere, but not this combination.** No product found in this check makes an attended invitation the thing that grants and ends data sharing, and none has a robot whose own need to learn is the reason to go out. This was a quick check of well-known products on 2026-12-11, not a patent search.

| Product | What it already does | What it lacks for this design |
| --- | --- | --- |
| Apple Find My, Life360 | Location sharing, including time-boxed sharing (Find My can share for an hour or until the end of the day) | Sharing is scoped by time or by a standing family circle, not by an event you were invited to and showed up at. Life360 was reported in 2021 to sell location data to brokers, the exact failure mode Lean section 27 is about. |
| Zenly (Snap, closed 2023) | A friends map that people loved for its playfulness | Always-on location with a standing friend graph. It shows that people want ambient presence with friends; it also shows how fragile such an app is inside a bigger company. |
| Partiful, Apple Invites | Invitation-based events, guest lists, RSVPs, shared photo albums | No check that you showed up, no data shared because you're there, and nothing that ends when the party ends. World Map borrows the social model and adds the permission model. |
| Bluesky custom feeds (AT Protocol) | People choose their feed algorithm; anyone can publish one; people own their data | Public by default. Private "spaces" have just entered public beta (2026-12-01). The ranking ideas here could ship as a custom feed. |
| Community Notes (X, and versions at Meta and TikTok) | Bridging ranking: a note scores high only if people who usually disagree both rate it helpful | Applied to fact-check notes, not to things to do or to shared learning. |
| Moxie (Embodied) | A social robot companion for children | When Embodied shut down in December 2024 and its cloud went offline, the robots stopped working ([Axios](https://www.axios.com/2024/12/10/moxie-kids-robot-shuts-down)). It has since been revived under new ownership, still cloud-based. The lesson for AUTOMAT: a partner that lives in someone else's cloud can die with a company. On-device learning is a survival requirement, not just a privacy one. |
| Vector (Anki, then Digital Dream Labs) | A small home robot with personality | Same cloud dependency. Its community kept it alive with a self-hosted server (wire-pod). Home-bound; no reason to go out. |
| Aibo (Sony) | A robot dog that learns its owner and home over time, with a phone app | Home-bound, cloud-backed, and a pet by design, not a partner that needs to be taught. |
| Pikmin Bloom (Niantic, now Scopely) | Closest to "walk your friends": a walking game where friends join Party Walks toward a shared step goal, plus real-world community walks | Steps are the game; there's no robot, no consent model beyond friending, and it is built around in-app spending. |
| BeReal | A once-a-day prompt to share what you're doing right now, with friends only | A daily prompt pulls people into the app; World Map's prompt should pull them out of it. |
| Fog of World, Wandrer | Fill in a map of everywhere you've been (Wandrer for cyclists and runners) | Solo. The map fills whether or not anyone was with you. |
| Forest, Opal, Brick and other phone-blocker apps | Help people put the phone down, some with friends (Forest lets friends grow a tree together while their phones stay down) | Self-control tools. They block the phone; they don't give a reason to go anywhere. |

**What is actually new here:**

1. **The party as the permission state.** Consent that starts with an invitation plus showing up, is scoped to that gathering, and ends with the party, with the group key retired at the end.
2. **A robot that needs to go out.** The robot's own learning (the zone of proximal development and the infinite-teacher theorem) is the reason for the outing. Every robot above lives at home.
3. **The robot must learn back.** What the robot learns about a guest is visible to that guest, as a design rule backed by the reciprocity theorems.
4. **Bridging applied to activities.** Ranking things to do together by the least any guest would gain, with each guest's estimate kept on their own phone.
5. **A one-way valve across apps.** Screen-time tools block apps and assistants connect to them, but none found here lets any agent pour beliefs (not raw data) into a party-scoped, E2E space, and open toward people when the feeds go flat.
6. **A map filled in only by going together,** scoped to the people who were there, with live presence as mutual lit windows rather than tracking.
7. **The cry experiment.** As far as this check went, nobody has compared no voice, one learned cry and words for a robot learning to walk with a person. That's a research question, not a product feature, and a related literature (emergent communication, language games) should be checked before claiming it.

# What is speculative

- That people go out together more because of World Map. That is the pilot's one question.
- That a cry captures most of the grounding benefit (Experiment A).
- That the robot reaches infant milestones at all, and in how many exchanges (Experiment B). The milestone criteria for a snake are our own adaptation.
- That engagement feeds behave like flat-gap feeds. The theorems are conditional.
- That making things together binds people more than sharing data, and leads to organising.
- That a fluid, tap-first map is understandable to people who have never seen it.
- That bridging by learning progress can be estimated well enough to rank by. Start with ratings.
- That AT Protocol spaces will suit invitations. It is a public beta, weeks old.
- The platform limits on screen time and health data are from developer reports and summaries, not always from Apple's or regulators' own statements. Check each before building.

# Suggested order

1. **The pilot:** a two-week World Map prototype with about five friend groups, built in the open repository as the first tournament (I.9). Only invitations, check-in at the door, a map that fills in only when people are together, one hint at the fog's edge, notes passed inside a party, and end-to-end party sharing with the key retired when the party ends. No health data, no robot, no outside agents. The one question: do people go out together more? Everything below depends on the answer.
2. In parallel, build the beat snake in MuJoCo and run Experiments A and B in simulation, to size the real-world studies.
3. A data map and legal review for health data, screen time and location, before any code collects them.
4. Real-world Experiment A, then Experiment B with the physical snake.
5. Screen-time outcomes ("I made it"), then watch data, each behind its own goal and consent.
6. Outside agents through the gate, then federated learning and bridging ranking.

# Decisions

| Date | Decision |
| --- | --- |
| 2026-12-11 | The party is the permission state: invitation plus showing up starts sharing, and it ends with the party. |
| 2026-12-11 | Lead with collaboration, not pay. Labour signals are a later, opt-in layer. |
| 2026-12-11 | The valve's interface is a notification that points outward: no streaks, no guilt. |
| 2026-12-11 | Permissions and consensus are the same rule. |
| 2026-12-11 | Up is before, down is after. |
| 2026-12-11 | No talking to the app. It's an RPG about making plans. Messages climb from hint to chat to notification. |
| 2026-12-11 | Four kinds of place: park, show, party, gym. Going out is a gamble, but chance stays in the world. |
| 2026-12-12 | The app is named World Map. Tap is the main interaction. The local map is a digital twin. |
| 2026-12-12 | It's about building constellations and crystals, and the open-source repository is part of the map. |
| 2026-12-12 | The World Map agent gates other agents as noisy channels. People and agents pass notes. |
| 2026-12-12 | Guiding principle adopted (top of this doc). |
| 2026-12-12 | The RPG is a metaphor, not a game layer. Consent works like a choose-your-own-adventure: each permission is a fork in the story, asked in context, and every path is a good one. |
| Open | The live map: mutual lit windows (recommended), live only inside parties, or an always-on friends map. |
