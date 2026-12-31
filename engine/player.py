"""The player. It never changes, and it never sees an answer it has not earned.

How a persona knows things, all decided by code so it is the same for every puzzle:
- It reads every article on its own topic, but by evening it has forgotten part of
  each one: the opening mostly sticks, about half of the rest is gone.
- For everything else it has only seen the headlines.
- A clue works like a cue. It brings back the few remembered lines and headlines
  that share words with it, and only those are in the persona's mind when it answers.

The model then answers each open clue three times. How often it gives the same
answer is how sure it is, and it writes in the one it is surest of. This file, not
the model, marks the guess, fills in the letters and counts the misses.
"""
import math
import random
import re

from .config import PERSONAS, PLAYER_MODEL
from .llm import STR, ask, obj

KEEP_OPENING, KEEP_REST = 0.95, 0.5      # chance that a line is still remembered in the evening
LINES, HEADLINES = 5, 5                  # how much one clue can bring back
TRIES = 3
SURE_ENOUGH = 2           # the same answer at least twice out of three, otherwise the word is left blank


def _stems(text):
    return {w[:5] for w in re.findall(r"[a-z]{3,}|\d+", text.lower())}


def read_news(persona, articles, seed):
    """What is left in memory by the evening."""
    rng = random.Random(f"{persona}-{seed}")
    lines = []
    for a in articles:
        if a["topic"] == PERSONAS[persona]["reads"]:
            for n, line in enumerate(re.split(r"(?<=[.!?])\s+(?=[A-Z\"'‘“])", a["body"])):
                if len(line) > 25 and rng.random() < (KEEP_OPENING if n < 3 else KEEP_REST):
                    lines.append(line[:320])
    return {"lines": lines, "headlines": [a["title"] for a in articles]}


def recall(memory, clue):
    """The lines and headlines this clue brings back. Rare shared words count for more."""
    everything = [_stems(x) for x in memory["lines"] + memory["headlines"]]
    rare = lambda w: math.log(len(everything) / (1 + sum(w in s for s in everything)))
    cue = _stems(clue)

    def best(items, n):
        scored = [(sum(rare(w) for w in cue & _stems(x)), i, x) for i, x in enumerate(items)]
        return [x for v, _, x in sorted(scored, key=lambda t: (-t[0], t[1]))[:n] if v > 0]

    return (("You remember from today's papers:\n" + "\n".join("- " + x for x in best(memory["lines"], LINES)) + "\n\n")
            if memory["lines"] else "") + "Headlines you saw:\n" + "\n".join("- " + x for x in best(memory["headlines"], HEADLINES))


def _cells(w):
    dr, dc = (1, 0) if w["direction"] == "down" else (0, 1)
    return [(w["row"] + dr * i, w["col"] + dc * i) for i in range(len(w["answer"]))]


def _nearest(guess, in_mind):
    """Repairs a slip of one letter in a word the persona is looking at."""
    if guess.upper() in in_mind:
        return guess
    near = [w for w in sorted(in_mind) if len(w) == len(guess) and sum(x != y for x, y in zip(w, guess.upper())) == 1]
    return near[0].capitalize() if near else guess


def _think(persona, memory, clue, pattern, seed):
    """What could this clue be? Returns (guess, how many of the tries agreed, all tries)."""
    memory = recall(memory, clue)
    known = "" if set(pattern) == {"_"} else f" Letters so far: {' '.join(pattern)}."
    # written like a name, "Kohli" and not "KOHLI", because that is how the model knows words
    shape = "^" + "".join(("[A-Z]" if i == 0 else "[a-z]") if ch == "_" else ch if i == 0 else ch.lower()
                          for i, ch in enumerate(pattern)) + "$"
    in_clue = {w.upper() for w in re.findall(r"[A-Za-z]+", clue)}       # nobody answers with a word the clue already says
    fits = lambda x: re.match(shape, x) and x.upper() not in in_clue
    in_mind = {w.upper() for w in re.findall(r"[A-Za-z]+", memory) if len(w) == len(pattern)}
    system = f"You are {PERSONAS[persona]['who']}, doing today's news crossword. Answer from what you know."
    prompt = (f"{memory}\n\nCrossword clue: {clue}\nThe answer is one word of {len(pattern)} letters.{known}\n"
              "What is the word?")
    votes = {}
    for n in range(TRIES):
        d = ask(PLAYER_MODEL, system, prompt, obj(answer=STR), seed + 101 * n, temperature=0.5, max_tokens=30)
        a = re.sub(r"[^a-z]", "", str((d or {}).get("answer", "")).lower()).capitalize()
        if not fits(a):
            # A person counts the squares, sees it does not fit and thinks again. Held to the squares, the model
            # can make words up, so this second thought only counts if it is a word it remembers from today.
            d = ask(PLAYER_MODEL, system, f"{prompt} It is not {a or 'blank'}, that does not fit the squares.",
                    obj(answer={"type": "string", "pattern": shape}), seed + 101 * n, temperature=0.5, max_tokens=30)
            a = _nearest(str((d or {}).get("answer", "")), in_mind)
            if a.upper() not in in_mind:
                continue
        a = _nearest(a, in_mind)
        if fits(a):
            a = a.upper()
            votes[a] = votes.get(a, 0) + 1
    if not votes:
        return "", 0, votes
    best = max(votes, key=votes.get)
    return best, votes[best], votes


def play_one(persona, words, articles, seed=1):
    memory = read_news(persona, articles, seed)
    cells, attempts, thoughts, streak = {}, [], {}, 0
    said = []
    todo = {w["id"]: w for w in words}
    while todo and streak < PERSONAS[persona]["limit"]:
        for w in todo.values():
            pattern = "".join(cells.get(c, "_") for c in _cells(w))
            if (w["id"], pattern) not in thoughts:      # think again only when a new letter has appeared
                thoughts[w["id"], pattern] = _think(persona, memory, w["clue"], pattern, seed)
        now = {i: thoughts[i, "".join(cells.get(c, "_") for c in _cells(w))] for i, w in todo.items()}
        wid = max(now, key=lambda i: now[i][1])
        guess, sure, votes = now[wid]
        guess = guess if sure >= SURE_ENOUGH else ""
        w = todo.pop(wid)
        attempts.append({"word": wid, "guess": guess})
        said.append({"word": wid, "tries": votes})
        if guess == w["answer"]:
            streak = 0
            cells.update(zip(_cells(w), guess))
        else:
            streak += 1
    answers = {w["id"]: w["answer"] for w in words}
    return {"persona": persona, "attempts": attempts,
            "gave_up": streak >= PERSONAS[persona]["limit"],
            "words_solved": sum(a["guess"] == answers[a["word"]] for a in attempts), "tries": said}


def play(words, articles, seed=1):
    """All three personas play the same puzzle, separately."""
    return [play_one(p, words, articles, seed) for p in PERSONAS]
