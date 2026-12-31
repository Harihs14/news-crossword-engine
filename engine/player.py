"""The player. It never changes, and it never sees an answer it has not earned.

Two steps for each persona, both starting from nothing:
1. Read. The persona gets full articles on its own topic and notes the few facts
   it would still remember that evening. The articles are then gone.
2. Play. With only those notes, the day's headlines and the letters so far, it
   answers each open clue three times. How often it gives the same answer is how
   sure it is, and it writes in the one it is surest of. This file, not the
   model, marks the guess, fills in the letters and counts the misses.
"""
import random
import re
from functools import lru_cache

from .config import ARTICLE_CHARS, PERSONAS, PLAYER_MODEL
from .llm import STR, arr, ask, obj

FACTS = 3
TRIES = 3
SURE_ENOUGH = 2           # the same answer at least twice out of three, otherwise the word is left blank


def read_news(persona, articles, seed):
    mine = tuple((a["title"], a["body"][:ARTICLE_CHARS]) for a in articles if a["topic"] == PERSONAS[persona]["reads"])
    return [f for title, body in mine for f in _remember(persona, title, body, seed)]


@lru_cache(None)        # same article, same seed, same notes: saves time, changes nothing
def _remember(persona, title, body, seed):
    d = ask(PLAYER_MODEL, f"You are {PERSONAS[persona]['who']}, an ordinary reader with an ordinary memory.",
            f"{title}\n\n{body}\n\nYou read this over breakfast. It is evening now. "
            f"Write the {FACTS} facts you would still remember, one short sentence each. Use the names of the main "
            "people, teams or titles. Forget the small details.",
            obj(facts=arr(STR, 1, FACTS)), seed, max_tokens=220)
    return tuple(str(f) for f in (d or {}).get("facts", [])[:FACTS])


def _cells(w):
    dr, dc = (1, 0) if w["direction"] == "down" else (0, 1)
    return [(w["row"] + dr * i, w["col"] + dc * i) for i in range(len(w["answer"]))]


def _think(persona, memory, clue, pattern, seed):
    """What could this clue be? Returns (guess, how many of the tries agreed)."""
    known = "" if set(pattern) == {"_"} else f" Letters so far: {' '.join(pattern)}."
    # a person can count squares and small models cannot, so the reply is held to the shape of the squares
    shape = "^" + "".join("[A-Z]" if ch == "_" else ch for ch in pattern) + "$"
    votes = {}
    for n in range(TRIES):
        d = ask(PLAYER_MODEL,
                f"You are {PERSONAS[persona]['who']}, doing today's news crossword. Answer from what you know.",
                f"{memory}\n\nCrossword clue: {clue}\nThe answer is one word of {len(pattern)} letters.{known}\n"
                "What is the word?",
                obj(answer={"type": "string", "pattern": shape}), seed + 101 * n, temperature=0.8, max_tokens=30)
        a = re.sub(r"[^A-Z]", "", str((d or {}).get("answer", "")).upper())
        if re.match(shape, a):
            votes[a] = votes.get(a, 0) + 1
    if not votes:
        return "", 0
    best = max(votes, key=votes.get)
    if votes[best] >= SURE_ENOUGH and not re.search(rf"\b{best}\b", memory, re.I):
        # the squares can force a made-up word ("ELEPHA"), so outside the news it must also come up freely
        d = ask(PLAYER_MODEL, f"You are {PERSONAS[persona]['who']}, doing today's news crossword. Answer from what you know.",
                f"{memory}\n\nCrossword clue: {clue}\nThe answer is one word of {len(pattern)} letters.{known}\nWhat is the word?",
                obj(answer=STR), seed, temperature=0, max_tokens=30)
        if re.sub(r"[^A-Z]", "", str((d or {}).get("answer", "")).upper()) != best:
            return "", 0
    return best, votes[best]


def play_one(persona, words, articles, seed=1):
    headlines = [a["title"] for a in articles]
    random.Random(0).shuffle(headlines)
    memory = ("Headlines you saw today:\n" + "\n".join("- " + h for h in headlines)
              + "\n\nWhat you remember from the articles you read:\n"
              + "\n".join("- " + f for f in read_news(persona, articles, seed)))
    cells, attempts, thoughts, streak = {}, [], {}, 0
    todo = {w["id"]: w for w in words}
    while todo and streak < PERSONAS[persona]["limit"]:
        for w in todo.values():
            pattern = "".join(cells.get(c, "_") for c in _cells(w))
            if (w["id"], pattern) not in thoughts:      # think again only when a new letter has appeared
                thoughts[w["id"], pattern] = _think(persona, memory, w["clue"], pattern, seed)
        now = {i: thoughts[i, "".join(cells.get(c, "_") for c in _cells(w))] for i, w in todo.items()}
        wid = max(now, key=lambda i: now[i][1])
        guess, sure = now[wid]
        guess = guess if sure >= SURE_ENOUGH else ""
        w = todo.pop(wid)
        attempts.append({"word": wid, "guess": guess})
        if guess == w["answer"]:
            streak = 0
            cells.update(zip(_cells(w), guess))
        else:
            streak += 1
    answers = {w["id"]: w["answer"] for w in words}
    return {"persona": persona, "attempts": attempts,
            "gave_up": streak >= PERSONAS[persona]["limit"],
            "words_solved": sum(a["guess"] == answers[a["word"]] for a in attempts)}


def play(words, articles, seed=1):
    """All three personas play the same puzzle, separately."""
    return [play_one(p, words, articles, seed) for p in PERSONAS]
