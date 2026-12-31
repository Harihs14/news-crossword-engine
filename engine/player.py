"""The player. It never changes, and it never sees an answer it has not earned.

Two steps for each persona, both starting from nothing:
1. Read. The persona gets full articles on its own topic and notes the few facts
   it would still remember that evening. The articles are then gone.
2. Play. With only those notes, the day's headlines and the letters so far, it
   says what each open clue might be and how sure it is, then writes in the one
   it is surest of. This file, not the model, marks the guess, fills in the
   letters and counts the misses.
"""
import random
import re

from .config import ARTICLE_CHARS, PERSONAS, PLAYER_MODEL
from .llm import STR, arr, ask, obj

FACTS = 3
SURE_ENOUGH = 20          # below this the persona leaves the word blank rather than guess


def read_news(persona, articles, seed):
    me, facts = PERSONAS[persona], []
    for a in articles:
        if a["topic"] != me["reads"]:
            continue
        d = ask(PLAYER_MODEL, f"You are {me['who']}, an ordinary reader with an ordinary memory.",
                f"{a['title']}\n\n{a['body'][:ARTICLE_CHARS]}\n\nYou read this over breakfast. It is evening now. "
                f"Write the {FACTS} facts you would still remember, one short sentence each. Use the names of the main "
                "people, teams or titles. Forget the small details.",
                obj(facts=arr(STR, 1, FACTS)), seed, max_tokens=220)
        facts += [str(f) for f in (d or {}).get("facts", [])[:FACTS]]
    return facts


def _cells(w):
    dr, dc = (1, 0) if w["direction"] == "down" else (0, 1)
    return [(w["row"] + dr * i, w["col"] + dc * i) for i in range(len(w["answer"]))]


def _think(persona, memory, clue, pattern, seed):
    """What could this clue be? Returns (guess, how sure). Words that do not fit the squares are dropped."""
    known = "" if set(pattern) == {"_"} else f" Letters so far: {' '.join(pattern)}."
    d = ask(PLAYER_MODEL,
            f"You are {PERSONAS[persona]['who']}, doing today's news crossword. Answer honestly from what you know.",
            f"{memory}\n\nCrossword clue: {clue}\nThe answer is one word of {len(pattern)} letters.{known}\n"
            "Give up to 3 possible answers, best first, and how sure you are of the first one from 0 to 100. "
            "If you have no idea, give 0.",
            obj(answers=arr(STR, 1, 3), sure={"type": "integer", "minimum": 0, "maximum": 100}), seed, max_tokens=90)
    if not d:
        return "", 0
    for n, a in enumerate(d["answers"]):
        a = re.sub(r"[^A-Z]", "", str(a).upper())
        if len(a) == len(pattern) and all(p in ("_", ch) for p, ch in zip(pattern, a)):
            return a, max(0, int(d["sure"]) - 15 * n)
    return "", 0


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
