"""Choose 8 words and fit them into a 9x9 grid.

Randomised construction with many restarts: put one word down, keep adding
crossing words, reject anything that touches another word side by side. Each
finished layout is scored on the learner's prediction for the three personas,
on clue quality and on how well it interlocks. The best one wins.
"""
import math
import random
import re

from .config import PERSONAS, SIZE, TOPICS, WORDS
from .learner import on_target


def _fits(grid, word, r, c, down):
    """Number of crossings if `word` can go here legally, else -1."""
    dr, dc = (1, 0) if down else (0, 1)
    n = len(word)
    er, ec = r + dr * (n - 1), c + dc * (n - 1)
    if r < 0 or c < 0 or er >= SIZE or ec >= SIZE:
        return -1
    if (r - dr, c - dc) in grid or (er + dr, ec + dc) in grid:
        return -1
    cross = 0
    for i, ch in enumerate(word):
        y, x = r + dr * i, c + dc * i
        have = grid.get((y, x))
        if have is None:
            if (y + dc, x + dr) in grid or (y - dc, x - dr) in grid:
                return -1
        elif have == ch:
            cross += 1
        else:
            return -1
    return cross if cross < n else -1


def _spots(grid, word):
    for (y, x), ch in grid.items():
        for i, w in enumerate(word):
            if w == ch:
                for down in (False, True):
                    r, c = (y - i, x) if down else (y, x - i)
                    cross = _fits(grid, word, r, c, down)
                    if cross > 0:
                        yield cross, r, c, down


def _clash(a, b):
    """Same story, overlapping answers, or one clue giving away the other answer."""
    if a["article"] == b["article"] or a["answer"] in b["answer"] or b["answer"] in a["answer"]:
        return True
    squash = lambda s: re.sub(r"[^A-Z]", "", s.upper())
    return a["answer"] in squash(b["clue"]) or b["answer"] in squash(a["clue"])


def _build(cands, rng):
    grid, placed = {}, []
    pool = cands[:]
    # weighted shuffle: words wanted by the recipe come up earlier
    pool.sort(key=lambda c: rng.random() ** (1 / c["weight"]), reverse=True)
    for _ in range(3):
        for cand in pool:
            if len(placed) == WORDS:
                return grid, placed
            if any(_clash(cand, p[0]) for p in placed):
                continue
            word = cand["answer"]
            if not placed:
                down = rng.random() < 0.5
                a, b = rng.randint(0, SIZE - len(word)), rng.randint(0, SIZE - 1)
                spot = (a, b, down) if down else (b, a, down)
            else:
                spots = list(_spots(grid, word))
                if not spots:
                    continue
                top = max(s[0] for s in spots)
                spot = rng.choice([s for s in spots if s[0] == top])[1:]
            r, c, down = spot
            for i, ch in enumerate(word):
                grid[(r + i, c) if down else (r, c + i)] = ch
            placed.append((cand, r, c, down))
    return (grid, placed) if len(placed) == WORDS else None


def _crossings(placed):
    count = {}
    for cand, r, c, down in placed:
        for i in range(len(cand["answer"])):
            cell = (r + i, c) if down else (r, c + i)
            count[cell] = count.get(cell, 0) + 1
    return [sum(count[(r + i, c) if down else (r, c + i)] > 1 for i in range(len(cand["answer"])))
            / len(cand["answer"]) for cand, r, c, down in placed]


def make(cands, model, recipe, seed, builds=12000):
    """`cands`: dicts with answer, clue, topic, depth, style, article, fun."""
    rng = random.Random(seed)
    cands = [dict(c, weight=0.25 + recipe.get("/".join((c["topic"], c["depth"], c["style"])), 0))
             for c in cands]
    best, best_score, tried = None, -1e9, 0
    for _ in range(builds):          # a fixed amount of search, so the same input gives the same puzzle
        built = _build(cands, rng)
        if not built:
            continue
        grid, placed = built
        if any(all(p[0]["topic"] != t for p in placed) for t in TOPICS):
            continue
        tried += 1
        cross = _crossings(placed)
        fit = sum(math.log(on_target([model.p(u, p[0]["topic"], p[0]["depth"], p[0]["style"], x)
                                      for p, x in zip(placed, cross)]) + 1e-6) for u in PERSONAS)
        have = {}
        for p in placed:
            k = "/".join((p[0]["topic"], p[0]["depth"], p[0]["style"]))
            have[k] = have.get(k, 0) + 1
        off_recipe = sum(abs(have.get(k, 0) - recipe.get(k, 0)) for k in set(have) | set(recipe)) / 2
        fun = sum(p[0]["fun"] for p in placed) / WORDS
        score = fit + 0.5 * fun + 1.0 * sum(cross) / WORDS - 0.3 * off_recipe
        if score > best_score:
            best, best_score = (grid, placed, cross), score
    if not best:
        raise RuntimeError("no 8-word layout found; the candidate list is too thin")
    return _number(*best), tried


def _number(grid, placed, cross):
    rows = ["".join(grid.get((r, c), "#") for c in range(SIZE)) for r in range(SIZE)]
    starts = sorted({(r, c) for _, r, c, _ in placed})
    words = []
    for (cand, r, c, down), x in zip(placed, cross):
        words.append({"id": f"{starts.index((r, c)) + 1}{'D' if down else 'A'}",
                      "direction": "down" if down else "across", "row": r + 1, "col": c + 1,
                      "crossing": round(x, 2), **{k: v for k, v in cand.items() if k != "weight"}})
    words.sort(key=lambda w: (int(w["id"][:-1]), w["id"][-1]))
    return rows, words
