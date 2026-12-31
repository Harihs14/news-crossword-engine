"""What the creator has learned about who solves what.

A small Bayesian logistic regression, refitted after every round on all the
attempts seen so far:

    logit P(solve) = persona + topic + depth + style + crossings
                   + persona x topic + persona x depth + persona x style
                   + persona x topic x depth

Every weight starts at zero with a Gaussian prior, so the untrained creator
believes every word is a coin flip for everyone. It is never told what the
personas read; it has to find that out from the plays.
"""
import math
from itertools import combinations_with_replacement

from .config import DEPTHS, PERSONAS, STYLES, TARGET, TOPICS, WORDS

PRIOR_SD = 1.2


def features(persona, topic, depth, style, crossing=0.0):
    f = {k: 1.0 for k in (
        f"persona={persona}", f"topic={topic}", f"depth={depth}", f"style={style}",
        f"{persona}*{topic}", f"{persona}*{depth}", f"{persona}*{style}",
        f"{persona}*{topic}*{depth}")}
    f["crossings"] = crossing
    return f


def _sig(z):
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


class SolveModel:
    def __init__(self, weights=None, observations=None):
        self.w = dict(weights or {})
        self.obs = list(observations or [])

    def p(self, persona, topic, depth, style, crossing=0.0):
        return _sig(sum(self.w.get(k, 0.0) * v
                        for k, v in features(persona, topic, depth, style, crossing).items()))

    def learn(self, new_observations):
        self.obs += new_observations
        rows = [(features(o["persona"], o["topic"], o["depth"], o["style"], o["crossing"]),
                 o["solved"], o["weight"]) for o in self.obs]
        w = {k: 0.0 for f, _, _ in rows for k in f}
        lr = 4.0 / (len(rows) + 4)
        for _ in range(3000):                       # convex, so plain gradient ascent is enough
            g = {k: -v / PRIOR_SD ** 2 for k, v in w.items()}
            for f, y, weight in rows:
                err = weight * (y - _sig(sum(w[k] * v for k, v in f.items())))
                for k, v in f.items():
                    g[k] += err * v
            for k in w:
                w[k] += lr * 0.25 * g[k]
        self.w = w

    def table(self):
        """P(solve) for every persona and kind of word, averaged over clue style."""
        return {u: {f"{t}/{d}": round(sum(self.p(u, t, d, s) for s in STYLES) / len(STYLES), 2)
                    for t in TOPICS for d in DEPTHS} for u in PERSONAS}


def observations(puzzle):
    """Turn plays into training rows.

    Words a persona never reached because it gave up are left out: they say
    nothing about how hard those words were.
    """
    by_id = {w["id"]: w for w in puzzle["words"]}
    sittings = 1 + len(puzzle.get("extra_plays", [])) // len(PERSONAS)
    weight = round(sittings ** -0.5, 2)       # three tries at one clue tell you less than three clues
    rows = []
    for play in puzzle["plays"] + puzzle.get("extra_plays", []):
        for a in play["attempts"]:
            w = by_id[a["word"]]
            rows.append({"persona": play["persona"], "topic": w["topic"], "depth": w["depth"],
                         "style": w["style"], "crossing": w["crossing"],
                         "solved": int(a["guess"] == w["answer"]), "weight": weight})
    return rows


def dist(ps):
    """Distribution of the number of words solved (Poisson-binomial)."""
    d = [1.0]
    for p in ps:
        d = [(d[i] if i < len(d) else 0) * (1 - p) + (d[i - 1] * p if i else 0)
             for i in range(len(d) + 1)]
    return d


def on_target(ps):
    return sum(dist(ps)[TARGET[0]:TARGET[1] + 1])


CELLS = [(t, d, s) for t in TOPICS for d in DEPTHS for s in STYLES]


def best_recipe(model):
    """The mix of 8 words that gives all three personas the best chance of solving 5 or 6."""
    p = {u: [model.p(u, *c) for c in CELLS] for u in PERSONAS}
    best, best_score = None, -1e9
    for combo in combinations_with_replacement(range(len(CELLS)), WORDS):
        topics = [sum(CELLS[i][0] == t for i in combo) for t in TOPICS]
        if min(topics) < 1 or max(topics) > 4:      # every persona gets something, no topic takes over
            continue
        fit = sum(math.log(on_target([p[u][i] for i in combo]) + 1e-6) for u in PERSONAS)
        variety = 0.02 * len(set(combo))            # tie-break: spread out while nothing is known
        if fit + variety > best_score:
            best, best_score = combo, fit + variety
    recipe = {}
    for i in best:
        key = "/".join(CELLS[i])
        recipe[key] = recipe.get(key, 0) + 1
    return recipe
