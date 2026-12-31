"""The creator: turns a day's news into a puzzle, then updates itself from the plays.

What it can change about itself, all kept in one state file:
  model    how likely each persona is to solve each kind of word (learner.py)
  recipe   the mix of 8 words it aims for, worked out from the model
  lessons  its own past clues that worked and that failed, shown to the clue
           writer as examples the next time

It never runs or imitates the player while making a puzzle. All it ever gets is
the finished plays.
"""
import json
import re

from . import grid
from .config import ARTICLE_CHARS, CREATOR_MODEL, PERSONAS, STYLES
from .learner import SolveModel, best_recipe, observations, on_target
from .llm import STR, arr, ask, obj

KEEP_LESSONS = 4
SETTER = "You set a daily news crossword that people look forward to. You write short, clear, accurate clues."

# Stories nobody wants in a morning puzzle: death, violence, and gossip about private lives.
GRIM = re.compile(r"\b(dead|dies?|died|deaths?|kill\w*|murder\w*|rape\w*|suicide|molest\w*|assault\w*|abus\w*|"
                  r"funeral|bodies|corpse|stabb\w*|terror\w*|bomb\w*|massacre|genocide|cancer|crash\w*|firing|gunm[ae]n|shot dead|"
                  r"passes away|passed away|remembering|tributes?|mourn\w*|earthquake|dating|divorce\w*|affair|rumou?rs?|"
                  r"nude|sex\w*|arrest\w*)\b", re.I)
DULL = set("""the and for are but not you all any can had her was one our out has him his how its may new now old see
two way who did get let say she too use that with have this will your from they know want been good much some time very
when come here just like long make many more only over such take than them well were what said says year years also
after about again could every first found great house large never other place right small still their there these thing
think three under water where which while world would being before between both during each into last most must same
should since through told until week weeks month months today people according including added report reports news
monday tuesday wednesday thursday friday saturday sunday january february march april june july august september
october november december guardian article around because against another already without within became become across
himself herself themselves something nothing however though although having made went going back down even next then
four five six seven eight nine ten million billion per cent percent read photo image via film movie match team india indian south north east west new day official statement
lanka africa zealand kong pradesh bengal nadu kingdom states khan singh kumar instagram twitter facebook youtube journal
press ltd limited party group minister president singer actor actress player captain""".upper().split())


class Creator:
    def __init__(self, state=None):
        state = state or {}
        self.version = state.get("version", 0)
        self.model = SolveModel(state.get("weights"), state.get("observations"))
        self.recipe = state.get("recipe") or best_recipe(self.model)
        self.lessons = state.get("lessons", {"worked": [], "failed": []})

    def state(self):
        return {"version": self.version, "recipe": self.recipe, "lessons": self.lessons,
                "beliefs": self.model.table(), "weights": self.model.w, "observations": self.model.obs}

    # ---------- create ----------

    def create(self, articles, seed):
        self.drafts = []                      # every clue written, kept for the record
        cands = []
        for i, a in enumerate(articles):
            if not GRIM.search(a["title"]):
                cands += self._write(i, articles, seed)
        rows, words = grid.make(cands, self.model, self.recipe, seed)[0]
        predicted = {u: [self.model.p(u, w["topic"], w["depth"], w["style"], w["crossing"])
                         for w in words] for u in PERSONAS}
        return {"grid": rows, "words": words, "recipe": self.recipe, "drafts": self.drafts,
                "predicted": {u: {"expected_solved": round(sum(p), 1), "chance_on_target": round(on_target(p), 2)}
                              for u, p in predicted.items()}}

    def _write(self, i, articles, seed):
        a = articles[i]
        head, body = answer_options(a, articles)
        clues = []
        for answer in head[:2] + body[:2]:
            clues += self._clues_for(answer, a, seed)
        fair = self._open_book_test(f"{a['title']}\n\n{a['body'][:ARTICLE_CHARS]}", clues, seed)
        done = [self._finish(c, i, articles) for c in clues]
        self.drafts += [{**{k: c[k] for k in ("answer", "clue", "topic", "depth", "style")}, "fair": c0 in fair}
                        for c0, c in zip(clues, done)]
        return [c for c0, c in zip(clues, done) if c0 in fair]

    def _clues_for(self, answer, a, seed):
        """One small job at a time: turn the sentences that mention one word into two clues for it."""
        got, note = {}, ""
        for attempt in range(2):
            d = ask(CREATOR_MODEL, SETTER, f"""Today's news: {a['title']}
What it says about {answer.title()}: {evidence(answer, a)}

Write two crossword clues for the answer {answer}, each at most 14 words, using only the facts above.
- plain: say what happened, so anyone who saw this news gets it.
- tricky: point at {answer.title()} from the side, so the reader has to think for a moment.
Each clue must name another person, team, place, title or number from the facts above, so the reader knows which news
it is. Never use the word {answer} itself.

Examples from made-up news:
- TROPHY, plain: Silverware Kerala lifted after beating Goa on penalties
- TROPHY, tricky: It left Kochi in the arms of the Kerala captain
- KAPOOR, plain: Surname of the actor who sang live at the Pune premiere of Monsoon
- KAPOOR, tricky: He swapped his script for a microphone in Pune
{self._lesson_text()}{note}""", obj(plain=STR, tricky=STR), seed + attempt, temperature=0.5, max_tokens=120)
            for style in STYLES:
                clue = tidy((d or {}).get(style, ""), answer)
                if style not in got and clue and specific(clue, a) and clue not in got.values():
                    got[style] = clue
            if len(got) == len(STYLES):
                break
            note = f"\nYour last try had no name or number from the facts, or used the word {answer}. Do better."
        return [{"answer": answer, "clue": c, "style": s} for s, c in got.items()]

    def _lesson_text(self):
        out = ""
        if self.lessons["worked"]:
            out += "\nClues of yours that readers enjoyed solving:\n" + "\n".join(
                f"- {l['clue']} = {l['answer']}" for l in self.lessons["worked"])
        if self.lessons["failed"]:
            out += "\nClues of yours that nobody could solve. Do not write clues like these:\n" + "\n".join(
                f"- {l['clue']} = {l['answer']}" + (f" (readers said {', '.join(l['guesses'])})" if l["guesses"] else "")
                for l in self.lessons["failed"])
        return out + ("\nThose are from other days. Learn from how they are written, do not reuse them." if out else "")

    def _open_book_test(self, text, clues, seed):
        """A clue is fair only if someone holding the article can answer it. Checked in a fresh call."""
        if not clues:
            return []
        listing = "\n".join(f"{n}. {c['clue']} ({len(c['answer'])} letters)" for n, c in enumerate(clues, 1))
        d = ask(CREATOR_MODEL, "You solve crosswords carefully.",
                f"{text}\n\nAnswer each clue with one word from the story above.\n{listing}",
                obj(answers=arr(STR, len(clues), len(clues))), seed, temperature=0, max_tokens=200)
        got = [re.sub(r"[^A-Z]", "", str(x).upper()) for x in (d or {}).get("answers", [])]
        return [c for c, g in zip(clues, got) if g == c["answer"]]

    def _finish(self, c, i, articles):
        a = articles[i]
        word = re.compile(rf"\b{c['answer']}\b", re.I)
        name = re.search(rf"[a-z,] ({c['answer'].title()})\b", a["body"]) is not None
        return {**c, "topic": a["topic"], "article": i,
                "depth": "headline" if any(word.search(b["title"]) for b in articles) else "body",
                "fun": 3 + 0.5 * name + 0.5 * (len(c["answer"]) >= 5)}

    # ---------- learn ----------

    def learn(self, puzzle):
        """Read the plays, work out what to change, change it. Returns the log entry."""
        before = self.state()
        self.model.learn(observations(puzzle))
        self.recipe = best_recipe(self.model)
        self._keep_lessons(puzzle)
        self.version += 1
        after = self.state()
        return {"before": {k: before[k] for k in ("recipe", "beliefs", "lessons")},
                "after": {k: after[k] for k in ("recipe", "beliefs", "lessons")}}

    def _keep_lessons(self, puzzle):
        """Good clue: some personas got it and it took some thought or knowledge. Bad clue: all who tried missed."""
        lessons = {"worked": list(self.lessons["worked"]), "failed": list(self.lessons["failed"])}
        for w in puzzle["words"]:
            tries = [a["guess"] for p in puzzle["plays"] for a in p["attempts"] if a["word"] == w["id"]]
            solved = sum(g == w["answer"] for g in tries)
            entry = {"answer": w["answer"], "clue": w["clue"], "solved_by": solved,
                     "guesses": sorted({g for g in tries if g and g != w["answer"]})}
            if solved == 2 or (solved == 3 and w["style"] == "tricky"):
                lessons["worked"].append(entry)
            elif solved == 0 and len(tries) >= 2:
                lessons["failed"].append(entry)
        self.lessons = {k: v[-KEEP_LESSONS:] for k, v in lessons.items()}      # newest last


def evidence(answer, a):
    """The two sentences that mention the word and say the most about it."""
    sentences = [x for x in re.split(r"(?<=[.!?])\s+", a["body"][:ARTICLE_CHARS]) if re.search(rf"\b{answer}\b", x, re.I)]
    detail = lambda x: len(re.findall(r"(?<=[a-z,] )[A-Z][a-z]+|\d+", x)) - len(x) / 150
    return " ".join(sorted(sentences, key=detail, reverse=True)[:2])[:600] or a["title"]


def specific(clue, a):
    """A clue needs a real name or number from the story, and none that the story does not have."""
    text = " " + (a["title"] + " " + a["body"]).lower()
    details = re.findall(r"(?<=\s)[A-Z][A-Za-z]{2,}|\d[\d,.]*\d|\d", clue)
    return bool(details) and all(re.search(rf"(?<![\w]){re.escape(x.lower())}", text) for x in details)


def answer_options(a, articles):
    """Words from the article that could be answers, best first: (seen in a headline, only in the text).
    The model may only choose from these, so an answer that is not in the news is impossible."""
    text = f"{a['title']}. {a['body'][:ARTICLE_CHARS]}"
    heads = {w.upper() for b in articles for w in re.findall(r"[A-Za-z]+", b["title"])}
    score, part = {}, {}
    for m in re.finditer(r"(?<![\w'’.-])[A-Za-z]{3,9}(?![\w'’-])", a["title"] + ". " + a["body"][:ARTICLE_CHARS]):
        w, key = m.group(), m.group().upper()
        if key in DULL or (w.isupper() and len(w) < 5):
            continue
        if m.start() < len(a["title"]):                # headlines capitalise everything, so judge names in the text
            score[key] = score.get(key, 0) + 2
            continue
        named = w[0].isupper() and re.search(r"[a-z,] $", text[max(0, m.start() - 2):m.start()])
        score[key] = score.get(key, 0) + (3 if named else 0.4)
        if w[0].isupper():
            # half a name ("South" in South Africa) makes an unfair answer; a surname is fine
            follows = bool(re.match(r" [A-Z][a-z]", text[m.end():m.end() + 3]))
            part[key] = part.get(key, 0) + (1 if follows else -1)
    names = {m.group().upper() for m in re.finditer(r"(?<=[a-z,] )[A-Z][a-z]{2,8}\b", text[len(a["title"]) + 2:])}
    spread = lambda w: sum(bool(re.search(rf"\b{w}\b", b["title"] + " " + b["body"], re.I)) for b in articles)

    def good(w):
        """Names, unless half the day's stories have them, and nouns that belong to this story alone."""
        if w in names:
            return spread(w) <= 5
        return len(w) >= 5 and spread(w) == 1 and score[w] >= 0.8 and not re.search(r"(ING|ED|LY)$", w)

    ranked = sorted((w for w in score if part.get(w, 0) <= 0 and good(w)),
                    key=lambda w: (-min(score[w], 9) - (len(w) >= 5), w))
    return [w for w in ranked if w in heads], [w for w in ranked if w not in heads]


def tidy(clue, answer):
    """Clean a clue, or reject it."""
    clue = re.sub(r"<[^>]*>|[”“\"*]", "", str(clue))
    clue = re.sub(r"\s*\(\d+( letters)?\)\s*$", "", clue.strip()).rstrip(". ").strip()
    stem = answer[:max(4, len(answer) - 2)] if len(answer) > 4 else answer
    if not 3 <= len(clue.split()) <= 18 or stem in re.sub(r"[^A-Z]", "", clue.upper()):
        return None
    if re.search(r"\b(article|headline|story|answer|clue|letters?)\b", clue, re.I) or GRIM.search(clue):
        return None
    return clue[0].upper() + clue[1:]


def load(path):
    return Creator(json.loads(path.read_text(encoding="utf-8")))
