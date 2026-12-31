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
four five six seven eight nine ten million billion per cent percent read photo image via film movie match team india indian south north east west new day december official statement""".upper().split())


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
        text = f"{a['title']}\n\n{a['body'][:ARTICLE_CHARS]}"
        head, body = answer_options(a, articles)
        # one word that any headline reader has seen, and two that only a reader of the story would know
        slots = {f"answer_{n}": o for n, o in enumerate([o for o in (head[:6], body[:10:2], body[1:10:2]) if o], 1)}
        if not slots:
            return []
        lists = "\n".join(f"{k}: choose one of {', '.join(o)}" for k, o in slots.items())
        d = ask(CREATOR_MODEL, SETTER, f"""{text}

You are writing crossword clues from this story. Choose the words that matter most to it:
{lists}

For each chosen word write two different clues, at most 14 words each. Both must be true to the story and must not
contain the word itself.
- plain: say what happened, with a real name, place or number from the story, so the reader knows which news it is.
- tricky: point at the same word from the side, still with one real detail from this story.

The reader sees only the clue. "The team leader made a surprising decision" is bad: which team, what decision?
Good clues, from made-up news:
- TROPHY, plain: Silverware Kerala lifted after beating Goa on penalties
- TROPHY, tricky: It left Kochi in the arms of the Kerala captain
- MUMBAI, plain: City where the new metro line opened to 90,000 riders
- MUMBAI, tricky: Home of the Gateway, and now of a 33 km underground line
{self._lesson_text()}""",
                obj(**{k: obj(answer={"type": "string", "enum": o}, plain=STR, tricky=STR) for k, o in slots.items()}),
                seed, temperature=0.6)
        clues = []
        for it in (d or {}).values():
            for style in STYLES:
                clue = tidy(it[style], it["answer"])
                if clue and all(c["clue"] != clue for c in clues):
                    clues.append({"answer": it["answer"], "clue": clue, "style": style})
        fair = self._open_book_test(text, clues, seed)
        done = [self._finish(c, i, articles) for c in clues]
        self.drafts += [{**{k: c[k] for k in ("answer", "clue", "topic", "depth", "style")}, "fair": c0 in fair}
                        for c0, c in zip(clues, done)]
        return [c for c0, c in zip(clues, done) if c0 in fair]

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
    ranked = sorted((w for w in score if part.get(w, 0) <= 0),
                    key=lambda w: (-min(score[w], 9) - (len(w) >= 5), w))
    return [w for w in ranked if w in heads], [w for w in ranked if w not in heads]


def tidy(clue, answer):
    """Clean a clue, or reject it."""
    clue = re.sub(r"\s*\(\d+( letters)?\)\s*$", "", str(clue)).strip().strip('"').rstrip(".").strip()
    stem = answer[:max(4, len(answer) - 2)] if len(answer) > 4 else answer
    if not 3 <= len(clue.split()) <= 18 or stem in re.sub(r"[^A-Z]", "", clue.upper()):
        return None
    if re.search(r"\b(article|headline|story|answer|clue|letters?)\b", clue, re.I) or GRIM.search(clue):
        return None
    return clue[0].upper() + clue[1:]


def load(path):
    return Creator(json.loads(path.read_text(encoding="utf-8")))
