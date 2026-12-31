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
LINKS = ["who", "whose", "where", "that", "which", "in which"]
SETTER = "You set a daily news crossword that people look forward to. You write short, clear, accurate clues."

# Stories nobody wants in a morning puzzle: death, violence, and gossip about private lives.
GRIM = re.compile(r"\b(dead|dies?|died|deaths?|kill\w*|murder\w*|rape\w*|suicide|molest\w*|assault\w*|abus\w*|"
                  r"funeral|bodies|corpse|stabb\w*|terror\w*|bomb\w*|massacre|genocide|cancer|crash\w*|firing|gunm[ae]n|shot dead|"
                  r"passes away|passed away|remembering|tributes?|mourn\w*|earthquake|dating|divorce\w*|affair|rumou?rs?|"
                  r"nude|sex\w*|arrest\w*|explosions?|blast\w*|injur\w*|drown\w*|electrocut\w*|collaps\w*|gas leak|minor girls?)\b", re.I)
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
pakistani african lankan australian english chinese american british bangla bangladeshi israeli russian european asian
board league cup final test school area green blue gold seals strip times office court house police road park cricket
football stadium assembly congress seats section team club trust fund bank central state city district high supreme
chief sir shri smt prime dear love life world big top best full free live super royal star stars award awards season
episode series show song songs film films actors players minister ministry cabinet indians hindi english tamil
control national support rate rates company solutions command commander officer candidate ratings member members
lanka africa zealand kong pradesh bengal nadu kingdom states khan singh kumar instagram twitter facebook youtube journal
press ltd limited party group minister president singer actor actress player captain""".upper().split())


class Creator:
    def __init__(self, state=None):
        state = state or {}
        self.version = state.get("version", 0)
        self.model = SolveModel(state.get("weights"), state.get("observations"))
        self.recipe = state.get("recipe") or best_recipe(self.model)
        self.lessons = state.get("lessons", {"worked": [], "failed": []})
        self.used = state.get("used", [])                     # answers of earlier puzzles, avoided where possible

    def state(self):
        return {"version": self.version, "recipe": self.recipe, "lessons": self.lessons, "used": self.used,
                "beliefs": self.model.table(), "weights": self.model.w, "observations": self.model.obs}

    # ---------- create ----------

    def create(self, articles, seed):
        self.drafts = []                      # every clue written, kept for the record
        cands = []
        for i, a in enumerate(articles):
            if not GRIM.search(a["title"] + " " + a["body"][:400]):
                cands += self._write(i, articles, seed)
        rows, words = grid.make(cands, self.model, self.recipe, seed)[0]
        predicted = {u: [self.model.p(u, w["topic"], w["depth"], w["style"], w["crossing"])
                         for w in words] for u in PERSONAS}
        return {"grid": rows, "words": words, "recipe": self.recipe, "drafts": self.drafts,
                "predicted": {u: {"expected_solved": round(sum(p), 1), "chance_on_target": round(on_target(p), 2)}
                              for u, p in predicted.items()}}

    def _write(self, i, articles, seed):
        a = articles[i]
        head, body = (sorted(ws, key=lambda w: w in self.used) for ws in answer_options(a, articles))   # fresh answers first
        words = head[:2] + body[:2]
        if not words:
            return []
        text = f"{a['title']}\n\n{a['body'][:ARTICLE_CHARS]}"
        about = "\n".join(f"- {w}: {evidence(w, a)}" for w in words)
        part = lambda: obj(kind=STR, link={"type": "string", "enum": LINKS}, fact=STR)
        d = ask(CREATOR_MODEL, SETTER, f"""{a['title']}
{a['body'][:900]}

Write crossword clues for these answers, using only this news:
{about}

The headline is the main point of this story. For any answer that is in the headline, the plain fact must be what the
headline says, not a side detail.
Build every clue from three parts that read as one phrase describing the answer: kind + link + fact.
plain: say exactly who or what the answer is, then the main thing it did or that happened to it in this news.
tricky: give only a loose but true kind (such as "Star", "City", "Company"), then a smaller fact, so the reader has to think.
Each fact is 4 to 10 words and includes another name or number from the news. Never use the answer word itself.

If the answer is one part of a person's name, give the other part or say "Surname of", so only one word fits.
Never name a child in a clue, and do not mention illness, accidents or death.
Set skip to true for an answer that is a dull everyday word, a child or private person, or too obscure to be fair.

Examples from made-up news, for the answer KOCHI:
plain: kind "Kerala port city", link "where", fact "Goa lost the cup final on penalties"
tricky: kind "City", link "whose", fact "new metro line carried 90,000 riders in one day"
Example for the answer KAPOOR:
plain: kind "Actor", link "who", fact "sang live at the Pune premiere of Monsoon"
tricky: kind "Star", link "who", fact "swapped his script for a microphone in Pune"
{self._lesson_text()}""", obj(**{w: obj(skip={"type": "boolean"}, plain=part(), tricky=part()) for w in words}), seed, temperature=0.4, max_tokens=900)
        clues = []
        for w in words:
            if (d or {}).get(w, {}).get("skip"):
                continue
            for style in STYLES:
                c = (d or {}).get(w, {}).get(style)
                clue = tidy(join(c), w) if c else None
                if clue and specific(clue, a) and all(x["clue"] != clue for x in clues):
                    clues.append({"answer": w, "clue": clue, "style": style})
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
        # "headline" means a headline reader could get it: the word is there, and so is what the clue says
        in_title = {w[:5] for w in re.findall(r"[a-z]{3,}|\d+", a["title"].lower())}
        said = {w[:5] for w in re.findall(r"[a-z]{4,}|\d+", c["clue"].lower())} - {"whose", "where", "which", "that", "with", "from"}
        visible = c["answer"].lower()[:5] in in_title and len(said & in_title) >= max(1, 0.3 * len(said))
        name = re.search(rf"[a-z,] ({c['answer'].title()})\b", a["body"]) is not None
        return {**c, "topic": a["topic"], "article": i,
                "depth": "headline" if visible else "body",
                "fun": 3 + 0.5 * name + 0.5 * (len(c["answer"]) >= 5) - 2 * (c["answer"] in self.used)}

    # ---------- learn ----------

    def learn(self, puzzle, explore=False):
        """Read the plays, work out what to change, change it. Returns the log entry."""
        before = self.state()
        self.model.learn(observations(puzzle))
        self.recipe = best_recipe(self.model, explore)
        self.used += [w["answer"] for w in puzzle["words"]]
        self._keep_lessons(puzzle)
        self.version += 1
        after = self.state()
        return {"before": {k: before[k] for k in ("recipe", "beliefs", "lessons")},
                "after": {k: after[k] for k in ("recipe", "beliefs", "lessons")}}

    def _keep_lessons(self, puzzle):
        """Good clue: some personas got it and it took some thought or knowledge. Bad clue: all who tried missed."""
        lessons = {"worked": list(self.lessons["worked"]), "failed": list(self.lessons["failed"])}
        for w in puzzle["words"]:
            who = {}
            for p in puzzle["plays"] + puzzle.get("extra_plays", []):
                for a in p["attempts"]:
                    if a["word"] == w["id"]:
                        who.setdefault(p["persona"], []).append(a["guess"])
            tries = [g for gs in who.values() for g in gs]
            solved = sum(gs.count(w["answer"]) * 2 > len(gs) for gs in who.values())      # personas who usually get it
            entry = {"answer": w["answer"], "clue": w["clue"], "solved_by": solved,
                     "guesses": sorted({g for g in tries if g and g != w["answer"]})}
            if solved == 2 or (solved == 3 and w["style"] == "tricky"):
                lessons["worked"].append(entry)
            elif w["answer"] not in tries and len(who) >= 2:
                lessons["failed"].append(entry)
        self.lessons = {k: v[-KEEP_LESSONS:] for k, v in lessons.items()}      # newest last


def evidence(answer, a):
    """The two sentences that mention the word and say the most about it."""
    sentences = [x for x in re.split(r"(?<=[.!?])\s+", a["body"][:ARTICLE_CHARS]) if re.search(rf"\b{answer}\b", x, re.I)]
    detail = lambda x: len(re.findall(r"(?<=[a-z,] )[A-Z][a-z]+|\d+", x)) - len(x) / 150
    return " ".join(sorted(sentences, key=detail, reverse=True)[:2])[:600] or a["title"]


def specific(clue, a):
    """Code's own check on facts: a clue needs a real name or number from the story, none that the story
    does not have, and most of its other words must come from the story too."""
    text = " " + (a["title"] + " " + a["body"]).lower()
    details = re.findall(r"(?<=\s)[A-Z][A-Za-z]{2,}|\d[\d,.]*\d|\d", clue)
    words = [w for w in re.findall(r"[a-z]{4,}", clue.lower()) if w not in ("whose", "where", "which", "that", "with", "from", "their")]
    seen = sum(w[:5] in text for w in words)
    return bool(details) and seen >= 0.6 * len(words) \
        and all(re.search(rf"(?<![\w]){re.escape(x.lower())}", text) for x in details)


ORG = r"(Group|Ports|Ltd|Limited|Enterprises|Government|Party|Police|Minister|Chief|Airport|Stadium|Electric|Motors|Bank)"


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
            after = text[m.end():m.end() + 14]
            follows = bool(re.match(r" [A-Z][a-z]", after)) and not re.match(" " + ORG, after)
            part[key] = part.get(key, 0) + (1 if follows else -1)
    names = {m.group().upper() for m in re.finditer(r"(?<=[a-z,] )[A-Z][a-z]{2,8}\b", text[len(a["title"]) + 2:])}
    spread = lambda w: sum(bool(re.search(rf"\b{w}\b", b["title"] + " " + b["body"], re.I)) for b in articles)

    opening = a["body"][:500]
    times = lambda w, t: len(re.findall(rf"\b{w}\b", t, re.I))

    def good(w):
        """A word a reader could remember: a name from the headline, the opening, or said more than once.
        Other nouns only if this story keeps using them and no other story does."""
        if w in names:
            return spread(w) <= 5 and (w in heads or times(w, opening) or times(w, a["body"]) >= 2)
        return len(w) >= 5 and spread(w) == 1 and times(w, a["body"]) >= 3 and not re.search(r"(ING|ED|LY|S)$", w)

    ranked = sorted((w for w in score if part.get(w, 0) <= 0 and good(w)),
                    key=lambda w: (-min(score[w], 9) - (len(w) >= 5), w))
    return [w for w in ranked if w in heads], [w for w in ranked if w not in heads]


def join(c):
    """kind + link + fact as one readable phrase, or "" if the parts cannot fit together."""
    kind, link, fact = (str(c[k]).strip(" .,") for k in ("kind", "link", "fact"))
    fact = re.sub(r"^(who|whose|where|that|which|in which)\s+", "", fact, flags=re.I)
    kind = re.sub(r",?\s+(who|whose|where|that|which|in which)$", "", kind, flags=re.I)
    if not kind or not fact:
        return ""
    first = fact.split()[0]
    if re.search(r"ed$", first) or first.lower() in ("gave", "was", "is", "has", "took", "made", "hit", "won", "will", "guest"):
        fact = fact[0].lower() + fact[1:]
        link = "who" if link in ("whose", "where", "in which") else link
    if link == "who" and re.search(r"\b(conglomerate|company|firm|nation|country|city|state|team|side|film|movie|series|platform|"
                                   r"party|body|board|brand|club|industry|place|location|location|tournament)$", kind, re.I):
        link = "that"
    return f"{kind} {link} {fact}"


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
