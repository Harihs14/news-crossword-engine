"""Offline tests: no model calls and no network. Run: python -m unittest discover tests"""
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import run
from check_puzzle import check
from engine import creator, grid, player
from engine.config import PERSONAS, STYLES, TOPICS
from engine.learner import SolveModel, best_recipe, on_target

WORDS = """ORANGE TIGER STADIUM CAPTAIN WICKET MEDAL TROPHY KEEPER RACKET TENNIS SPINNER INNINGS
ACTOR SINGER ALBUM TRAILER SEQUEL DIRECTOR SCREEN GUITAR AWARD CINEMA THEATRE COMEDY
BUDGET MERGER SENATE TARIFF ELECTION MINISTER ROCKET SATELLITE TREATY MARKET LOAN REFORM""".split()


def fake_news():
    out = []
    for i, w in enumerate(WORDS):
        head = i % 2 == 0
        out.append({"topic": TOPICS[i // 12], "title": f"Story {i} on {w.lower() if head else 'things'}",
                    "body": f"Hint number {i} plain tricky Page {i} text about {w.title()} here.", "url": f"https://example.com/{i}", "date": "2026-12-20"})
    return out


class FakeModel:
    """Stands in for every model call. Its player solves by a fixed hidden rule the creator is never told."""

    def __init__(self, seed):
        self.seed = seed

    @staticmethod
    def owns(system, n):
        return next(p for p in PERSONAS.values() if p["who"] in system)["reads"] == TOPICS[n // 12]

    def ask(self, model, system, prompt, schema, seed, **_):
        if "Write crossword clues for" in prompt:
            out = {}
            for w in schema["properties"]:
                n = WORDS.index(w) if w in WORDS else 99
                out[w] = {"skip": False} | {s: {"kind": f"Hint number {n} Page", "link": "that", "fact": s} for s in STYLES}
            return out
        if "Answer each clue" in prompt:
            n = int(prompt.split("Hint number ")[1].split()[0])
            return {"answers": [WORDS[n] if n < 99 else ""] * schema["properties"]["answers"]["minItems"]}
        memory, clue = prompt.split("Crossword clue: ")
        n = int(clue.split("number ")[1].split()[0])
        if n % 2:
            assert self.owns(system, n) or WORDS[n].lower() not in prompt.lower(), "an answer leaked to the player"
        who = next(u for u, p in PERSONAS.items() if p["who"] in system)
        p = 0.95 if TOPICS[n // 12] == PERSONAS[who]["reads"] else 0.8 if n % 2 == 0 else 0.1
        knows = random.Random(f"{who}{n}{seed // 1000}{self.seed}").random() < p      # same answer on every try
        return {"answer": WORDS[n].capitalize() if knows else "No"}


class Tests(unittest.TestCase):
    def test_grid_is_valid_and_numbered_like_the_sample(self):
        cands = [{"answer": w, "clue": "x", "topic": TOPICS[i // 12], "depth": "body", "style": "plain",
                  "article": i, "fun": 3} for i, w in enumerate(WORDS)]
        rows, words = grid.make(cands, SolveModel(), {}, seed=1, builds=800)[0]
        plays = [{"persona": u, "attempts": [], "gave_up": False, "words_solved": 0} for u in PERSONAS]
        for w in words:
            w["source"] = {"title": "t", "url": "http://x", "published_date": "2026-12-20"}
        self.assertEqual(check({"puzzle_id": "t", "news_date": "2026-12-20", "grid": rows, "words": words, "plays": plays}), [])

    def test_untrained_creator_has_no_opinion_about_the_personas(self):
        m = SolveModel()
        self.assertTrue(all(m.p(u, t, d, s) == 0.5 for u in PERSONAS for t in TOPICS for d in ("headline", "body") for s in STYLES))

    def test_answers_must_really_be_in_the_news(self):
        news = fake_news()
        text = (news[0]["title"] + news[0]["body"]).upper()
        head, body = creator.answer_options(news[0], news)
        self.assertIn("ORANGE", head)
        self.assertTrue(all(w in text for w in head + body))

    def test_half_of_a_name_is_not_an_answer(self):
        a = {"title": "Bavuma leads fightback", "body": "Captain Temba Bavuma led South Africa well. Later South Africa won, and Bavuma smiled."}
        words = sum(creator.answer_options(a, [a]), [])
        self.assertIn("BAVUMA", words)
        self.assertNotIn("SOUTH", words)
        self.assertNotIn("TEMBA", words)

    def test_bad_clues_are_rejected(self):
        self.assertEqual(creator.tidy("Won the final by two wickets (5)", "INDIA"), "Won the final by two wickets")
        for clue in ("Too short", "The Indian side that won", "City named in the headline today", "Man killed in the city"):
            self.assertIsNone(creator.tidy(clue, "INDIA"))

    def test_clue_must_name_something_real_from_the_story(self):
        a = {"title": "Kohli ton", "body": "Kohli made 117 in Pune against Australia."}
        self.assertTrue(creator.specific("He made 117 in Pune", a))
        self.assertFalse(creator.specific("The team leader made a surprising decision", a))
        self.assertFalse(creator.specific("He made 117 in Chennai", a))

    def test_player_only_knows_headlines_outside_its_topic(self):
        news = fake_news()
        memory = player.read_news("sports_fan", news, 1)
        self.assertEqual(len(memory["headlines"]), len(news))
        self.assertFalse(any("Album" in line or "Merger" in line for line in memory["lines"]))
        self.assertNotIn("merger", player.recall(memory, "Hint about text number 25").lower().replace("story 25", ""))

    def test_player_does_not_answer_with_a_word_from_the_clue(self):
        with mock.patch.object(player, "ask", lambda *a, **k: {"answer": "Nikhat"}):
            memory = {"lines": ["Nikhat Zareen won."], "headlines": ["Zareen in final"]}
            self.assertEqual(player._think("sports_fan", memory, "Boxer Nikhat who won the final", "______", 1)[0], "")

    def test_words_never_reached_teach_nothing(self):
        from engine.learner import observations
        w = lambda i: {"id": i, "answer": "AAA", "topic": "sports", "depth": "body", "style": "plain", "crossing": 0}
        p = {"news_date": "2026-12-20", "words": [w("1A"), w("2A")], "plays": [{"persona": "sports_fan", "attempts": [{"word": "1A", "guess": ""}]}]}
        self.assertEqual(len(observations(p)), 1)

    def test_whole_run_and_the_creator_discovers_who_reads_what(self):
        fake = FakeModel(3)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(creator, "ask", fake.ask), mock.patch.object(player, "ask", fake.ask), \
                mock.patch.object(run.news, "load", lambda d: [{**a, "date": d} for a in fake_news()]), \
                mock.patch.object(grid.make, "__defaults__", (800,)):
            out = Path(tmp)
            run.learn(out, [f"2026-12-2{i}" for i in range(5)])
            run.final(out, ["2026-12-25", "2026-12-26", "2026-12-27"])
            run.compare(out, ["2026-12-25", "2026-12-26", "2026-12-27"], replays=1)
            beliefs = json.loads((out / "creator_v5.json").read_text())["beliefs"]
            for u, p in PERSONAS.items():
                best = max((t for t in TOPICS), key=lambda t: beliefs[u][f"{t}/body"])
                self.assertEqual(best, p["reads"])
            for n in (1, 2, 3):
                self.assertEqual(check(json.loads((out / "final" / f"final-{n}.json").read_text(encoding="utf-8"))), [])
            self.assertIn("Round 5", (out / "improvement_log.md").read_text(encoding="utf-8"))
            self.assertNotIn("/*PUZZLES*/", (out / "final" / "play.html").read_text(encoding="utf-8"))

    def test_one_impossible_clue_does_not_condemn_its_whole_kind(self):
        """In the first full run a few clues nobody could solve made the creator think all such words were hard."""
        model = SolveModel()
        model.learn([{"persona": u, "topic": "current_affairs", "depth": "body", "style": "plain", "crossing": 0.3,
                      "solved": int(clue > 0), "clue": f"clue{clue}"} for clue in range(4) for u in PERSONAS for _ in range(3)])
        self.assertGreater(model.p("current_affairs_fan", "current_affairs", "body", "plain", 0.3), 0.5)

    def test_link_word_is_not_written_twice(self):
        self.assertNotIn("who who", creator.join({"kind": "Surname of cricketer Mohammed, who", "link": "who", "fact": "hit back at Azam"}))

    def test_target_chance(self):
        self.assertAlmostEqual(on_target([1] * 5 + [0] * 3), 1)
        self.assertEqual(sum(best_recipe(SolveModel()).values()), 8)


if __name__ == "__main__":
    unittest.main()
