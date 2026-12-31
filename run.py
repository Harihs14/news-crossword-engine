"""Crossword engine that learns.

  python run.py fetch   2026-12-23 2026-12-24 ...    download the news for these days
  python run.py learn   DAY1 DAY2 DAY3 DAY4 DAY5     the 5 self-improvement rounds, no input needed
  python run.py final   DAY6 DAY7 DAY8               final creator, frozen, on 3 unseen days
  python run.py compare DAY6 DAY7 DAY8               untrained creator on the same days, plus replays
  python run.py all     DAY1 ... DAY8                everything above in one go

Finished steps are saved in runs/<name>/ and skipped if you run the command again.
"""
import argparse
import json
import sys
import time

from check_puzzle import check
from engine import creator as cr
from engine import llm, news, player, report
from engine.config import CREATOR_MODEL, PLAYER_MODEL, RUNS_DIR


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def puzzle_round(creator, day, puzzle_id, seed, sittings=1):
    """Create one puzzle, then have the player play it. The first sitting is the score.
    Extra sittings (same player, another random seed) only give the creator more to learn from."""
    articles = news.load(day)
    print(f"[{puzzle_id}] {day}: creator v{creator.version} is writing the puzzle", flush=True)
    made = creator.create(articles, seed)
    print(f"[{puzzle_id}] playing: " + ", ".join(w["answer"] for w in made["words"]), flush=True)
    plays = player.play(made["words"], articles)
    puzzle = {"puzzle_id": puzzle_id, "news_date": day, **made, "plays": plays,
              "extra_plays": [x for k in range(1, sittings) for x in player.play(made["words"], articles, seed=k + 1)],
              "headlines": [a["title"] for a in articles]}
    for w in puzzle["words"]:
        a = articles[w["article"]]
        w["source"] = {"title": a["title"], "url": a["url"], "published_date": a["date"]}
    errors = check(public(puzzle))
    if errors:
        raise RuntimeError(f"{puzzle_id} fails the format check: {errors}")
    print(f"[{puzzle_id}] solved: " + ", ".join(f"{p['persona']} {p['words_solved']}/8" for p in plays), flush=True)
    return puzzle


def public(p):
    """Only the fields in dubdub's file format."""
    keep = ("id", "direction", "row", "col", "answer", "clue", "topic", "source")
    return {"puzzle_id": p["puzzle_id"], "news_date": p["news_date"], "grid": p["grid"],
            "words": [{k: w[k] for k in keep} for w in p["words"]], "plays": [{k: x[k] for k in ("persona", "attempts", "gave_up", "words_solved")} for x in p["plays"]]}


def learn(run, days):
    assert len(set(days)) == 5, "learn needs 5 different days"
    state = run / "creator_v0.json"
    if not state.exists():
        save(state, cr.Creator().state())
    for n, day in enumerate(days, 1):
        out = run / "rounds" / f"round_{n}.json"
        if not out.exists():
            creator = cr.load(run / f"creator_v{n - 1}.json")
            puzzle = puzzle_round(creator, day, f"round-{n}", seed=n, sittings=3)
            change = creator.learn(puzzle, explore=n < len(days))
            save(run / f"creator_v{n}.json", creator.state())
            save(out, {"round": n, "puzzle": puzzle, "change": change})
        report.improvement_log(run)
    print("wrote", run / "improvement_log.md")


def final(run, days):
    seen = {read(f)["puzzle"]["news_date"] for f in (run / "rounds").glob("*.json")}
    assert len(seen) == 5, "run learn first"
    assert not seen & set(days), "the final days must be days the creator has not seen"
    for n, day in enumerate(days, 1):
        out = run / "final" / f"final-{n}.full.json"
        if not out.exists():
            puzzle = puzzle_round(cr.load(run / "creator_v5.json"), day, f"final-{n}", seed=100 + n)
            save(out, puzzle)
            save(run / "final" / f"final-{n}.json", public(puzzle))
    report.playable(run)


def compare(run, days, replays=2):
    """Is the improvement real? Same days, same player, but the creator from before round 1."""
    for n, day in enumerate(days, 1):
        out = run / "compare" / f"untrained-{n}.json"
        if not out.exists():
            save(out, puzzle_round(cr.load(run / "creator_v0.json"), day, f"untrained-{n}", seed=100 + n))
        for kind, src in (("untrained", out), ("final", run / "final" / f"final-{n}.full.json")):
            for k in range(1, replays + 1):
                rep = run / "compare" / f"{kind}-{n}.replay{k}.json"
                if not rep.exists():
                    p = read(src)
                    save(rep, player.play(p["words"], news.load(day), seed=k + 1))
                    print(f"[{kind}-{n}] replay {k} done", flush=True)
    report.comparison(run)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["fetch", "learn", "final", "compare", "all"])
    ap.add_argument("days", nargs="+")
    ap.add_argument("--run", default="main", help="name of the folder under runs/")
    a = ap.parse_args()
    run, start = RUNS_DIR / a.run, time.time()
    if a.command != "fetch":
        save(run / "models.json", llm.fingerprint(CREATOR_MODEL, PLAYER_MODEL))
    if a.command == "fetch":
        for d in a.days:
            news.load(d)
    elif a.command == "learn":
        learn(run, a.days)
    elif a.command == "final":
        final(run, a.days)
    elif a.command == "compare":
        compare(run, a.days)
    else:
        assert len(a.days) == 8, "all needs 8 days: 5 to learn on, then 3 for the final run"
        for d in a.days:
            news.load(d)
        learn(run, a.days[:5])
        final(run, a.days[5:])
        compare(run, a.days[5:])
    print(f"done in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    sys.exit(main())
