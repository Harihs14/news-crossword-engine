"""Everything a person reads: the improvement log, the comparison and the playable page."""
import json
from statistics import mean

from .config import PERSONAS, ROOT, TARGET

SHORT = {"sports_fan": "Sports fan", "entertainment_fan": "Entertainment fan", "current_affairs_fan": "Current affairs fan"}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _solved(plays):
    return {p["persona"]: p["words_solved"] for p in plays}


def _hit(n):
    return TARGET[0] <= n <= TARGET[1]


def _gap(n):
    return max(TARGET[0] - n, n - TARGET[1], 0)


def _average(p):
    return {u: round(mean(x["words_solved"] for x in p["plays"] + p.get("extra_plays", []) if x["persona"] == u), 1) for u in PERSONAS}


def _diagnosis(p):
    """Plain words for the numbers the creator acted on."""
    out = []
    for play in p["plays"]:
        n = play["words_solved"]
        verdict = "on target" if _hit(n) else f"{_gap(n)} too few, so the next mix must be easier for them" if n < TARGET[0] \
            else f"{_gap(n)} too many, so the next mix must be harder for them"
        out.append(f"{SHORT[play['persona']]} solved {n}, {verdict}")
    missed = [w["answer"] for w in p["words"]
              if not any(a["word"] == w["id"] and a["guess"] == w["answer"] for x in p["plays"] for a in x["attempts"])]
    return "; ".join(out) + "." + (f" Nobody got {', '.join(missed)}." if missed else "")


def improvement_log(run):
    entries, md = [], ["# Improvement log", "", "Written by the code after each round. Nobody edits it.", "",
                       "| Round | News day | Sports fan | Entertainment fan | Current affairs fan | On target (5 or 6) |",
                       "|---|---|---|---|---|---|"]
    detail = []
    for f in sorted((run / "rounds").glob("round_*.json")):
        r = _read(f)
        p, c = r["puzzle"], r["change"]
        s = _solved(p["plays"])
        md.append(f"| {r['round']} | {p['news_date']} | " + " | ".join(f"{s[u]}/8" for u in PERSONAS)
                  + f" | {sum(_hit(n) for n in s.values())} of 3 |")
        rb, ra = c["before"]["recipe"], c["after"]["recipe"]
        moves = [f"{k}: {rb.get(k, 0)} -> {ra.get(k, 0)}" for k in sorted(set(rb) | set(ra)) if rb.get(k, 0) != ra.get(k, 0)]
        lb, la = c["before"]["lessons"], c["after"]["lessons"]
        new = {k: [l for l in la[k] if l not in lb[k]] for k in la}
        bb, ba = c["before"]["beliefs"], c["after"]["beliefs"]
        shifts = sorted(((abs(ba[u][k] - bb[u][k]), u, k) for u in ba for k in ba[u]), reverse=True)[:5]
        entries.append({"round": r["round"], "news_date": p["news_date"], "words_solved": s,
                        "average_of_3_sittings": _average(p), "gave_up": {x["persona"]: x["gave_up"] for x in p["plays"]},
                        "creator_expected": {u: v["expected_solved"] for u, v in p["predicted"].items()},
                        "what_it_worked_out": _diagnosis(p), "recipe_changes": moves,
                        "beliefs_changed_most": [{"persona": u, "kind_of_word": k, "from": bb[u][k], "to": ba[u][k]} for _, u, k in shifts],
                        "new_clue_lessons": new})
        e = entries[-1]
        detail += ["", f"## Round {r['round']}: {p['news_date']}", "",
                   "Solved: " + ", ".join(f"{SHORT[u]} {s[u]}/8" for u in PERSONAS)
                   + ". Average over 3 sittings: " + ", ".join(str(e["average_of_3_sittings"][u]) for u in PERSONAS)
                   + ". The creator expected " + ", ".join(str(e["creator_expected"][u]) for u in PERSONAS) + ".", "",
                   "| Word | Clue | Topic | Answer found in | Clue style | " + " | ".join(SHORT[u] for u in PERSONAS) + " |",
                   "|---|---|---|---|---|---|---|---|"]
        for w in p["words"]:
            cells = []
            for play in p["plays"]:
                a = next((a for a in play["attempts"] if a["word"] == w["id"]), None)
                cells.append("not reached" if a is None else "solved" if a["guess"] == w["answer"] else a["guess"].lower() or "blank")
            detail.append(f"| {w['answer']} | {w['clue']} | {w['topic']} | {w['depth']} | {w['style']} | " + " | ".join(cells) + " |")
        detail += ["", "**What it worked out:** " + _diagnosis(p), "", "**What it changed:**", ""]
        detail += ["- Word mix: " + ("; ".join(moves) if moves else "unchanged")]
        detail += [f"- Belief: chance that the {SHORT[u].lower()} solves a {k.replace('_', ' ')} word, {bb[u][k]} -> {ba[u][k]}" for _, u, k in shifts]
        detail += [f"- Clue kept as a good example: {l['clue']} ({l['answer']})" for l in new["worked"]]
        detail += [f"- Clue kept as a warning: {l['clue']} ({l['answer']})" for l in new["failed"]]
    (run / "improvement_log.md").write_text("\n".join(md + detail) + "\n", encoding="utf-8")
    (run / "improvement_log.json").write_text(json.dumps(entries, indent=1, ensure_ascii=False), encoding="utf-8")


def comparison(run):
    """Trained against untrained creator on the same unseen days, each puzzle played more than once."""
    out = {}
    for kind in ("untrained", "final"):
        plays = []
        for n in (1, 2, 3):
            first = run / ("compare" if kind == "untrained" else "final") / (f"untrained-{n}.json" if kind == "untrained" else f"final-{n}.full.json")
            sets = [_read(first)["plays"]] + [_read(f) for f in sorted((run / "compare").glob(f"{kind}-{n}.replay*.json"))]
            plays += [{"puzzle": n, "play": i, **_solved(s)} for i, s in enumerate(sets, 1)]
        scores = [x[u] for x in plays for u in PERSONAS]
        first = [x[u] for x in plays if x["play"] == 1 for u in PERSONAS]
        out[kind] = {"plays": plays, "first_play_on_target": f"{sum(map(_hit, first))} of {len(first)}",
                     "all_plays_on_target": f"{sum(map(_hit, scores))} of {len(scores)}",
                     "mean_distance_from_target": round(mean(map(_gap, scores)), 2),
                     "mean_solved": {u: round(mean(x[u] for x in plays), 1) for u in PERSONAS}}
    (run / "comparison.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    md = ["# Trained against untrained creator", "",
          "Same 3 unseen days, same player. Each puzzle was played more than once, with a different random seed, to see how much is luck.", "",
          "| Creator | Puzzle | Play | " + " | ".join(SHORT[u] for u in PERSONAS) + " |", "|---|---|---|---|---|---|"]
    for kind, label in (("untrained", "Before round 1"), ("final", "After round 5")):
        md += [f"| {label} | {x['puzzle']} | {x['play']} | " + " | ".join(str(x[u]) for u in PERSONAS) + " |" for x in out[kind]["plays"]]
    md += ["", "| | Before round 1 | After round 5 |", "|---|---|---|"]
    for key, label in (("first_play_on_target", "On target, first play"), ("all_plays_on_target", "On target, all plays"),
                       ("mean_distance_from_target", "Average words away from 5 or 6")):
        md.append(f"| {label} | {out['untrained'][key]} | {out['final'][key]} |")
    (run / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[-5:]))


def playable(run):
    """One self-contained HTML page with the final puzzles, for a human to play."""
    puzzles = []
    for f in sorted((run / "final").glob("final-?.json")):
        p = _read(f)
        p["headlines"] = _read(f.with_name(f.stem + ".full.json"))["headlines"]
        puzzles.append(p)
    page = (ROOT / "engine" / "play_template.html").read_text(encoding="utf-8")
    data = json.dumps(puzzles, ensure_ascii=False).replace("</", "<\\/")
    (run / "final" / "play.html").write_text(page.replace("/*PUZZLES*/[]", data), encoding="utf-8")
