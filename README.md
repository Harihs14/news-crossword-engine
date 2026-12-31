# News crossword engine that learns

Two agents. The **creator** turns one day of news into a 9x9 crossword with 8 words. The **player** plays it as three
different readers. After each round the creator changes itself, using only how the player played.

The creator writes its clues with Claude. The player is a small open model on your own machine, so it stays the same.

**Result of the submitted run:** the creator worked out what two of the three readers know without being told, but its
final puzzles were not better than the untrained creator's (4 of 9 readers on target against 5 of 9). [NOTE.md](NOTE.md) explains why.

## Run it

You need Python 3.10 or newer (no packages to install), [Ollama](https://ollama.com) for the player, and
[Claude Code](https://claude.com/claude-code), signed in, for the creator.

```
ollama pull llama3.2
python run.py all 2026-12-22 2026-12-23 2026-12-24 2026-12-25 2026-12-26 2026-12-28 2026-12-29 2026-12-30 --run mytest
```

The first 5 days are the learning rounds. The last 3 are the final run, on days the creator has not seen. A full run takes a few hours on a laptop. Results go to
`runs/mytest/`. The submitted results are in `runs/main/`, and finished steps are never run twice, so give your run its own name.
If it stops, run the same command again and it carries on.

No Claude? Set `CREATOR_MODEL=gemma3:4b-it-qat` after `ollama pull gemma3:4b-it-qat`. It works, but its clues are weaker.

| Command | What it does |
|---|---|
| `python run.py learn` + 5 days | the 5 self-improvement rounds, with no input between them |
| `python run.py final` + 3 days | the trained creator, frozen, on 3 unseen days |
| `python run.py compare` + the same 3 days | the creator from before round 1 on those days, to check the improvement is real |
| `python -m unittest discover tests` | offline tests, no model needed |
| `python check_puzzle.py runs/main/final/final-1.json` | dubdub's format checker |

Open `runs/main/final/play.html` in a browser to play the three puzzles yourself against the three fans.

## How it works

1. `engine/news.py` reads a day of the Free Press Journal through its dated sitemap.
2. `engine/creator.py` picks answers and writes a plain and a tricky clue for each. The model can only choose words that
   are in the article, and every clue must pass an open-book test: a fresh call, holding the article, has to get the answer.
3. `engine/grid.py` tries thousands of layouts and keeps the one most likely to land all three readers on 5 or 6.
4. `engine/player.py` reads as one persona, forgets part of what it read, then plays from the lines each clue brings back. Code marks the guesses.
5. `engine/learner.py` updates the creator's estimate of who can solve what, and from that the mix of words it aims for.

The creator is never told what the three readers like. It starts at 50% for everything and finds out from the plays.

## What is where

- `runs/main/improvement_log.md` one entry per round, written by the code
- `runs/main/final/final-1.json` to `final-3.json` the three puzzles
- `runs/main/comparison.md` trained against untrained creator
- `runs/main/creator_v0.json` to `creator_v5.json` the creator's full state after each round
- `NOTE.md` key choices, what was learned and what went wrong
- branch `next-learner`: a fix for the learner, tested only in simulation
