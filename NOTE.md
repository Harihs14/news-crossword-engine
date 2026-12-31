# Crossword assignment: one-page note

Harisudhan M

**The idea.** The creator is never told what the three readers read. It starts at 50% for every kind of word and has to find out who knows what from their plays alone. To check that the learning is real, I also ran the untrained creator on the same three final days.

**Result: it worked out two of the three readers, and the final puzzles did not improve.** In the learning rounds, the readers it got to 5 or 6 went 2, 1, 1, 2, 3 out of 3. On the three unseen days:

| Creator | On target, first play | On target, 3 plays each | Average words off target |
|---|---|---|---|
| Before round 1 | 5 of 9 | 16 of 27 | 0.56 |
| After round 5 (submitted) | 4 of 9 | 12 of 27 | 0.67 |

Without that control, round 5 alone would have looked like success.

**What the creator learned.** From the plays alone, it worked out that the sports fan knows sports and the entertainment fan knows entertainment. It never worked out the current affairs fan: it gave that fan 26% on current affairs details and 29% on sports. It also learned that words in headlines are easy for everyone.

**Where it went wrong.** It tried no current affairs details until round 4, and nobody could solve three of the five it then tried (CORRIDOR, RESERVE, CIVIC). So it kept believing they were hard even for the current affairs fan, who went on to solve all six in the finals. The mix then had too many headline words: the final puzzles were too easy in 14 of 27 plays and too hard in only 1. The next version gives each clue its own difficulty and explores more while learning. In a simulation with made-up readers it was on target 74% of the time, against 64% untrained and 70% for this version. It has not had a real run. It is on the `next-learner` branch, so `main` is exactly the code behind these results.

**Key choices**

- **Creator: Claude Sonnet.** A local Gemma 3 4B got facts wrong in 3 of 8 clues in a trial, so I switched.
- **Player: Llama 3.2 3B, run locally.** It is small, fixed and a different model from the creator. Code, not the model, decides what each reader forgets and when they give up.
- **Learning: a Bayesian logistic regression** over reader, topic, headline or detail, and clue style. It copes with little data and I can read what it believes. Clues that worked or failed are also shown to the creator as examples.
- **Fairness: an open-book test.** A clue is kept only if a fresh call holding the article gets the answer.
- **News: Free Press Journal**, one dated page list per day. Article text stays out of the repo.

**What I rejected:** letting a model rewrite its own prompt (five rounds are too few to tell a better prompt from luck), fine-tuning (too little data), and asking a model to draw the grid (code does it reliably).

**Where the player is unlike a real person.** It solves almost any headline word, because it has just read every headline. It forgets at random, not by interest. It knows little beyond the day's news, never gets bored, and guesses the same way at breakfast or midnight.

**What I would still fix.** I left the puzzles exactly as the code wrote them, so one clue has a doubled "who who", and a few answers (RYU, BELAGAVI) are more obscure than I would like.

I built this with Claude Code. To play the three puzzles against the readers, open `runs/main/final/play.html`.
