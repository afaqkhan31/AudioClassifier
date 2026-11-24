# How we work (read this once, follow it daily)

## Branches and pull requests
* `main` always runs. Never push directly to `main`.
* Branch name: `feat/<module>-<short-what>` (e.g. `feat/pitch-yin`), `fix/...`, `docs/...`.
* Open a pull request when a piece works. **Reviewer rotation:** Hamdan's PRs -> Hamna reviews,
  Hamna's PRs -> Afaq reviews, Afaq's PRs -> Hamdan reviews. Reviewing is also viva preparation:
  you must be able to explain the code you approved.
* Squash-merge is fine, but keep the feature branch commits small while you work.

## Commit rules (strict)
* **Commit on every working day.** Spread the work across the schedule - the history is part of the
  evidence that all three of us did our share. One giant commit at the end is not acceptable.
* Small, single-purpose commits (rule of thumb: < 200 changed lines, one idea).
* Message format ([Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/)):
  `feat(pitch): add YIN difference function`, `fix(io): handle stereo files`, `docs: ...`,
  `test: ...`, `chore: ...`, `exp: ...` (experiment results).
* Commit real work only. Do not back-date commits, do not force-push `main`.
* Never commit: raw datasets, `.wav` files (except `data/samples/`), checkpoints > 50 MB, passwords/tokens.

## Daily rhythm
1. `git checkout main && git pull` then `git checkout <your-branch> && git rebase main` (or merge).
2. Work -> `git add -p` -> `git commit` (repeat).
3. `git push` your branch at least once per day.
4. Post a 3-line stand-up in the group chat by 10 pm: *done / doing next / blocked*.

## Code style
* Python 3.10+, type hints on public functions, docstring with units (Hz, seconds, samples).
* Every public function in `sns_audio/` gets at least one test in `tests/`.
* Global constants live in `src/sns_audio/__init__.py` (`SR`, `CLIP_SECONDS`, `CLASSES`). Do not hard-code 16000 elsewhere.
* Random seeds: use `np.random.default_rng(seed)`, never the global generator.

## Definition of done for a task
Code + test + docstring + a figure/table in `results/` if it produces results + PR merged + issue closed.
