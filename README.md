# Canon Wars

This repository holds two things built on the same data:

- A website that ranks American authors and works by canonicity, using ratings from head-to-head comparisons judged by large language models: <https://fredner.org/lit-elo/>.
- A research project that studies those rankings against scholarly attention in the *MLA International Bibliography* (MLAIB): how LLMs' canons depend on the question asked, and where they diverge from the MLAIB by gender, ethnicity, period and form.

Authors and works come from the MLAIB. Each item starts from a prior based on its MLAIB record count. LLM judges then compare pairs of items, asking each pair in both orders. Ratings are a Bradley–Terry fit over all comparisons, reported on the Elo scale. Each ranking is also divided into numbered tiers of items that the comparisons can't clearly tell apart, shown on the site's Tiers pages.

## Setup

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/). API keys go in `.env` (see `.env.example`).

```bash
uv sync                       # add --group analysis for the research scripts
python manage.py migrate
python manage.py runserver
pytest
```

The MLAIB records (`data/`) and the matchup database (`db.sqlite3`) are not in the repository. The MLAIB data cannot be shared.

## Website

```bash
python manage.py submit_llm_batch --mode both --count 50   # pair items, send them to the judges (OpenRouter)
python manage.py collect_llm_batches --wait                # apply results and refit ratings
python manage.py build_static                              # render every page to _site/
ghp-import -n -p _site                                     # deploy to GitHub Pages
```

The site is fully static: Django renders each page locally, and `build_static` saves the output.

## Research

- `analysis/gender/` compares the LLM and MLAIB rankings by author gender (see its README).
- `analysis/prompts/` compares the rankings that different prompts produce. The prompts themselves are in `prompts/`; `professor` is the default and the only one the site publishes.
- `essay/presentations/adho/` holds the DH2027 short paper. Every number in it is computed from these analyses when it renders:

```bash
uv run python analysis/gender/mlaib_year_counts.py              # needs the MLAIB records
uv run --group analysis python analysis/gender/build_dataset.py  # needs db.sqlite3
uv run --group analysis quarto render essay/presentations/adho/short-paper.qmd
```

## Layout

```
core/       Django app: models, judging, ratings, views, management commands
templates/  static/   site templates and assets
prompts/    system prompts for the LLM judges
scripts/    MLAIB, VIAF, Wikidata, gender and ethnicity data pipeline
analysis/   research analyses (read-only)
essay/      papers and presentations
tests/      pytest suite
```

`CLAUDE.md` has detailed notes on every command, the rating model and the data pipeline.

## License

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See `LICENSE`.

## AI Statement

I used Claude Opus 5.5 and other large language models to write code for this project (including most of the README).