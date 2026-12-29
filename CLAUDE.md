# CLAUDE.md

## Project

"Canon Wars": ranks American literary authors and works by canonicity using ELO ratings driven by LLM-judged head-to-head comparisons. Rankings are computed locally against a SQLite DB and published as a pre-rendered static site on GitHub Pages; the live site has no server.

## Commands

```bash
uv sync                      # install deps (Python 3.13+, uv-managed via pyproject.toml)
uv sync --group analysis     # also pandas/statsmodels for analysis/ scripts
python manage.py runserver   # dev server

# Tests (pytest + pytest-django, configured in pyproject.toml; all tests live in tests/)
pytest
pytest tests/test_elo.py
pytest tests/test_elo.py::test_name

# Database
python manage.py migrate

# Import authors/works from data/authors.csv and data/works.csv (skips existing records)
python manage.py import_csv_data                 # top 5% by mlaib_record_count (--top-pct N)
python manage.py import_csv_data --works FILE    # custom works CSV; imports only its referenced authors
python manage.py import_csv_data --dry-run

# Seed Elo priors from log-scaled MLAIB citation counts (run after import_csv_data; then rebuild_ratings if items have played)
python manage.py seed_mlaib_elo [--calibrate] [--dry-run]

# Back-fill VIAF IDs from data/authors.csv into Author records (--overwrite also corrects differing IDs)
python manage.py update_viaf_ids [--overwrite] [--dry-run]

# Batch LLM matchups via OpenRouter (requires OPENROUTER_API_KEY in .env) — the main pipeline
python manage.py submit_llm_batch --mode both --count 50 [--models a/b,c/d] [--votes-per-pairing 2] [--dry-run] [--max-cost 2]
python manage.py collect_llm_batches [--wait]   # poll OpenRouter; apply finished batches to all Elo ladders
python manage.py rebuild_ratings                # replay all LLMMatchups from priors (aggregate + per-model + per-maker)
python manage.py submit_llm_batch --mode both --games-per-item 5 --sync         # same requests as ordinary calls (~2x price), applied at once
python manage.py submit_llm_batch --mode authors --top 150 --games-per-item 10 --sync   # top-tier round: pair only the top N by the fit
python manage.py submit_llm_batch --mode both --models typesafe/jev-1.14 --prompt plain --replay-model anthropic/claude-haiku-5.5 --sync   # prompt experiment (prompts/plain.md)
python manage.py submit_llm_batch --mode both --count 500 --models a/b,c/d --prompt choose-one --neutral-schema --pair-by random --seed 1 --sync   # no criterion; answer field "choice", uniform random pairs
python manage.py submit_llm_batch --mode authors --games-per-item 8 --models a/b,c/d --prompt choose-one --neutral-schema --ignore-history --seed 1 --sync   # one prompt-experiment arm; rerun per prompt (and per --mode) for the same pairs
python manage.py submit_llm_batch --mode authors --games-per-item 8 --skip-pairs 500 --models a/b,c/d --prompt choose-one --neutral-schema --ignore-history --seed 1 --sync   # extend an earlier --count 500 run of that arm
python manage.py fit_ratings                    # refit Bradley–Terry ratings + rank intervals + tiers (also run by collect, --sync, rebuild, build_static)

# Legacy sync LLM ELO matchups (requires OPENAI_API_KEY, loaded from .env)
python manage.py run_llm_elo --mode authors --count 50     # --mode authors|works|both
python manage.py run_llm_elo --mode works --count 50 --dry-run   # print prompts + token estimates, no API calls
# Options: --model (default gpt-5.4-nano), --concurrency, --seed, --reps,
#          --votes-per-pairing (default 3, majority wins), --system-prompt, --exclude-overrepresented

# Diagnostics (read-only; do not modify the DB)
python manage.py test_self_consistency --mode authors --count 10 --dry-run   # model agreement with itself across reps
python manage.py analyze_convergence --mode authors --output-csv /tmp/conv.csv  # upset rate / mean |ΔELO| per batch

# Static site (output dir _site/ is gitignored; deploy pushes it to the gh-pages branch)
python manage.py build_static           # outputs to _site/  (-o DIR for another dir)
python -m http.server -d _site          # preview the built files
ghp-import -n -p _site                  # deploy to GitHub Pages (ghp-import is a dev dependency)
```

The only database is local SQLite (`db.sqlite3`; dated manual backups go in gitignored `backups/`). There is no production server or database: the published site is the static build. API keys go in `.env` (see `.env.example`).

Django tests (`tests/test_core.py`) use `django.test.TestCase`; pytest-django gives them a temporary test DB. Don't put tests back in `core/tests.py` — pytest won't collect them there.

## Architecture

- `core/models.py` — `Author`, `Work` (FK to Author), `LLMMatchup`. Author/Work carry two ELO fields: `elo_rating` (live matchup rating, default 1200) and `mlaib_elo` (prior: `1200 + slope·(ln count − mean ln count)` over the DB items (max count over a name's CSV rows: the CSV has homonyms), slope 350 Elo per e-fold or `--calibrate`d from the fit; counts follow a power law, so a linear scale left the prior flat). `seed_mlaib_elo` sets `elo_rating = mlaib_elo` for items with no published matchups; played items keep their Elo until `rebuild_ratings`. `LLMMatchup` stores one row per judgment (content type, item A/B PKs, winner, ELO before/after, model) and is the source of truth for history, comparison pages, and the diagnostics commands.
- `core/models.py` (cont.) — `LLMMatchup.score_a` is the fractional result for A (mean P(A) over order-swapped votes; null for legacy binary rows, see `result_a`) and `votes` holds the raw per-vote records. `LLMBatch` tracks one OpenRouter batch (model × content type), including the pairing `manifest` needed to apply results later. `ItemRating` holds per-scope Elo, where a scope is `model:<openrouter slug>` or `maker:<maker>`.
- `SystemPrompt` — named prompt text (`prompts/<name>.md`, registered on first use by `judging.resolve_system_prompt`; a registered name's text can't change). `LLMBatch` and `LLMMatchup` both FK to it. Exactly one is `is_default` (`professor`); only its matchups are published. `LLMMatchup.objects` is filtered to the default prompt (or null, from legacy `run_llm_elo`), so views, ladders, fits and pairing ignore experiments; use `LLMMatchup.all_objects` (also the default/related manager) for every prompt. Matchups under another prompt update no aggregate/model/maker ladder, only `model:<slug>@<prompt>` (Elo and fit) plus the fit-only `all@<prompt>` (that prompt's judges pooled), which `available_scopes` and item pages skip. `--replay-model` replays only default-prompt source batches and resumes per prompt. `--replicate` registers a prompt whose text duplicates another's (e.g. `professor-retest`, a test–retest noise baseline). The answer field's name reaches the model (the JSON schema property for chat models, the question key for decision models), so by default every request says `more_canonical` even when the prompt doesn't; `--neutral-schema` names it `choice` (`judging.response_format`/`answer_key`), and a prompt's runs can't mix schemas (`request_options["answer_schema"]`, absent = canonical). Every run before `choose-one` (Nov 25, 2026), `university-course` included, used `more_canonical`.
- `core/judging.py` — prompt/schema, vote parsing, logprob→probability, order alternation, scoring. `core/openrouter.py` — stdlib Batch API client. `core/ratings.py` — scopes, `RatingBook` (applies one result to the aggregate and scoped ladders, starting from the `mlaib_elo` prior), `rebuild_ratings`. `core/rankings.py` — per-scope leaderboard/judge-stat queries shared by views and `build_static`. `LLMMatchup` has over 500,000 rows (~400 MB), so pages shouldn't scan it: leaderboards take comparison counts from `FittedRating.games`, and `judge_report` (the Judges page) is kept in memory until matchups are added or removed.
- `core/bt.py` — Bradley–Terry fit over all matchups (order-independent), with standard errors and posterior rank intervals. Its prior is MLAIB: `theta ~ N(b·x, tau²)`, `x = (mlaib_elo − 1200)/ELO_SCALE`, with `b` fitted jointly (prior N(1, 1)) and `tau` by EM, per scope (empirical Bayes); unplayed items sit at their prior. `fit(..., prior=None)` / `fit_content_type(prior=False)` is the zero-mean fit, which `seed_mlaib_elo --calibrate` uses to avoid measuring its own assumption; `refit()` writes `FittedRating` rows per scope (`all`, `model:…`, `maker:…`). Leaderboards, detail pages and the search index are ordered by the fit and show rating ± 95% and "likely rank"; they fall back to Elo order when no fit exists. Elo ladders remain for the history charts and for pairing in `run_llm_elo` (and `submit_llm_batch --pair-by elo`).
- `core/tiers.py` — tiers (1 = most canonical), stored as `FittedRating.tier` by `bt.refit` for published scopes (null for prompt experiments). A tier runs from its leader down to the first item the leader beats with ≥95% posterior probability, which leads the next tier. The pooled cut (`all`) adds the between-judge variance (`judge_variance`: judges rescaled to the pooled spread, sampling noise removed) for both items, i.e. asks whether a typical judge would agree; without it the pooled ladder splits into ~3x as many tiers and keeps splitting as games accumulate. The pooled cut sets the number of tiers (11 for authors and works in Dec 2026) and every judge's ladder is cut to at most that many, at a stricter confidence, so numbers are roughly comparable across judges (a model's tier is within one of the pooled tier for 92% of authors and 84% of works). Expect tier numbers to shift when judges or many games are added.
- `core/elo.py` — pure `expected()` / `update()`; K-factor and defaults in `core/constants.py`.
- `core/views.py` — FBVs, and the only renderer for every page (`build_static` just requests them). Pagination is path-based (`…/page/N/`), never `?page=`, so pages can be frozen to flat files. Ranks are leaderboard positions (Elo ties broken by name/title, or by `item_id` within a scope).
- `core/search_index.py` — `build_search_index()`, served as `/search-data.json` and written to the static build.
- Tier pages: `/tiers/<mode>/[by/<judge>/]` lists every tier with a random sample; `/leaderboard/<mode>/[by/<judge>/]tier/<n>/[page/N/]` is the leaderboard filtered to one tier, reached from there. The full leaderboards are plain ordinal rankings and deliberately don't mention tiers; author and work pages show the item's tier. Samples are drawn by the server with a fixed seed (so rebuilds don't churn) and redrawn in the browser by `static/js/tier-sample.js` from `search-data.json`; its `<li>` markup must match `partials/tier_sample.html`. A maker with a single model has no tier pages of its own: links go to the model's.

### LLM matchups (`run_llm_elo`)

Uses the OpenAI **Responses API** (`client.responses.parse` with a Pydantic `_Verdict` schema), not Chat Completions. System prompt: `prompts/professor.md`. Each pairing gets `--votes-per-pairing` calls and the majority verdict is applied. The first item of each pair is always a least-played item (history plus the batch so far), which keeps games even across the ladder; its opponent is weighted by ELO proximity (`exp(-diff/200)`) × per-item novelty (`1/sqrt(games+1)`) × per-pair novelty (`1/sqrt(pair_count+1)`). A pair appears at most once per batch, and `_load_matchup_index` counts games per pairing (max over judge models). `test_self_consistency` imports its pairing/prompt helpers from `run_llm_elo`, so changes to those private functions affect both. `analyze_convergence` compares batch upset rates against the model's self-inconsistency noise floor (~13%) to judge whether more runs are still informative.

### Batch matchups (`submit_llm_batch` / `collect_llm_batches`)

OpenRouter batch requests are inline JSON (no JSONL file), and `requests` must be the last key. Results come back unordered (match on `custom_id` `p{pair}-v{vote}`) and can take up to 24h (Google up to 96h). Pairing reuses `_generate_pairings` from `run_llm_elo`, drawn once and shared across models, but opponent proximity uses the pooled Bradley–Terry fit (`pairing_ratings`; the fit's prior places items with no games) rather than the Elo ladder, which lags the fit; `--pair-by elo` restores the ladder, and `--pair-by random` (`random_pairings`) draws distinct pairs uniformly, so pairs span the ladder instead of being close calls. The draw evens out games over the published history (the first item is the least played), which gives the much-played top of the canon few or no games in a small run; `--ignore-history` starts every item at zero, so each gets about `--games-per-item`, and the same seed, `--mode` and pooled fit then draw the same pairs under any prompt (a `--count N` draw is the first N pairs of a larger one; `--mode both` draws works after authors from one RNG). Experiment arms that must share pairs therefore run before any new professor matchups change the fit. `--skip-pairs N` extends such a run: it draws as usual and drops the first N pairs, but only if they are exactly the pairs this prompt's earlier batches for each model drew with the same seed, `--pair-by` and `--ignore-history` (`check_skipped`; `request_options` records `seed` and `skip_pairs`), so no pair is judged twice or left out. Ratings are applied when a batch is collected, not when it is submitted, so Elo "before" values reflect the state at apply time.

Decision models (OpenRouter output modality `decisions`, e.g. `typesafe/jev-1.14`) reject chat completions and are missing from the default `/models` listing. Each vote is one `choice` question (options `"1"`/`"2"`) on `/api/alpha/decisions` (`openrouter.decide`, `judging.build_decision_body`); `apply_results` reads `answers` instead of `choices`. They have no Batch API, so they need `--sync`. Votes are binary like every other judge; the model's probability is kept as `p_decision` and is used for scoring only with `--logprobs`.

### Static site

The dynamic site is the preview of the static one. `build_static` lists every URL (`site_urls()`), fetches each through Django's test client, and writes the response to `<out>/<path>/index.html`, rewriting root-relative `href`/`src` to relative paths so the site works under a GitHub Pages subpath. Adding a page means adding a view plus its URL(s) to `site_urls()`; don't render templates in `build_static`.

Search is client-side everywhere: `templates/search.html` fetches `../search-data.json` (relative, so it works in dev and under any base path) and filters in JavaScript, including accent-insensitive matching. There is no server-side search.

## Data pipeline scripts

Scripts in `scripts/` operate on files in `data/` (gitignored):

- `build_author_work_mapping.py` — processes XML records in `data/mlaib_data/` with multiprocessing; outputs `author_work_mapping.csv`, `author_presence.csv`, and the import-ready `authors.csv` and `works.csv`. Subjects are the direct-child `<co:subjectAuthor>`s of American-literature `<co:basicClassification>`s in every `<co:nationalLiteratures>` section (a record can have several); co-authors in one block share its works. `record_count` is records: an author or work counts once per record (`parse_record`, `_add_record`); `analysis/gender/mlaib_year_counts.py` counts the same way. `authors.csv` carries each author's MLAIB `heading` and `isni` (the `<co:isni>` right after the `<co:subjectAuthor>`; it occasionally holds `VIAFID:<id>` instead). Uses parsing helpers from `normalize_mlaib.py`. Independent of Django. A rerun merges into the existing `authors.csv` on the aggregation key (last name, birth year, first-name prefix): known authors keep their `author_id`, name fields, heading and every `lookup_viaf.py` column, new ones are numbered after the old file's largest ID with those columns blank, and the old file is kept as `authors.prev.csv` (`--renumber` starts over). Then `lookup_viaf.py`, `lookup_ethnicity.py` and `lookup_gender.py` fetch only for the new authors, since their caches cover the rest. `data/validated_works.csv` predates the current numbering (its `author_id` 1 is James, now Faulkner), so don't import from it as is.
- `lookup_viaf.py` — links `data/authors.csv` rows to VIAF clusters, keyed by `heading` (so namesakes get separate lookups): `MANUAL_VIAF_IDS`, then a VIAF ID or ISNI from the MLAIB, then AutoSuggest (heading parsing and matching rules ported from the MLAIB project's `viaf.py`). Fetches cluster records ten per request through VIAF's SRU search (`local.viafID any "…"`; SRU can't search by source ID) and writes gender, nationality, language, fields of activity, occupations and Wikidata ID into `authors.csv`. Then `scripts/wikidata.py` (SPARQL, 200 items per query; no quota) adds each cluster's Wikidata gender and English Wikipedia article: `gender` is VIAF's male/female, else Wikidata's (VIAF says "unknown" for e.g. Morrison and Wharton); `viaf_gender` and `wikidata_gender` keep both, and disagreements go to the review file. A cluster no Wikidata item links to (by VIAF's WKP source or P214) is usually a thin duplicate: the author is searched in Wikidata by name (accepted only if a birth or death year matches), and the match moves to the item's VIAF cluster if it fits and has more sources (method `wikidata`). `check_cluster` tests each cluster against its heading; date conflicts drop AutoSuggest matches, and an ISNI match that fails is retried through AutoSuggest (the MLAIB's ISNIs sometimes belong to a relative). Doubtful matches and gender disagreements go to `data/viaf_review.csv`. Caches: `data/.viaf_cache.json` (heading → match), `data/.viaf_records.json` (VIAF ID → metadata), `data/.wikidata_cache.json` (items, VIAF-ID and name-search results). `--seed` imports a `viaf.py` table; `--offline` makes no requests; `--limit 0` skips new ID lookups (records and Wikidata only). VIAF's quota is ~1,000 requests/day (`x-ratelimit-remaining-day` header); the script stops on a 429. Independent of Django.
- `lookup_wikipedia.py` — **uses Django**, no network: copies `wikipedia_url` from `data/authors.csv` into `Author.wikipedia_url`, matching authors like `update_viaf_ids` (name, then birth year among namesakes); never clears a URL (`--dry-run`). `data/.wikipedia_cache.json` is from its old VIAF-fetching version and unused.
- `lookup_ethnicity.py` — multi-select ethnic group proxy with a confidence per label, for every `data/authors.csv` row, from three sources: Wikidata ethnic group (P172), English Wikipedia categories (identity, descent, emigrant and nationality categories; ancestry-only ones are capped below the 0.5 threshold) and MLAIB "by <group>" tags in the author's own `<co:basicClassification>` ("novel by African American women novelists"; tags elsewhere in a record are about subjects and ignored). Broad groups: black, native_american, latino, asian_american, mena, pacific_islander, jewish (its own group: Jewish American literature is a subfield), white, poc_unspecified; plus specific heritages (Ojibwe, Haitian American, Italian American, …), all matched by one table of names (`_NAMES`, `_NATIONS`). Sources combine by noisy-OR. MLAIB strength rises with the tagged record count and with the tagged share of the author's records, on a per-group scale (`MLAIB_SCALE`): writers about a group (Hillerman, Mary Austin) get stray tags on a few percent of their records, and whiteness and Jewishness are tagged far more sparsely than membership in other groups. `presumed_white` = no non-white group reaches the threshold; it means little for authors with little evidence. Writes `data/author_ethnicity.csv` (wide: `groups`, `heritages`, `conf_<group>`) and `data/author_ethnicity_evidence.csv` (one row per piece of evidence); caches the MLAIB scan in `data/mlaib_author_groups.csv` (records per heading by tag set, shared flag and year directory; `--rescan`) and web lookups in `data/.ethnicity_cache.json` (`--offline`, `--refresh`). Independent of Django; joins to the DB on VIAF ID like gender.
- `lookup_gender.py` — gender proxy with a confidence per label (female, male, nonbinary, plus transgender) for every `data/authors.csv` row, adding English Wikipedia (gendered person categories, lead-section pronouns) and the MLAIB (women/men/transgender "by" tags from `lookup_ethnicity.py`'s scan) to authors.csv's VIAF and Wikidata values. MLAIB marks women, not men, so missing women tags are evidence for male in proportion to the author's exposure: records from years when indexers tagged (none before 1981, common from 2008; `TAG_RATES`), under a negative-binomial model of women's tag counts (`TAG_SHAPE`, `STRAY_RATE`; `--calibrate` re-measures them on the VIAF/Wikidata-gendered authors). That support is capped below the threshold (`ABSENCE_CAP`; uncapped in `male_by_absence`) because the women indexers skip are of a kind (children's writers, regionalists). Sources combine by noisy-OR, then Dempster's rule over the exclusive labels (`conflict`). Writes `data/author_gender.csv` (`gender`, `conf_<label>`, `agrees` with authors.csv) and `data/author_gender_evidence.csv`; caches pronoun counts in `data/.gender_cache.json` and shares the categories in `data/.ethnicity_cache.json`. Adds ~1,300 women and ~100 men beyond authors.csv's gender, all in the long tail; the analyses still read authors.csv. Independent of Django.

Typical pipeline:

```bash
python scripts/build_author_work_mapping.py   # → authors.csv, works.csv
python scripts/lookup_viaf.py                 # optional: VIAF IDs, metadata, Wikidata gender and Wikipedia URLs in authors.csv
python manage.py import_csv_data
python manage.py seed_mlaib_elo
python manage.py update_viaf_ids --overwrite  # optional: VIAF IDs into the DB
python scripts/lookup_wikipedia.py            # optional: Wikipedia URLs from authors.csv into the DB
python scripts/lookup_ethnicity.py            # optional: ethnic group proxy → data/author_ethnicity.csv
python scripts/lookup_gender.py               # optional: gender proxy from VIAF, Wikidata, Wikipedia and MLAIB → data/author_gender.csv
python manage.py run_llm_elo --mode both --count 200
python manage.py build_static
```

## Analyses

`analysis/gender/` holds read-only research scripts that compare LLM and MLAIB rankings by author gender, ethnicity, birth year and literary form (see its README). They need the `analysis` dependency group (pandas, statsmodels; `uv run --group analysis …`) and write to gitignored `data/analysis/gender/`. `build_dataset.py` uses Django and refits every scope with `core.bt.fit(..., prior=None)`, so the MLAIB prior doesn't hide disagreements with MLAIB. `mlaib_year_counts.py` rescans `data/mlaib_data/<year>/` with the helpers from `scripts/build_author_work_mapping.py` to count records per author and per work by year, and per author by the record's set of genre tags (the form profiles in `common.form_profile`). `wikidata_occupations.py` fetches the authors' Wikidata occupations through `scripts/wikidata.py`. `report.py` prints the tables for each finding; `report_ethnicity.py` does the same for ethnicity and its intersections with birth, gender and form, from `data/author_ethnicity.csv` (`common.ethnicity`, joined on MLAIB heading). The DB has no gender or ethnicity field: gender comes from `data/authors.csv`, joined on VIAF ID.

`analysis/prompts/choose_one.py` reports the no-criterion prompts (`choose-one`, `professor-choose-one`; any prompt names as arguments): position bias, order-swap splits, and agreement with each judge's professor fit (the zero-prior ratings in `data/analysis/gender/`) and with MLAIB, read-only. `analysis/prompts/compare_prompts.py` tabulates each fitted prompt run's Spearman ρ with MLAIB records from 1981 on (`--since`), per judge, with item-bootstrap intervals for ρ and for its difference from the same judge's professor run (works resampled by author), plus rating reliability and the all-years ρ; read-only. The DH2027 paper (`essay/presentations/adho/short-paper.qmd`) uses the same 1981 baseline for authors and works through `analysis/gender/common.counts_since`.
