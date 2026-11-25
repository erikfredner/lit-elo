# Gender, birth year and form in LLM vs MLAIB rankings

These scripts compare how the LLM judges and MLAIB citation counts rank authors and works, by author gender (VIAF, with Wikidata filling VIAF's unknowns), birth year and literary form. They only read the DB. Outputs go to `data/analysis/gender/`, which is gitignored.

```bash
uv run python analysis/gender/mlaib_year_counts.py                    # MLAIB records per author/work per year and genre (~20 s)
uv run --group analysis python analysis/gender/build_dataset.py       # zero-prior fits per judge/prompt + metadata
uv run python analysis/gender/wikidata_occupations.py                 # Wikidata occupations (P106), for the form section
uv run --group analysis python analysis/gender/report.py              # every table; or name sections:
uv run --group analysis python analysis/gender/report.py works eras   # works birth eras judges interaction adjacent form
```

Rerun `build_dataset.py` after new matchups are collected. Rerun `mlaib_year_counts.py` only when `data/mlaib_data/` changes, and `wikidata_occupations.py` when the set of authors changes.

Notes:

- **Ratings are refit with no prior.** The published fit has an MLAIB prior, which pulls ratings toward MLAIB and would hide the disagreements being measured.
- **"Against MLAIB" means a regression coefficient:** the gender (or birth) term in an OLS of a judge's rating on log MLAIB count (a spline) plus covariates.
- **MLAIB volume grew about 50×** between the 1930s and the 2000s, so raw counts favor authors studied recently. `report.py` also uses counts in which each year's records are weighted by `total_year^-alpha`: alpha 0 is the raw count, and alpha 1 counts every year's scholarship equally.
- **Work-level MLAIB counts start around 1980,** because MLAIB lists subject works almost only from then on. Work comparisons are therefore against recent scholarship.
- **Gender here is binary.** None of the 811 ranked authors is non-binary or trans, and there is no race or ethnicity metadata.
- **The sample is MLAIB's top 5% by count,** so the results describe disagreement within that tier.
- **Form comes from MLAIB's genre tags** (`<co:genre>` in a record's workGroups: "novel", "poetry", "prose", "science fiction novel"...), which 72% of American-literature author records carry. `common.genre_class` maps each tag to fiction, poetry, drama, nonfiction prose ("prose" is MLAIB's term) or media (screen, comics, song) by its last word. An author's form profile is the share of their tagged records in each class, with a record split among the classes it names, so multi-form authors (Emerson: 87% prose, 13% poetry) get shares, not one label. Works use `Work.form` in the report; `build_dataset.py` also exports each work's tags (`genres`) and `common.work_form`'s classification for aggregate analyses: `form_group` (prose, poetry, drama, other: the class of the most cited tag that names a form), `form_mode` (fiction or nonfiction, for prose), `form_short` (short fiction), `form_life` (life writing), `form_graphic` (comics) and `form_popular` (popular genres). Of the 1,539 works: prose 1,297 (fiction 1,070, nonfiction 227), poetry 120, drama 114, other 8 (all film). VIAF and Wikidata occupations are a cross-check. MLAIB has almost no oral-literature tags for American literature, so oral works can't be tested.
- **Within-author comparisons** (author fixed effects over the 58 authors with ranked works in 2+ forms) compare, say, Baldwin's essays with his novels, which removes everything about the author.
