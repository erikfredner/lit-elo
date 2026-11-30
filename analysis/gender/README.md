# Gender, ethnicity, birth year and form in LLM vs MLAIB rankings

These scripts compare how the LLM judges and MLAIB citation counts rank authors and works, by author gender (VIAF, with Wikidata filling VIAF's unknowns), ethnicity (the proxy from `scripts/lookup_ethnicity.py`), birth year and literary form. They only read the DB. Outputs go to `data/analysis/gender/`, which is gitignored.

```bash
uv run python analysis/gender/mlaib_year_counts.py                    # MLAIB records per author/work per year and genre (~20 s)
uv run --group analysis python analysis/gender/build_dataset.py       # zero-prior fits per judge/prompt + metadata
uv run python analysis/gender/wikidata_occupations.py                 # Wikidata occupations (P106), for the form section
uv run --group analysis python analysis/gender/report.py              # every table; or name sections:
uv run --group analysis python analysis/gender/report.py works eras   # works birth eras judges interaction adjacent form
uv run --group analysis python analysis/gender/report_ethnicity.py    # ethnicity; sections: coverage authors eras works
                                                                      #   cohort gender form all movers summary
```

Rerun `build_dataset.py` after new matchups are collected. Rerun `mlaib_year_counts.py` only when `data/mlaib_data/` changes, `wikidata_occupations.py` when the set of authors changes, and `scripts/lookup_ethnicity.py` (which writes `data/author_ethnicity.csv`, read by `report_ethnicity.py`) when either does.

Notes:

- **Ratings are refit with no prior.** The published fit has an MLAIB prior, which pulls ratings toward MLAIB and would hide the disagreements being measured.
- **"Against MLAIB" means a regression coefficient:** the gender (or birth) term in an OLS of a judge's rating on log MLAIB count (a spline) plus covariates.
- **MLAIB volume grew about 50×** between the 1930s and the 2000s, so raw counts favor authors studied recently. `report.py` also uses counts in which each year's records are weighted by `total_year^-alpha`: alpha 0 is the raw count, and alpha 1 counts every year's scholarship equally.
- **Work-level MLAIB counts start around 1980,** because MLAIB lists subject works almost only from then on. Work comparisons are therefore against recent scholarship. `common.counts_since(a, w, 1981)` puts authors on the same window (the DH2027 paper's baseline); the report scripts still use all-years counts.
- **Gender here is binary.** None of the 811 ranked authors is non-binary or trans.
- **Ethnicity is a proxy** (Wikidata ethnic group, Wikipedia categories, MLAIB "by <group>" tags), joined on MLAIB heading by `common.ethnicity`. Among the ranked authors it is nearly binary: 181 have a non-white group at confidence 0.9 or more ("POC"), 613 have no non-white evidence at all, and the 9 in between (Saroyan, Nin, Hillerman, Hearn...) are left out. Jewish authors (110) are a group of their own; the rest are white, explicitly (119, mostly MLAIB "White Southern American" tags: an older, more-studied set) or presumably (392). Every ranked author has a Wikidata item and a Wikipedia article, so "presumed white" means no non-white evidence in a full article, not missing data. Black authors (103) and other authors of color (Latino 31, Asian American 27, Native American 17, MENA 5) differ in opposite directions, so `report_ethnicity.py` reports them apart.
- **Prompt runs that skip items:** an unplayed item's zero-prior rating is 1200, so `report_ethnicity.py` compares a prompt only on the items its run played, against the default prompt on the same items. The `university-course` run first left out the 75 authors (122 works) with the most MLAIB records; every judge has since played all 811 authors and 1,539 works under it.
- **The sample is MLAIB's top 5% by count,** so the results describe disagreement within that tier.
- **Form comes from MLAIB's genre tags** (`<co:genre>` in a record's workGroups: "novel", "poetry", "prose", "science fiction novel"...), which 72% of American-literature author records carry. `common.genre_class` maps each tag to fiction, poetry, drama, nonfiction prose ("prose" is MLAIB's term) or media (screen, comics, song) by its last word. An author's form profile is the share of their tagged records in each class, with a record split among the classes it names, so multi-form authors (Emerson: 87% prose, 13% poetry) get shares, not one label. Works use `Work.form` in the report; `build_dataset.py` also exports each work's tags (`genres`) and `common.work_form`'s classification for aggregate analyses: `form_group` (prose, poetry, drama, other: the class of the most cited tag that names a form), `form_mode` (fiction or nonfiction, for prose), `form_short` (short fiction), `form_life` (life writing), `form_graphic` (comics) and `form_popular` (popular genres). Of the 1,539 works: prose 1,297 (fiction 1,070, nonfiction 227), poetry 120, drama 114, other 8 (all film). VIAF and Wikidata occupations are a cross-check. MLAIB has almost no oral-literature tags for American literature, so oral works can't be tested.
- **Within-author comparisons** (author fixed effects over the 58 authors with ranked works in 2+ forms) compare, say, Baldwin's essays with his novels, which removes everything about the author.
