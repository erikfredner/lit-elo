#!/usr/bin/env python3
"""Infer authors' gender from VIAF, Wikidata, English Wikipedia and the MLAIB, with a confidence for each label.

data/authors.csv's gender column is VIAF's, else Wikidata's, so it covers only
the authors linked to VIAF (lookup_viaf.py). This script adds two sources and
scores every authors.csv row on female, male and nonbinary, plus transgender
(which combines with the others: a trans woman is female and transgender):

  viaf       the cluster's gender (male, female or unknown), from authors.csv
  wikidata   the item's sex or gender (P21) values, from authors.csv
  wikipedia  gendered categories of the person ("American women novelists",
             "20th-century American male poets", "Lesbian writers", "American
             transgender men"; topic categories such as "Violence against women"
             or "Lambda Literary Award for Lesbian Fiction winners" don't count),
             and the pronouns in the article's lead section
  mlaib      MLAIB indexers' "by <group>" tags on the author's own records
             ("novel by African American women novelists"; "by men writers" and
             "by transgender writers" are rarer), from the scan that
             lookup_ethnicity.py makes, and their absence

MLAIB indexers mark women, not men: "by ... women ..." tags are on ~20 times as
many records as "by ... men ...". So the absence of women tags is evidence too,
in proportion to how many of the author's records would carry one if she were a
woman. That depends on when the records were indexed: "by" tags start in 1981
and became common in 2008 (TAG_RATES). An author's exposure is the number of
women tags her records would carry at a typical woman's rate. Women's own rates
vary (some are tagged on most records, others rarely), so the number of tags k
on a woman's records is modeled as negative binomial, Poisson(λ·exposure) with
λ ~ Gamma(TAG_SHAPE, TAG_SHAPE); a man's k is Poisson(STRAY_RATE·exposure),
indexers' stray tags. The likelihood ratio between the two gives MLAIB's support
for female (k well above what strays explain) or male (no tags over a large
exposure: Faulkner's records would carry hundreds). Support for male from
missing tags is capped below the threshold (ABSENCE_CAP), like ancestry-only
evidence in lookup_ethnicity.py: the women indexers didn't tag are of a kind
(children's writers, regionalists), so letting it decide would bias comparisons
by gender. Uncapped, it is the male_by_absence column. It is ignored for authors
with transgender tags, who are tagged as such rather than as women. Men tags and
transgender tags are rare and reliable, and count like ethnicity tags (1 − 0.3^k).
So for the long tail of authors with no VIAF link, MLAIB tags give women (1,300
of them) far more often than men (100).

Each source's support for a label combines its pieces of evidence by noisy-OR,
capped per source; sources combine by noisy-OR as in lookup_ethnicity.py.
Female, male and nonbinary exclude each other, so conflicting support is then
discounted by Dempster's rule: conf(X) = s_X·Π(1 − s_Y) / Z over the other
labels Y, Z normalizing over the outcomes where at most one label's evidence is
right. conflict is 1 − Z (high when sources disagree). The confidences measure
the strength of the evidence and are not calibrated probabilities. Transgender
is scored on its own, without the normalization; a value that pairs it with a
gender ("trans woman", "Transgender women writers") counts for it only as far as
that gender holds up (Wikidata calls Joe Sacco a trans woman).

Outputs (data/ is gitignored):
  data/author_gender.csv           one row per authors.csv row (see FIELDS)
  data/author_gender_evidence.csv  one row per piece of evidence, for auditing
Reads data/mlaib_author_groups.csv (lookup_ethnicity.py's scan; --rescan
rescans) and the Wikipedia categories in data/.ethnicity_cache.json (fetching
what isn't there); caches lead-section pronoun counts in data/.gender_cache.json.

Independent of Django; joins to the DB on VIAF ID or heading. The first run
fetches lead sections for ~1,600 articles (20 per request, about seven minutes).

Usage:
    python scripts/lookup_gender.py               # fetch what isn't cached, score
    python scripts/lookup_gender.py --offline     # score from the scan and caches only
    python scripts/lookup_gender.py --calibrate   # print TAG_RATES etc. as measured on VIAF/Wikidata-gendered authors
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import lookup_ethnicity as ethnicity  # noqa: E402
from lookup_ethnicity import noisy_or, wiki_title  # noqa: E402

DATA = ethnicity.DATA
AUTHORS_CSV = ethnicity.AUTHORS_CSV
OUT_CSV = DATA / "author_gender.csv"
EVIDENCE_CSV = DATA / "author_gender_evidence.csv"
CACHE = DATA / ".gender_cache.json"

THRESHOLD = 0.5

FEMALE, MALE, NONBINARY, TRANS = "female", "male", "nonbinary", "transgender"
GENDERS = [FEMALE, MALE, NONBINARY]          # exclusive
LABELS = GENDERS + [TRANS]

# ── VIAF and Wikidata values ──────────────────────────────────────────────────

# authors.csv viaf_gender values and Wikidata P21 labels (as wikidata.py gives them) → labels
VALUES = {
    "female": {FEMALE}, "male": {MALE}, "trans woman": {FEMALE, TRANS}, "trans man": {MALE, TRANS},
    "transgender": {TRANS}, "transfeminine": {TRANS}, "transmasculine": {TRANS}, "non-binary": {NONBINARY},
    "genderqueer": {NONBINARY}, "genderfluid": {NONBINARY}, "agender": {NONBINARY},
    "unknown": set(), "intersex": set(),
}
VIAF_STRENGTH = 0.85
WIKIDATA_STRENGTH = 0.85

# ── Wikipedia categories ──────────────────────────────────────────────────────

# (regex, labels); tried in order, earlier matches consuming their text
_CATEGORY_WORDS = [
    (r"trans(?:gender)? wom[ae]n", {FEMALE, TRANS}),
    (r"trans(?:gender)? (?:men|man|male)", {MALE, TRANS}),
    (r"transgender|transsexual", {TRANS}),
    (r"non-?binary|genderqueer|genderfluid|agender", {NONBINARY}),
    (r"wom[ae]n|female|lesbians?|actresses|nuns|(?:business|sports|congress|police|news|chair|frontiers)women",
     {FEMALE}),
    (r"gay men|men|male|(?:business|sports|congress|police|news|chair|frontiers)men", {MALE}),
]
_CATEGORY_RX = [(re.compile(rf"(?<![\w-])(?:{rx})(?!'s|[\w-])", re.I), labels) for rx, labels in _CATEGORY_WORDS]
# categories about a subject, an institution or an award rather than a kind of person
_TOPIC_CATEGORY = re.compile(
    r"\bagainst\b|\bhistory\b|^History of|\bAwards?\b|\bPrize\b|winners$|alumni$|faculty$|^Members of|^Presidents of"
    r"|^Deans of|^Writers of|\b(?:for|of) [Ww]omen\b|\bOrganization\b|\bCongress of\b|\bSociety\b|\bLeague\b"
    r"|\bAssociation\b|\bgenital\b|\bCollege\b|\bUniversity\b|\bbasketball\b|\bsuffrage\b|in popular culture"
    r"|\bstudies\b|\bmovement\b|\bmagazines\b|\bjournals\b|\bperiodicals\b", re.I)
CATEGORY_STRENGTH = 0.8
WIKIPEDIA_CAP = 0.95     # categories and text are by the same editors: not independent


def category_labels(cat: str) -> set[str]:
    """the labels a Wikipedia category gives its members; empty if it isn't a gendered category of people"""
    if _TOPIC_CATEGORY.search(cat):
        return set()
    taken = [False] * len(cat)
    labels: set[str] = set()
    for rx, found in _CATEGORY_RX:
        for m in rx.finditer(cat):
            if not any(taken[m.start():m.end()]):
                taken[m.start():m.end()] = [True] * (m.end() - m.start())
                labels |= found
    return labels


# ── Wikipedia lead pronouns ───────────────────────────────────────────────────

PRONOUNS = {"he": r"he|him|his|himself", "she": r"she|her|hers|herself"}
_PRONOUN_RX = {k: re.compile(rf"\b(?:{rx})\b", re.I) for k, rx in PRONOUNS.items()}
# Strength of a lead whose dominant pronoun outnumbers the other by m: PRONOUN_MAX·(1 − 0.5^m), and none
# unless it has at least PRONOUN_PURITY of the gendered pronouns (leads mention spouses and parents).
PRONOUN_MAX = 0.9
PRONOUN_PURITY = 0.75


def count_pronouns(text: str) -> dict[str, int]:
    return {k: len(rx.findall(text)) for k, rx in _PRONOUN_RX.items()}


def pronoun_support(he: int, she: int) -> tuple[str, float] | None:
    """(label, strength) from a lead's pronoun counts; None if they don't settle one"""
    if he == she:
        return None
    label, top, other = (MALE, he, she) if he > she else (FEMALE, she, he)
    if top / (top + other) < PRONOUN_PURITY:
        return None
    return label, PRONOUN_MAX * (1 - 0.5 ** (top - other))


def fetch_leads(titles: list[str]) -> dict[str, dict[str, int]]:
    """{title: pronoun counts in its lead section}; {} for missing pages"""
    text: dict[str, str] = {t: "" for t in titles}
    params = {"prop": "extracts", "exintro": 1, "explaintext": 1, "exlimit": "max"}
    for title, page in ethnicity.wikipedia_pages(titles, params, batch=20):
        text[title] = text.get(title, "") + page.get("extract", "")
    return {t: ({**count_pronouns(x), "chars": len(x)} if x else {}) for t, x in text.items()}


# ── MLAIB tags ────────────────────────────────────────────────────────────────

FEMALE_TAG = re.compile(r"(?<![\w-])(?:wom[ae]n|lesbians?)(?![\w-])")
MALE_TAG = re.compile(r"(?<![\w-])men(?![\w-])")
TRANS_TAG = re.compile(r"(?<![\w-])transgender(?![\w-])")

# Share of a woman's records that carry a women tag, by the year directory they are filed under, as measured
# (--calibrate) on the 520 women VIAF or Wikidata gives a gender: none before 1981, when the "by" descriptors
# start; ~4% to 2007; ~16% from 2008; ~22% from 2020. Undated records ("0000", "1000") ~4%. Men's records
# carry women tags at ~1/4,000 of a woman's rate per record (3.5 stray tags in 183,000 records: Cormac
# McCarthy's "women novelists").
TAG_RATES = [(1981, 0.0), (2008, 0.043), (2020, 0.164), (10000, 0.222)]   # (before year, rate)
UNDATED_RATE = 0.043
UNDATED = {"0000", "1000"}
STRAY_RATE = 0.00025      # a man's women tags per unit of exposure
# Women's own tag rates vary: λ ~ Gamma(shape, shape), mean 1, fitted by maximum likelihood (--calibrate).
# With shape 2, a woman with exposure 2 has no tags with probability (2/4)² = 0.25 (observed 0.22 for
# exposure 1–4), with exposure 8, 0.04.
TAG_SHAPE = 2.0
MLAIB_MAX = 0.95
MLAIB_PER_TAG = 0.3       # men and transgender tags: 1 − 0.3^k, as in lookup_ethnicity
# Missing women tags can't make an author male alone. On the gendered authors they are right 90% of the time
# at strengths 0.5–0.8 and 99% above 0.9, but only because those authors are two-thirds men; the women they
# miss are of a kind (children's and young-adult writers, regionalists: Lois Lowry, S. E. Hinton, Bobbie Ann
# Mason, Ruth Suckow) whom indexers didn't tag, so the errors would bias any comparison by gender.
ABSENCE_KINDS = {"no-women-tags", "few-women-tags"}
ABSENCE_CAP = 0.45
SOURCE_CAPS = {"wikipedia": WIKIPEDIA_CAP, "mlaib": MLAIB_MAX}


def _period(year: str) -> int | None:
    """the TAG_RATES row of a year directory; None if undated"""
    if not year.isdigit() or year in UNDATED:
        return None
    return next(i for i, (before, _) in enumerate(TAG_RATES) if int(year) < before)


def tag_rate(year: str) -> float:
    """a woman's chance of a women tag on a record filed under `year`"""
    i = _period(year)
    return UNDATED_RATE if i is None else TAG_RATES[i][1]


def tag_likelihood_ratio(k: float, exposure: float, shape: float = TAG_SHAPE, stray: float = STRAY_RATE) -> float:
    """P(k women tags | female) / P(k | male) at an exposure; k may be fractional (shared records count half)"""
    exposure = max(exposure, 1e-3)
    log_female = (math.lgamma(k + shape) - math.lgamma(shape) + shape * math.log(shape / (shape + exposure))
                  + k * math.log(exposure / (shape + exposure)))
    log_male = k * math.log(stray * exposure) - stray * exposure
    return math.exp(max(-700.0, min(700.0, log_female - log_male)))


def mlaib_support(lr: float) -> tuple[str, float] | None:
    """(label, strength) from a likelihood ratio: a simple support of 1 − 1/LR for female, 1 − LR for male"""
    if lr > 1:
        return FEMALE, min(MLAIB_MAX, 1 - 1 / lr)
    if lr < 1:
        return MALE, min(MLAIB_MAX, 1 - lr)
    return None


def mlaib_counts(rows: list[tuple]) -> dict:
    """records, exposure and tagged records (shared ones counted half) from an author's load_scan(by_year=True) rows"""
    out = {"records": 0, "exposure": 0.0, FEMALE: 0.0, MALE: 0.0, TRANS: 0.0}
    for tags, shared, year, n in rows:
        weight = n / 2 if shared else n
        out["records"] += n
        out["exposure"] += n * tag_rate(year)
        for label, rx in ((FEMALE, FEMALE_TAG), (MALE, MALE_TAG), (TRANS, TRANS_TAG)):
            if any(rx.search(t) for t in tags):
                out[label] += weight
    return out


# ── scoring ───────────────────────────────────────────────────────────────────

def dempster(support: dict[str, float]) -> tuple[dict[str, float], float]:
    """({label: confidence}, conflict) for exclusive labels, each with a combined support"""
    doubt = {g: 1 - support.get(g, 0.0) for g in GENDERS}
    only = {g: support.get(g, 0.0) * math.prod(doubt[o] for o in GENDERS if o != g) for g in GENDERS}
    z = math.prod(doubt.values()) + sum(only.values())
    return {g: only[g] / z for g in GENDERS}, 1 - z


def score_author(viaf: str, wikidata: list[str], cats: list[str], lead: dict, mlaib: dict,
                 unmapped: Counter) -> tuple[dict[str, float], float, float, list[dict]]:
    """({label: confidence}, conflict, male_by_absence, evidence rows) for one author

    viaf is authors.csv's viaf_gender; wikidata its wikidata_gender values; cats
    the article's categories and lead its pronoun counts ({} without an
    article); mlaib is mlaib_counts(). male_by_absence is the MLAIB's support
    for male from missing women tags before ABSENCE_CAP (0 if none).
    """
    evidence = []          # (source, evidence, kind, label, value, strength, gender a transgender claim comes with)

    def claim(source, raw, kind, labels, value, strength):
        gender = next((g for g in GENDERS if g in labels), None)
        for label in sorted(labels):
            evidence.append((source, raw, kind, label, value, strength, gender if label == TRANS else None))

    for source, kind, values in (("viaf", "gender", [viaf] if viaf else []), ("wikidata", "P21", wikidata)):
        for value in values:
            labels = VALUES.get(value)
            if labels is None:
                unmapped[f"{source} {value}"] += 1
            claim(source, value, kind, labels or set(), "", VIAF_STRENGTH if source == "viaf" else WIKIDATA_STRENGTH)
    for cat in cats:
        claim("wikipedia", cat, "category", category_labels(cat), "", CATEGORY_STRENGTH)
    if lead and (found := pronoun_support(lead.get("he", 0), lead.get("she", 0))):
        label, strength = found
        claim("wikipedia", f"lead: he {lead['he']}, she {lead['she']}", "pronouns", {label},
              lead["he"] + lead["she"], strength)
    male_by_absence = 0.0
    if mlaib["records"]:
        k, exposure = mlaib[FEMALE], mlaib["exposure"]
        found = mlaib_support(tag_likelihood_ratio(k, exposure))
        # transgender writers are tagged as such, often instead of "women": their missing women tags say nothing
        if found and not (found[0] == MALE and mlaib[TRANS]):
            label, strength = found
            kind = "women-tags" if label == FEMALE else "few-women-tags" if k else "no-women-tags"
            if label == MALE:
                male_by_absence = strength
            claim("mlaib", f"{k:g} of {mlaib['records']} records, exposure {exposure:.2f}", kind, {label}, k,
                  strength)
        for label, kind in ((MALE, "men-tags"), (TRANS, "transgender-tags")):
            if mlaib[label]:
                claim("mlaib", f"{mlaib[label]:g} of {mlaib['records']} records", kind, {label}, mlaib[label],
                      MLAIB_MAX * (1 - MLAIB_PER_TAG ** mlaib[label]))

    def support(label, confidence=None):
        by_source: dict = defaultdict(list)
        for source, _, kind, lab, _, strength, gender in evidence:
            if lab == label:
                if kind in ABSENCE_KINDS:
                    strength = min(strength, ABSENCE_CAP)
                if gender and confidence:      # "trans woman" counts for transgender as far as female holds up
                    strength *= confidence[gender]
                by_source[source].append(strength)
        return noisy_or(min(SOURCE_CAPS.get(source, 1.0), noisy_or(v)) for source, v in by_source.items())

    confidence, conflict = dempster({g: support(g) for g in GENDERS})
    confidence[TRANS] = support(TRANS, confidence)
    rows = [dict(zip(EVIDENCE_FIELDS[2:], (src, raw, kind, label, value, round(st, 3))))
            for src, raw, kind, label, value, st, _ in evidence]
    return confidence, conflict, male_by_absence, rows


# ── calibration ───────────────────────────────────────────────────────────────

def calibrate(rows: list[dict], scan: dict) -> None:
    """print the MLAIB tag rates, the women's shape and the men's stray rate as measured on gendered authors"""
    def era(year):
        i = _period(year)
        return "undated" if i is None else f"{TAG_RATES[i - 1][0] if i else ''}–{TAG_RATES[i][0] - 1}"
    records: dict = defaultdict(Counter)
    tagged: dict = defaultdict(Counter)
    known = [(r["gender"], mlaib_rows) for r in rows
             if r["gender"] in (FEMALE, MALE) and (mlaib_rows := scan.get(r["heading"]))]
    for gender, mlaib_rows in known:
        for tags, shared, year, n in mlaib_rows:
            records[gender][era(year)] += n
            if any(FEMALE_TAG.search(t) for t in tags):
                tagged[gender][era(year)] += n / 2 if shared else n
    for gender in (FEMALE, MALE):
        print(f"{gender}: women-tag rate by period (records)")
        for e in sorted(records[gender]):
            print(f"  {e:8} {tagged[gender][e] / records[gender][e]:.4f}  ({records[gender][e]:,})")
    women = [(c[FEMALE], c["exposure"]) for g, r in known if g == FEMALE
             for c in [mlaib_counts(r)] if c["exposure"] > 0]
    men = [mlaib_counts(r) for g, r in known if g == MALE]

    def log_likelihood(shape):
        return sum(math.lgamma(k + shape) - math.lgamma(shape) + shape * math.log(shape / (shape + e))
                   + k * math.log(e / (shape + e)) for k, e in women)
    shape = max((x / 20 for x in range(2, 400)), key=log_likelihood)
    stray = sum(c[FEMALE] for c in men) / sum(c["exposure"] for c in men)
    print(f"TAG_SHAPE {shape:.2f} (now {TAG_SHAPE}) from {len(women)} women; "
          f"STRAY_RATE {stray:.5f} (now {STRAY_RATE}) from {len(men)} men")


# ── main ──────────────────────────────────────────────────────────────────────

EVIDENCE_FIELDS = ["author_id", "heading", "source", "evidence", "kind", "label", "value", "strength"]
FIELDS = ["author_id", "heading", "viaf_id", "wikidata_id", "authors_csv_gender", "gender", "agrees",
          "conf_female", "conf_male", "conf_nonbinary", "conflict", "conf_transgender", "male_by_absence", "sources",
          "mlaib_records", "mlaib_exposure", "wikipedia"]


def update_cache(rows: list[dict], offline: bool, refresh: bool) -> tuple[dict, dict]:
    """(categories by title, lead pronoun counts by title), fetching what isn't cached unless offline"""
    titles = sorted({wiki_title(r.get("wikipedia_url", "")) for r in rows} - {""})
    eth = json.loads(ethnicity.CACHE.read_text()) if ethnicity.CACHE.exists() else {}
    eth.setdefault("p172", {})
    eth.setdefault("categories", {})
    cache = json.loads(CACHE.read_text()) if CACHE.exists() and not refresh else {}
    cache.setdefault("leads", {})
    if not offline:
        missing = [t for t in titles if t not in eth["categories"]]
        if missing:
            print(f"Wikipedia: categories for {len(missing):,} articles", flush=True)
            eth["categories"].update(ethnicity.fetch_categories(missing))
            eth["fetched"] = date.today().isoformat()
            ethnicity.CACHE.write_text(json.dumps(eth, indent=1, ensure_ascii=False, sort_keys=True))
        missing = [t for t in titles if t not in cache["leads"]]
        if missing:
            print(f"Wikipedia: lead sections of {len(missing):,} articles", flush=True)
            cache["leads"].update(fetch_leads(missing))
            cache["fetched"] = date.today().isoformat()
            CACHE.write_text(json.dumps(cache, indent=1, ensure_ascii=False, sort_keys=True))
    return eth["categories"], cache["leads"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true", help="make no requests; score from the caches")
    parser.add_argument("--rescan", action="store_true", help=f"rescan the MLAIB ({ethnicity.SCAN_CSV.name})")
    parser.add_argument("--refresh", action="store_true", help="refetch Wikipedia lead sections")
    parser.add_argument("--calibrate", action="store_true", help="print the MLAIB tag model as measured; write nothing")
    parser.add_argument("--threshold", type=float, default=THRESHOLD,
                        help=f"confidence at which a gender is assigned (default {THRESHOLD})")
    args = parser.parse_args(argv)

    if args.rescan or not ethnicity.SCAN_CSV.exists():
        ethnicity.scan_mlaib()
    with AUTHORS_CSV.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    scan = ethnicity.load_scan(by_year=True)
    if args.calibrate:
        calibrate(rows, scan)
        return 0
    categories, leads = update_cache(rows, args.offline, args.refresh)

    unmapped: Counter = Counter()
    out_rows, evidence_rows = [], []
    for row in rows:
        heading = row["heading"]
        title = wiki_title(row.get("wikipedia_url", ""))
        mlaib = mlaib_counts(scan.get(heading, []))
        wikidata = [v.strip() for v in row.get("wikidata_gender", "").split(";") if v.strip()]
        confidence, conflict, male_by_absence, evidence = score_author(
            row.get("viaf_gender", ""), wikidata, categories.get(title, []) if title else [],
            leads.get(title, {}) if title else {}, mlaib, unmapped)
        best = max(GENDERS, key=lambda g: confidence[g])
        gender = best if confidence[best] >= args.threshold else ""
        current = row.get("gender", "")
        current_labels = VALUES.get(current, set()) & set(GENDERS)
        out_rows.append({
            "author_id": row["author_id"], "heading": heading, "viaf_id": row.get("viaf_id", ""),
            "wikidata_id": row.get("wikidata_id", ""), "authors_csv_gender": current, "gender": gender,
            "agrees": "" if not (gender and current_labels) else int(gender in current_labels),
            **{f"conf_{g}": f"{confidence[g]:.3f}" for g in LABELS}, "conflict": f"{conflict:.3f}",
            "male_by_absence": f"{male_by_absence:.3f}",
            "sources": ";".join(dict.fromkeys(e["source"] for e in evidence)),
            "mlaib_records": mlaib["records"], "mlaib_exposure": f"{mlaib['exposure']:.2f}",
            "wikipedia": int(bool(title)),
        })
        evidence_rows += [{"author_id": row["author_id"], "heading": heading, **e} for e in evidence]

    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(out_rows)
    with EVIDENCE_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=EVIDENCE_FIELDS)
        writer.writeheader()
        writer.writerows(evidence_rows)

    assigned = Counter(r["gender"] for r in out_rows)
    before = sum(1 for r in out_rows if VALUES.get(r["authors_csv_gender"], set()) & set(GENDERS))
    new = sum(1 for r in out_rows if r["gender"] and not VALUES.get(r["authors_csv_gender"], set()) & set(GENDERS))
    disagree = sum(1 for r in out_rows if r["agrees"] == 0)
    trans = sum(1 for r in out_rows if float(r["conf_transgender"]) >= args.threshold)
    print(f"{len(out_rows):,} authors → {OUT_CSV.name}; {len(evidence_rows):,} pieces of evidence → "
          f"{EVIDENCE_CSV.name}")
    print(f"  gender (confidence ≥ {args.threshold:.2f}): " + ", ".join(
        f"{g} {assigned[g]:,}" for g in GENDERS) + f", none {assigned['']:,}; transgender {trans}")
    print(f"  {before:,} had a gender in {AUTHORS_CSV.name}; {new:,} new; {disagree} disagree with it")
    if unmapped:
        print("  values not mapped: " + ", ".join(f"{k} ({n})" for k, n in unmapped.most_common()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
