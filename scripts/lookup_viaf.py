"""Look up VIAF clusters, and the author metadata they carry, for data/authors.csv.

Authors are keyed by their MLAIB heading ("Melville, Herman(1819-1891)", the
heading column that build_author_work_mapping.py writes), so namesakes with
different dates get separate lookups. Each is resolved in this order, recorded
in the viaf_method column:

1. manual: MANUAL_VIAF_IDS, for headings the rules below get wrong
2. mlaib: a VIAF ID the MLAIB gives in its ISNI field ("VIAFID:41027358")
3. isni: the VIAF cluster that the author's MLAIB ISNI belongs to
4. autosuggest: the best VIAF AutoSuggest match for the author's name, scored
   on the birth/death/floruit years parsed from the heading

("legacy" marks IDs kept from the earlier lookup, which was keyed by name, and
"wikidata" a cluster taken from Wikidata in place of a thin one; see below.)

The script then fetches each matched cluster's record, ten per request through
VIAF's SRU search, and keeps its metadata: gender, nationality, language,
fields of activity, occupations, dates, Wikidata ID and English Wikipedia URL.
Each cluster is checked against its heading (viaf_check): "dates" if the
cluster's lifespan rules out the heading's dates, "name" if none of its main
headings resembles the heading's name (often a pseudonym or a married name),
"missing" if VIAF has deleted it, otherwise "ok". An autosuggest or legacy
match whose dates conflict is dropped and looked up again, skipping that
cluster. An ISNI match that fails either check is tried again through
AutoSuggest, since the MLAIB's ISNIs sometimes belong to someone else (Louisa
May Alcott's is her father's), and kept if AutoSuggest finds nothing
acceptable. Every check other than "ok" is listed in data/viaf_review.csv;
correct a wrong match in MANUAL_VIAF_IDS. A merged cluster's record carries
its new ID, which is what authors.csv gets.

Last, each cluster's Wikidata item (VIAF's link to it, or else the item that
lists the cluster's VIAF ID) gives the wikidata_gender and wikipedia_url (the
English article) columns. gender is VIAF's when VIAF says male or female and
Wikidata's otherwise (VIAF has "unknown" for Toni Morrison and Edith Wharton);
where the two disagree, VIAF's stands and the pair is listed in
viaf_review.csv. A cluster no Wikidata item links to is often a thin duplicate
(Hunter S. Thompson's has two sources and the wrong birth year), so the author
is searched for in Wikidata by name, accepting an item that shares a birth or
death year with the heading; if that item lists a VIAF cluster that fits the
heading and has more sources, the match moves to it (method "wikidata").

Three JSON caches make the script resumable and keep it from repeating requests:
data/.viaf_cache.json (heading -> match), data/.viaf_records.json (VIAF ID ->
metadata) and data/.wikidata_cache.json (Wikidata items, and searches). Authors already in the cache, matched or not, are skipped, except
AutoSuggest matches that the current rules reject. Delete an entry to look it
up again.

--seed imports matches from a heading-keyed table such as the
subject_author_viaf.csv that the MLAIB project's viaf.py writes (columns
subjectAuthor, viaf_id, viaf_method, viaf_term). Seeded matches replace legacy
ones and fill headings not yet cached; nothing else is overwritten.

VIAF allows about 1,000 requests a day. When it refuses one (HTTP 429), the
script stops, writes what it has, and says when the quota resets; rerun it then
to continue. Authors are looked up most-studied first.

Usage:
    python scripts/lookup_viaf.py                   # authors with >= 20 records
    python scripts/lookup_viaf.py --min-count 0     # everyone
    python scripts/lookup_viaf.py --limit 10        # at most 10 new ID lookups
    python scripts/lookup_viaf.py --offline         # no requests: rewrite authors.csv from the caches
    python scripts/lookup_viaf.py --limit 0         # no new ID lookups: only records and Wikidata
    python scripts/lookup_viaf.py --seed subject_author_viaf.csv
"""

from __future__ import annotations

import argparse
import collections
import csv
import http.client
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path

import wikidata as W  # scripts/wikidata.py

# ── Configuration ──────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent.parent / "data"
AUTHORS_CSV = DATA_DIR / "authors.csv"
CACHE_FILE = DATA_DIR / ".viaf_cache.json"
RECORDS_FILE = DATA_DIR / ".viaf_records.json"
WIKIDATA_FILE = DATA_DIR / ".wikidata_cache.json"
REVIEW_CSV = DATA_DIR / "viaf_review.csv"

VIAF_AUTOSUGGEST = "https://viaf.org/viaf/AutoSuggest"
VIAF_SOURCE_ID = "https://viaf.org/viaf/sourceID/"
VIAF_SEARCH = "https://viaf.org/viaf/search"
VIAF_CLUSTER = "https://viaf.org/viaf/"
# Cloudflare on viaf.org blocks Python's default User-Agent; a browser UA is required.
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
SEARCH_DELAY = 1.0
TIMEOUT = 60  # an SRU page of ten full records runs to a few megabytes
MAX_RETRIES = 3
SRU_BATCH = 10  # VIAF's SRU search returns at most ten records per request
YEAR_TOLERANCE = 5  # years a heading's birth or death may differ from VIAF's
FLORUIT_TOLERANCE = 20  # years a floruit may fall outside a VIAF lifespan
MAX_LIFESPAN = 100  # years a floruit may precede a VIAF death year, or follow a birth year

# Headings whose AutoSuggest match is wrong in ways the date and name checks cannot
# catch, or that they reject without finding the right person; IDs from Wikidata (P214).
# The first block comes from the MLAIB project's viaf.py.
MANUAL_VIAF_IDS = {
    "McCarthy, Mary(1912-1989)": "94457792",  # AutoSuggest's term fits, but its cluster is an Irish writer (1951-2013)
    "Davy, Sir Humphry(1778-1829)": "29630108",  # not Sir Humphry Davy Rolleston
    "Riis, Jacob(1849-1914)": "56682145",  # not Jacob Riis-Olsen
    "Terry, Ellen(1848-1928)": "47558240",  # not the Ellen Terry born in 1928
    "Wilkins, George(fl. 1605-1608)": "41932422",  # the dramatist, not the Archdeacon of Nottingham
    # right, but undated terms with descriptors ("Younghill Kang Korean writer") that the name check rejects
    "Brigid, Saint(ca. 460-ca. 528)": "14737102",
    "Isidoro de Sevilla(ca. 560-636)": "803890",
    "Kang, Younghill(1903-1972)": "1257556",
    "Lin Yutang(1895-1976)": "66481926",
    # AutoSuggest found no acceptable match; IDs are the VIAF clusters of the Wikidata items (sourceID WKP|Q...)
    "Aesop(fl. 570 B.C.)": "64013451",  # Q43423
    "Hesiod(fl. ca. 800 B.C.)": "122220717",  # Q44233
    "Kemp, William(fl. 1600)": "26090066",  # Q2028014, the clown
    "Lucan(39 A.D.-65 A.D.)": "100902938",  # Q188646
    "Lucretius(b. ca. 95 B.C.)": "106388020",  # Q47154
    "Martialis(40-103)": "8099277",  # Q2098
    "Paul, Saint(d. ca. 64 A.D.)": "100178828",  # Q9200
    "Peter, Saint(ca. 10-65)": "13581141",  # Q33923
    "Pindar(522-422 B.C.)": "100181310",  # Q134929
    "Plautus(254?-184 B.C.)": "66462281",  # Q47160
    "Tacitus(b. 55 A.D.)": "100226923",  # Q2161
    # wrong AutoSuggest matches found by cross-checking against Wikidata; clusters of the Wikidata items, as above
    "Aldred": "71341310",  # Q4713982, the Lindisfarne scribe, not Cyril Aldred (1914-1991)
    "Craft, William(fl. 1860-1875)": "8288084",  # Q18534974, not the composer William Kraft
    "George IV, King of England(1762-1830)": "265481029",  # Q130586, not George V
    "Hirai Masao(1911-2005)": "108219489",  # Q11482022, the translator, not the linguist (1908-1996)
    "Montgomerie, Alexander(1556?-1610?)": "100225543",  # Q4302000, the poet; VIAF's dates are 11 years off the MLAIB's
    "Orosius(fl. ca. 380-420)": "2479624",  # Q311456, not Orosius de Oxio (d. 1456)
    # American authors (this project)
    "Hammon, Jupiter(ca. 1720-ca. 1800)": "282866820",  # Q937369; VIAF has 1711-ca. 1800, too far from the MLAIB's ca. 1720
    "Smith, David(1942- )": "109598949",  # the poet Dave Smith, not the Indologist David Smith (1944-) AutoSuggest prefers
    "Blume, Judy Kitchens(1938- )": "111750191",  # Q441214; AutoSuggest's term is undated and lacks her maiden name
    # Q3376165, the LC cluster, with the 1825-1900 dates scholarship has since established (VIAF also has a thin
    # 1808-1870 duplicate, 28123467, without LC or Wikidata)
    "Wilson, Mrs. Harriet E.(1808-ca. 1870)": "287241427",
}

SUFFIXES = {"jr", "jr.", "sr", "sr.", "ii", "iii", "iv"}
HONORIFICS = {"mr", "mrs", "miss", "ms", "dr", "rev", "sir", "lady", "lord"}
GENDERS = {"a": "female", "b": "male", "u": "unknown"}  # VIAF's fixed-field codes

# Columns this script adds to authors.csv (after build_author_work_mapping.py's own)
OUTPUT_FIELDS = [
    "viaf_id", "viaf_method", "viaf_check", "gender", "viaf_gender", "wikidata_gender",
    "nationality", "language", "fields_of_activity", "occupations", "wikidata_id", "wikipedia_url",
]
REVIEW_FIELDS = ["heading", "mlaib_record_count", "viaf_id", "viaf_method", "issue", "detail"]


class LookupFailed(Exception):
    """a VIAF request failed even after retries; the author should not be cached"""


class RateLimited(Exception):
    """VIAF refused a request because the request quota is used up"""

    def __init__(self, retry_after=None):
        self.retry_after = int(retry_after) if str(retry_after or "").isdigit() else None
        super().__init__(f"retry after {self.retry_after}s" if self.retry_after else "rate limited")


# ── Headings ──────────────────────────────────────────────────────────────────

_HEADING_YEAR = r"(\d{1,4})\s*(B\.\s*C\.?|A\.\s*D\.?)?"


def _signed(year, era, bc=False):
    """'384', 'B.C.' -> '-384'; an unmarked year is B.C. only if bc is true"""
    if not year:
        return ""
    return str(-int(year)) if (era.startswith("B") if era else bc) else year


def parse_dates(dates):
    """returns (birth, death, active years) from the parenthesized part of a heading

    Years are strings; B.C. years are negative ("384-322 B.C." -> "-384", "-322").
    Approximations (ca., ?, 1340/5) are reduced to their first year. Centuries
    ("fl. 13th C.") are dropped because VIAF terms would not match them year for year.
    """
    if re.search(r"\d(?:st|nd|rd|th)\s+C\b", dates):
        return "", "", ()
    s = re.sub(r"\bca\.\s*|\?", "", dates)
    s = re.sub(r"(\d{1,4})/\d+", r"\1", s).strip()
    if m := re.fullmatch(rf"fl\.\s*{_HEADING_YEAR}(?:\s*-\s*{_HEADING_YEAR})?", s):
        y1, e1, y2, e2 = m.groups()
        return "", "", tuple(y for y in (_signed(y1, e1, bool(e2 and e2.startswith("B"))), _signed(y2, e2)) if y)
    if m := re.fullmatch(rf"b\.\s*{_HEADING_YEAR}", s):
        return _signed(*m.groups()), "", ()
    if m := re.fullmatch(rf"d\.\s*{_HEADING_YEAR}", s):
        return "", _signed(*m.groups()), ()
    if m := re.fullmatch(rf"{_HEADING_YEAR}\s*-\s*(?:{_HEADING_YEAR})?", s):
        y1, e1, y2, e2 = m.groups()
        return _signed(y1, e1, bool(e2 and e2.startswith("B"))), _signed(y2, e2), ()
    return "", "", ()


def invert_name(name):
    """'James, Henry, Jr.' -> 'Henry James Jr.'; names with more commas are left alone"""
    parts = [p.strip() for p in name.split(",")]
    suffix = []
    if len(parts) > 2 and parts[-1].lower() in SUFFIXES:
        suffix = [parts.pop()]
    if len(parts) == 2 and all(parts):
        return " ".join([parts[1], parts[0], *suffix])
    return name


def parse_heading(heading):
    """returns (name in natural order, birth, death, active years) for an MLAIB heading"""
    m = re.fullmatch(r"(.*?)\s*\(([^()]*)\)\s*", heading)
    if not m:
        return invert_name(heading.strip()), "", "", ()
    return (invert_name(m.group(1)), *parse_dates(m.group(2)))


def parse_identifiers(field):
    """(ISNIs, VIAF IDs) from an authors.csv isni field ('0000000121287491 | VIAFID:41027358')"""
    tokens = [t.strip() for t in (field or "").split("|") if t.strip()]
    viaf_ids = [t.split(":", 1)[1] for t in tokens if t.upper().startswith("VIAFID:")]
    return [t for t in tokens if not t.upper().startswith("VIAFID:")], viaf_ids


# ── Matching ──────────────────────────────────────────────────────────────────

def name_tokens(name):
    """lowercase ASCII tokens for name similarity, without digits, suffixes and honorifics

    Honorifics ('Mrs. Harriet E. Wilson') are dropped so that an undated VIAF
    term can still equal the name; viaf.py keeps them.
    """
    nfd = unicodedata.normalize("NFD", name)
    ascii_only = nfd.encode("ascii", "ignore").decode()
    tokens = set(re.findall(r"\w+", ascii_only.lower()))
    return {t for t in tokens if len(t) > 1 and not t.isdigit() and t not in SUFFIXES | HONORIFICS}


def name_similarity(a, b):
    """word-level Jaccard similarity between two name strings"""
    ta = name_tokens(a)
    tb = name_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


_BC = r"B\.?\s?C\b\.?(?:E\b\.?)?|v\.\s?Chr\b\.?|av\.\s?J\.?-C\.?|a\.\s?C\.|f\.\s?Kr\b\.?"
_AD = r"A\.?\s?D\b\.?|n\.\s?Chr\b\.?|apr\.\s?J\.?-C\.?|d\.\s?C\."
# 3- and 4-digit numbers, or shorter ones marked B.C. or A.D.; not "18.." or "13.."
_TERM_YEAR = re.compile(rf"(?<!\d)(\d{{3,4}}|\d{{1,2}}(?=\??\s*(?:{_BC}|{_AD})))(?!\d|\.\.)\??\s*({_BC}|{_AD})?")


def term_dates(term):
    """returns (years, birth, death) for a VIAF term such as 'Ovid, 43 B.C.-17 A.D.'

    years lists every year in the term; birth and death are ints or None. B.C.
    years are negative: those marked B.C., unmarked years before one marked
    B.C. ('448-380 B.C.'), and descending ranges with no era ('v445-v385').
    """
    matches = list(_TERM_YEAR.finditer(term))
    years = []
    for i, m in enumerate(matches):
        era = m.group(2) or next((n.group(2) for n in matches[i + 1:] if n.group(2)), "")
        years.append(-int(m.group(1)) if re.match(_BC, era) else int(m.group(1)))
    for i, m in enumerate(matches):
        before, after = term[: m.start()], term[m.end():]
        if re.match(r"[?.]?\s*-", after):
            nxt = matches[i + 1] if i + 1 < len(matches) else None
            if not (nxt and re.fullmatch(r"[?.]?\s*-\D{0,14}", term[m.end(): nxt.start()])):
                return years, years[i], None
            if years[i] > years[i + 1] > 0 and not any(n.group(2) for n in matches):
                years = [-y for y in years]
            return years, years[i], years[i + 1]
        if re.search(r"(?<!\w)-\s*\D{0,3}$", before) or re.search(r"\bd\.\s*$", before):
            return years, None, years[i]
        if re.search(r"\bb\.\s*$", before):
            return years, years[i], None
    return years, None, None


def score_candidate(candidate, name, birth, death, active=()):
    """-1 for non-personal names; otherwise higher is better

    Each matching birth or death year, or any matching floruit year, counts
    2 points; name similarity (0-1) breaks ties.
    """
    if candidate.get("nametype") != "personal":
        return -1.0
    term = candidate.get("term", "")
    years = term_dates(term)[0]
    date_score = 0.0
    if birth and int(birth) in years:
        date_score += 1.0
    if death and int(death) in years:
        date_score += 1.0
    if any(int(y) in years for y in active):
        date_score += 1.0
    return date_score * 2 + name_similarity(name, term)


_HONORIFIC_WORD = re.compile(r"\b(?:" + "|".join(HONORIFICS) + r")\b\.?\s*", re.IGNORECASE)


def _viaf_query(name):
    """strip trailing suffixes ('Jr.') and honorifics ('Mrs.', 'Dr.'), for which AutoSuggest returns nothing

    name_tokens() already ignores these tokens, so similarity is unaffected.
    """
    name = _HONORIFIC_WORD.sub("", name)
    return re.sub(r"[\s,]+\b(jr\.?|sr\.?|ii|iii|iv|v)\b\.?\s*$", "", name, flags=re.IGNORECASE).strip()


def dates_conflict(birth, death, active, term):
    """whether a VIAF term's years rule it out as the author of a heading's dates

    The term conflicts if the heading has birth/death years, the term shares none
    of them, and any of them is more than YEAR_TOLERANCE from all the term's years
    (a namesake: 'Hirai Masao, 1908-1996' for 1911-2005); if the two lifespans
    do not overlap ('Ellen Terry 1928-' for 1848-1928); or if a floruit year
    falls more than FLORUIT_TOLERANCE outside the term's lifespan, more than
    MAX_LIFESPAN from its only birth or death year, or away from all of its
    years when it has neither.
    """
    years, term_birth, term_death = term_dates(term)
    if not years:
        return False
    lifespan = [int(y) for y in (birth, death) if y]
    if lifespan and not set(lifespan) & set(years) and not all(
        any(abs(y - t) <= YEAR_TOLERANCE for t in years) for y in lifespan
    ):
        return True
    if term_birth is not None and death and term_birth >= int(death):
        return True
    if term_death is not None and birth and term_death <= int(birth):
        return True
    for y in map(int, active):
        if term_birth is None and term_death is None:
            if not any(abs(y - t) <= FLORUIT_TOLERANCE for t in years):
                return True
        elif (term_birth is not None and y < term_birth - FLORUIT_TOLERANCE) or (
            term_death is not None and y > term_death + FLORUIT_TOLERANCE
        ):
            return True
        elif (term_death is None and y > term_birth + MAX_LIFESPAN) or (
            term_birth is None and y < term_death - MAX_LIFESPAN
        ):
            return True
    return False


def _numerals(name):
    """regnal numbers in a name ('George IV' -> {'IV'}), which name_tokens() ignores"""
    return set(re.findall(r"\b[IVX]+\b", name))


def acceptable(name, birth, death, active, term):
    """whether a VIAF term can name the author of a parsed heading

    A term is rejected if its dates conflict with the heading's, or if its name is
    too dissimilar. A term without years must have exactly the heading's name
    tokens and regnal numbers, since nothing else rules out 'Humphry Davy
    Rolleston' for 'Humphry Davy' or 'King of England George V' for George IV.
    A low similarity is tolerated when the term contains every token of the name
    and shares a year with it, as for 'Bede' -> 'Bede, the Venerable, Saint, 673-735'.
    """
    years = term_dates(term)[0]
    tokens = name_tokens(name)
    if not years:
        return bool(tokens) and tokens == name_tokens(term) and _numerals(name) == _numerals(term)
    if dates_conflict(birth, death, active, term):
        return False
    known = {int(y) for y in (birth, death, *active) if y}
    contained = bool(tokens) and tokens <= name_tokens(term) and bool(known & set(years))
    return name_similarity(name, term) >= 0.3 or contained


def short_query(heading):
    """'Wilson, Mrs. Harriet E.(1808-ca. 1870)' -> 'Harriet Wilson', or '' if no shorter form exists

    AutoSuggest finds nothing for many full MLAIB forms (with honorifics, middle
    or maiden names: 'Judy Kitchens Blume'), so a heading that gets no match is
    queried again as its first given name and surname. The match is still
    checked against the full name.
    """
    name = re.sub(r"\s*\([^()]*\)\s*$", "", heading)
    if "," not in name:
        return ""
    surname, given = (p.strip() for p in name.split(",", 1))
    words = [w for w in re.split(r"[\s,]+", given) if w and w.lower().rstrip(".") not in HONORIFICS | SUFFIXES]
    if not words:
        return ""
    short = f"{words[0]} {surname}"
    return short if short.lower() != _viaf_query(invert_name(name)).lower() else ""


def dated_query(heading):
    """'Hamilton, Dr. Alexander(1712-1756)' -> 'Hamilton, Alexander, 1712-1756', or '' without A.D. dates

    The last query for a heading that gets no match: with its dates in LC's
    form, AutoSuggest can rank a little-known author above a famous namesake
    who crowds them out of the name's results.
    """
    _, birth, death, _ = parse_heading(heading)
    if not (birth or death) or any(y.startswith("-") for y in (birth, death)):
        return ""
    name = _HONORIFIC_WORD.sub("", re.sub(r"\s*\([^()]*\)\s*$", "", heading)).strip(" ,")
    return f"{name}, {birth}-{death}"


def find_viaf_id(name, birth, death, active=(), exclude=(), fallbacks=()):
    """returns (VIAF ID, matched term) for the best acceptable AutoSuggest match, or ('', '')

    Clusters in exclude (ones already rejected for this heading) are skipped.
    If the name's query finds no acceptable match, each fallback query is tried in turn.
    """
    queries = [_viaf_query(name), *fallbacks]
    for query in (q for i, q in enumerate(queries) if q and q.lower() not in {p.lower() for p in queries[:i]}):
        personal = [
            r for r in viaf_autosuggest(query)
            if r.get("nametype") == "personal" and str(r.get("viafid", "")) not in exclude
        ]
        personal.sort(key=lambda r: score_candidate(r, name, birth, death, active), reverse=True)
        for candidate in personal:
            term = candidate.get("term", "")
            if acceptable(name, birth, death, active, term):
                return str(candidate.get("viafid", "")), term
    return "", ""


# ── HTTP ──────────────────────────────────────────────────────────────────────

_last_request = 0.0
requests_made = 0
quota_remaining = None  # VIAF's x-ratelimit-remaining-day header on the last response


def _get_json(url):
    """GET url as JSON, at most one request per SEARCH_DELAY seconds

    Returns None for a 404; raises RateLimited at once for a 429, since VIAF's
    quota is daily and retrying only wastes time; raises LookupFailed once
    retries are exhausted.
    """
    global _last_request, requests_made, quota_remaining
    for attempt in range(1, MAX_RETRIES + 1):
        wait = SEARCH_DELAY - (time.monotonic() - _last_request)
        if wait > 0:
            time.sleep(wait)
        requests_made += 1
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                quota_remaining = resp.headers.get("x-ratelimit-remaining-day", quota_remaining)
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            if exc.code == 429:
                raise RateLimited(exc.headers.get("Retry-After")) from exc
            error = exc
        # OSError covers URLError, timeouts, and connections reset mid-response
        except (OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
            error = exc
        finally:
            _last_request = time.monotonic()
        if attempt < MAX_RETRIES:
            print(f"\n  Attempt {attempt} failed ({error}); retrying in {2 ** attempt}s …")
            time.sleep(2 ** attempt)
    raise LookupFailed(f"{url}: {error}")


def viaf_autosuggest(query):
    """VIAF AutoSuggest results for a query"""
    data = _get_json(f"{VIAF_AUTOSUGGEST}?{urllib.parse.urlencode({'query': query})}")
    return (data or {}).get("result") or []


def _strip_ns(obj):
    """drop the namespace prefixes VIAF puts on JSON keys, which vary by endpoint ('ns1:', 'ns2:')"""
    if isinstance(obj, dict):
        return {re.sub(r"^ns\d+:", "", k): _strip_ns(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_strip_ns(v) for v in obj]
    return obj


def _as_list(value):
    """VIAF's JSON gives one item as a bare value and several as a list"""
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _cluster(data):
    """the VIAFCluster object in a VIAF response, or None"""
    data = _strip_ns(data or {})
    return data.get("VIAFCluster") if isinstance(data.get("VIAFCluster"), dict) else None


def viaf_from_isni(isni):
    """the cluster containing an ISNI, as (VIAF ID, record), or ('', None) if VIAF does not know it

    The sourceID endpoint returns the whole cluster, so no second request is
    needed for its metadata.
    """
    cluster = _cluster(_get_json(f"{VIAF_SOURCE_ID}ISNI%7C{isni}"))
    if not cluster or not cluster.get("viafID"):
        return "", None
    return str(cluster["viafID"]), extract_record(cluster)


def fetch_records(viaf_ids):
    """{requested VIAF ID: record} for up to SRU_BATCH IDs

    One SRU search fetches them all. IDs it does not return (clusters merged
    into another, or deleted) are fetched one at a time: VIAF redirects a merged
    ID to its new cluster, whose ID the record carries. A deleted cluster gets
    {"missing": True}.
    """
    query = 'local.viafID any "' + " ".join(viaf_ids) + '"'
    params = {"query": query, "maximumRecords": SRU_BATCH, "httpAccept": "application/json"}
    data = _get_json(f"{VIAF_SEARCH}?{urllib.parse.urlencode(params)}") or {}
    response = data.get("searchRetrieveResponse") or {}
    found = {}
    for rec in _as_list((response.get("records") or {}).get("record")):
        cluster = _cluster(rec.get("recordData"))
        if cluster and cluster.get("viafID"):
            found[str(cluster["viafID"])] = extract_record(cluster)
    for viaf_id in viaf_ids:
        if viaf_id not in found:
            data = _strip_ns(_get_json(f"{VIAF_CLUSTER}{viaf_id}") or {})
            # {"abandoned_viaf_record": {"redirect": {"viafID": 94457792, "directto": 105465037}}}
            redirect = (data.get("abandoned_viaf_record") or {}).get("redirect") or {}
            if target := redirect.get("directto"):
                data = _strip_ns(_get_json(f"{VIAF_CLUSTER}{target}") or {})
            cluster = data.get("VIAFCluster")
            found[viaf_id] = extract_record(cluster) if isinstance(cluster, dict) else {"missing": True}
    return {viaf_id: found[viaf_id] for viaf_id in viaf_ids}


def resolve(row, exclude=(), use_isni=True):
    """returns (cache entry {viaf_id, method, term}, record or None) for a row of authors.csv

    Clusters in exclude are skipped; use_isni=False goes straight to AutoSuggest
    (for an ISNI match already rejected).
    """
    heading = row["heading"]
    if viaf_id := MANUAL_VIAF_IDS.get(heading):
        return {"viaf_id": viaf_id, "method": "manual", "term": ""}, None
    isnis, mlaib_ids = parse_identifiers(row.get("isni"))
    if mlaib_ids:
        return {"viaf_id": mlaib_ids[0], "method": "mlaib", "term": ""}, None
    if isnis and use_isni:
        viaf_id, record = viaf_from_isni(isnis[0])
        if viaf_id and viaf_id not in exclude:
            return {"viaf_id": viaf_id, "method": "isni", "term": ""}, record
    fallbacks = (short_query(heading), dated_query(heading))
    viaf_id, term = find_viaf_id(*parse_heading(heading), exclude=exclude, fallbacks=fallbacks)
    return {"viaf_id": viaf_id, "method": "autosuggest" if viaf_id else "", "term": term}, None


# ── Cluster records ───────────────────────────────────────────────────────────

def _values(cluster, field):
    """[[text, [source codes]], …] for a multi-source field such as occupation"""
    out = []
    for item in _as_list((cluster.get(field) or {}).get("data")):
        text = str(item.get("text", "")).strip()
        if text:
            out.append([text, [str(s) for s in _as_list((item.get("sources") or {}).get("s"))]])
    return out


def extract_record(cluster):
    """the metadata kept from a VIAF cluster (the full record runs to hundreds of KB)"""
    sources = [str(s.get("content", "")) for s in _as_list((cluster.get("sources") or {}).get("source"))]
    headings = sorted(_values(cluster, "mainHeadings"), key=lambda v: -len(v[1]))
    wikipedia = [
        str(x.get("content", "")) for x in _as_list((cluster.get("xLinks") or {}).get("xLink"))
        if isinstance(x, dict) and x.get("type") == "Wikipedia" and "://en.wikipedia.org/" in str(x.get("content", ""))
    ]
    return {
        "viaf_id": str(cluster.get("viafID", "")),
        "name_type": cluster.get("nameType", ""),
        "headings": [h for h, _ in headings[:8]],
        "birth": str(cluster.get("birthDate", "")),
        "death": str(cluster.get("deathDate", "")),
        "date_type": cluster.get("dateType", ""),
        "gender": GENDERS.get((cluster.get("fixed") or {}).get("gender", ""), ""),
        "nationality": _values(cluster, "nationalityOfEntity"),
        "language": _values(cluster, "languageOfEntity"),
        "fields_of_activity": _values(cluster, "fieldOfActivity"),
        "occupations": _values(cluster, "occupation"),
        "wikidata_id": next((s.split("|", 1)[1] for s in sources if s.startswith("WKP|")), ""),
        "wikipedia_url": next((u for u in wikipedia if u.startswith("https://")), wikipedia[0] if wikipedia else ""),
        "sources": sorted({s.split("|", 1)[0] for s in sources if s}),
        "fetched": date.today().isoformat(),
    }


def _record_year(value):
    """1897 from '1897-09-25', -384 from '-0384'; None for VIAF's '0' (unknown)"""
    m = re.match(r"(-?)0*(\d{1,4})\b", value or "")
    if not m or m.group(2) == "0":
        return None
    return -int(m.group(2)) if m.group(1) else int(m.group(2))


def _lifespan_term(birth, death):
    """a term in VIAF's style for a cluster's years, for term_dates() and dates_conflict()"""
    fmt = lambda y: f"{-y} B.C." if y < 0 else str(y)  # noqa: E731
    if birth is not None and death is not None:
        return f"{fmt(birth)}-{fmt(death)}"
    if birth is not None:
        return f"{fmt(birth)}-"
    return f"-{fmt(death)}" if death is not None else ""


def check_cluster(heading, record):
    """'dates', 'name' or 'ok': whether a cluster's record fits an MLAIB heading

    'dates' when the cluster's lived dates conflict with the heading's (by
    dates_conflict); 'name' when none of its main headings resembles the
    heading's name, which is often a pseudonym or a married name rather than
    a wrong match.
    """
    name, birth, death, active = parse_heading(heading)
    if record.get("date_type") in ("", "lived"):
        term = _lifespan_term(_record_year(record.get("birth")), _record_year(record.get("death")))
        if term and dates_conflict(birth, death, active, term):
            return "dates"
    tokens = name_tokens(name)
    for h in record.get("headings", []):
        if name_similarity(name, h) >= 0.3 or (tokens and tokens <= name_tokens(h)):
            return "ok"
    return "name"


# Sources of English terms for the occupation and field-of-activity columns. The
# Library of Congress and the National Library of Israel (which uses LC's
# vocabulary) are preferred; Getty ULAN and RILM, whose terms are singular
# ("novelist"), are used only for clusters without LC terms.
LC_SOURCES = {"LC", "J9U"}
OTHER_ENGLISH_SOURCES = {"JPG", "NYNYRILM"}
# Country names and MARC codes that VIAF's sources give instead of ISO 3166 codes
COUNTRY_ALIASES = {"usa": "US", "xxu": "US", "uk": "GB", "xxk": "GB", "enk": "GB"}
# ISO 639-2 terminology codes, mapped to the bibliographic codes LC uses
LANGUAGE_ALIASES = {
    "deu": "ger", "fra": "fre", "zho": "chi", "ces": "cze", "nld": "dut", "ell": "gre",
    "fas": "per", "hye": "arm", "kat": "geo", "ron": "rum", "slk": "slo", "sqi": "alb",
    "cym": "wel", "eus": "baq", "isl": "ice", "mkd": "mac", "msa": "may", "mya": "bur", "bod": "tib",
}


def _terms(values):
    """English terms from [[text, sources], …], most widely attested first"""
    for vocab in (LC_SOURCES, OTHER_ENGLISH_SOURCES):
        terms = collections.Counter()
        for text, sources in values:
            if vocab.intersection(sources):
                terms[text.rstrip(". ").lower()] += len(sources)
        if terms:
            return "; ".join(t for t, _ in terms.most_common())
    return ""


def summarize(record):
    """the authors.csv metadata columns for a cluster record"""
    countries = collections.Counter()
    for text, sources in record.get("nationality", []):
        code = COUNTRY_ALIASES.get(text.strip().lower(), text.strip().upper())
        if re.fullmatch(r"[A-Z]{2}", code):
            countries[code] += len(sources)
    languages = collections.Counter()
    for text, sources in record.get("language", []):
        code = text.strip().lower()
        if re.fullmatch(r"[a-z]{3}", code):
            languages[LANGUAGE_ALIASES.get(code, code)] += len(sources)
    return {
        "viaf_gender": record.get("gender", ""),
        "nationality": "; ".join(c for c, _ in countries.most_common()),
        "language": "; ".join(lang for lang, _ in languages.most_common()),
        "fields_of_activity": _terms(record.get("fields_of_activity", [])),
        "occupations": _terms(record.get("occupations", [])),
    }


def resolve_gender(viaf_gender, wikidata_genders):
    """(gender, whether the sources disagree): VIAF's male or female, else Wikidata's values

    VIAF codes gender as male, female or unknown; Wikidata may give several
    values ('female; transgender'). Any difference from a known VIAF value is
    a disagreement, left for review rather than resolved here.
    """
    wikidata = "; ".join(wikidata_genders)
    if viaf_gender in ("male", "female"):
        return viaf_gender, bool(wikidata) and wikidata != viaf_gender
    return wikidata or viaf_gender, False


# ── Caches ────────────────────────────────────────────────────────────────────

def load_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_json(path, data, indent=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=indent, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def save_records(records):
    """write the records cache, compactly: it holds a few KB per cluster"""
    save_json(RECORDS_FILE, records, indent=None)


def is_stale(heading, entry):
    """whether a cache entry predates MANUAL_VIAF_IDS or the current AutoSuggest rules"""
    if entry.get("retry"):
        return True
    if heading in MANUAL_VIAF_IDS:
        return entry.get("method") != "manual" or entry.get("viaf_id") != MANUAL_VIAF_IDS[heading]
    return entry.get("method") == "autosuggest" and not acceptable(*parse_heading(heading), entry.get("term", ""))


def seed_cache(cache, path, headings):
    """import matches for headings from a heading-keyed table; returns how many were added or replaced"""
    added = 0
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            heading, viaf_id = row["subjectAuthor"], row.get("viaf_id", "").strip()
            if heading not in headings or not viaf_id or not row.get("viaf_method"):
                continue
            current = cache.get(heading)
            if current is None or current.get("method") == "legacy":
                cache[heading] = {"viaf_id": viaf_id, "method": row["viaf_method"], "term": row.get("viaf_term", "")}
                added += 1
    return added


# ── Main ──────────────────────────────────────────────────────────────────────

def _fetch_missing_records(viaf_ids, records):
    """fetch and cache records for the IDs not yet in records, SRU_BATCH at a time"""
    todo = list(dict.fromkeys(v for v in viaf_ids if v and v not in records))
    if not todo:
        return
    print(f"Fetching {len(todo)} cluster records, {SRU_BATCH} per request …")
    for n, start in enumerate(range(0, len(todo), SRU_BATCH), 1):
        batch = todo[start: start + SRU_BATCH]
        try:
            records.update(fetch_records(batch))
        except LookupFailed as exc:
            print(f"  batch failed, not cached ({exc})")
            continue
        if n % 10 == 0:
            save_records(records)
        print(f"  {min(start + SRU_BATCH, len(todo))}/{len(todo)}", end="\r", flush=True)
    save_records(records)
    print()


def _reject_conflicts(rows, cache, records):
    """mark matches whose cluster does not fit the heading for another lookup; returns their headings

    An autosuggest or legacy match is dropped when its cluster's dates conflict
    with the heading's. An ISNI match is retried through AutoSuggest when its
    cluster's dates or name do not fit, since the MLAIB's ISNIs sometimes belong
    to a relative (Louisa May Alcott's is her father's) or to a thin cluster
    under another name (Mark Twain's is Samuel Clemens's); it is kept if
    AutoSuggest finds nothing acceptable. Rejected clusters are remembered, so
    later lookups skip them.
    """
    marked = []
    for row in rows:
        heading = row["heading"]
        entry = cache.get(heading)
        if not entry or not entry.get("viaf_id") or entry.get("retry") or entry.get("kept"):
            continue
        record = records.get(entry["viaf_id"])
        if not record or record.get("missing"):
            continue
        check = check_cluster(heading, record)
        method = entry.get("method")
        if not ((method in ("autosuggest", "legacy") and check == "dates") or (method == "isni" and check != "ok")):
            continue
        rejected = sorted({*entry.get("rejected", []), entry["viaf_id"], record["viaf_id"]})
        if method == "isni":
            cache[heading] = {**entry, "retry": True, "rejected": rejected}
        else:
            cache[heading] = {"viaf_id": "", "method": "", "term": "", "retry": True, "rejected": rejected}
        marked.append(heading)
    return marked


def query_viaf(eligible, cache, records, limit=None):
    """fill the caches for the eligible rows (sorted most-studied first); raises RateLimited"""
    # 1. Records for clusters already matched (cheap: ten per request), so that
    #    matches they rule out are looked up again below
    _fetch_missing_records([cache[r["heading"]]["viaf_id"] for r in eligible if r["heading"] in cache], records)
    if marked := _reject_conflicts(eligible, cache, records):
        print(f"{len(marked)} matches whose cluster does not fit the heading will be looked up again")
        save_json(CACHE_FILE, cache)

    # 2. IDs for authors not yet looked up
    to_fetch = [r for r in eligible if r["heading"] not in cache or is_stale(r["heading"], cache[r["heading"]])]
    print(f"{len(eligible) - len(to_fetch)} cached, {len(to_fetch)} to look up")
    to_fetch = to_fetch[:limit]
    width = len(str(len(to_fetch)))
    for i, row in enumerate(to_fetch, 1):
        heading = row["heading"]
        print(f"[{i:{width}}/{len(to_fetch)}] {heading!r} ...", end=" ", flush=True)
        previous = cache.get(heading, {})
        exclude = set(previous.get("rejected", []))
        retrying_isni = bool(previous.get("retry") and previous.get("method") == "isni")
        try:
            entry, record = resolve(row, exclude, use_isni=not retrying_isni)
        except LookupFailed as exc:
            print(f"failed, not cached ({exc})")
            continue
        if exclude:
            entry["rejected"] = sorted(exclude)
        if retrying_isni and not entry["viaf_id"]:
            # AutoSuggest found nothing better: keep the ISNI match, flagged in viaf_review.csv
            entry = {k: v for k, v in previous.items() if k != "retry"} | {"kept": True}
        cache[heading] = entry
        if record:
            records[entry["viaf_id"]] = record
        save_json(CACHE_FILE, cache)
        if i % 100 == 0:
            save_records(records)
        print(f"→ {entry['viaf_id']} ({entry['method']})" if entry["viaf_id"] else "no match")

    # 3. Records for the new matches
    _fetch_missing_records([cache[r["heading"]]["viaf_id"] for r in eligible if r["heading"] in cache], records)
    if marked := _reject_conflicts(eligible, cache, records):
        print(f"{len(marked)} new matches do not fit their headings; rerun to look them up again")
        save_json(CACHE_FILE, cache)


# ── Wikidata ──────────────────────────────────────────────────────────────────

def item_for(heading, record, wd, search=True):
    """the Wikidata item for an author's cluster, or {}

    VIAF's own link (the WKP source) comes first, then the item that lists the
    cluster's VIAF ID, then (if search) the item a name search found for the heading.
    """
    qids = [record.get("wikidata_id"), wd.get("by_viaf", {}).get(record.get("viaf_id", ""))]
    if search:
        qids.append(wd.get("search", {}).get(heading))
    for qid in filter(None, qids):
        item = wd.get("items", {}).get(qid)
        if item and not item.get("missing"):
            return item
    return {}


def _fetch_items(qids, wd, quiet=False):
    if todo := sorted(set(filter(None, qids)) - wd["items"].keys()):
        if not quiet:
            print(f"Fetching {len(todo)} Wikidata items …")
        wd["items"].update(W.fetch_items(todo))


def find_item(heading, wd):
    """the QID of an item a Wikidata name search finds for a heading, or ''

    The item must share a birth or death year with the heading, and its dates
    must not conflict with the heading's (as dates_conflict judges VIAF terms),
    so headings without dates are not searched.
    """
    name, birth, death, active = parse_heading(heading)
    known = {int(y) for y in (birth, death) if y}
    if not known:
        return ""
    for query in dict.fromkeys(filter(None, (_viaf_query(name), short_query(heading)))):
        qids = W.search(query)
        _fetch_items(qids, wd, quiet=True)
        for qid in qids:
            item = wd["items"].get(qid, {})
            years = {y for y in (item.get("birth"), item.get("death")) if y is not None}
            term = _lifespan_term(item.get("birth"), item.get("death"))
            if not item.get("missing") and known & years and not dates_conflict(birth, death, active, term):
                return item["qid"]
    return ""


def _wikidata_cluster(heading, record, item, records):
    """the VIAF ID of a cluster the item lists that fits the heading and has more sources than record, or ''"""
    candidates = [v for v in item.get("viaf_ids", []) if v != record["viaf_id"]]
    missing = [v for v in candidates if v not in records]
    for start in range(0, len(missing), SRU_BATCH):
        records.update(fetch_records(missing[start: start + SRU_BATCH]))
    fits = [records[v] for v in candidates
            if not records[v].get("missing") and check_cluster(heading, records[v]) == "ok"]
    best = max(fits, key=lambda r: len(r.get("sources", [])), default=None)
    return best["viaf_id"] if best and len(best.get("sources", [])) > len(record.get("sources", [])) else ""


def query_wikidata(rows, cache, records, wd):
    """fill the Wikidata cache for the rows' clusters, and move thin clusters to the one Wikidata lists

    Raises wikidata.WikidataError, or RateLimited if VIAF refuses a cluster record.
    """
    for key in ("items", "by_viaf", "search"):
        wd.setdefault(key, {})
    linked = [(row, records[cache[row["heading"]]["viaf_id"]]) for row in rows
              if cache.get(row["heading"], {}).get("viaf_id") in records
              and not records[cache[row["heading"]]["viaf_id"]].get("missing")]
    # 1. Items for clusters VIAF does not link to Wikidata, by their VIAF ID (P214)
    if todo := sorted({rec["viaf_id"] for _, rec in linked if not rec.get("wikidata_id")} - wd["by_viaf"].keys()):
        print(f"Looking up {len(todo)} clusters in Wikidata by VIAF ID …")
        wd["by_viaf"].update(W.items_by_viaf(todo))
    _fetch_items([rec.get("wikidata_id") or wd["by_viaf"].get(rec["viaf_id"]) for _, rec in linked], wd)

    # 2. Authors whose cluster no item links to: search by name
    orphans = [(row, rec) for row, rec in linked
               if not item_for(row["heading"], rec, wd, search=False) and row["heading"] not in wd["search"]]
    if orphans:
        print(f"Searching Wikidata for {len(orphans)} authors whose VIAF cluster no item links to …")
    for row, _ in orphans:
        wd["search"][row["heading"]] = find_item(row["heading"], wd)

    # 3. Move those to the item's own cluster when it fits the heading and has more sources
    switched = 0
    for row, rec in linked:
        heading, entry = row["heading"], cache[row["heading"]]
        qid = wd["search"].get(heading)
        if not qid or entry.get("method") in ("manual", "mlaib", "wikidata") or item_for(heading, rec, wd, search=False):
            continue
        if viaf_id := _wikidata_cluster(heading, rec, wd["items"][qid], records):
            cache[heading] = {"viaf_id": viaf_id, "method": "wikidata", "term": "",
                              "rejected": sorted({*entry.get("rejected", []), entry["viaf_id"]})}
            print(f"  {heading!r}: {entry['viaf_id']} → {viaf_id} (Wikidata {qid}'s cluster)")
            switched += 1
    if switched:
        print(f"Moved {switched} authors to the VIAF cluster their Wikidata item lists")


def write_outputs(rows, cache, records, wd, fieldnames):
    """merge the caches into authors.csv and list doubtful matches in viaf_review.csv"""
    review = []
    for row in rows:
        heading = row["heading"]
        entry = cache.get(heading, {})
        record = records.get(entry.get("viaf_id", ""), {})
        found = bool(record) and not record.get("missing")
        check = "missing" if record.get("missing") else check_cluster(heading, record) if record else ""
        item = item_for(heading, record, wd) if found else {}
        summary = summarize(record) if found else dict.fromkeys(
            ("viaf_gender", "nationality", "language", "fields_of_activity", "occupations"), "")
        gender, disagree = resolve_gender(summary["viaf_gender"], item.get("gender", []))
        row.update(
            viaf_id=record.get("viaf_id") or entry.get("viaf_id", ""),  # a merged cluster's new ID
            viaf_method=entry.get("method", ""),
            viaf_check=check,
            gender=gender,
            wikidata_gender="; ".join(item.get("gender", [])),
            wikidata_id=item.get("qid") or record.get("wikidata_id", ""),
            wikipedia_url=item.get("wikipedia_url") or record.get("wikipedia_url", ""),
            **summary,
        )
        base = {"heading": heading, "mlaib_record_count": row["mlaib_record_count"],
                "viaf_id": row["viaf_id"], "viaf_method": row["viaf_method"]}
        if check == "missing":
            review.append({**base, "issue": check, "detail": "VIAF has deleted the cluster"})
        elif check not in ("", "ok"):
            detail = f"{' | '.join(record.get('headings', [])[:3])} ({record.get('birth', '')} to {record.get('death', '')})"
            review.append({**base, "issue": check, "detail": detail + (f"; matched {entry['term']!r}" if entry.get("term") else "")})
        if disagree:
            review.append({**base, "issue": "gender",
                           "detail": f"VIAF: {row['viaf_gender']}; Wikidata {row['wikidata_id']}: {row['wikidata_gender']}"})
    with AUTHORS_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with REVIEW_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(sorted(review, key=lambda r: -int(r["mlaib_record_count"] or 0)))
    return review


def _run_step(step, *args):
    """run a lookup step, reporting (not raising) a used-up VIAF quota or a failed Wikidata query"""
    try:
        step(*args)
    except RateLimited as exc:
        when = (
            f"after about {datetime.now() + timedelta(seconds=exc.retry_after):%Y-%m-%d %H:%M}"
            if exc.retry_after else "later"
        )
        print(f"\nVIAF's request quota is used up. Rerun {when} to continue.")
    except W.WikidataError as exc:
        print(f"\nWikidata lookup failed ({exc}); rerun to try again.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--min-count", type=int, default=20, metavar="N",
                        help="only look up authors with mlaib_record_count >= N (default: 20)")
    parser.add_argument("--limit", type=int, default=None, metavar="N", help="stop after N new ID lookups")
    parser.add_argument("--offline", action="store_true",
                        help="make no requests; rewrite authors.csv and viaf_review.csv from the caches")
    parser.add_argument("--seed", type=Path, metavar="CSV",
                        help="first import matches from a heading-keyed table (viaf.py's subject_author_viaf.csv)")
    args = parser.parse_args(argv)

    if not AUTHORS_CSV.exists():
        print(f"Not found: {AUTHORS_CSV} (run scripts/build_author_work_mapping.py first)", file=sys.stderr)
        return 1
    with AUTHORS_CSV.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fieldnames = [f for f in reader.fieldnames if f not in OUTPUT_FIELDS] + OUTPUT_FIELDS
        rows = list(reader)
    if rows and "heading" not in rows[0]:
        print(f"{AUTHORS_CSV} has no heading column; rerun scripts/build_author_work_mapping.py", file=sys.stderr)
        return 1

    cache = load_json(CACHE_FILE)
    records = load_json(RECORDS_FILE)
    wd = load_json(WIKIDATA_FILE)
    if args.seed:
        print(f"Seeded {seed_cache(cache, args.seed, {r['heading'] for r in rows})} matches from {args.seed}")
        save_json(CACHE_FILE, cache)

    eligible = sorted(
        (r for r in rows if int(r.get("mlaib_record_count") or 0) >= args.min_count),
        key=lambda r: -int(r.get("mlaib_record_count") or 0),
    )
    print(f"{len(eligible)} authors with mlaib_record_count >= {args.min_count} (of {len(rows)})")

    if not args.offline:
        try:
            # Wikidata runs even when VIAF's quota is used up; it needs VIAF only for a cluster it moves to
            _run_step(query_viaf, eligible, cache, records, args.limit)
            _run_step(query_wikidata, eligible, cache, records, wd)
        except KeyboardInterrupt:
            print("\nInterrupted; saving what has been fetched.")
        finally:
            save_json(CACHE_FILE, cache)
            save_records(records)
            save_json(WIKIDATA_FILE, wd)

    review = write_outputs(rows, cache, records, wd, fieldnames)
    methods = collections.Counter(cache[r["heading"]]["method"] for r in eligible if r["heading"] in cache)
    linked = [r for r in eligible if r["viaf_id"]]
    checks = collections.Counter(r["viaf_check"] for r in linked)
    print(f"{requests_made} requests to VIAF this run"
          + (f"; {quota_remaining} left in today's quota" if quota_remaining is not None else ""))
    print(f"Of {sum(methods.values())} eligible authors looked up: "
          + ", ".join(f"{methods[m]} via {m}" for m in ("manual", "mlaib", "isni", "autosuggest", "legacy", "wikidata"))
          + f", {methods['']} unmatched")
    print(f"Cluster checks for eligible matches: {dict(checks)}")
    from_wikidata = sum(1 for r in linked if r["gender"] and r["gender"] != r["viaf_gender"])
    print(f"Gender for {sum(1 for r in linked if r['gender'] not in ('', 'unknown'))} of {len(linked)} eligible matches "
          f"({from_wikidata} from Wikidata where VIAF has none); "
          f"{sum(1 for r in linked if r['wikipedia_url'])} with an English Wikipedia article")
    print(f"Wrote {len(rows)} rows to {AUTHORS_CSV} ({sum(1 for r in rows if r['viaf_id'])} with VIAF IDs, "
          f"{sum(1 for r in rows if r['gender'] or r['occupations'])} with metadata); "
          f"{len(review)} entries in {REVIEW_CSV}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
