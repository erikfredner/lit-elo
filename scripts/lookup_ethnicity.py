#!/usr/bin/env python3
"""Infer authors' ethnic groups from Wikidata, English Wikipedia and the MLAIB, with a confidence for each.

Every row of data/authors.csv is scored on each broad group, and on the
specific heritages behind them (Mexican American, Ojibwe, Haitian American,
Italian American, ...). An author can belong to several. Three sources:

  wikidata   ethnic group (P172) statements on the author's item
  wikipedia  the article's categories: identity categories ("African-American
             novelists", "Jewish American poets", "Ojibwe people"), descent
             categories ("American writers of Mexican descent"; "American
             people of Irish descent" counts for less: it records ancestry),
             emigrant and nationality categories ("Jamaican emigrants to the
             United States", "Nigerian novelists"; national origin, weak)
  mlaib      MLAIB indexers' "by <group>" tags on the author's own records:
             "novel by African American women novelists" in a
             <co:basicClassification> whose subject author is the author. Tags
             elsewhere in a record ("treatment of African Americans",
             "relationship to Jewish American writers") are about subjects, not
             authors, and are ignored.

Each source gives a strength in [0, 1] for each label, and they combine by
noisy-OR: confidence = 1 − Π(1 − strength). Repeated evidence counts: each
further MLAIB record and each further Wikipedia category raises the strength.
MLAIB strength also depends on the tagged share of the author's records: writers
about a group (Tony Hillerman, Mary Austin) pick up stray tags on a few percent
of their records, members on far more. The share that counts differs by group,
since whiteness and Jewishness are tagged much more sparsely (see MLAIB_SCALE).
Ancestry-only Wikipedia evidence (people-of-X-descent, emigrant, nationality
categories) is capped below the reporting threshold, so it can't place an
author in a group alone. The confidences measure the strength of the evidence
and are not calibrated probabilities.

"white" is scored like the other groups, from explicit evidence (MLAIB "White
novelists", Wikidata "White Americans", European heritages). Whiteness is
rarely stated, so the output also gives presumed_white: no non-white group
reaches the threshold. That presumption means little where there is little
evidence of any kind (no Wikidata item, few MLAIB records); see the evidence
columns. Jewish is a group of its own (Jewish American literature is a
subfield) and doesn't count against presumed_white.

Outputs (data/ is gitignored):
  data/author_ethnicity.csv           one row per authors.csv row (see FIELDS)
  data/author_ethnicity_evidence.csv  one row per piece of evidence, for auditing
  data/mlaib_author_groups.csv        the MLAIB scan: records per heading by their
                                      set of "by" groups (tags; "" for none),
                                      whether they name a co-subject (shared) and
                                      their year directory (lookup_gender.py uses
                                      it); reused unless --rescan
Cache: data/.ethnicity_cache.json (P172 values by QID, categories by article).

Independent of Django. The MLAIB scan takes about 20 seconds on 8 cores; the
first Wikidata/Wikipedia lookups took about ten minutes for ~1,600 authors (no
quota; requests are paced as in wikidata.py), later runs fetch only new ones.

Usage:
    python scripts/lookup_ethnicity.py               # scan MLAIB if needed, fetch what isn't cached, score
    python scripts/lookup_ethnicity.py --offline     # score from the scan and cache only
    python scripts/lookup_ethnicity.py --rescan      # rescan data/mlaib_data/
    python scripts/lookup_ethnicity.py --refresh     # refetch Wikidata and Wikipedia
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import urllib.parse
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import date
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import wikidata  # noqa: E402
from build_author_work_mapping import _co, _is_american_lit  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA = REPO_ROOT / "data"
AUTHORS_CSV = DATA / "authors.csv"
MLAIB_SRC = DATA / "mlaib_data"
SCAN_CSV = DATA / "mlaib_author_groups.csv"
OUT_CSV = DATA / "author_ethnicity.csv"
EVIDENCE_CSV = DATA / "author_ethnicity_evidence.csv"
CACHE = DATA / ".ethnicity_cache.json"
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"

THRESHOLD = 0.5
MIN_HERITAGE = 0.2   # heritages listed in the output

# ── groups and the names that signal them ─────────────────────────────────────

BLACK, NATIVE, LATINO, ASIAN, MENA, PACIFIC, JEWISH, WHITE, POC = (
    "black", "native_american", "latino", "asian_american", "mena", "pacific_islander",
    "jewish", "white", "poc_unspecified")
GROUPS = [BLACK, NATIVE, LATINO, ASIAN, MENA, PACIFIC, JEWISH, WHITE, POC]
NONWHITE = {BLACK, NATIVE, LATINO, ASIAN, MENA, PACIFIC, POC}


def _am(name):
    """'Mexican' → 'Mexican American'"""
    return f"{name} American"


# (regex, [(heritage or None, group or None), ...]); tried in order, earlier
# matches consuming their text, so compounds come before their parts. A
# heritage of None means a pan-ethnic label (counts for the group only); a
# group of None, a heritage that doesn't settle a group (Caribbean American).
_NAMES: list[tuple[str, list[tuple[str | None, str | None]]]] = [
    # Jewish, including "Russian-Jewish descent" (Jewish, not Russian)
    (r"[A-Z][a-z]+-Jewish|Jewish[- ]Americans?|American Jews?|Jew(?:s|ish)(?: people)?|Sephardic|Sephardi"
     r"|Ashkenazi(?:c)?(?: Jews)?|Mizrahi|Yiddish|Hasidic", [(None, JEWISH)]),
    (r"Afro-Puerto Ricans?", [("Puerto Rican", LATINO), (None, BLACK)]),
    (r"Afro-Cubans?", [("Cuban American", LATINO), (None, BLACK)]),
    (r"Afro-(?:Hispanic|Latin[oaxe]s?|Latin American)", [(None, LATINO), (None, BLACK)]),
    (r"Afro-Caribbeans?", [("Caribbean American", None), (None, BLACK)]),
    (r"West Indians?|Caribbeans?", [("Caribbean American", None)]),
    (r"African[- ]Americans?|Afro-Americans?|Negro(?:es)?", [("African American", BLACK)]),
    (r"Black(?! Mountain| Lives| Sox| Hills| Sea| Forest| Hawk)|mulatto(?:es|s)?", [(None, BLACK)]),
    (r"South Africans?", [("South African", None)]),
    (r"Africans?", [(None, BLACK)]),
    (r"of colou?r", [(None, POC)]),
    # Native American: pan-tribal names here; nations in _NATIONS below
    (r"Native[- ]Americans?|American Indians?|Indigenous(?: peoples?)?(?: of the Americas)?|First Nations"
     r"|Amerindians?|Alaska Natives?", [(None, NATIVE)]),
    (r"Native Hawaiians?|Kanaka Maoli|Hawaiians?|Chamorros?|Samoans?|Tongans?|Fijians?|Pacific Islanders?"
     r"|Polynesians?|Micronesians?|M[aā]ori", [(None, PACIFIC)]),
    # Latino
    (r"Hispanics?(?: and Latin[oa]s?)?|Latin[oaxe]s?|Latinx", [(None, LATINO)]),
    (r"Chican[oaxe]s?|Tejan[oa]s?", [("Mexican American", LATINO)]),
    (r"Nuyoricans?", [("Puerto Rican", LATINO)]),
    (r"Puerto Ricans?", [("Puerto Rican", LATINO)]),
    (r"mestiz[oa]s?", [(None, LATINO)]),
    *[(rf"(?:{n})s?", [(_am(h), LATINO)]) for n, h in [
        ("Mexican", "Mexican"), ("Cuban", "Cuban"), ("Dominican(?: Republic)?", "Dominican"),
        ("Salvadorans?|Salvadoreans?", "Salvadoran"), ("Guatemalan", "Guatemalan"), ("Honduran", "Honduran"),
        ("Nicaraguan", "Nicaraguan"), ("Costa Rican", "Costa Rican"), ("Panamanian", "Panamanian"),
        ("Colombian", "Colombian"), ("Venezuelan", "Venezuelan"), ("Ecuadorian", "Ecuadorian"),
        ("Peruvian", "Peruvian"), ("Bolivian", "Bolivian"), ("Chilean", "Chilean"),
        ("Argentin(?:e|ian)", "Argentine"), ("Uruguayan", "Uruguayan"), ("Paraguayan", "Paraguayan"),
        ("Brazilian", "Brazilian")]],
    # Black heritages by national origin (a presumption: there are white Jamaicans)
    *[(rf"(?:{n})s?", [(_am(h), BLACK)]) for n, h in [
        ("Haitian", "Haitian"), ("Jamaican", "Jamaican"), ("Trinidadian(?: and Tobagonian)?|Trinidad and Tobago",
                                                            "Trinidadian"),
        ("Barbadian|Bajan", "Barbadian"), ("Bahamian", "Bahamian"), ("Grenadian", "Grenadian"),
        ("Antiguan", "Antiguan"), ("Guyanese", "Guyanese"), ("Nigerian", "Nigerian"), ("Igbo", "Nigerian"),
        ("Yoruba", "Nigerian"), ("Ghanaian", "Ghanaian"), ("Ethiopian", "Ethiopian"), ("Eritrean", "Eritrean"),
        ("Somali", "Somali"), ("Kenyan", "Kenyan"), ("Liberian", "Liberian"), ("Sierra Leonean", "Sierra Leonean"),
        ("Cameroonian", "Cameroonian"), ("Senegalese", "Senegalese"), ("Ugandan", "Ugandan"),
        ("Zimbabwean", "Zimbabwean"), ("Sudanese", "Sudanese"), ("Congolese", "Congolese"),
        ("Cape Verdean", "Cape Verdean")]],
    # Asian
    (r"(?:Asian |East )?Indian[- ]Americans?|Asian Indians?", [("Indian American", ASIAN)]),
    (r"South Asians?(?:[- ]Americans?)?", [("South Asian American", ASIAN)]),
    (r"(?:Southeast |East )?Asians?", [(None, ASIAN)]),
    *[(rf"(?:{n})s?", [(_am(h), ASIAN)]) for n, h in [
        ("(?:Han )?Chinese|Cantonese", "Chinese"), ("Taiwanese", "Taiwanese"), ("Hong Kong(?:er)?", "Hong Kong"),
        ("Japanese|Okinawan", "Japanese"), ("(?:South )?Korean", "Korean"), ("Filipin[oax]|Filipina", "Filipino"),
        ("Vietnamese", "Vietnamese"), ("Cambodian|Khmer", "Cambodian"), ("Laotian|Lao", "Lao"),
        ("Hmong|Miao", "Hmong"), ("Thai", "Thai"), ("Burmese", "Burmese"), ("Malaysian", "Malaysian"),
        ("Indonesian", "Indonesian"), ("Singaporean", "Singaporean"), ("Mongolian", "Mongolian"),
        ("Tibetan", "Tibetan"), ("Pakistani", "Pakistani"), ("Bangladeshi", "Bangladeshi"),
        ("Bengali", "Bengali"), ("Sri Lankan", "Sri Lankan"), ("Nepal(?:i|ese)", "Nepali"), ("Tamil", "Tamil"),
        ("Punjabi", "Punjabi"), ("Gujarati", "Gujarati"), ("Sikh", "Sikh"), ("Parsi", "Parsi"),
        ("Afghan", "Afghan")]],
    # Middle Eastern / North African (Armenian and Turkish as in most MENA definitions)
    (r"Arabs?(?:[- ]Americans?)?|Middle Eastern(?:ers)?|West Asians?|North Africans?", [(None, MENA)]),
    *[(rf"(?:{n})s?", [(_am(h), MENA)]) for n, h in [
        ("Lebanese", "Lebanese"), ("Syrian", "Syrian"), ("Palestinian", "Palestinian"), ("Egyptian", "Egyptian"),
        ("Iraqi", "Iraqi"), ("Iranian|Persian", "Iranian"), ("Yemeni", "Yemeni"), ("Jordanian", "Jordanian"),
        ("Moroccan", "Moroccan"), ("Algerian", "Algerian"), ("Tunisian", "Tunisian"), ("Libyan", "Libyan"),
        ("Saudi", "Saudi"), ("Kurdish|Kurd", "Kurdish"), ("Chaldean", "Chaldean"), ("Assyrian", "Assyrian"),
        ("Armenian", "Armenian"), ("Turkish|Turk", "Turkish")]],
    # White, and European heritages
    (r"White(?! House)|whites|Caucasians?|Anglos?|Anglo-Americans?|European[- ]Americans?|Euro-Americans?",
     [(None, WHITE)]),
    *[(rf"(?:{n})s?", [(_am(h), WHITE)]) for n, h in [
        ("Scotch-Irish|Scots-Irish|Ulster Scots?", "Scotch-Irish"), ("English", "English"), ("British", "British"),
        ("Scottish|Scots|Scotch", "Scottish"), ("Irish", "Irish"), ("Welsh", "Welsh"), ("Cornish", "Cornish"),
        ("Pennsylvania Dutch|Pennsylvania German", "Pennsylvania Dutch"), ("German", "German"), ("Dutch", "Dutch"),
        ("Frisian", "Frisian"), ("Flemish|Belgian", "Belgian"), ("French Canadian|Québécois", "French Canadian"),
        ("French", "French"), ("Acadian|Cajun", "Cajun"), ("Huguenot", "Huguenot"), ("Swiss", "Swiss"),
        ("Romansh", "Swiss"), ("Austrian", "Austrian"), ("Italian|Sicilian", "Italian"), ("Basque", "Basque"),
        ("Catalan", "Catalan"), ("Galician", "Galician"), ("Portuguese", "Portuguese"), ("Greek", "Greek"), ("Maltese", "Maltese"),
        ("Polish|Poles?", "Polish"), ("Czech|Bohemian", "Czech"), ("Slovak", "Slovak"), ("Hungarian", "Hungarian"),
        ("Romanian", "Romanian"), ("Bulgarian", "Bulgarian"), ("Serbian|Serb", "Serbian"), ("Croatian|Croat", "Croatian"),
        ("Sloven(?:e|ian)", "Slovenian"), ("Bosnian", "Bosnian"), ("Macedonian", "Macedonian"),
        ("Albanian", "Albanian"), ("Ukrainian", "Ukrainian"), ("Russian", "Russian"), ("Belarusian", "Belarusian"),
        ("Lithuanian", "Lithuanian"), ("Latvian", "Latvian"), ("Estonian", "Estonian"), ("Finnish|Finn", "Finnish"),
        ("Swedish|Swede", "Swedish"), ("Norwegian", "Norwegian"), ("Danish|Dane", "Danish"),
        ("Icelandic", "Icelandic"), ("Scandinavian", "Scandinavian"), ("Lemko|Rusyn|Carpatho-Rusyn", "Rusyn")]],
    # heritages that settle no group
    (r"Spanish|Spaniards?", [("Spanish American", None)]),
    (r"(?:Louisiana )?Creoles?", [("Creole", None)]),
    (r"[Mm]ultiracial|[Bb]iracial|[Mm]ixed[- ]race|mixed bloods?", [("Multiracial", None)]),
]

# Native nations: canonical name → spellings. Matched only as a whole label
# ("Cherokee", "Laguna Pueblo people") or followed by a word that makes it a
# people ("Ojibwa Indian women novelists"), so "Writers from Sioux City" and
# "People from Omaha, Nebraska" don't count.
_NATIONS = {
    "Cherokee": "Cherokee", "Ojibwe": "Ojibw[ae]|Chippewa|Anishinaabe?", "Laguna Pueblo": "Laguna(?: Pueblo)?",
    "Lakota": "Lakota", "Dakota": "Dakota", "Sioux": "Sioux", "Kiowa": "Kiowan?", "Muscogee (Creek)": "Muscogee|Creek",
    "Chickasaw": "Chickasaw", "Choctaw": "Choctaw", "Navajo": "Navajo|Navaho|Diné", "Blackfeet": "Blackfe(?:et|oot)",
    "Spokane": "Spokane", "Coeur d'Alene": "Coeur d'Alene", "Okanagan": "Okanagan|Syilx", "Colville": "Colville",
    "Paiute": "Paiute", "Mohawk": "Mohawk", "Osage": "Osage", "Hopi": "Hopi", "Acoma Pueblo": "Acoma(?: Pueblo)?",
    "Pequot": "Pequot", "Mohegan": "Mohegan", "Penobscot": "Penobscot", "Abenaki": "Abenaki|Abnaki",
    "Omaha": "Omaha", "Meskwaki": "Meskwaki|Mesquakie", "Mojave": "Mohave|Mojave", "Seneca": "Seneca",
    "Oneida": "Oneida", "Onondaga": "Onondaga", "Tuscarora": "Tuscarora", "Cheyenne": "Cheyenne",
    "Arapaho": "Arapaho", "Crow": "Crow", "Shoshone": "Shoshon[ei]", "Comanche": "Comanche", "Apache": "Apache",
    "Tohono O'odham": "Tohono O'odham|Papago", "Yaqui": "Yaqui", "Ho-Chunk": "Ho-Chunk|Winnebago",
    "Menominee": "Menominee", "Potawatomi": "Potawatomi", "Odawa": "Odawa|Ottawa", "Cree": "Cree",
    "Métis": "M[ée]tis", "Inuit": "Inuit|Inupiat|Iñupiat|Yup'ik|Yupik|Aleut", "Tlingit": "Tlingit",
    "Lumbee": "Lumbee", "Wampanoag": "Wampanoag", "Narragansett": "Narragansett", "Shinnecock": "Shinnecock",
    "Yakama": "Yakama|Yakima", "Nez Perce": "Nez Perce", "Salish": "Salish", "Klamath": "Klamath",
    "Modoc": "Modoc", "Pomo": "Pomo", "Miwok": "Miwok", "Washoe": "Washoe", "Ute": "Ute", "Pawnee": "Pawnee",
    "Ponca": "Ponca", "Kickapoo": "Kickapoo", "Shawnee": "Shawnee", "Lenape": "Lenape|Delaware",
    "Seminole": "Seminole", "Hidatsa": "Hidatsa", "Mandan": "Mandan", "Assiniboine": "Assiniboine",
    "Gros Ventre": "Gros Ventre", "Kumeyaay": "Kumeyaay", "Cahuilla": "Cahuilla", "Chumash": "Chumash",
    "Ohlone": "Ohlone", "Tewa": "Tewa", "Zuni": "Zuni", "Pueblo": "Pueblo",
}
_PEOPLE_WORD = (r"(?= (?:Indians?|people|peoples|Nation|Nations|Tribe|tribe|tribes|Pueblo|writers|poets|novelists"
                r"|women|men|authors|dramatists|storytellers)\b)")

_COMPILED = [(re.compile(rf"(?<![\w'-])(?:{rx})(?:[- ]Americans?| peoples?)?(?![\w'-])", re.I), labels)
             for rx, labels in _NAMES]
# case-sensitive, unlike _COMPILED: "Crow", "Ute", "Omaha" are also ordinary words and places
_NATION_RX = {name: re.compile(rf"(?<![\w'-])(?:{rx})s?(?:[- ]Americans?| peoples?| Nations?| tribes?| Tribe)?(?![\w'-])")
              for name, rx in _NATIONS.items()}
# Wikidata values that name no ethnic group
NOT_ETHNIC = {"Americans", "American people", "United States of America"}
_GENERIC_NATION = re.compile(r"(?<![\w-])([A-Z][\w'-]+) Indians?\b")
_NOT_NATION = {"American", "West", "East", "South", "North", "Asian", "Native", "Southeast", "Central"}


@lru_cache(maxsize=None)
def match_names(text: str, whole: bool) -> tuple[tuple[str | None, str | None], ...] | None:
    """the (heritage, group) labels named in text

    whole=True reads text as a bare label (a Wikidata value, or the X of a
    Wikipedia "of X descent" category) and returns None unless names account
    for all of it; then a lone "Indian" means South Asian and a nation needs no
    following "Indian"/"people". whole=False reads an MLAIB group ("Ojibwa
    Indian women novelists"), where other words are expected.
    """
    if whole and text.strip() in NOT_ETHNIC:
        return ()
    taken = [False] * len(text)
    found: list[tuple[str | None, str | None]] = []

    def take(m, labels):
        if any(taken[m.start():m.end()]):
            return
        taken[m.start():m.end()] = [True] * (m.end() - m.start())
        found.extend(labels)

    for name, rx in _NATION_RX.items():
        for m in rx.finditer(text):
            rest = text[m.end():]
            if (whole and not rest.strip(" -,")) or re.match(_PEOPLE_WORD, rest) or rest.startswith(" Indian"):
                take(m, [(name, NATIVE)])
    if not whole:
        for m in _GENERIC_NATION.finditer(text):
            if m.group(1) not in _NOT_NATION and not any(taken[m.start():m.end()]):
                take(m, [(m.group(1), NATIVE)])
    for rx, labels in _COMPILED:
        for m in rx.finditer(text):
            take(m, labels)
    if whole:
        for m in re.finditer(r"(?<![\w-])(?:Asian |East )?Indians?(?![\w-])", text):
            take(m, [("Indian American", ASIAN)])
        leftover = "".join(c if not t else " " for c, t in zip(text, taken))
        if re.sub(r"\b(?:and|people|of|the|in|United States)\b|[\s,()-]", "", leftover, flags=re.I):
            return None
    return tuple(dict.fromkeys(found))


# ── Wikipedia categories ──────────────────────────────────────────────────────

# kind → strength of one category of that kind
# "self-identified" is Wikipedia's "American people who self-identify as being of X descent", kept for
# disputed claims: it is listed in the evidence file but carries no weight
STRENGTH = {"identity": 0.85, "descent": 0.7, "people-descent": 0.4, "emigrant": 0.4, "nationality": 0.4,
            "self-identified": 0.0}
ANCESTRY_KINDS = {"people-descent", "emigrant", "nationality", "self-identified"}
ANCESTRY_CAP = 0.45      # ancestry-only Wikipedia evidence stays below THRESHOLD
WIKIPEDIA_CAP = 0.95     # categories are added by the same editors: not independent

_CENTURY = r"(?:\d+(?:st|nd|rd|th)-century )?"
_SKIP_CATEGORY = re.compile(
    r"\bhistory\b|\bstudies\b|\brelations\b|\bculture\b|\bliterature\b|\borganizations\b|\bmuseums?\b|\bmusic\b"
    r"|\bneighborhoods\b|\bnewspapers\b|\bchurches\b|in popular culture|self-identify|-related|rights activists"
    r"|civil rights|^Activists|^Scholars|^Burials|^People from|^Writers from|^Novelists from|^Poets from|alumni$"
    r"|faculty$|\bschools?\b|\bPrize\b|\bAward\b|\bfamily\b|\bfamilies\b", re.I)
_OCCUPATION = (r"(?:(?:women|men|male|female|LGBTQ|gay|lesbian|feminist) )*(?:writers|novelists|poets|people|artists"
               r"|academics|essayists|dramatists and playwrights|dramatists|playwrights|short story writers"
               r"|memoirists|autobiographers|journalists|non-fiction writers|children's writers|screenwriters"
               r"|activists|feminists|educators|historians|scholars|philosophers|critics|translators|women"
               r"|men|Catholics|Christians|Muslims|Buddhists|atheists|agnostics|socialists|communists"
               r"|anarchists|centenarians|humorists|illustrators|publishers|editors|literary critics)")
# identity if the X of "X novelists" is one of these (a nationality otherwise: "Indian novelists")
_IDENTITY_X = re.compile(r"^(?:Jew|Jewish|Yiddish|Sephardic|Chican|Nuyorican|Puerto Rican|Native Hawaiian|Hispanic"
                         r"|Latin[oax]|Black Arts Movement)", re.I)


def category_evidence(cat: str) -> list[tuple[str, str | None, str | None]]:
    """[(kind, heritage, group)] that one Wikipedia category gives; [] if it says nothing about ethnicity"""
    if m := re.match(r"^American people who self-identify as being of (?P<x>.+?) descent$", cat):
        return [("self-identified", h, g) for h, g in match_names(m["x"], whole=True) or []]
    if _SKIP_CATEGORY.search(cat):
        return []
    if m := re.match(r"^(?P<who>.+?) of (?P<x>.+?) descent$", cat):
        kind = "descent" if m["who"].startswith("American ") and m["who"] != "American people" else "people-descent"
        return [(kind, h, g) for h, g in match_names(m["x"], whole=True) or []]
    if re.match(rf"^{_CENTURY}American Jews$", cat) or re.match(r"^Jewish ", cat):
        # including "Jewish emigrants from Nazi Germany to the United States"
        return [("identity", None, JEWISH)]
    if m := (re.match(r"^(?P<x>.+?) emigrants to the United States$", cat)
             or re.match(r"^Emigrants from (?:the )?(?P<x>.+?) to the United States$", cat)):
        return [("emigrant", h, g) for h, g in match_names(m["x"], whole=True) or []]
    if re.match(r"^Black Arts Movement ", cat):
        return [("identity", None, BLACK)]
    if m := re.match(rf"^{_CENTURY}(?P<x>.+?)[- ]American (?P<rest>.+)$", cat):
        found = match_names(m["x"] + " American", whole=True)
        if found:
            return [("identity", h, g) for h, g in found]
    if m := re.match(rf"^{_CENTURY}(?P<x>.+?)(?: Nation| Pueblo)? {_OCCUPATION}$", cat):
        found = match_names(m["x"], whole=True)
        if found:
            native_nation = all(g == NATIVE and h for h, g in found)
            kind = "identity" if native_nation or _IDENTITY_X.match(m["x"]) else "nationality"
            return [(kind, h, g) for h, g in found]
    return []


# ── MLAIB scan ────────────────────────────────────────────────────────────────

def _by_groups(el):
    """group texts directly preceded by roleIndicator "by", anywhere under el"""
    prev = None
    for child in el:
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "roleIndicator":
            prev = (child.text or "").strip()
        elif tag == "group":
            if prev == "by" and child.text and child.text.strip():
                yield child.text.strip()
        else:
            yield from _by_groups(child)


def scan_chunk(paths: list[str]) -> Counter:
    """{(heading, tags, shared, year): records}, where tags is the record's "|"-joined, sorted "by" groups for that heading

    A record with no tags counts under tags "". shared is True when a
    <co:basicClassification> naming the heading names another subject author
    too, so its tags may belong to the other. year is the record's directory
    under data/mlaib_data/ ("0000" and "1000" hold undated records).
    """
    counts: Counter = Counter()
    for path in paths:
        year = Path(path).parent.name
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError:
            continue
        descriptors = root.find(f".//{_co('descriptors')}")
        if descriptors is None:
            continue
        tags: dict = defaultdict(set)
        shared: dict = defaultdict(bool)
        for nat_lits in descriptors.findall(_co("nationalLiteratures")):
            for bc in nat_lits.findall(_co("basicClassification")):
                if not _is_american_lit(bc):
                    continue
                headings = [e.text.strip() for e in bc.findall(_co("subjectAuthor")) if e.text and e.text.strip()]
                groups = set(_by_groups(bc))
                for h in headings:
                    tags[h] |= groups
                    shared[h] |= bool(groups) and len(headings) > 1
        for h, groups in tags.items():
            counts[(h, "|".join(sorted(g.replace("|", "/") for g in groups)), shared[h], year)] += 1
    return counts


def scan_mlaib() -> None:
    files = sorted(str(p) for p in MLAIB_SRC.rglob("*.xml"))
    jobs = [files[i:i + 500] for i in range(0, len(files), 500)]
    counts: Counter = Counter()
    with Pool(os.cpu_count()) as pool:
        for k, c in enumerate(pool.imap_unordered(scan_chunk, jobs), 1):
            counts.update(c)
            if k % 500 == 0:
                print(f"  {k:,}/{len(jobs):,} chunks", flush=True)
    with SCAN_CSV.open("w", newline="", encoding="utf-8") as fh:
        out = csv.writer(fh)
        out.writerow(["heading", "tags", "shared", "year", "records"])
        out.writerows([h, t, int(sh), y, n] for (h, t, sh, y), n in sorted(counts.items()))
    print(f"MLAIB: {len(files):,} files → {SCAN_CSV}")


def load_scan(by_year: bool = False) -> dict[str, list[tuple]]:
    """{heading: [(tags, shared, records)]}, or [(tags, shared, year, records)] if by_year

    A heading's records are the sum over its rows.
    """
    counts: dict = defaultdict(Counter)
    with SCAN_CSV.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if by_year and "year" not in (reader.fieldnames or []):
            raise SystemExit(f"{SCAN_CSV.name} predates the year column: rerun with --rescan")
        for row in reader:
            tags = tuple(row["tags"].split("|")) if row["tags"] else ()
            key = (tags, row["shared"] == "1") + ((row["year"],) if by_year else ())
            counts[row["heading"]][key] += int(row["records"])
    return {h: [(*key, n) for key, n in c.items()] for h, c in counts.items()}


# MLAIB strength = MLAIB_MAX × R(k) × F(share): k tagged records (shared ones counted half) out of the
# author's records. R(k) = 1 − 0.3^k (one tag 0.7, two 0.91) is the reliability of repeated tagging;
# F = share²/(share² + scale²) discounts tags that are a small share of the author's records, where
# false tags live. Tuned on the authors with Wikipedia articles, against Wikipedia and Wikidata:
#   - Black, Native American, Latino and Asian American authors whom Wikipedia or Wikidata place in the
#     group have tags on 10–40% of their records (10th to 50th percentile). Authors who write about a
#     group without belonging to it get stray tags on at most ~5% (Tony Hillerman 2/48 "Native American",
#     Lola Ridge 1/23 and Jonathan Lethem 1/53 "African American"), so the scale is 7%. Above it, tags
#     were right even where Wikipedia says nothing (Jay Wright 5/20, David Bradley 4/25).
#   - Jewish authors are tagged far more sparsely (25th percentile 1.3%), and non-Jewish authors almost
#     never are: scale 0.5%.
#   - Whiteness is rarely marked (Faulkner's "White Southern American novelists" are 0.3% of his records,
#     Twain's "White novelists" 0.1%), and the tags seen were right: scale 0.1%.
#   - "of color" tags (scale 1%) are few and were all right.
MLAIB_MAX = 0.95
MLAIB_PER_TAG = 0.3
MLAIB_SCALE = {JEWISH: 0.005, WHITE: 0.001, POC: 0.01}
MLAIB_DEFAULT_SCALE = 0.07


def mlaib_strength(tagged: float, total: int, group: str | None) -> float:
    """strength of `tagged` records out of an author's `total` for a label of `group`"""
    if tagged <= 0:
        return 0.0
    share = tagged / max(total, tagged)
    scale = MLAIB_SCALE.get(group, MLAIB_DEFAULT_SCALE)
    return MLAIB_MAX * (1 - MLAIB_PER_TAG ** tagged) * share ** 2 / (share ** 2 + scale ** 2)


# ── Wikidata and Wikipedia ────────────────────────────────────────────────────

WIKIDATA_STRENGTH = 0.85


def wiki_title(url: str) -> str:
    return urllib.parse.unquote(url.rsplit("/wiki/", 1)[-1]).replace("_", " ") if "/wiki/" in url else ""


def fetch_p172(qids: list[str]) -> dict[str, list[str]]:
    """{qid: English labels of its ethnic group (P172) values}; [] for items without one"""
    out = {q: [] for q in qids}
    for start in range(0, len(qids), wikidata.BATCH):
        batch = qids[start:start + wikidata.BATCH]
        rows = wikidata.sparql(f"""SELECT ?item ?eLabel WHERE {{
  VALUES ?item {{ {wikidata._values(batch)} }}
  ?item wdt:P172 ?e .
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}}""")
        for row in rows:
            out.setdefault(wikidata._qid(row["item"]), []).append(row.get("eLabel", ""))
    return out


def wikipedia_pages(titles: list[str], params: dict, batch: int = 50):
    """(requested title, page) for each English Wikipedia page in each response to a prop query

    Follows redirects and continuations; a page can come back in several
    responses, each with part of its props.
    """
    for start in range(0, len(titles), batch):
        chunk = titles[start:start + batch]
        wanted = set(chunk)
        query_params = {"action": "query", "titles": "|".join(chunk), "redirects": 1, "format": "json", **params}
        while True:
            data = wikidata._json(f"{WIKIPEDIA_API}?{urllib.parse.urlencode(query_params)}")
            query = data.get("query", {})
            back = {}
            for step in ("normalized", "redirects"):
                for n in query.get(step, []):
                    back[n["to"]] = back.get(n["from"], n["from"])
            for page in query.get("pages", {}).values():
                title = page["title"]
                while title in back and title not in wanted:
                    title = back[title]
                yield title, page
            if "continue" not in data:
                break
            query_params.update(data["continue"])


def fetch_categories(titles: list[str]) -> dict[str, list[str]]:
    """{title: its visible English Wikipedia categories}, following redirects; [] for missing pages"""
    out = {t: [] for t in titles}
    for title, page in wikipedia_pages(titles, {"prop": "categories", "cllimit": "max", "clshow": "!hidden"}):
        out.setdefault(title, []).extend(c["title"].split(":", 1)[1] for c in page.get("categories", []))
    return {t: sorted(set(c)) for t, c in out.items()}


def update_cache(rows: list[dict], offline: bool, refresh: bool) -> dict:
    cache = json.loads(CACHE.read_text()) if CACHE.exists() and not refresh else {}
    cache.setdefault("p172", {})
    cache.setdefault("categories", {})
    if offline:
        return cache
    qids = sorted({r["wikidata_id"] for r in rows if r.get("wikidata_id")} - set(cache["p172"]))
    titles = sorted({wiki_title(r.get("wikipedia_url", "")) for r in rows} - {""} - set(cache["categories"]))
    if qids:
        print(f"Wikidata: ethnic group for {len(qids):,} items", flush=True)
        cache["p172"].update(fetch_p172(qids))
    if titles:
        print(f"Wikipedia: categories for {len(titles):,} articles", flush=True)
        cache["categories"].update(fetch_categories(titles))
    if qids or titles:
        cache["fetched"] = date.today().isoformat()
        CACHE.write_text(json.dumps(cache, indent=1, ensure_ascii=False, sort_keys=True))
    return cache


# ── scoring ───────────────────────────────────────────────────────────────────

def noisy_or(strengths) -> float:
    doubt = 1.0
    for s in strengths:
        doubt *= 1 - s
    return 1 - doubt


def _key(heritage, group):
    """the labels a (heritage, group) pair scores: ("group", g) and ("heritage", h)"""
    return [k for k in (("group", group), ("heritage", heritage)) if k[1]]


def score_author(p172: list[str], cats: list[str], mlaib: list[tuple],
                 unmapped: Counter) -> tuple[dict, dict, int, list[dict]]:
    """({group: confidence}, {heritage: confidence}, MLAIB records, evidence rows) for one author

    mlaib is the author's load_scan() rows. Wikidata gives one strength per
    label however many statements name it; Wikipedia's categories combine by
    noisy-OR (capped); MLAIB's strength comes from the distinct records with
    any tag for the label, shared records counting half.
    """
    wd: dict = defaultdict(list)            # label → Wikidata values
    wp: dict = defaultdict(dict)            # label → {category: kind}
    tagged: Counter = Counter()             # label → records (shared ones count half)
    evidence = []
    for value in p172:
        found = match_names(value, whole=True)
        if found is None:
            unmapped[value] += 1
        for heritage, group in found or ():
            evidence.append(("wikidata", value, "statement", heritage, group, "", WIKIDATA_STRENGTH))
            for k in _key(heritage, group):
                wd[k].append(value)
    for cat in cats:
        for kind, heritage, group in category_evidence(cat):
            evidence.append(("wikipedia", cat, kind, heritage, group, "", STRENGTH[kind]))
            for k in _key(heritage, group):
                wp[k][cat] = kind
    total = sum(n for _, _, n in mlaib)
    per_tag: Counter = Counter()
    group_of = {}                           # label → the group whose MLAIB scale applies
    for tags, shared, n in mlaib:
        weight = n / 2 if shared else n
        labels = set()
        for tag in tags:
            found = match_names(tag, whole=False)
            if found:
                per_tag[tag] += weight
                for h, g in found:
                    for k in _key(h, g):
                        labels.add(k)
                        group_of[k] = g
        for k in labels:
            tagged[k] += weight
    for tag, n in per_tag.items():
        for heritage, group in match_names(tag, whole=False):
            evidence.append(("mlaib", tag, "by-group", heritage, group, n, mlaib_strength(n, total, group)))

    confidence = {}
    for k in set(wd) | set(wp) | set(tagged):
        strengths = []
        if k in wd:
            strengths.append(WIKIDATA_STRENGTH)
        if k in wp and any(STRENGTH[kind] for kind in wp[k].values()):
            s = min(WIKIPEDIA_CAP, noisy_or(STRENGTH[kind] for kind in wp[k].values()))
            if all(kind in ANCESTRY_KINDS for kind in wp[k].values()):
                s = min(s, ANCESTRY_CAP)
            strengths.append(s)
        if k in tagged:
            strengths.append(mlaib_strength(tagged[k], total, group_of[k]))
        confidence[k] = noisy_or(strengths)
    groups = {g: c for (kind, g), c in confidence.items() if kind == "group"}
    heritages = {h: c for (kind, h), c in confidence.items() if kind == "heritage"}
    rows = [dict(zip(EVIDENCE_FIELDS[2:], (src, raw, kind, g or "", h or "", n, round(st, 3))))
            for src, raw, kind, h, g, n, st in evidence]
    return groups, heritages, total, rows


EVIDENCE_FIELDS = ["author_id", "heading", "source", "evidence", "kind", "group", "heritage", "mlaib_records",
                   "strength"]
FIELDS = (["author_id", "heading", "viaf_id", "wikidata_id", "mlaib_records", "wikipedia_categories",
           "groups", "heritages", "presumed_white", "max_nonwhite"] + [f"conf_{g}" for g in GROUPS])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true", help="make no requests; score from the cache")
    parser.add_argument("--rescan", action="store_true", help=f"rescan {MLAIB_SRC} even if {SCAN_CSV.name} exists")
    parser.add_argument("--refresh", action="store_true", help="refetch Wikidata and Wikipedia data")
    parser.add_argument("--threshold", type=float, default=THRESHOLD,
                        help=f"confidence at which a group is listed (default {THRESHOLD})")
    args = parser.parse_args(argv)

    if args.rescan or not SCAN_CSV.exists():
        scan_mlaib()
    with AUTHORS_CSV.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    scan = load_scan()
    cache = update_cache(rows, args.offline, args.refresh)

    unmapped: Counter = Counter()
    out_rows, evidence_rows = [], []
    for row in rows:
        heading = row["heading"]
        title = wiki_title(row.get("wikipedia_url", ""))
        cats = cache["categories"].get(title, []) if title else []
        groups, heritages, total, evidence = score_author(
            cache["p172"].get(row.get("wikidata_id", ""), []), cats, scan.get(heading, []), unmapped)
        listed = sorted((g for g, c in groups.items() if c >= args.threshold), key=lambda g: (-groups[g], g))
        max_nonwhite = max([c for g, c in groups.items() if g in NONWHITE], default=0.0)
        out_rows.append({
            "author_id": row["author_id"], "heading": heading, "viaf_id": row.get("viaf_id", ""),
            "wikidata_id": row.get("wikidata_id", ""), "mlaib_records": total,
            "wikipedia_categories": len(cats) if title else "",
            "groups": ";".join(listed),
            "heritages": ";".join(f"{h}:{c:.2f}" for h, c in sorted(heritages.items(), key=lambda x: (-x[1], x[0]))
                                  if c >= MIN_HERITAGE),
            "presumed_white": int(max_nonwhite < args.threshold), "max_nonwhite": f"{max_nonwhite:.3f}",
            **{f"conf_{g}": f"{groups.get(g, 0):.3f}" for g in GROUPS},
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

    counts = Counter(g for r in out_rows for g in r["groups"].split(";") if g)
    print(f"{len(out_rows):,} authors → {OUT_CSV.name}; {len(evidence_rows):,} pieces of evidence → "
          f"{EVIDENCE_CSV.name}")
    print("  listed (confidence ≥ %.2f): " % args.threshold + ", ".join(f"{g} {n:,}" for g, n in counts.most_common()))
    if unmapped:
        print("  Wikidata ethnic groups not mapped: " + ", ".join(f"{k} ({n})" for k, n in unmapped.most_common()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
