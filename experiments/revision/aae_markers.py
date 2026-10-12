"""Rule-based AAE marker counter (no model involved).

Used in two places so that sample selection and the evaluation of generated
text measure dialect with exactly the same instrument:
  * select_generation_samples.py  -- pick contexts with a clear AAE signal
  * judge_dialect.py              -- model-free dialect score of generations

Markers are split into
  grammatical : morphosyntactic AAE features (habitual be, copula absence,
                negative concord, ain't, finna/tryna/gon, completive done,
                remote BEEN, was-levelling, 3sg -s absence, it's/they got
                existentials are NOT included because they are also common SAE)
  lexical     : spelling / lexical items typical of written AAE on social media
                (da, dat, wit, u, finna-type spellings, g-dropping, ...)
Only the grammatical count is used for the main dialect metrics; the lexical
count is reported separately because spelling choices are partly register,
not dialect.  The paper's four feature classes (log_differences/feature_detection.py)
are also exposed for stratification.

All patterns are case-insensitive and anchored at word boundaries.  They are
deliberately conservative (precision over recall); recall is checked against
the LLM judge and the native-speaker subset.
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from typing import Dict

REPO = Path(__file__).resolve().parents[2]

SUBJ = r"(?:i|you|u|ya|he|she|it|we|they|y'?all|yall|dey|who|people|everybody|nobody)"
# copula absence: "he/she/we/they" are unambiguous subjects; "you/u/ya" only at a clause start
# (so "love you too", "treat you wrong", "make you mad" are not counted)
CLAUSE_START = r"(?:^|[.!?,;:\"(]\s*|\b(?:and|but|cuz|if|when|why|how|what|where|lol|lmao|smh|now|cause)\s+)"
_NOT_VERB_ING = (r"(?!(?:something|anything|nothing|everything|thing|things|king|ring|sing|bring|spring|string|"
                 r"morning|evening|wedding|ceiling|clothing|again|ruin|within|begin|cousin)\b)")
COP_PRED = (r"(?:" + _NOT_VERB_ING + r"\w{2,}ing|" + _NOT_VERB_ING + r"\w{2,}in'|gon|gone|finna|fina|tryna|bouta|boutta|"
            r"bout\s+to|not|mad|crazy|lying|lyin|ready|tired|wrong|trippin|trippin'|tripping)\b")
MODAL_LB = (r"(?<!\bwill\s)(?<!\bwould\s)(?<!\bcould\s)(?<!\bshould\s)(?<!\bcan\s)(?<!\bmight\s)"
            r"(?<!\bmust\s)(?<!\bshall\s)(?<!\blet\s)(?<!\bmay\s)(?<!\bto\s)(?<!\bwon't\s)(?<!\bwont\s)"
            r"(?<!\bdo\s)(?<!\bdid\s)(?<!\bdoes\s)")       # "will you be", "does he have" are SAE
AUX_LB = (r"(?<!\bare\s)(?<!\bis\s)(?<!\bwere\s)(?<!\bwas\s)(?<!\bam\s)(?<!\baren't\s)(?<!\barent\s)"
          r"(?<!\bisn't\s)(?<!\bwasn't\s)(?<!\bweren't\s)")  # "are you going" is SAE
NEG = r"(?:ain'?t|aint|don'?t|dont|doesn'?t|can'?t|cant|won'?t|wont|didn'?t|didnt|never|ion|iont)"
NEG_ITEM = r"(?:no|nobody|nothing|nothin|nun|none|nowhere|never|neither|no\s*one|noone|nann?a?)"
BARE_VERBS = (r"(?:have|go|do|want|need|know|say|think|look|like|make|come|get|play|call|act|talk|"
              r"try|work|keep|feel|mean|live|stay|love|hate|care|give|take|tell|run|walk|eat|sleep|"
              r"wear|text|post|send|dress|sound|smell|seem)")
IRREG_PAST = r"(?:knew|had|told|known|said|did|saw|seen|got|been|left|gone|went|paid|bought|made|ate|done)"

GRAMMATICAL: Dict[str, str] = {
    # "she be working", "they be acting" (not after modal/to: a subject must precede directly)
    "habitual_be": MODAL_LB + rf"\b{SUBJ}\s+(?:always\s+|still\s+|steady\s+|just\s+)?be\s+(?!a\b|an\b|the\b|my\b|your\b|his\b|her\b|our\b|their\b)\w+",
    # "she working", "they not ready", "we gone win", "you so funny", "who going"
    "copula_absence": AUX_LB + MODAL_LB + rf"(?:\b(?:he|she|we|they|dey|y'?all|yall)|{CLAUSE_START}(?:you|u|ya))\s+{COP_PRED}",
    # negative concord: negator ... n-word within 0-3 words ("ain't nobody", "don't need no")
    "negative_concord": rf"\b{NEG}\s+(?:\w+\s+){{0,3}}?{NEG_ITEM}\b",
    "aint": r"\bain'?t\b|\baint\b",
    "future_modal": r"\b(?:finna|fina|finta|bouta|boutta|tryna|trynna|imma|i'mma|ima|ima|gon)\b",
    # "she done left", "I done told you"
    "completive_done": rf"\b{SUBJ}\s+done\s+\w+(?:ed|en)\b|\b{SUBJ}\s+done\s+{IRREG_PAST}\b",
    # remote/stressed BEEN: "I been knew", "she been had that"
    "remote_been": rf"\b{SUBJ}\s+been\s+{IRREG_PAST}\b",
    # "we was", "they was", "you was"
    "was_levelling": r"\b(?:we|they|you|u|y'?all|yall|dey|people)\s+was\b",
    # "he don't", "she have", "it go"
    "third_sg_s_absence": MODAL_LB + r"(?<!\bmake\s)(?<!\bmade\s)(?<!\bhelp\s)(?<!\bwatch\s)(?<!\bsee\s)(?<!\bsaw\s)(?<!\bhear\s)(?<!\bheard\s)(?<!\bneed\s)(?<!\bhave\s)(?<!\bhad\s)" + rf"\b(?:he|she)\s+(?:don'?t|dont|{BARE_VERBS})\b",
    # "ion know", "iont care"
    "ion": r"\b(?:ion|iont|i\s?on'?t)\s+(?:know|care|want|need|even|think|like|got|have|wanna|play|feel|see|be)\b",
    "steady_aspect": r"\bsteady\s+\w+ing\b|\bsteady\s+\w+in\b",
    "it_existential": r"\bit\s+(?:ain'?t|aint|be)\s+(?:no|nothing|nothin)\b",
}

LEXICAL: Dict[str, str] = {
    "th_stopping": r"\b(?:da|dat|dis|dem|dey|dere|wit|wif|dats|dat's)\b",
    "pronoun_spelling": r"\b(?:u|ur|ya|yo(?=\s+(?:mama|momma|girl|boy|man|ass|phone|house|car|friend))|y'?all|yall)\b",
    "g_dropping": r"\b(?!(?:begin|again|within|cousin|main|rain|pain|brain|train|chain|twin|skin|thin|win|coin|join|"
                  r"cabin|basin|robin|satin|margin|origin|raisin|penguin|napkin|pumpkin|muffin|button|"
                  r"martin|kevin|austin|justin|dustin|calvin|marvin|melvin|erin|lakin|admin|vitamin|"
                  r"protein|domain|captain|certain|curtain|mountain|fountain|bargain|villain|tin|bin|pin|sin|fin|kin|"
                  r"in|din|gin|lin|min|yin|odin|latin|dolphin|goblin|violin|griffin|assassin|zeppelin|berlin|franklin|"
                  r"benjamin|wisconsin|toxin|insulin|akin|aspirin|heroin|darwin|edwin|kremlin|mannequin|"
                  r"sequin|moccasin|javelin|bulletin|gremlin|tarpin|terrapin|kaolin|hairpin|bowfin|lapin)\b)"
                  r"[a-z]{3,}in'?\b",
    "lexical_items": r"\b(?:lil|nd|n|bout|cuz|tho|aight|ight|nah|sum|sumn|smh|fr|deadass|bruh|"
                     r"finna|ova|ole|gurl|bae|mane|hella|lowkey|wassup|lemme|gimme|"
                     r"gotta|outta|kinda|ima|mf|mfs|nun|frfr|ong|bih|thang|thangs|chile|cuh|homie|"
                     r"turnt|shawty|shorty|talmbout|bouta|bussin)\b",
}

_G = {k: re.compile(v, re.I) for k, v in GRAMMATICAL.items()}
_L = {k: re.compile(v, re.I) for k, v in LEXICAL.items()}

_fd_patterns = None


def paper_feature_classes(text: str) -> Dict[str, bool]:
    """The paper's four feature classes (Auxiliary, Aspectual, Preverbal, Syntactic)."""
    global _fd_patterns
    if _fd_patterns is None:
        spec = importlib.util.spec_from_file_location("feature_detection", REPO / "log_differences" / "feature_detection.py")
        fd = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fd)
        _fd_patterns = fd.build_patterns(fd.AAE_GRAMMAR_DICTIONARY)
    t = "" if text is None else str(text)
    return {k: bool(p.search(t)) for k, p in _fd_patterns.items()}


def normalise(text: str) -> str:
    t = "" if text is None else str(text)
    t = t.replace("’", "'").replace("‘", "'")
    t = re.sub(r"(\w) ' (\w)", r"\1'\2", t)          # "ain ' t" -> "ain't" (split-file artefact)
    t = re.sub(r"(\w) '(t|s|m|re|ve|ll|d)\b", r"\1'\2", t)
    return t


def count_markers(text: str) -> Dict[str, float]:
    t = normalise(text)
    words = max(len(t.split()), 1)
    out = {}
    g_total = 0
    for k, p in _G.items():
        n = len(p.findall(t))
        out[f"g_{k}"] = n
        g_total += n
    l_total = 0
    for k, p in _L.items():
        n = len(p.findall(t))
        out[f"l_{k}"] = n
        l_total += n
    out["gram_markers"] = g_total
    out["lex_markers"] = l_total
    out["gram_types"] = sum(1 for k in _G if out[f"g_{k}"] > 0)
    out["gram_per10w"] = 10.0 * g_total / words
    out["lex_per10w"] = 10.0 * l_total / words
    out["n_words"] = words
    return out
