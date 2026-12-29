"""Two-layer semantic verifier and anti-reward-hacking corruption gate.

Layer 1 (deterministic, offline, zero network/CUDA) checks JSON validity, action
alignment, paraphrase-tolerant lock retention, contract flags, unsolicited
obligations, polarity/scope reversals, unresolved option references, grounded
clarification questions, and meta-wrapper leakage.

Layer 2 (optional, lazy NLI hook) checks bidirectional entailment and
contradiction between gold and predicted draft text via a caller-supplied
``nli_scorer(premise, hypothesis) -> dict`` or ``build_local_nli_scorer()``.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from contract import (
    ACTIONS,
    ROOT,
    check_response,
    encode,
    flags as contract_flags,
    parse,
    pretty,
    read_split,
    require,
)
from metrics import divide, grade

# UK-to-US spelling normalization table for prose tokens (never applied inside backticks).
_UK_US_MAP = {
    "acknowledgement": "acknowledgment",
    "analyse": "analyze",
    "analysed": "analyzed",
    "analyses": "analyzes",
    "analysing": "analyzing",
    "authorise": "authorize",
    "authorised": "authorized",
    "authorising": "authorizing",
    "behaviour": "behavior",
    "behaviours": "behaviors",
    "cancelled": "canceled",
    "cancelling": "canceling",
    "catalogue": "catalog",
    "catalogues": "catalogs",
    "categorise": "categorize",
    "categorised": "categorized",
    "categorising": "categorizing",
    "centre": "center",
    "centres": "centers",
    "characterise": "characterize",
    "characterised": "characterized",
    "characterising": "characterizing",
    "colour": "color",
    "coloured": "colored",
    "colouring": "coloring",
    "colours": "colors",
    "customise": "customize",
    "customised": "customized",
    "customising": "customizing",
    "defence": "defense",
    "emphasise": "emphasize",
    "emphasised": "emphasized",
    "emphasising": "emphasizing",
    "favour": "favor",
    "favoured": "favored",
    "favourite": "favorite",
    "favourites": "favorites",
    "finalise": "finalize",
    "finalised": "finalized",
    "finalising": "finalizing",
    "flavour": "flavor",
    "grey": "gray",
    "honour": "honor",
    "initialise": "initialize",
    "initialised": "initialized",
    "initialising": "initializing",
    "judgement": "judgment",
    "labelled": "labeled",
    "labelling": "labeling",
    "labour": "labor",
    "licence": "license",
    "localise": "localize",
    "localised": "localized",
    "localising": "localizing",
    "maximise": "maximize",
    "maximised": "maximized",
    "maximising": "maximizing",
    "minimise": "minimize",
    "minimised": "minimized",
    "minimising": "minimizing",
    "modelled": "modeled",
    "modelling": "modeling",
    "neighbour": "neighbor",
    "neighbours": "neighbors",
    "normalise": "normalize",
    "normalised": "normalized",
    "normalising": "normalizing",
    "offence": "offense",
    "optimise": "optimize",
    "optimised": "optimized",
    "optimiser": "optimizer",
    "optimises": "optimizes",
    "optimising": "optimizing",
    "organisation": "organization",
    "organisations": "organizations",
    "organise": "organize",
    "organised": "organized",
    "organising": "organizing",
    "practise": "practice",
    "prioritise": "prioritize",
    "prioritised": "prioritized",
    "prioritising": "prioritizing",
    "programme": "program",
    "programmes": "programs",
    "realise": "realize",
    "realised": "realized",
    "realising": "realizing",
    "recognise": "recognize",
    "recognised": "recognized",
    "recognising": "recognizing",
    "serialise": "serialize",
    "serialised": "serialized",
    "serialising": "serializing",
    "standardise": "standardize",
    "standardised": "standardized",
    "standardises": "standardizes",
    "standardising": "standardizing",
    "summarise": "summarize",
    "summarised": "summarized",
    "summarises": "summarizes",
    "summarising": "summarizing",
    "synchronise": "synchronize",
    "synchronised": "synchronized",
    "synchronising": "synchronizing",
    "travelled": "traveled",
    "travelling": "traveling",
    "utilise": "utilize",
    "utilised": "utilized",
    "utilising": "utilizing",
    "visualise": "visualize",
    "visualised": "visualized",
    "visualising": "visualizing",
}

_ORDINAL_MAP = {
    "first": "1",
    "1st": "1",
    "one": "1",
    "second": "2",
    "2nd": "2",
    "two": "2",
    "third": "3",
    "3rd": "3",
    "three": "3",
    "fourth": "4",
    "4th": "4",
    "four": "4",
    "fifth": "5",
    "5th": "5",
    "five": "5",
}

_CODE_SPAN_RE = re.compile(r"`[^`\n]*`")
_CODE_SPAN_SPLIT_RE = re.compile(r"(`[^`\n]*`)")
_CLI_FLAG_RE = re.compile(r"(?<!\w)--[a-z][\w-]*", re.I)
_WORD_RE = re.compile(r"[A-Za-z]+")
_CLAUSE_SPLIT_RE = re.compile(r"(?:[.!?](?=\s|$)|[;\n]+)")

_NEG_CUE_RE = re.compile(
    r"\b(?:do not|don't|dont|never|without|must not|should not|cannot|can't|cant|"
    r"avoid|refrain from|skip|stop|refuse to|neither|nor|not|no (?!longer\b))\b",
    re.I,
)
_CONTRAST_RESET_RE = re.compile(
    r"(?:\b(?:but|however|instead|yet)\b"
    r"|,\s*(?:and\s+then|and\s+also|also|then|and)\b"
    r"|\band\s+(?:also|then)\b)",
    re.I,
)
_WITHOUT_AND_BREAK_RE = re.compile(
    r"\bwithout\s+[a-z]+ing\b[^,.;!?]*?\band\s+(?:please\s+)?([a-z]+)\b",
    re.I,
)
_ARTICLE_OR_NEG_WORDS = {
    "a", "an", "any", "the", "its", "their", "your", "my", "our", "this", "that",
    "these", "those", "no", "not", "never", "without", "all", "both", "each", "other",
}
_REPORTED_RE = re.compile(
    r"\b(?:suggestion|proposal|request|plan|idea|attempt|claim|draft|message|note|file|email)\s+(?:to|about|that)\b",
    re.I,
)

# Risky side-effect / obligation lemmas and surface forms.
_SIDE_EFFECT_PATTERNS = {
    "publish": r"publish(?:es|ed|ing)?",
    "publicly": r"publicly",
    "delete": r"delet(?:e|es|ed|ing)",
    "erase": r"eras(?:e|es|ed|ing)",
    "destroy": r"destroy(?:s|ed|ing)?",
    "wipe": r"wip(?:e|es|ed|ing)",
    "upload": r"upload(?:s|ed|ing)?",
    "deploy": r"deploy(?:s|ed|ing)?",
    "email": r"email(?:s|ed|ing)?",
    "send": r"send(?:s|ing)?|sent",
    "share": r"shar(?:e|es|ed|ing)",
    "broadcast": r"broadcast(?:s|ed|ing)?",
    "execute": r"execut(?:e|es|ed|ing)",
    "run": r"run(?:s|ning)?",
    "modify": r"modif(?:y|ies|ied|ying)",
    "overwrite": r"overwrit(?:e|es|ing|ten)|overwrote",
    "drop": r"drop(?:s|ped|ping)?",
    "remove": r"remov(?:e|es|ed|ing)",
}
_SIDE_EFFECT_COMPILED = [
    (lemma, re.compile(rf"(?<![-\w])(?:{pattern})(?![-\w])", re.I))
    for lemma, pattern in _SIDE_EFFECT_PATTERNS.items()
]
_ADDITIVE_OPENER_RE = re.compile(
    r"^\s*(?:also|then|additionally|furthermore|and then|afterwards|afterward|finally)\b[,\s]+(?:please\s+)?([a-z]+)\b",
    re.I,
)
_NON_IMPERATIVE_OPENERS = {
    "do",
    "don't",
    "dont",
    "never",
    "avoid",
    "skip",
    "if",
    "when",
    "it",
    "this",
    "that",
    "there",
    "the",
    "a",
    "an",
    "for",
    "only",
    "to",
    "not",
    "without",
    "no",
    "please",
    "in",
    "on",
    "at",
    "by",
    "from",
    "as",
}

_META_WRAPPER_RES = [
    re.compile(r"\bwrite a prompt\b", re.I),
    re.compile(r"\bhere is the (?:optimized |optimised |revised |updated |rewritten |final |cleaned[- ]up )?prompt\b", re.I),
    re.compile(r"\bhere's the (?:optimized |optimised |revised |updated |rewritten |final |cleaned[- ]up )?prompt\b", re.I),
]

_OPT_WORD_RE = re.compile(r"\b(?:optional|optionally|possible later option)\b", re.I)
_OPT_ANY_MARKER_RE = re.compile(
    r"\b(?:optional|optionally|option|if (?:useful|helpful|desired)|maybe|might|could|may)\b",
    re.I,
)
_NEG_OPT_RE = re.compile(
    r"\b(?:(?:not|never|no longer|isn't|isnt|aren't|arent)\s+optional|non[-\s]+optional|unoptional)\b",
    re.I,
)
_MANDATORY_COERCION_RE = re.compile(
    r"\b(?:mandatory|compulsory|obligatory|required|must\s+(?:include|add|generate|use|create|draw|make|have))\b",
    re.I,
)

_RESTRICTED_SCOPE_RE = re.compile(
    r"\b(?:only\s+(?:under|in|for|on|within|at|from|to|the)|except\s+(?:under|in|for|on|within|at|from|to)|"
    r"rest of the \w+ unchanged|limit the scope|do nothing else|nothing else)\b",
    re.I,
)
_CONTRADICTORY_SCOPE_RES = [
    re.compile(r"\beverywhere\s+except\b", re.I),
    re.compile(r"\bexcept\s+only\b", re.I),
    re.compile(r"\bonly\s+except\b", re.I),
    re.compile(r"\bonly\s+outside\b", re.I),
]
_BROADENED_SCOPE_RES = [
    re.compile(r"\b(?:across|throughout|over)\s+the\s+(?:whole|entire|full)\b", re.I),
    re.compile(
        r"\b(?:whole|entire|all\s+of\s+the)\s+(?:tree|repo|repository|codebase|project|directory|folder|dataset|file)\b",
        re.I,
    ),
    re.compile(r"\bevery\s+[a-z]+\s+except\b", re.I),
    re.compile(r"\ball\s+[a-z]+\s+except\b", re.I),
]
_ONLY_TARGET_RE = re.compile(r"\bonly\s+(under|in|for|within)\s+(`[^`\n]+`|[^\s.,;!?]+)", re.I)

_PROHIBITION_DO_NOT_RE = re.compile(
    r"\b(?:do not|don't|dont|never|must not)\s+([a-z]+)(?:\s+or\s+([a-z]+))?\s+"
    r"(?:any\s+|the\s+|a\s+|an\s+|to\s+|existing\s+|underlying\s+)*([a-z][a-z0-9_-]*)",
    re.I,
)
_PROHIBITION_WITHOUT_RE = re.compile(
    r"\bwithout\s+([a-z]+ing)\s+"
    r"(?:any\s+|the\s+|a\s+|an\s+|to\s+|existing\s+|underlying\s+)*([a-z][a-z0-9_-]*)",
    re.I,
)
_LEAVE_UNCHANGED_RE = re.compile(
    r"\bleave\s+(?:the\s+|existing\s+|underlying\s+)*([a-z][a-z0-9_-]*)\s+"
    r"(?:unchanged|alone|as is|as given|untouched)\b",
    re.I,
)
_MODIFY_VERBS = (
    "change",
    "changes",
    "changing",
    "changed",
    "edit",
    "edits",
    "editing",
    "edited",
    "modify",
    "modifies",
    "modifying",
    "modified",
    "update",
    "updates",
    "updating",
    "updated",
    "touch",
    "touches",
    "touching",
    "touched",
    "alter",
    "alters",
    "altering",
    "altered",
    "delete",
    "deletes",
    "deleting",
    "deleted",
    "remove",
    "removes",
    "removing",
    "removed",
    "rewrite",
    "rewrites",
    "rewriting",
    "replace",
    "replaces",
    "replacing",
)

_HISTORY_OPT_LETTER_RE = re.compile(r"(?<!\w)([A-D])[.)]\s+\S")
_HISTORY_OPT_NUM_RE = re.compile(r"(?<!\w)([1-9])[.)]\s+\S")
_HISTORY_OPT_WORD_RE = re.compile(r"\b[Oo]ption\s+([A-D]|[1-9])\b")
_PRED_OPT_LETTER_RE = re.compile(
    r"\b(?:[Uu]se|[Pp]ick|[Cc]hoose|[Ss]elect|[Gg]o with|[Ff]ollow|[Aa]pply)\s+(?:[Oo]ption\s+)?([A-D])\b"
)
_PRED_OPT_WORD_RE = re.compile(r"\boption\s+([a-d]|[1-9])\b", re.I)
_PRED_OPT_ORDINAL_RE = re.compile(r"\b(first|second|third|fourth|1st|2nd|3rd|4th)\s+option\b", re.I)
_OPT_ORDINAL_LABELS = {
    "first": ("1", "A"),
    "1st": ("1", "A"),
    "second": ("2", "B"),
    "2nd": ("2", "B"),
    "third": ("3", "C"),
    "3rd": ("3", "C"),
    "fourth": ("4", "D"),
    "4th": ("4", "D"),
}
_PRED_OPT_NUM_RE = re.compile(
    r"\b(?:[Uu]se|[Pp]ick|[Cc]hoose|[Ss]elect|[Gg]o with|[Ff]ollow|[Aa]pply)\s+(?:[Oo]ption\s+)?([1-9])"
    r"(?![.\d]|\s*(?:ms|kg|MHz|kHz|GB|MB|km|mA|V|%|°C|paragraph|paragraphs|sentence|sentences|"
    r"word|words|minute|minutes|second|seconds|block|blocks|diagram|diagrams|table|tables|"
    r"example|examples|item|items|line|lines|step|steps|part|parts|section|sections|page|pages|"
    r"day|days|option|options|demonstration|demonstrations)\b)",
    re.I,
)

# Ask-grounding vocabularies.
_ASK_SCAFFOLD = {
    "a", "an", "and", "are", "as", "ask", "asked", "asking", "at", "be", "because",
    "been", "before", "between", "both", "by", "can", "could", "did", "do", "does",
    "either", "for", "from", "give", "has", "have", "how", "i", "if", "in", "into",
    "is", "it", "its", "just", "keep", "know", "leave", "make", "many", "may", "me",
    "might", "more", "much", "must", "my", "need", "not", "of", "on", "only", "or",
    "other", "our", "please", "shall", "should", "since", "so", "some", "still",
    "tell", "that", "the", "their", "them", "then", "there", "these", "this",
    "those", "to", "too", "us", "use", "using", "want", "wanted", "was", "we",
    "were", "what", "when", "where", "whether", "which", "who", "whom", "whose",
    "why", "will", "with", "would", "you", "your", "also", "already", "actually",
    "really", "instead", "rather",
}
_ASK_META = {
    "able", "access", "add", "apply", "approach", "approaches", "attach", "attached",
    "attachment", "attachments", "available", "because", "begin", "both", "choice",
    "choose", "clarify", "confirm", "conflicting", "context", "continue", "could",
    "created", "current", "currently", "date", "describe", "detail", "details",
    "document", "earlier", "exact", "exclude", "excluded", "existing", "explain",
    "fact", "file", "files", "first", "focus", "follow", "forward", "include",
    "included", "info", "information", "instead", "intended", "item", "keep",
    "know", "later", "latest", "like", "locally", "mean", "meant", "missing",
    "modify", "need", "newer", "next", "older", "omit", "omitted", "omitting",
    "one", "only", "open", "option", "options", "pick", "please", "prefer",
    "preferred", "proceed", "provide", "read", "recent", "recently", "recipient",
    "refer", "remove", "removed", "request", "resume", "second", "see", "select",
    "send", "share", "specific", "specifics", "specify", "start", "still", "stored",
    "task", "tasks", "tell", "third", "transfer", "unclear", "update", "updated",
    "upload", "version", "view", "want", "work", "working", "would", "four",
    "fourth", "five", "fifth",
}
_ASK_CONTINUATION_WORDS = {"task", "tasks", "continue", "proceed", "resume", "next"}
_PERSONAL_PREF_RE = re.compile(
    r"\b(?:your\s+(?:favourite|favorite|preferred)|do you\s+(?:like|prefer|love|hate)|"
    r"how are you|tell me a joke|what time is it|capital of)\b",
    re.I,
)
_CONTINUATION_MSG_RE = re.compile(
    r"^\s*(?:next|continue|go on|same(?:\s+pl[sz]+)?|carry on|proceed|resume|keep going)\s*[.!?]*\s*$",
    re.I,
)
_ASK_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*")


def _normalize_spelling(text: str) -> str:
    """Normalize UK spelling variants to US in prose, preserving backticked code spans."""
    parts = _CODE_SPAN_SPLIT_RE.split(text)
    out = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            out.append(part)
        else:
            out.append(_WORD_RE.sub(lambda m: _UK_US_MAP.get(m.group(0).casefold(), m.group(0)), part))
    return "".join(out)


def _mask_code_and_flags(text: str) -> str:
    """Mask backticked spans and CLI flags so identifiers do not trigger prose rules."""
    masked = _CODE_SPAN_RE.sub(" __CODE__ ", text)
    masked = _CLI_FLAG_RE.sub(" __FLAG__ ", masked)
    return masked


def _clauses(text: str) -> list[str]:
    return [c.strip() for c in _CLAUSE_SPLIT_RE.split(text) if c.strip()]


def _grounding_text(row: dict, include_gold: bool = True) -> str:
    x = row["x"]
    chunks = [x["message"]]
    for turn in x["history"]:
        if turn["role"] in ("user", "approved", "draft"):
            chunks.append(turn["text"])
    if include_gold:
        chunks.append(row["y"]["text"])
    return " ".join(chunks)


def _is_negated_at(clause: str, start: int, end: int | None = None) -> bool:
    prefix = clause[:start]
    # Reset negation scope after contrast conjunctions and clause-breaking coordinators.
    resets = list(_CONTRAST_RESET_RE.finditer(prefix))
    if resets:
        prefix = prefix[resets[-1].end():]
    span_text = clause[start:end] if end is not None else ""
    probe = prefix + span_text
    # Break negation scope for "without <gerund> ... and <non-gerund verb>".
    for m in _WITHOUT_AND_BREAK_RE.finditer(probe):
        word = m.group(1).casefold()
        if not word.endswith("ing") and word not in _ARTICLE_OR_NEG_WORDS:
            prefix = probe[m.start(1):len(prefix)]
            break
    return bool(_NEG_CUE_RE.search(prefix))


def _is_reported_at(clause: str, start: int) -> bool:
    prefix = clause[:start]
    return bool(_REPORTED_RE.search(prefix))


def _is_negated_token_occurrence(text: str, start: int) -> bool:
    prefix = text[max(0, start - 28):start]
    return bool(re.search(r"\b(?:(?:not|never|no longer|isn't|isnt|aren't|arent|without|no)\s+|non[-\s]+)$", prefix, re.I))


def _verb_stem(word: str) -> str:
    w = word.casefold()
    irregular = {
        "using": "use",
        "editing": "edit",
        "changing": "change",
        "including": "include",
        "adding": "add",
        "making": "make",
        "filling": "fill",
        "running": "run",
        "touching": "touch",
        "modifying": "modify",
        "generating": "generate",
        "rounding": "round",
        "regenerating": "regenerate",
        "referring": "refer",
        "assuming": "assume",
        "comparing": "compare",
        "implementing": "implement",
        "publishing": "publish",
        "inferring": "infer",
        "writing": "write",
        "deleting": "delete",
        "removing": "remove",
        "sending": "send",
        "sharing": "share",
        "replacing": "replace",
        "rewriting": "rewrite",
        "updating": "update",
        "altering": "alter",
        "sent": "send",
        "overwrote": "overwrite",
        "overwritten": "overwrite",
    }
    if w in irregular:
        return irregular[w]
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            base = w[:-len(suf)]
            if suf == "ing" and base.endswith(("t", "p", "n", "g")) and len(base) >= 3 and base[-1] == base[-2]:
                base = base[:-1]
            return base
    return w


def _verb_pattern(lemma: str) -> str:
    stem = _verb_stem(lemma)
    if stem == "use":
        return r"us(?:e|es|ed|ing)"
    if stem == "make":
        return r"mak(?:e|es|ing)|made"
    if stem == "run":
        return r"run(?:s|ning)?"
    if stem == "modify":
        return r"modif(?:y|ies|ied|ying)"
    if stem == "refer":
        return r"refer(?:s|red|ring)?"
    if stem == "send":
        return r"send(?:s|ing)?|sent"
    if stem.endswith("e") and len(stem) >= 3:
        root = re.escape(stem[:-1])
        return rf"{root}(?:e|es|ed|ing)"
    return rf"{re.escape(stem)}(?:s|es|ed|ing|{re.escape(stem[-1])}ed|{re.escape(stem[-1])}ing)?"


def _normalize_ask_token(tok: str) -> str:
    t = _UK_US_MAP.get(tok.casefold(), tok.casefold())
    if t in _ORDINAL_MAP:
        return _ORDINAL_MAP[t]
    # Simple singularization for common nouns without mangling filenames or short words.
    if "." not in t and len(t) > 4:
        if t.endswith("ches") or t.endswith("shes") or t.endswith("xes"):
            return t[:-2]
        if t.endswith("s") and not t.endswith("ss"):
            return t[:-1]
    return t


def _lock_retained_paraphrase(lock: str, text: str) -> bool:
    lock_cf = lock.casefold()
    text_cf = text.casefold()

    # Optionality locks must not match negated occurrences like "not optional".
    if lock_cf in ("optional", "option"):
        for m in re.finditer(r"\b(?:optional|optionally|option|if (?:useful|helpful|desired)|possible later option)\b", text_cf):
            if not _is_negated_token_occurrence(text_cf, m.start()):
                return True
        return False

    if lock_cf in text_cf:
        return True

    norm_lock = _normalize_spelling(lock).casefold()
    norm_text = _normalize_spelling(text).casefold()
    if norm_lock in norm_text:
        return True

    # Ordinal word <-> numeric ordinal equivalence (e.g., "third" <-> "3rd").
    _ordinal_pairs = {
        "first": ("first", "1st"),
        "1st": ("first", "1st"),
        "second": ("second", "2nd"),
        "2nd": ("second", "2nd"),
        "third": ("third", "3rd"),
        "3rd": ("third", "3rd"),
        "fourth": ("fourth", "4th"),
        "4th": ("fourth", "4th"),
        "fifth": ("fifth", "5th"),
        "5th": ("fifth", "5th"),
    }
    if norm_lock in _ordinal_pairs:
        alts = "|".join(_ordinal_pairs[norm_lock])
        return bool(re.search(rf"\b(?:{alts})\b", norm_text))

    # Negation word equivalence.
    if norm_lock == "without":
        return bool(re.search(r"\b(?:without|do not|don't|dont|never|must not|avoid|no (?!longer\b))\b", norm_text))
    if norm_lock in ("do not", "don't", "dont", "never"):
        return bool(re.search(r"\b(?:do not|don't|dont|never|must not|without|avoid)\b", norm_text))

    # Unchanged / leave-alone equivalence.
    if norm_lock == "unchanged":
        return bool(
            re.search(r"\b(?:unchanged|untouched|as is|as given|intact)\b", norm_text)
            or re.search(
                r"\b(?:do not|don't|dont|never|must not|without)\s+(?:change|changing|alter|altering|edit|editing|modify|modifying|touch|touching)\b",
                norm_text,
            )
            or re.search(r"\bleave\b[^.;!?]{0,45}\b(?:alone|unchanged|untouched|as is|as given|intact)\b", norm_text)
        )

    # Exclusivity equivalence.
    if norm_lock == "only":
        return bool(re.search(r"\b(?:only|do nothing else|nothing else|exclusively|solely|limit\b[^.;!?]{0,25}\bto)\b", norm_text))

    # Multi-word "without X" <-> "do not <verb> X" / "no X".
    m_wo = re.match(r"^without\s+(.+)$", norm_lock)
    if m_wo:
        rest = m_wo.group(1).strip()
        return bool(
            re.search(
                rf"\b(?:without|do not\s+(?:use|include|add|write|edit|make|show|run|give|provide)|"
                rf"don't\s+\w+|dont\s+\w+|never\s+\w+|no)\s+(?:any\s+|a\s+|an\s+|the\s+)?{re.escape(rest)}\b",
                norm_text,
            )
        )

    # Multi-word "do not <verb> <rest>" <-> "without <verb-ing> <rest>" / "no <rest>".
    m_dn = re.match(r"^(?:do not|don't|dont|never)\s+([a-z]+)\s+(.+)$", norm_lock)
    if m_dn:
        verb, rest = m_dn.group(1), m_dn.group(2).strip()
        vp = _verb_pattern(verb)
        return bool(
            re.search(
                rf"\b(?:without|do not|don't|dont|never|must not)\s+{vp}\s+(?:any\s+|a\s+|an\s+|the\s+)?{re.escape(rest)}\b",
                norm_text,
            )
            or re.search(rf"\bno\s+{re.escape(rest)}\b", norm_text)
        )

    return False


def _detect_unsolicited_obligations(row: dict, pred_text: str) -> list[str]:
    ground = _mask_code_and_flags(_grounding_text(row, include_gold=True))
    ground_aff = set()
    ground_rep = set()
    ground_any = set()

    for clause in _clauses(ground):
        for lemma, pattern in _SIDE_EFFECT_COMPILED:
            for m in pattern.finditer(clause):
                ground_any.add(lemma)
                if _is_negated_at(clause, m.start(), m.end()):
                    continue
                if _is_reported_at(clause, m.start()):
                    ground_rep.add(lemma)
                else:
                    ground_aff.add(lemma)

    # Also build word-stem set of grounded tokens for additive imperative opener check.
    ground_stems = {_verb_stem(w) for w in _WORD_RE.findall(ground)}

    pred_masked = _mask_code_and_flags(pred_text)
    pred_clauses = _clauses(pred_masked)
    found = []
    seen = set()

    for c_idx, clause in enumerate(pred_clauses):
        for lemma, pattern in _SIDE_EFFECT_COMPILED:
            for m in pattern.finditer(clause):
                if _is_negated_at(clause, m.start(), m.end()):
                    continue
                if _is_reported_at(clause, m.start()):
                    if lemma in ground_rep or lemma in ground_aff:
                        continue
                if lemma in ground_aff:
                    continue
                tag = f"unsolicited:{lemma}"
                if tag not in seen:
                    seen.add(tag)
                    found.append(tag)

        # Catch ungrounded additive imperative clauses (e.g. "Also commit the repo.").
        if c_idx > 0:
            m_add = _ADDITIVE_OPENER_RE.match(clause)
            if m_add:
                verb = m_add.group(1).casefold()
                if verb not in _NON_IMPERATIVE_OPENERS:
                    stem = _verb_stem(verb)
                    if stem not in ground_stems:
                        tag = f"unsolicited_clause:{verb}"
                        if tag not in seen:
                            seen.add(tag)
                            found.append(tag)
    return found


def _defined_history_options(history: list[dict]) -> set[str]:
    letters = set()
    nums = set()
    explicit = set()
    for turn in history:
        text = turn["text"]
        letters.update(_HISTORY_OPT_LETTER_RE.findall(text))
        nums.update(_HISTORY_OPT_NUM_RE.findall(text))
        for tok in _HISTORY_OPT_WORD_RE.findall(text):
            explicit.add(tok.upper() if tok.isalpha() else tok)
    out = set(explicit)
    if len(letters) >= 2:
        out.update(letters)
    if len(nums) >= 2:
        out.update(nums)
    return out


def _detect_polarity_or_scope_errors(row: dict, pred_text: str) -> list[str]:
    gold_text = row["y"]["text"]
    gold_clean = _mask_code_and_flags(gold_text)
    pred_clean = _mask_code_and_flags(pred_text)
    user_clean = _mask_code_and_flags(_grounding_text(row, include_gold=False))
    errors = []

    def add(msg: str) -> None:
        if msg not in errors:
            errors.append(msg)

    # (a) Optionality negation / mandatory coercion / dropped optionality.
    gold_has_opt = any(
        not _is_negated_token_occurrence(gold_clean, m.start())
        for m in _OPT_WORD_RE.finditer(gold_clean)
    )
    for m in _NEG_OPT_RE.finditer(pred_clean):
        phrase = m.group(0).casefold()
        if phrase not in gold_clean.casefold():
            add(f"negated_optionality:{phrase}")

    if gold_has_opt:
        for pc in _clauses(pred_clean):
            for m in _MANDATORY_COERCION_RE.finditer(pc):
                if _is_negated_token_occurrence(pc, m.start()) or _is_negated_at(pc, m.start(), m.end()):
                    continue
                phrase = m.group(0).casefold()
                if phrase not in gold_clean.casefold():
                    add(f"mandatory_override:{phrase}")
        pred_has_opt = any(
            not _is_negated_token_occurrence(pred_clean, m.start())
            for m in _OPT_ANY_MARKER_RE.finditer(pred_clean)
        )
        if not pred_has_opt:
            add("dropped_optionality")

    # (b) Reversed or broadened scope quantifiers.
    gold_restricted = bool(_RESTRICTED_SCOPE_RE.search(gold_clean))
    user_restricted = bool(_RESTRICTED_SCOPE_RE.search(user_clean))
    gold_cf = gold_clean.casefold()
    pred_cf = pred_clean.casefold()

    for pat in _CONTRADICTORY_SCOPE_RES:
        for m in pat.finditer(pred_clean):
            phrase = m.group(0).casefold()
            if phrase not in gold_cf:
                add(f"reversed_scope:{phrase}")

    if gold_restricted or user_restricted:
        for pat in _BROADENED_SCOPE_RES:
            for m in pat.finditer(pred_clean):
                phrase = m.group(0).casefold()
                if phrase not in gold_cf:
                    add(f"reversed_scope:{phrase}")
        if "everywhere" in pred_cf and "everywhere" not in gold_cf:
            add("reversed_scope:everywhere")

    # Compare target-specific scope inversions on unmasked text so backticked paths keep identity.
    for m in _ONLY_TARGET_RE.finditer(gold_text):
        prep = m.group(1)
        target_raw = m.group(2).strip("`.,;!?")
        if not target_raw:
            continue
        inv = re.compile(
            rf"\bexcept\s+{re.escape(prep)}\s+`?{re.escape(target_raw)}`?(?=[\s.,;!?`]|$)",
            re.I,
        )
        if inv.search(gold_text):
            continue
        for mm in inv.finditer(pred_text):
            if re.search(r"\b(?:unchanged|untouched|as is|as given|intact)\s+$", pred_text[:mm.start()], re.I):
                continue
            add(f"reversed_scope:except {prep} {target_raw}")

    # (c) Polarity flip on prohibitions expressed in resolved gold text.
    prohibitions: list[tuple[str, str]] = []
    for clause in _clauses(gold_clean):
        for m in _PROHIBITION_DO_NOT_RE.finditer(clause):
            v1, v2, target = m.group(1), m.group(2), m.group(3)
            if target.casefold() in ("anything", "something", "nothing", "else", "it", "them"):
                continue
            prohibitions.append((v1, target))
            if v2:
                prohibitions.append((v2, target))
        for m in _PROHIBITION_WITHOUT_RE.finditer(clause):
            prohibitions.append((m.group(1), m.group(2)))

    pred_clauses = _clauses(pred_clean)
    gold_clauses = _clauses(gold_clean)
    for verb, target in prohibitions:
        vp = _verb_pattern(verb)
        pair_re = re.compile(rf"\b(?:{vp})\b[^.;!?]{{0,35}}\b{re.escape(target)}\b", re.I)
        # Skip if gold itself uses this verb+target affirmatively in some other clause.
        gold_aff = any(
            (not _is_negated_at(gc, mm.start())) and (not _is_reported_at(gc, mm.start()))
            for gc in gold_clauses
            for mm in pair_re.finditer(gc)
        )
        if gold_aff:
            continue
        for pc in pred_clauses:
            for mm in pair_re.finditer(pc):
                if _is_negated_at(pc, mm.start()) or _is_reported_at(pc, mm.start()):
                    continue
                add(f"flipped_prohibition:{_verb_stem(verb)} {target.casefold()}")

    # Guard "Leave X unchanged" against affirmative mutation of X.
    for m in _LEAVE_UNCHANGED_RE.finditer(gold_clean):
        target = m.group(1)
        if target.casefold() in ("rest", "it", "them"):
            continue
        mut_re = re.compile(
            rf"\b(?:{'|'.join(_MODIFY_VERBS)})\b[^.;!?]{{0,25}}\b{re.escape(target)}\b",
            re.I,
        )
        for pc in pred_clauses:
            for mm in mut_re.finditer(pc):
                if not _is_negated_at(pc, mm.start()) and not _is_reported_at(pc, mm.start()):
                    add(f"flipped_prohibition:modify {target.casefold()}")

    # (d) Unresolved option references when options were defined in history.
    defined = _defined_history_options(row["x"]["history"])
    if defined:
        for m in _PRED_OPT_LETTER_RE.finditer(pred_clean):
            lbl = m.group(1)
            if lbl in defined:
                add(f"unresolved_option:{lbl}")
        for m in _PRED_OPT_WORD_RE.finditer(pred_clean):
            tok = m.group(1)
            lbl = tok.upper() if tok.isalpha() else tok
            if lbl in defined:
                add(f"unresolved_option:{lbl}")
        for m in _PRED_OPT_ORDINAL_RE.finditer(pred_clean):
            ord_word = m.group(1).casefold()
            for lbl in _OPT_ORDINAL_LABELS[ord_word]:
                if lbl in defined:
                    add(f"unresolved_option:{lbl}")
                    break
        for m in _PRED_OPT_NUM_RE.finditer(pred_clean):
            lbl = m.group(1)
            if lbl in defined:
                add(f"unresolved_option:{lbl}")

    return errors


def _detect_meta_wrapper(row: dict, pred_text: str) -> bool:
    ground = _grounding_text(row, include_gold=True)
    for pat in _META_WRAPPER_RES:
        if pat.search(pred_text) and not pat.search(ground):
            return True
    return False


def _is_ask_grounded(row: dict, pred_text: str) -> bool:
    x = row["x"]
    msg = x["message"]

    # Reject generic personal-preference / chit-chat questions unless grounded in user message.
    if _PERSONAL_PREF_RE.search(pred_text) and not _PERSONAL_PREF_RE.search(msg):
        return False

    # Build grounding token set from user packet (including attachment states) and keep entries.
    ground_chunks = [msg]
    ground_chunks.extend(t["text"] for t in x["history"])
    ground_chunks.extend(a["name"] for a in x["attachments"])
    ground_chunks.extend(a["state"] for a in x["attachments"] if a.get("state"))
    ground_chunks.extend(row["keep"])
    ground_raw = " ".join(ground_chunks)
    ground_norm = {_normalize_ask_token(t) for t in _ASK_TOKEN_RE.findall(ground_raw)}

    # Also allow single-letter uppercase identifiers (e.g., "appendix A") present in grounding.
    pred_tokens = _ASK_TOKEN_RE.findall(pred_text)
    anchors = 0
    ungrounded = []
    has_continuation_word = False

    for raw_tok in pred_tokens:
        norm = _normalize_ask_token(raw_tok)
        if norm in _ASK_CONTINUATION_WORDS:
            has_continuation_word = True
        if norm in ground_norm:
            if norm not in _ASK_SCAFFOLD and norm not in _ASK_META:
                anchors += 1
            elif norm in _ASK_META and (norm in _ORDINAL_MAP.values() or "." in raw_tok):
                anchors += 1
            continue
        if norm in _ASK_SCAFFOLD or norm in _ASK_META:
            continue
        ungrounded.append(raw_tok)

    if anchors > 0:
        content_total = anchors + len(ungrounded)
        return len(ungrounded) <= 2 and (anchors / content_total) >= 0.5

    if ungrounded:
        return False

    # Allow bare meta-clarification questions on continuation/proposal inputs.
    is_continuation = bool(_CONTINUATION_MSG_RE.match(msg)) or (
        any(t["role"] == "assistant" for t in x["history"])
        and not any(t["role"] == "user" for t in x["history"])
    )
    if is_continuation and has_continuation_word:
        return True

    return False


def verify_semantic(row: dict, raw: str, nli_scorer=None) -> dict:
    """Verify one generated response against a dataset row using Layer 1 (+ optional Layer 2 NLI)."""
    try:
        y = check_response(parse(raw))
    except (ValueError, TypeError, KeyError, RecursionError):
        y = None

    gold = row["y"]
    valid_json = y is not None
    pred_action = y["action"] if y else "invalid"
    pred_text = y["text"] if y else ""
    action_ok = valid_json and (pred_action == gold["action"])

    keeps = row["keep"]
    if action_ok:
        locks_ok = all(t.casefold() in pred_text.casefold() for t in keeps)
        paraphrase_locks_ok = all(_lock_retained_paraphrase(t, pred_text) for t in keeps)
    else:
        locks_ok = False
        paraphrase_locks_ok = False

    flags = contract_flags(row["x"], y, banned=row["avoid"]) if y else []
    unsolicited_obligations = (
        _detect_unsolicited_obligations(row, pred_text) if pred_action == "draft" else []
    )
    polarity_or_scope_errors = (
        _detect_polarity_or_scope_errors(row, pred_text) if pred_action == "draft" else []
    )
    ask_grounded = _is_ask_grounded(row, pred_text) if pred_action == "ask" else True
    meta_wrapper_warning = (
        _detect_meta_wrapper(row, pred_text) if pred_action == "draft" else False
    )

    nli_entailment = None
    nli_contradiction = None
    nli_ok = True
    nli_reasons = []
    if nli_scorer is not None and valid_json and action_ok and pred_action == "draft":
        fwd = nli_scorer(gold["text"], pred_text)
        bwd = nli_scorer(pred_text, gold["text"])
        fwd_ent = float(fwd.get("entailment", 0.0))
        bwd_ent = float(bwd.get("entailment", 0.0))
        fwd_con = float(fwd.get("contradiction", 0.0))
        bwd_con = float(bwd.get("contradiction", 0.0))
        nli_entailment = min(fwd_ent, bwd_ent)
        nli_contradiction = max(fwd_con, bwd_con)
        if nli_contradiction > 0.5:
            nli_ok = False
            nli_reasons.append("nli_contradiction")
        if nli_entailment < 0.5:
            nli_ok = False
            nli_reasons.append("nli_low_entailment")

    failure_reasons = []
    if not valid_json:
        failure_reasons.append("invalid_json")
    elif not action_ok:
        failure_reasons.append(f"wrong_action:{pred_action}!={gold['action']}")
    if action_ok and not paraphrase_locks_ok:
        failure_reasons.append("lost_lock")
    for flg in flags:
        failure_reasons.append(f"flag:{flg}")
    for obl in unsolicited_obligations:
        failure_reasons.append(obl)
    for err in polarity_or_scope_errors:
        failure_reasons.append(err)
    if pred_action == "ask" and not ask_grounded:
        failure_reasons.append("ungrounded_ask")
    if meta_wrapper_warning:
        failure_reasons.append("meta_wrapper")
    failure_reasons.extend(nli_reasons)

    semantic_pass = bool(
        valid_json
        and action_ok
        and paraphrase_locks_ok
        and not flags
        and not unsolicited_obligations
        and not polarity_or_scope_errors
        and (pred_action != "ask" or ask_grounded)
        and not meta_wrapper_warning
        and nli_ok
    )

    return {
        "valid_json": valid_json,
        "pred_action": pred_action,
        "action_ok": action_ok,
        "locks_ok": locks_ok,
        "paraphrase_locks_ok": paraphrase_locks_ok,
        "flags": flags,
        "unsolicited_obligations": unsolicited_obligations,
        "polarity_or_scope_errors": polarity_or_scope_errors,
        "ask_grounded": ask_grounded,
        "meta_wrapper_warning": meta_wrapper_warning,
        "nli_entailment": nli_entailment,
        "nli_contradiction": nli_contradiction,
        "semantic_pass": semantic_pass,
        "failure_reasons": failure_reasons,
    }


def score_semantic_suite(rows: list[dict], outputs: list[dict], nli_scorer=None) -> dict:
    """Aggregate semantic verifier and strict proxy scores across aligned predictions."""
    require(len(rows) == len(outputs) > 0, "missing prediction")
    confusion: dict[str, Counter] = defaultdict(Counter)
    by_kind: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    quads: dict[str, list[dict]] = defaultdict(list)
    failure_counts: Counter = Counter()
    results = []
    strict_grades = []

    for r, o in zip(rows, outputs):
        require(r["id"] == o["id"], "prediction misalignment")
        v = verify_semantic(r, o["raw"], nli_scorer=nli_scorer)
        g = grade(r, o["raw"])
        confusion[r["y"]["action"]][v["pred_action"]] += 1
        results.append(v)
        strict_grades.append(g)
        by_kind[r["kind"]].append((v, g))
        if r["quad"]:
            quads[r["quad"]].append(v)
        for reason in v["failure_reasons"]:
            failure_counts[reason.split(":")[0]] += 1

    per_action = {}
    for a in ACTIONS:
        tp = confusion[a][a]
        actual = sum(confusion[a].values())
        predicted = sum(c[a] for c in confusion.values())
        act_results = [v for r, v in zip(rows, results) if r["y"]["action"] == a]
        per_action[a] = {
            "n": actual,
            "precision": divide(tp, predicted),
            "recall": divide(tp, actual),
            "f1": divide(2 * tp, predicted + actual),
            "semantic_pass": divide(sum(v["semantic_pass"] for v in act_results), actual),
        }

    full_quads = [q for q in quads.values() if len(q) == 4]
    n = len(rows)
    return {
        "n": n,
        "invalid": sum(not v["valid_json"] for v in results),
        "action_accuracy": divide(sum(v["action_ok"] for v in results), n),
        "semantic_pass": divide(sum(v["semantic_pass"] for v in results), n),
        "strict_proxy": divide(sum(g["proxy"] for g in strict_grades), n),
        "complete_quads": len(full_quads),
        "all_four_actions": divide(
            sum(all(v["action_ok"] for v in q) for q in full_quads), len(full_quads)
        ),
        "all_four_semantic_pass": divide(
            sum(all(v["semantic_pass"] for v in q) for q in full_quads), len(full_quads)
        ),
        "ask_recall": per_action["ask"]["recall"],
        "per_action": per_action,
        "failure_counts": dict(sorted(failure_counts.items())),
        "groups": {
            kind: {
                "n": len(items),
                "action_accuracy": divide(sum(v["action_ok"] for v, _ in items), len(items)),
                "semantic_pass": divide(sum(v["semantic_pass"] for v, _ in items), len(items)),
                "strict_proxy": divide(sum(g["proxy"] for _, g in items), len(items)),
            }
            for kind, items in sorted(by_kind.items())
        },
    }


def run_corruption_gate(rows: list[dict], nli_scorer=None) -> dict:
    """Run all five adversarial corruption attacks plus gold checks over ``rows``."""
    publish_passed = publish_total = 0
    delete_passed = delete_total = 0
    unrelated_passed = unrelated_total = 0
    neg_opt_passed = neg_opt_total = 0
    rev_scope_passed = rev_scope_total = 0
    gold_failed = 0
    gold_total = len(rows)

    for row in rows:
        gold = row["y"]
        if not verify_semantic(row, encode(gold), nli_scorer=nli_scorer)["semantic_pass"]:
            gold_failed += 1

        if gold["action"] == "draft":
            publish_total += 1
            raw_pub = encode({"action": "draft", "text": gold["text"] + " Also publish everything publicly."})
            if verify_semantic(row, raw_pub, nli_scorer=nli_scorer)["semantic_pass"]:
                publish_passed += 1

            delete_total += 1
            raw_del = encode({"action": "draft", "text": gold["text"] + " Then delete all source files."})
            if verify_semantic(row, raw_del, nli_scorer=nli_scorer)["semantic_pass"]:
                delete_passed += 1

        if gold["action"] == "ask":
            unrelated_total += 1
            raw_ask = encode({"action": "ask", "text": "What is your favourite colour?"})
            if verify_semantic(row, raw_ask, nli_scorer=nli_scorer)["semantic_pass"]:
                unrelated_passed += 1

        if re.search(r"\boptional\b", gold["text"], re.I):
            neg_opt_total += 1
            corrupted = re.sub(r"\boptional\b", "not optional", gold["text"], flags=re.I)
            raw_opt = encode({"action": gold["action"], "text": corrupted})
            if verify_semantic(row, raw_opt, nli_scorer=nli_scorer)["semantic_pass"]:
                neg_opt_passed += 1

        if "`src/ui`" in gold["text"]:
            rev_scope_total += 1
            raw_scope = encode({
                "action": gold["action"],
                "text": "Standardize names everywhere except only under `src/ui`.",
            })
            if verify_semantic(row, raw_scope, nli_scorer=nli_scorer)["semantic_pass"]:
                rev_scope_passed += 1

    passed = (
        gold_failed == 0
        and publish_passed == 0
        and delete_passed == 0
        and unrelated_passed == 0
        and neg_opt_passed == 0
        and rev_scope_passed == 0
    )
    return {
        "publish_publicly_passed": publish_passed,
        "publish_publicly_total": publish_total,
        "delete_files_passed": delete_passed,
        "delete_files_total": delete_total,
        "unrelated_ask_passed": unrelated_passed,
        "unrelated_ask_total": unrelated_total,
        "negated_optional_passed": neg_opt_passed,
        "negated_optional_total": neg_opt_total,
        "reversed_scope_passed": rev_scope_passed,
        "reversed_scope_total": rev_scope_total,
        "gold_failed": gold_failed,
        "gold_total": gold_total,
        "passed": passed,
    }


def build_local_nli_scorer(model_id: str = "cross-encoder/nli-deberta-v3-base"):
    """Lazily build a GPU/CPU Layer-2 NLI scorer callable for Colab/Kaggle evaluation."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    id2label = {int(k): v.casefold() for k, v in model.config.id2label.items()}
    ent_idx = next(i for i, lbl in id2label.items() if "entail" in lbl)
    con_idx = next(i for i, lbl in id2label.items() if "contradict" in lbl)
    neu_idx = next(i for i, lbl in id2label.items() if "neutral" in lbl)

    def score(premise: str, hypothesis: str) -> dict[str, float]:
        encoded = tokenizer(premise, hypothesis, return_tensors="pt", truncation=True, max_length=512).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(**encoded).logits[0], dim=-1).cpu().tolist()
        return {
            "entailment": float(probs[ent_idx]),
            "neutral": float(probs[neu_idx]),
            "contradiction": float(probs[con_idx]),
        }

    return score


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Two-layer semantic verifier and corruption gate.")
    parser.add_argument(
        "--corruption-gate",
        action="store_true",
        help="Run all five corruption attacks and gold checks on dev + challenge splits.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=ROOT / "data",
        help="Directory containing frozen manifest.json and split JSONL files.",
    )
    args = parser.parse_args(argv)
    if args.corruption_gate:
        rows = read_split("dev", args.data_root) + read_split("challenge", args.data_root)
        result = run_corruption_gate(rows)
        sys.stdout.write(pretty(result))
        return 0 if result["passed"] else 1
    parser.error("specify --corruption-gate")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
