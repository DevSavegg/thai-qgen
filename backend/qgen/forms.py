"""
Question forms (5W1H): what a single-answer question asks for, so a set mixes What, Which, Why,
How, When, Where, Who, How much and What-if as far as the lesson supports each one
(docs/design/question-forms.md).

One module for every use, so they always agree:

- classify(stem): the form a stem has, by its question word (English: the first question word of
  the last sentence ending in "?"; Thai: the question words that close the sentence, checked from
  the most specific: เพราะเหตุใด before อะไร). The form check, the scorecard metric, the training
  rows' labels and evaluation/form_mix.py all call it.
- supported_forms(text, lang): the forms an excerpt supports, by conservative cue words ("because",
  "เพราะ" for why; a digit for how much ...), each with the cue that allowed it. What and which
  are always available.
- allocate_forms(slots): the planner's choice per single-answer slot: among the forms its chunk
  supports and its Bloom's level allows (BLOOM_FORMS), the one furthest below its target share
  (TARGET_SHARES), ties in FORM_ORDER, with what + which held to SHALLOW_CAP of the set whenever
  another form is available; what or which when nothing else fits. Deterministic, no seed.

Multi-select questions are always "which" and true/false statements have no form: both carry
form None and the check skips them.

Tuning knobs: TARGET_SHARES, SHALLOW_CAP, BLOOM_FORMS, the cue lists (EN_CUES, TH_CUES).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence

from qgen.schema import Bloom, QuestionForm

__all__ = ["QuestionForm", "classify", "stem_form", "supported_forms", "allocate_forms",
           "form_instruction", "form_name"]

FORM_ORDER: tuple[QuestionForm, ...] = tuple(QuestionForm)
"""The order ties between forms are broken in (allocation) and reports list them in."""

TARGET_SHARES: dict[QuestionForm, float] = {
    QuestionForm.WHAT: 0.20,
    QuestionForm.WHICH: 0.15,
    QuestionForm.WHY: 0.15,
    QuestionForm.HOW: 0.15,
    QuestionForm.WHEN: 0.08,
    QuestionForm.WHAT_IF: 0.08,
    QuestionForm.HOW_MUCH: 0.07,
    QuestionForm.WHERE: 0.06,
    QuestionForm.WHO: 0.06,
}
"""
Each form's share of a set when every form is available (docs/design/question-forms.md). Measured before
forms existed: 83% of the app's English sets and 86% of the fine-tune's English stems were What,
with no Why at all, because nothing asked for anything else.
"""

SHALLOW_FORMS = frozenset({QuestionForm.WHAT, QuestionForm.WHICH})
"""The forms every excerpt supports, and the ones models fall back on."""

SHALLOW_CAP = 0.45
"""Most of a set's single-answer slots that what + which may take while another form fits."""

DEEP_FORMS = frozenset({QuestionForm.WHY, QuestionForm.HOW, QuestionForm.WHAT_IF})
"""The forms the v2 goal counts together (at least 30% where the lessons support them)."""

BLOOM_FORMS: dict[Bloom, tuple[QuestionForm, ...]] = {
    Bloom.REMEMBER: (QuestionForm.WHAT, QuestionForm.WHICH, QuestionForm.WHO, QuestionForm.WHEN,
                     QuestionForm.WHERE, QuestionForm.HOW_MUCH),
    Bloom.UNDERSTAND: (QuestionForm.WHY, QuestionForm.HOW, QuestionForm.WHICH, QuestionForm.WHAT),
    Bloom.APPLY: (QuestionForm.WHAT_IF, QuestionForm.HOW, QuestionForm.WHICH, QuestionForm.WHEN),
    Bloom.ANALYZE: (QuestionForm.WHY, QuestionForm.WHICH, QuestionForm.WHAT_IF, QuestionForm.HOW),
    Bloom.EVALUATE: (QuestionForm.WHY, QuestionForm.WHICH, QuestionForm.WHAT_IF, QuestionForm.HOW),
    Bloom.CREATE: (QuestionForm.WHAT_IF, QuestionForm.HOW, QuestionForm.WHICH),
}
"""
The forms each Bloom's level allows: the deep forms (why, how, what_if) go to understand, apply
and analyze. Evaluate and create, outside the spec's table, follow analyze and apply.
"""

ALWAYS = "always"
"""The cue recorded for what and which, which need none."""

FORM_GUIDE: dict[QuestionForm, tuple[str, str, str]] = {
    QuestionForm.WHAT: ("ask for a definition, name or concept", 'start the question with "What"',
                        'end the question with "คืออะไร" or "หมายถึงอะไร"'),
    QuestionForm.WHICH: ("ask for a choice, a classification or the best example",
                         'start the question with "Which"', 'start the question with "ข้อใด"'),
    QuestionForm.WHY: ("ask for a cause, reason or purpose that the excerpt states",
                       'start the question with "Why"',
                       'put "เพราะเหตุใด" or "ทำไม" in the question'),
    QuestionForm.HOW: ("ask for a process, method or mechanism", 'start the question with "How"',
                       'end the question with "อย่างไร"'),
    QuestionForm.WHEN: ("ask for a condition or a time",
                        'start the question with "When" or "Under what condition"',
                        'put "เมื่อใด" or "ในกรณีใด" in the question'),
    QuestionForm.WHERE: ("ask for a place, part or stage", 'start the question with "Where"',
                         'put "ที่ใด" or "ส่วนใด" in the question'),
    QuestionForm.WHO: ("ask for a person, role or group", 'start the question with "Who"',
                       'put "ใคร" or "ผู้ใด" in the question'),
    QuestionForm.HOW_MUCH: ("ask for a quantity or value",
                            'start the question with "How many" or "How much"',
                            'put "เท่าใด" or "กี่" in the question'),
    QuestionForm.WHAT_IF: ("ask for a consequence or prediction",
                           'start the question with "What happens if" or "What would happen if"',
                           'state a condition with "ถ้า" or "หาก" in the question and ask '
                           '"จะเกิดอะไรขึ้น"'),
}
"""
Per form: what it asks for, and where its question words go in an English and a Thai question
(the full prompts). The wording names question words instead of showing stem patterns: given
"… ที่ใด / ส่วนใด …", Typhoon copied the ellipsis and the slash into its Thai stems. It also says
that the words belong in the question: given only 'use "เพราะเหตุใด" or "ทำไม"', Typhoon wrote
those words as the options of 4 of 5 questions in a scenario set.
"""

OPTIONS_ARE_ANSWERS = "the options are answers, never question words"
"""Closes every form instruction (form_instruction)."""

WH_WORDS = {"what", "which", "why", "how", "when", "where", "who", "whom", "whose"}
AUXILIARIES = {"is", "are", "was", "were", "do", "does", "did", "can", "could", "should",
               "would", "will", "has", "have", "had", "may", "might", "must"}
QUANTITY_AFTER_HOW = {"many", "much", "long", "often", "far", "old"}
_EN_HYPOTHETICAL = re.compile(r"\b(?:if|suppose|supposing|imagine|were)\b")
_EN_CONSEQUENCE = re.compile(r"\b(?:would|will|happen|happens|happened)\b")

THAI_FORMS: list[tuple[str, list[str]]] = [
    ("why", ["เพราะเหตุใด", "เพราะอะไร", "ทำไม", "เหตุใด", "สาเหตุใด"]),
    ("how_much", ["เท่าใด", "เท่าไร", "เท่าไหร่", "กี่"]),
    ("how", ["อย่างไร", "ยังไง", "ด้วยวิธีใด", "วิธีใด"]),
    ("when", ["เมื่อใด", "เมื่อไร", "เมื่อไหร่", "ตอนไหน", "ช่วงใด", "เวลาใด", "ขณะใด", "กรณีใด"]),
    ("where", ["ที่ไหน", "ที่ใด", "แห่งใด", "บริเวณใด", "ตำแหน่งใด", "ส่วนใด"]),
    ("who", ["ใคร", "ผู้ใด", "บุคคลใด"]),
    ("which", ["ข้อใด", "ข้อไหน"]),
    ("which", ["ใด", "ไหน"]),
    ("what", ["อะไร"]),
    ("yes_no", ["หรือไม่", "ใช่ไหม", "ไหม"]),
]
"""Thai question words per form, checked in this order: the more specific first."""

_TH_HYPOTHETICAL = ("ถ้า", "หาก", "สมมติ", "สมมุติ")
_TH_CONSEQUENCE = re.compile("จะ[^ ]*(?:อะไร|อย่างไร|เท่าใด|เท่าไร)|ผลที่ตามมา|ส่งผล")
_TH_HOW_MUCH_CLASSIFIER = re.compile("กี่(?!ยว)")


def is_thai(text: str) -> bool:
    """
    @param text any text
    @return True when Thai letters are more than 30% of its letters
    """
    letters = [c for c in text if c.isalpha()]
    thai = sum(1 for c in letters if "฀" <= c <= "๿")
    return thai > 0.3 * max(1, len(letters))


def classify(stem: str) -> tuple[str, str]:
    """
    Classifies a question stem by its question word.

    English: the first question word of the last sentence that ends with "?" (how many/much/long
    is how_much; "what happens if", or a what/how question with "if" and "would", is what_if;
    "which of the following" is which). Thai: the question words that usually close the sentence,
    most specific first (เพราะเหตุใด is why before อะไร is what); a stem with ถ้า/หาก and a question
    about what will follow is what_if.

    @param stem the question text, English or Thai
    @return (lang, form): lang "en" or "th"; form a QuestionForm value, or "yes_no",
            "completion" (a fill-in) or "other"
    """
    if is_thai(stem):
        flat = "".join(stem.split())
        if not any(word in flat for word in THAI_FORMS[0][1]) and \
                any(flat.startswith(cue) or cue in flat[:12] for cue in _TH_HYPOTHETICAL) and \
                _TH_CONSEQUENCE.search(flat):
            return "th", QuestionForm.WHAT_IF.value
        for form, words in THAI_FORMS:
            if form == "how_much":
                if any(word in flat for word in words[:3]) or _TH_HOW_MUCH_CLASSIFIER.search(flat):
                    return "th", form
                continue
            if any(word in flat for word in words):
                return "th", form
        return "th", "other"
    sentences = re.split(r"(?<=[.?!])\s+", stem.strip())
    questions = [s for s in sentences if s.strip().endswith("?")]
    question = (questions[-1] if questions else sentences[-1]).strip().lower()
    tokens = re.findall(r"[a-z']+", question)
    if not tokens:
        return "en", "other"
    if not questions and ("___" in question or question.endswith(":")):
        return "en", "completion"
    hypothetical = bool(_EN_HYPOTHETICAL.search(question) and _EN_CONSEQUENCE.search(question))
    if tokens[0] in AUXILIARIES:
        return "en", "yes_no"
    for i, token in enumerate(tokens):
        if token not in WH_WORDS:
            continue
        if token == "how" and i + 1 < len(tokens) and tokens[i + 1] in QUANTITY_AFTER_HOW:
            return "en", QuestionForm.HOW_MUCH.value
        if token in ("whom", "whose"):
            return "en", QuestionForm.WHO.value
        if token in ("what", "how") and hypothetical:
            return "en", QuestionForm.WHAT_IF.value
        return "en", token
    return "en", "other"


def stem_form(stem: str) -> QuestionForm | None:
    """
    @param stem a question stem
    @return its QuestionForm, or None when it has none (a yes/no question, a fill-in, other)
    """
    _, label = classify(stem)
    try:
        return QuestionForm(label)
    except ValueError:
        return None


EN_CUES: dict[QuestionForm, tuple[str, ...]] = {
    QuestionForm.WHY: (r"\bbecause\b", r"\btherefore\b", r"\bso that\b", r"\bin order to\b",
                       r"\bdue to\b", r"\blead(?:s)? to\b", r"\bled to\b", r"\bas a result\b",
                       r"\bcaus(?:e|es|ed)\b"),
    QuestionForm.HOW: (r"\bsteps?\b", r"\bprocess(?:es)?\b", r"\bmethods?\b",
                       r"\bby [a-z]+ing\b", r"\bfirst\b[^.]*\bthen\b", r"\bmechanism\b"),
    QuestionForm.WHEN: (r"\bif\b", r"\bwhen\b", r"\bbefore\b", r"\bafter\b", r"\bduring\b",
                        r"\bunless\b", r"\b(?:1[0-9]|20)\d\d\b", r"\bcentur(?:y|ies)\b"),
    QuestionForm.WHERE: (r"\blocated\b", r"\bregions?\b", r"\blayers?\b", r"\bpart of\b",
                         r"\bcomponents?\b"),
    QuestionForm.WHO: (r"\b(?:developed|proposed|invented|discovered|founded|written|led) by\b",
                       r"\b(?:users?|developers?|scientists?|researchers?|engineers?|designers?"
                       r"|authors?|inventors?|kings?|queens?|emperors?|presidents?)\b"),
    QuestionForm.HOW_MUCH: (r"\d", r"\bpercent\b", r"%"),
    QuestionForm.WHAT_IF: (r"\bbecause\b", r"\btherefore\b", r"\bdue to\b", r"\blead(?:s)? to\b",
                           r"\bled to\b", r"\bas a result\b", r"\bresults? in\b",
                           r"\baffect(?:s|ed)?\b", r"\bcaus(?:e|es|ed)\b"),
}
"""English cues per form (regular expressions on the lower-cased excerpt), conservative."""

TH_CUES: dict[QuestionForm, tuple[str, ...]] = {
    QuestionForm.WHY: ("เพราะ", "เนื่องจาก", "ทำให้", "จึง", "เพื่อ", "สาเหตุ"),
    QuestionForm.HOW: ("ขั้นตอน", "วิธี", "กระบวนการ", "โดยการ", "หลักการ"),
    QuestionForm.WHEN: ("ถ้า", "หาก", "เมื่อ", "กรณี", "ก่อน", "หลัง", "พ.ศ.", "ค.ศ."),
    QuestionForm.WHERE: ("บริเวณ", "พื้นที่", "ชั้น", "ส่วน", "ตำแหน่ง"),
    QuestionForm.WHO: ("ผู้*", "นัก*", "บุคคล"),
    QuestionForm.WHAT_IF: ("เพราะ", "เนื่องจาก", "ทำให้", "สาเหตุ", "ส่งผล", "ผลกระทบ"),
}
"""
Thai cues per form, matched on newmm words (qgen.text.words), so "นัก" never matches inside
"น้ำหนัก": a cue is a word sequence of the excerpt's tokens; a trailing "*" matches a word that
starts with it (ผู้ใช้, นักวิทยาศาสตร์). How much is any Arabic or Thai digit.
"""

_THAI_DIGIT = re.compile("[0-9๐-๙]")


def supported_forms(text: str, lang: str) -> dict[QuestionForm, str]:
    """
    The forms an excerpt supports, each with the cue that allowed it.

    @param text the excerpt
    @param lang "th" or "en"
    @return form -> cue (what and which always, with ALWAYS), in FORM_ORDER
    """
    found: dict[QuestionForm, str] = {QuestionForm.WHAT: ALWAYS, QuestionForm.WHICH: ALWAYS}
    if lang == "th":
        found.update(_thai_cues(text))
    else:
        lowered = text.lower()
        for form, patterns in EN_CUES.items():
            for pattern in patterns:
                match = re.search(pattern, lowered)
                if match:
                    found[form] = match.group(0)
                    break
    return {form: found[form] for form in FORM_ORDER if form in found}


def _thai_cues(text: str) -> dict[QuestionForm, str]:
    """
    @param text a Thai excerpt
    @return the forms its newmm words support, each with its cue
    """
    from qgen.text import words

    tokens = [token for token in words(text, "th") if token.strip()]
    joined = "|" + "|".join(tokens) + "|"
    found: dict[QuestionForm, str] = {}
    digit = _THAI_DIGIT.search(text)
    if digit:
        found[QuestionForm.HOW_MUCH] = digit.group(0)
    for form, cues in TH_CUES.items():
        for cue in cues:
            if cue.endswith("*"):
                prefix = cue[:-1]
                hit = next((t for t in tokens if t.startswith(prefix)), None)
            else:
                cue_tokens = _cue_tokens(cue)
                hit = cue if f"|{'|'.join(cue_tokens)}|" in joined else None
            if hit:
                found[form] = hit
                break
    return found


_CUE_TOKENS: dict[str, tuple[str, ...]] = {}


def _cue_tokens(cue: str) -> tuple[str, ...]:
    """
    @param cue a Thai cue word
    @return how newmm splits it (cached), so a cue matches the excerpt's own word sequence
    """
    if cue not in _CUE_TOKENS:
        from qgen.text import words

        _CUE_TOKENS[cue] = tuple(token for token in words(cue, "th") if token.strip()) or (cue,)
    return _CUE_TOKENS[cue]


def allocate_forms(
    slots: Sequence[tuple[Bloom, Mapping[QuestionForm, str]]
                    | tuple[Bloom, Mapping[QuestionForm, str], object]],
) -> list[tuple[QuestionForm, str]]:
    """
    Gives each single-answer slot its question form.

    A slot's candidates are the forms its chunk supports that its Bloom's level allows
    (BLOOM_FORMS); none left means what or which (the one its level allows, else both). The pick
    is the candidate furthest below its target share of the slots handed out so far
    (TARGET_SHARES), ties in FORM_ORDER. What + which never pass SHALLOW_CAP of the set while a
    deeper candidate is there. Slots that can only be what or which are handed out first, so the
    shallow budget they use up is known before the slots with a choice pick (in set order, the
    forced ones and then the rest): otherwise the first chunks would spend it and a cue-less chunk
    later would push the set past the cap anyway. Within one chunk (a slot's optional third
    element), a form not used there yet is preferred while one fits, so one call's questions
    don't all ask "why".

    @param slots per single-answer slot: its Bloom's level, its chunk's supported forms (form ->
           cue, from supported_forms) and optionally its chunk's key
    @return per slot, aligned with slots: its form and the cue that allowed it (ALWAYS for what
            and which)
    """
    total_shares = sum(TARGET_SHARES.values())
    budget = SHALLOW_CAP * len(slots)
    candidates_of: list[list[QuestionForm]] = []
    for bloom, supported, *_ in slots:
        allowed = BLOOM_FORMS.get(bloom, FORM_ORDER)
        candidates = [form for form in allowed if form in supported]
        candidates_of.append(candidates or
                             [form for form in allowed if form in SHALLOW_FORMS] or list(SHALLOW_FORMS))
    forced = [i for i, c in enumerate(candidates_of) if all(f in SHALLOW_FORMS for f in c)]
    free = [i for i in range(len(slots)) if i not in set(forced)]
    counts: Counter = Counter()
    used: dict[object, set[QuestionForm]] = {}
    picks: dict[int, tuple[QuestionForm, str]] = {}
    for handed, i in enumerate([*forced, *free], 1):
        group = slots[i][2] if len(slots[i]) > 2 else None
        here = used.setdefault(group, set()) if group is not None else set()
        candidates = [form for form in candidates_of[i] if form not in here] or candidates_of[i]
        deeper = [form for form in candidates if form not in SHALLOW_FORMS]
        shallow_used = counts[QuestionForm.WHAT] + counts[QuestionForm.WHICH]
        if deeper and shallow_used + 1 > budget:
            candidates = deeper
        best = max(candidates, key=lambda form: (TARGET_SHARES[form] / total_shares * handed
                                                 - counts[form], -FORM_ORDER.index(form)))
        counts[best] += 1
        here.add(best)
        picks[i] = (best, slots[i][1].get(best, ALWAYS))
    return [picks[i] for i in range(len(slots))]


def form_instruction(form: QuestionForm, lang: str) -> str:
    """
    @param form a question form
    @param lang the lesson language
    @return the one-line instruction the prompts put next to a slot, with the question words of
            the lesson's language, e.g. 'ask for a cause, reason or purpose that the excerpt
            states; in Thai, put "เพราะเหตุใด" or "ทำไม" in the question; the options are answers,
            never question words'
    """
    meaning, english, thai = FORM_GUIDE[form]
    if lang == "th":
        return f"{meaning}; in Thai, {thai}; {OPTIONS_ARE_ANSWERS}"
    return f"{meaning}; {english}; {OPTIONS_ARE_ANSWERS}"


def form_name(form: QuestionForm) -> str:
    """
    @param form a question form
    @return its name in feedback, e.g. "Why", "How much", "What if"
    """
    return form.value.replace("_", " ").capitalize()
