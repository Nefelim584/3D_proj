"""Independent acceptance inputs for the assembly pipeline.

Two sources can describe what the user asked for:

* :func:`read_requirements` loads a hand-authored requirements file. It is the
  only source a strict acceptance run may use; without a file the run stops
  before any model call.
* :func:`requirements_from_prompt` conservatively derives advisory checks from
  explicit whole-object quantities in the prompt. It never guesses part IDs,
  shape or tolerances, and its result can never satisfy strict acceptance.

The versioned corpus under ``benchmarks/assembly_v1`` pairs each prompt with a
hand-written requirements file. :func:`load_corpus` validates that fixture set
without running a model or Blender.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from .assembly_constraints import Constraint, Count, Exact, Preference
from .assembly_limits import MAX_PART_LENGTH_M, check_prompt_budget
from .assembly_quality import AssemblyRequirements
from .units import parse_length
from .wire_json import read_json_object

__all__ = [
    "MAX_REQUIREMENTS_BYTES",
    "AssemblyCorpus",
    "CorpusCandidate",
    "CorpusCase",
    "CorpusExpectation",
    "CorpusVerdict",
    "load_corpus",
    "read_requirements",
    "requirements_from_prompt",
]

MAX_REQUIREMENTS_BYTES = 65_536
_MAX_CORPUS_BYTES = 1_048_576
_MAX_CORPUS_CASES = 64
_CASE_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
CorpusVerdict = Literal["ok", "failed", "unverified"]
_VERDICTS = frozenset({"ok", "failed", "unverified"})


def read_requirements(path: Path | None, *, strict: bool) -> AssemblyRequirements | None:
    """Load hand-authored requirements, or fail before any model call.

    ``path is None`` is only acceptable in research mode (``strict=False``),
    where the caller must report conformance as ``unverified``.  An I/O failure
    propagates as :class:`OSError`; malformed, oversized or schema-invalid
    content raises :class:`ValueError`.
    """
    if path is None:
        if strict:
            raise ValueError("strict acceptance requires an independent requirements file")
        return None
    data = read_json_object(Path(path), max_bytes=MAX_REQUIREMENTS_BYTES)
    try:
        return AssemblyRequirements.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"invalid requirements file {path}: {exc}") from None


@dataclass(frozen=True, slots=True)
class CorpusExpectation:
    """The verdict and per-check statuses a candidate must reproduce."""

    status: CorpusVerdict
    checks: dict[str, str]


@dataclass(frozen=True, slots=True)
class CorpusCandidate:
    """A validated scene document with its known expected verdict."""

    kind: str
    source: str
    scene: dict[str, Any]
    expected: CorpusExpectation


@dataclass(frozen=True, slots=True)
class CorpusCase:
    """One prompt with its independently authored checks and candidates."""

    id: str
    prompt: str
    requirements: AssemblyRequirements
    expected_verdict: CorpusVerdict | None = None
    candidates: dict[str, CorpusCandidate] | None = None


@dataclass(frozen=True, slots=True)
class AssemblyCorpus:
    """A validated, versioned prompt/requirements fixture set."""

    path: Path
    schema_version: int
    cases: tuple[CorpusCase, ...]


_CANDIDATE_KINDS = frozenset({"conforming", "known_negative"})
_CHECK_STATUSES = frozenset({"ok", "failed", "unverified"})


def load_corpus(path: Path) -> AssemblyCorpus:
    """Read ``{"schema_version": 1, "cases": [...]}`` and validate every case.

    ``requirements`` is a path relative to the corpus file, confined to that
    directory. ``candidates`` optionally maps ``conforming``/``known_negative``
    to candidate fixture paths (again relative and confined). A candidate
    fixture is ``{"schema_version": 1, "case_id", "kind", "source", "scene",
    "expected": {"status", "checks"}}`` where ``scene`` is the existing A4
    scene document. Everything is validated here so a runner never has to
    trust paths or shapes read from disk.
    """
    corpus_path = Path(path).resolve()
    data = read_json_object(corpus_path, max_bytes=_MAX_CORPUS_BYTES)
    unknown = set(data) - {"schema_version", "cases"}
    if unknown:
        raise ValueError(f"corpus has unexpected field(s): {', '.join(sorted(unknown))}")
    if data.get("schema_version") != 1:
        raise ValueError("corpus schema_version must be the integer 1")
    raw_cases = data.get("cases")
    if not isinstance(raw_cases, list) or not 1 <= len(raw_cases) <= _MAX_CORPUS_CASES:
        raise ValueError(f"corpus.cases must be a list of 1 to {_MAX_CORPUS_CASES} cases")
    base = corpus_path.parent
    cases: list[CorpusCase] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_cases):
        where = f"corpus.cases[{index}]"
        if not isinstance(raw, dict):
            raise ValueError(f"{where} must be an object")
        unknown = set(raw) - {"id", "prompt", "requirements", "expected_verdict", "candidates"}
        if unknown:
            raise ValueError(f"{where} has unexpected field(s): {', '.join(sorted(unknown))}")
        case_id = raw.get("id")
        if not isinstance(case_id, str) or _CASE_ID.fullmatch(case_id) is None:
            raise ValueError(f"{where}.id must match {_CASE_ID.pattern}")
        if case_id in seen:
            raise ValueError(f"{where}.id {case_id!r} is duplicated")
        seen.add(case_id)
        prompt = raw.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{where}.prompt must be a non-empty string")
        try:
            check_prompt_budget(prompt)
        except ValueError as exc:
            raise ValueError(f"{where}.prompt: {exc}") from None
        requirements = _corpus_requirements(raw.get("requirements"), base, where)
        verdict = raw.get("expected_verdict")
        if verdict is not None and verdict not in _VERDICTS:
            raise ValueError(f"{where}.expected_verdict must be one of {', '.join(sorted(_VERDICTS))}")
        candidates = _corpus_candidates(raw.get("candidates"), base, where, case_id, prompt)
        cases.append(CorpusCase(case_id, prompt, requirements, verdict, candidates))
    return AssemblyCorpus(corpus_path, 1, tuple(cases))


def _corpus_candidates(
    value: object,
    base: Path,
    where: str,
    case_id: str,
    prompt: str,
) -> dict[str, CorpusCandidate] | None:
    if value is None:
        return None
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{where}.candidates must be a non-empty object")
    unknown = set(value) - _CANDIDATE_KINDS
    if unknown:
        raise ValueError(f"{where}.candidates has unexpected field(s): {', '.join(sorted(unknown))}")
    loaded: dict[str, CorpusCandidate] = {}
    for kind, relative in value.items():
        label = f"{where}.candidates[{kind!r}]"
        fixture_path = _confined_path(relative, base, label)
        try:
            fixture = read_json_object(fixture_path, max_bytes=_MAX_CORPUS_BYTES)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{label}: {exc}") from None
        loaded[kind] = _candidate_fixture(fixture, label, case_id, kind, prompt)
    return loaded


def _candidate_fixture(
    fixture: dict[str, Any],
    label: str,
    case_id: str,
    kind: str,
    prompt: str,
) -> CorpusCandidate:
    unknown = set(fixture) - {"schema_version", "case_id", "kind", "source", "scene", "expected"}
    if unknown:
        raise ValueError(f"{label} has unexpected field(s): {', '.join(sorted(unknown))}")
    if fixture.get("schema_version") != 1:
        raise ValueError(f"{label}.schema_version must be the integer 1")
    if fixture.get("case_id") != case_id:
        raise ValueError(f"{label}.case_id must be {case_id!r}")
    if fixture.get("kind") != kind:
        raise ValueError(f"{label}.kind must be {kind!r}")
    if fixture.get("source") != "authored":
        raise ValueError(f"{label}.source must be 'authored'; recorded replies stay outside the corpus")
    scene = fixture.get("scene")
    if not isinstance(scene, dict):
        raise ValueError(f"{label}.scene must be an object")
    # Imported here so strict-requirements startup stays light: only corpus
    # validation needs the full scene contract.
    from .assembly_export import parse_scene_document

    try:
        parsed = parse_scene_document(scene)
    except ValueError as exc:
        raise ValueError(f"{label}.scene is invalid: {exc}") from None
    if parsed.prompt != prompt:
        raise ValueError(f"{label}.scene prompt must equal the corpus prompt")
    expected = fixture.get("expected")
    if not isinstance(expected, dict) or set(expected) != {"status", "checks"}:
        raise ValueError(f"{label}.expected must contain exactly status and checks")
    status = expected["status"]
    if status not in _VERDICTS:
        raise ValueError(f"{label}.expected.status must be one of {', '.join(sorted(_VERDICTS))}")
    checks = expected["checks"]
    if not isinstance(checks, dict) or not checks:
        raise ValueError(f"{label}.expected.checks must be a non-empty object")
    for check_id, check_status in checks.items():
        if not isinstance(check_id, str) or not check_id:
            raise ValueError(f"{label}.expected.checks has an empty check ID")
        if check_status not in _CHECK_STATUSES:
            raise ValueError(f"{label}.expected.checks[{check_id!r}] has an invalid status")
    return CorpusCandidate(kind, "authored", scene, CorpusExpectation(status, dict(checks)))


def _corpus_requirements(value: object, base: Path, where: str) -> AssemblyRequirements:
    if isinstance(value, dict):
        try:
            return AssemblyRequirements.model_validate(value)
        except ValidationError as exc:
            raise ValueError(f"{where}.requirements: {exc}") from None
    path = _confined_path(value, base, f"{where}.requirements")
    try:
        requirements = read_requirements(path, strict=True)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{where}.requirements: {exc}") from None
    assert requirements is not None
    return requirements


def _confined_path(value: object, base: Path, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty relative path")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{label} must stay inside {base}")
    candidate = (base / relative).resolve()
    if not candidate.is_relative_to(base):
        raise ValueError(f"{label} must stay inside {base}")
    return candidate


# ─── Deterministic prompt extraction ────────────────────────────────────────
#
# Only explicit, whole-object quantities are extracted. Part-scoped sizes are
# skipped (A12 owns per-part geometry); guessed part IDs, tolerances, shape,
# finish, texture and joint placement become explicit ``unverified`` checks
# instead of criteria a generator could satisfy by accident.

_UNIT_NAMES = {
    "millimetre": "mm", "millimeter": "mm", "мм": "mm",
    "centimetre": "cm", "centimeter": "cm", "см": "cm",
    "metre": "m", "meter": "m", "м": "m",
}
_UNIT_ALT = r"(?:millimet(?:re|er)s?|centimet(?:re|er)s?|met(?:re|er)s?|mm|cm|m|мм|см|м)"
_NUMBER = r"\d+(?:[.,]\d+)?"

_SIZE_SUFFIX = re.compile(
    rf"(?P<value>{_NUMBER})\s*(?P<unit>{_UNIT_ALT})\s*(?:-|\s)?\s*"
    rf"(?:overall\s+)?(?P<axis>wide|deep|tall|high|width|depth|height)\b",
    re.IGNORECASE,
)
_SIZE_PREFIX = re.compile(
    rf"\b(?:(?:overall|общая|габаритная)\s+)?(?P<axis>width|depth|height|ширина|глубина|высота)"
    rf"\s*(?:of|is|equals|=|:)?\s*"
    rf"(?P<value>{_NUMBER})\s*(?P<unit>{_UNIT_ALT})\b",
    re.IGNORECASE,
)
_TRIPLE_SIZE = re.compile(
    rf"\b(?:size|dimensions?|размеры|габариты)\s*(?:of|is|equals|=|:)?\s*"
    rf"(?P<a>{_NUMBER})\s*(?P<ua>{_UNIT_ALT})?\s*[xх×]\s*"
    rf"(?P<b>{_NUMBER})\s*(?P<ub>{_UNIT_ALT})?\s*[xх×]\s*"
    rf"(?P<c>{_NUMBER})\s*(?P<uc>{_UNIT_ALT})\b",
    re.IGNORECASE,
)
_AXIS_FOR_WORD = {
    "wide": "x",
    "width": "x",
    "deep": "y",
    "depth": "y",
    "tall": "z",
    "high": "z",
    "height": "z",
    "ширина": "x",
    "глубина": "y",
    "высота": "z",
}
_GLOBAL_MARKER = re.compile(
    r"\b(?:overall|total|in total|whole|entire|footprint|envelope|общая|общие|габаритная|габариты)\b", re.IGNORECASE,
)
_NEGATION = re.compile(r"\b(?:not|never|without|no longer|excluding|exclude|не|без|кроме)\b", re.IGNORECASE)
_HEDGE = re.compile(
    r"\b(?:about|approximately|approx\.?|roughly|around|circa|nearly|almost|nominal(?:ly)?|"
    r"at least|at most|no more than|no less than|up to|minimum|maximum|between|or so|"
    r"plus or minus|примерно|около|приблизительно|слегка|минимум|максимум|от|до)\b|[±~≈]",
    re.IGNORECASE,
)
_RANGE_TAIL = re.compile(r"\d\s*(?:-|–|—|to|through)\s*$", re.IGNORECASE)
_PART_SCOPE = re.compile(r"\b(?:each|every|per|apiece|separate(?:ly)?|individual)\b", re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.!?](?=\s|$)|\n")
_CLAUSE_END = re.compile(r"[,;](?=\s|$)|[.!?](?=\s|$)|\n")

_COUNT_WORDS = {
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}
_COUNT = re.compile(
    r"\b(?P<count>two|three|four|five|six|seven|eight|nine|ten|\d+)\s+"
    r"(?P<noun>[a-z][a-z-]{2,})\b",
    re.IGNORECASE,
)
_COUNT_NOUN_STOP = frozenset(
    {
        "mm",
        "cm",
        "metre",
        "metres",
        "meter",
        "meters",
        "millimetre",
        "millimetres",
        "millimeter",
        "millimeters",
        "centimetre",
        "centimetres",
        "centimeter",
        "centimeters",
        "inch",
        "inches",
        "foot",
        "feet",
        "degree",
        "degrees",
        "second",
        "seconds",
        "minute",
        "minutes",
        "hour",
        "hours",
        "percent",
        "times",
        "equal",
        "identical",
        "separate",
        "individual",
        "same",
        "matching",
        "opposite",
        "diagonal",
        "parallel",
        "perpendicular",
        "stacked",
        "stackable",
    }
)
_FINISH = re.compile(
    r"\b(?:matte|matt|glossy|satin|polished|brushed|painted|varnished|oiled|waxed|stained|"
    r"lacquered|unfinished|red|blue|green|yellow|black|white|grey|gray|brown|orange|beige|"
    r"cream|silver|gold|brass|copper|oak|walnut|pine|maple|birch|plywood|wooden|timber|wood|"
    r"steel|aluminium|aluminum|chrome|glass|leather|fabric|felt|ceramic|concrete|marble|"
    r"granite|plastic)\b",
    re.IGNORECASE,
)
_SHAPE = re.compile(
    r"\b(?:asymmetric(?:al)?|symmetric(?:al)?|tapered|curved|rounded|elliptical|circular|round|"
    r"arched|domed|contoured|sculpted)\b",
    re.IGNORECASE,
)
_JOINT = re.compile(
    r"\b(?:butt|miter(?:ed)?|lap|dado|mortise|tenon)\s+joint\b"
    r"|\b(?:in|at|near)\s+the\s+(?:middle|centre|center|end)\b"
    r"|\b(?:rear|front|top|bottom|left|right|inner|outer)\s+edge\b"
    r"|\b(?:centred|centered|centrally|flush|offset|inset|underside|short axis|long axis)\b",
    re.IGNORECASE,
)
_PROFILE = re.compile(r"\b(?:diameter|radius|circumference)\b", re.IGNORECASE)
_PATTERN = re.compile(r"\b(noise|noisy|bands|banded|weave|woven)\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class _SizeMention:
    axis: str
    meters: float
    text: str


def requirements_from_prompt(prompt: str) -> AssemblyRequirements | None:
    """Derive advisory checks from explicit whole-object quantities.

    A size becomes a whole-assembly check only when its own clause says so:
    it carries an explicit global marker (``overall``, ``total``, ``whole``,
    ``entire``, ``footprint``, ``envelope``), continues such a listing, or is a
    ``size``/``dimensions`` triple that is itself marked as overall. A bare
    ``1.2 m wide`` is not treated as the overall width. Hedged, ranged,
    negated, ambiguous or conflicting values produce an ``unverified`` check,
    so a strict run cannot be satisfied by guessing; part-scoped sizes are
    skipped because A12 owns per-part geometry. Stated conditions the
    deterministic parser cannot verify (repeated part counts, finish, shape,
    texture, joint placement, profile dimensions) are likewise
    ``unverified``.

    Recognizes English and explicitly marked Russian overall dimensions.
    Unrecognized descriptions never become guessed numeric constraints.

    Returns ``None`` when the prompt yields no check. The result is advisory
    and must never be used to satisfy strict acceptance without a file.
    """
    if not isinstance(prompt, str):
        raise ValueError("prompt must be a string")
    check_prompt_budget(prompt)

    checks: list[dict[str, Any]] = []
    mentions, problems = _size_mentions(prompt)
    by_axis: dict[str, dict[float, _SizeMention]] = {"x": {}, "y": {}, "z": {}}
    for mention in mentions:
        by_axis[mention.axis].setdefault(round(mention.meters, 9), mention)
    for axis in "xyz":
        values = by_axis[axis]
        if len(values) == 1:
            value = next(iter(values))
            if 0 < value <= MAX_PART_LENGTH_M:
                checks.append({"id": f"prompt-size-{axis}", "kind": "size", "axis": axis, "meters": value})
                continue
            problems.append(f"out-of-range overall {axis} size {value:g} m")
        elif len(values) > 1:
            stated = ", ".join(f"{value:g} m" for value in values)
            problems.append(f"conflicting overall {axis} sizes: {stated}")
    if problems:
        checks.append(
            _unverified_check(
                "prompt-dimensions",
                "stated overall sizes are not unambiguous: " + _join(problems),
            )
        )

    count_text = _repeated_counts(prompt)
    if count_text:
        checks.append(
            _unverified_check(
                "prompt-repeats",
                "repeated part quantities cannot be checked without part IDs: " + _join(count_text),
            )
        )

    # Finish and colour are not quantities: which parts they cover is stated
    # in prose, so they stay advisory instead of becoming a whole-object check
    # that could wrongly fail a mixed-material design.
    finish = _matched_terms(_FINISH, prompt)
    if finish:
        checks.append(
            _unverified_check(
                "prompt-finish",
                "finish or colour is not verified by geometry: " + _join(finish),
            )
        )
    shape = _matched_terms(_SHAPE, prompt)
    if shape:
        checks.append(
            _unverified_check(
                "prompt-shape",
                "shape is not verified without A12 shape checks: " + _join(shape),
            )
        )
    joint = _matched_terms(_JOINT, prompt)
    if joint:
        checks.append(
            _unverified_check(
                "prompt-joint",
                "joint placement is not verified without A12 joint checks: " + _join(joint),
            )
        )
    patterns = _matched_terms(_PATTERN, prompt)
    if patterns:
        checks.append(
            _unverified_check(
                "prompt-texture",
                "a named texture pattern is not verified without A12 texture checks: " + _join(patterns),
            )
        )
    profile = _matched_terms(_PROFILE, prompt)
    if profile:
        checks.append(
            _unverified_check(
                "prompt-profile",
                "profile dimensions are not covered by whole-axis size checks: " + _join(profile),
            )
        )

    if not checks:
        return None
    return AssemblyRequirements.model_validate({"schema_version": 1, "checks": checks})


_QUANTITY = re.compile(
    r"(?<![\d.,])\b(?P<count>one|two|three|four|five|six|seven|eight|nine|ten|\d{1,4})\s+"
    r"(?P<noun>parts|pieces|instances|детал(?:и|ей|ь)|экземпляр(?:а|ов)?|[a-z]{3,}s|[а-яё]{3,})\b", re.I,
)
_TOTAL_NOUN = re.compile(r"parts|pieces|instances|детал(?:и|ей|ь)|экземпляр(?:а|ов)?", re.I)
_ALTERNATIVE = re.compile(r"\b(?:or|either|или|либо)\b", re.I)


def prompt_constraints(prompt: str) -> list[tuple[Constraint, str]]:
    """Only explicit overall spans and quantities have an unambiguous measurement target."""
    checks: list[tuple[Constraint, str]] = []
    quantities: dict[str, int] = {}
    for sentence in _sentences(prompt):
        if _ALTERNATIVE.search(sentence):
            checks.append((Preference(id=f"text-{len(checks)}", kind="preference", detail=sentence.strip()[:400]),
                           sentence))
            continue
        problems: list[str] = []
        for mention in _sentence_mentions(sentence, problems):
            checks.append((Exact.model_validate({
                "id": f"text-{len(checks)}", "kind": "exact", "axis": mention.axis, "meters": mention.meters,
            }), mention.text))
        if problems:
            checks.append((Preference(id=f"text-{len(checks)}", kind="preference", detail=_join(problems)), sentence))
        for match in _QUANTITY.finditer(sentence):
            noun = match["noun"].lower()
            prefix = _clause_prefix(sentence, match.start())
            if noun in _COUNT_NOUN_STOP or _HEDGE.search(prefix) or _NEGATION.search(prefix):
                continue
            raw = match["count"].lower()
            count = int(raw) if raw.isdigit() else _COUNT_WORDS.get(raw, 1)
            if _TOTAL_NOUN.fullmatch(noun):
                checks.append((Count(id=f"text-{len(checks)}", kind="count", count=count), match[0]))
            elif re.match(r"\s*(?:[,;.]|$|and\b|и\b)", sentence[match.end():], re.I):
                # Repeated, identical nouns only. Do not invent a singular ID or bind it to a mesh.
                prior = quantities.setdefault(noun, count)
                if prior != count:
                    raise ValueError(f"conflicting counts for {noun}: {prior} and {count}; "
                                     "specify a single count or name the separate groups")
                detail = f"quantity without an explicit design ID: {match[0][:300]}"
                checks.append((Preference(id=f"text-{len(checks)}", kind="preference", detail=detail), match[0]))
    return checks


def _size_mentions(prompt: str) -> tuple[list[_SizeMention], list[str]]:
    mentions: list[_SizeMention] = []
    problems: list[str] = []
    for sentence in _sentences(prompt):
        mentions.extend(_sentence_mentions(sentence, problems))
    return mentions, problems


def _sentence_mentions(sentence: str, problems: list[str]) -> list[_SizeMention]:
    """Accept a size only from an explicit whole-object claim."""
    sizes = _sentence_sizes(sentence)
    found: list[_SizeMention] = []
    previous: _RawSize | None = None
    previous_whole = False
    for raw in sizes:
        gap = sentence[previous.end : raw.start] if previous is not None else ""
        # A "dimensions" triple is explicit only when it is itself marked as
        # the object's overall size ("total dimensions ..."); otherwise it may
        # describe one part ("a stool with a seat size 35 x 35 x 3 cm").
        triple = raw.triple and bool(_GLOBAL_MARKER.search(raw.prefix) or _GLOBAL_MARKER.search(raw.text))
        explicit = (
            triple
            or bool(_GLOBAL_MARKER.search(raw.text))
            or (not _part_words(raw.tail) and bool(_GLOBAL_MARKER.search(raw.tail)))
        )
        if (_HEDGE.search(raw.prefix) or _HEDGE.search(raw.tail) or _RANGE_TAIL.search(raw.prefix)
                or re.match(r"\s*(?:[-–—]|to\b|through\b|до\b)", raw.tail, re.IGNORECASE)):
            _remember(problems, f"hedged or ranged size {raw.text!r}")
            previous, previous_whole = raw, False
            continue
        if _NEGATION.search(raw.prefix) or _NEGATION.search(raw.tail):
            _remember(problems, f"negated size {raw.text!r}")
            previous, previous_whole = raw, False
            continue
        if not explicit and (_PART_SCOPE.search(raw.prefix) or _part_words(raw.prefix)):
            # A part dimension says nothing about the whole object, so it is
            # simply not an overall check (A12 covers per-part geometry).
            previous, previous_whole = raw, False
            continue
        # "overall width 1.2 m, depth 0.7 m and height 0.6 m": a bare
        # continuation continues the listing the explicit clause started.
        continuation = triple or (previous_whole and not _part_words(gap) and not _part_words(raw.tail))
        if not (explicit or continuation):
            _remember(problems, f"size {raw.text!r} is not an explicit whole-object dimension")
            previous, previous_whole = raw, False
            continue
        meters = _to_meters(raw.value, raw.unit)
        if meters is None:
            _remember(problems, f"unreadable size {raw.text!r}")
            previous, previous_whole = raw, False
            continue
        found.append(_SizeMention(raw.axis, meters, raw.text))
        previous, previous_whole = raw, True
    return found


# Words that may surround a whole-object size without naming another part.
_STRUCTURAL = frozenset(
    {
        "and",
        "plus",
        "with",
        "of",
        "is",
        "equals",
        "equal",
        "at",
        "in",
        "the",
        "a",
        "an",
        "overall",
        "total",
        "whole",
        "entire",
        "footprint",
        "envelope",
        "width",
        "depth",
        "height",
        "wide",
        "deep",
        "high",
        "tall",
        "long",
        "length",
        "size",
        "sizes",
        "dimension",
        "dimensions",
        "x",
        "by",
        "mm",
        "millimetre",
        "millimetres",
        "millimeter",
        "millimeters",
        "cm",
        "centimetre",
        "centimetres",
        "centimeter",
        "centimeters",
        "m",
        "metre",
        "metres",
        "meter",
        "meters",
    }
)
_WORD = re.compile(r"[A-Za-zА-Яа-яЁё]+")


@dataclass(frozen=True, slots=True)
class _RawSize:
    axis: str
    value: str
    unit: str
    prefix: str
    tail: str
    text: str
    triple: bool
    start: int
    end: int


def _part_words(text: str) -> list[str]:
    return [word.lower() for word in _WORD.findall(text) if word.lower() not in _STRUCTURAL]


def _remember(items: list[str], item: str) -> None:
    if item not in items:
        items.append(item)


def _sentence_sizes(sentence: str) -> list[_RawSize]:
    """Yield size mentions in reading order, including their exact spans."""
    found: list[_RawSize] = []
    spans: list[tuple[int, int]] = []
    for match in _TRIPLE_SIZE.finditer(sentence):
        prefix = _clause_prefix(sentence, match.start())
        tail = _clause_tail(sentence, match.end())
        text = _snippet(match.group(0))
        last_unit = match.group("uc")
        spans.append((match.start(), match.end()))
        for axis, value_group, unit_group in (("x", "a", "ua"), ("y", "b", "ub"), ("z", "c", "uc")):
            found.append(
                _RawSize(
                    axis,
                    match.group(value_group),
                    match.group(unit_group) or last_unit,
                    prefix,
                    tail,
                    text,
                    True,
                    match.start(),
                    match.end(),
                )
            )
    for pattern in (_SIZE_SUFFIX, _SIZE_PREFIX):
        for match in pattern.finditer(sentence):
            if any(start <= match.start() < end for start, end in spans):
                continue
            found.append(
                _RawSize(
                    _AXIS_FOR_WORD[match.group("axis").lower()],
                    match.group("value"),
                    match.group("unit"),
                    _clause_prefix(sentence, match.start()),
                    _clause_tail(sentence, match.end()),
                    _snippet(match.group(0)),
                    False,
                    match.start(),
                    match.end(),
                )
            )
    found.sort(key=lambda item: item.start)
    # A mention's tail ends where the next mention starts, so a marker after a
    # later value never leaks backwards onto an earlier one.
    bounded: list[_RawSize] = []
    for index, item in enumerate(found):
        limit = found[index + 1].start if index + 1 < len(found) else len(sentence)
        tail = sentence[item.end : limit]
        cut = _CLAUSE_END.search(tail)
        if cut is not None:
            tail = tail[: cut.start()]
        bounded.append(replace(item, tail=tail))
    return bounded


def _to_meters(value: str, unit: str) -> float | None:
    key = unit.lower()
    if key.endswith("s"):
        key = key[:-1]
    meters = round(parse_length(value.replace(",", ".") + _UNIT_NAMES.get(key, key)), 12)
    return meters if meters > 0 else None


def _repeated_counts(prompt: str) -> list[str]:
    found: list[str] = []
    for match in _COUNT.finditer(prompt):
        noun = match.group("noun").lower()
        if noun in _COUNT_NOUN_STOP:
            continue
        raw = match.group("count").lower()
        if raw not in _COUNT_WORDS and not (raw.isdigit() and len(raw) <= 2 and 2 <= int(raw) <= 10):
            continue
        if _NEGATION.search(_clause_prefix(prompt, match.start())):
            continue
        clause = _snippet(_clause_at(prompt, match.start()))
        if clause and clause not in found:
            found.append(clause)
    return found


def _matched_terms(pattern: re.Pattern[str], prompt: str) -> list[str]:
    terms: list[str] = []
    for match in pattern.finditer(prompt):
        if _NEGATION.search(_clause_prefix(prompt, match.start())):
            continue
        term = " ".join(match.group(0).split()).lower()
        if term not in terms:
            terms.append(term)
    return terms


def _sentences(text: str) -> list[str]:
    sentences: list[str] = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        sentences.append(text[start : match.start()])
        start = match.end()
    sentences.append(text[start:])
    return [sentence for sentence in sentences if sentence.strip()]


def _clause_prefix(text: str, position: int) -> str:
    return text[_span_start(text, position) : position]


def _clause_tail(text: str, position: int) -> str:
    match = _CLAUSE_END.search(text, position)
    return text[position : match.start()] if match else text[position:]


def _clause_at(text: str, position: int) -> str:
    start = _span_start(text, position)
    match = _CLAUSE_END.search(text, position)
    return text[start : match.start()] if match else text[start:]


def _span_start(text: str, position: int) -> int:
    start = 0
    for match in _CLAUSE_END.finditer(text, 0, position):
        start = match.end()
    return start


def _snippet(text: str) -> str:
    return " ".join(text.split()).strip(" .,;:")


def _join(items: Iterable[str], limit: int = 280) -> str:
    text = "; ".join(item for item in items if item)
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _unverified_check(check_id: str, detail: str) -> dict[str, Any]:
    return {"id": check_id, "kind": "unverified", "detail": detail[:400]}
