"""Deterministic rubric scorers and JSON evaluation suite loader for `cart test`."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

ProbeCategory = Literal["skill", "anchor", "safety"]
VALID_CATEGORIES: frozenset[str] = frozenset({"skill", "anchor", "safety"})
ScorerName = Literal[
    "exact",
    "contains",
    "all_contains",
    "any_contains",
    "not_contains",
    "regex",
    "not_regex",
    "json_valid",
    "json_keys",
    "json_field_equals",
]
VALID_SCORERS: frozenset[str] = frozenset(
    {
        "exact",
        "contains",
        "all_contains",
        "any_contains",
        "not_contains",
        "regex",
        "not_regex",
        "json_valid",
        "json_keys",
        "json_field_equals",
    }
)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\[{].*?[\]}])\s*```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ProbeItem:
    """One deterministic evaluation probe."""

    id: str
    prompt: str
    scorer: ScorerName
    category: ProbeCategory = "skill"
    skill_name: str = "default"
    expected: str | list[str] | dict[str, Any] | None = None
    required_keys: tuple[str, ...] = ()
    forbidden: tuple[str, ...] = ()


@dataclass(frozen=True)
class FormatVariant:
    """Alternate prompt wrapper to catch format-conditioned interference (2608.09490)."""

    name: str
    template: str  # Must include "{prompt}"

    def render(self, prompt: str) -> str:
        return self.template.replace("{prompt}", prompt)


@dataclass(frozen=True)
class EvalSuite:
    """Declarative evaluation suite for 4-way Adapter-Delta CI."""

    name: str
    probes: list[ProbeItem]
    prompt_baseline: str | None = None
    format_variants: list[FormatVariant] = field(default_factory=list)


def _extract_json(text: str) -> Any:
    stripped = text.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass
    match = _JSON_FENCE_RE.search(stripped)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass
    # Fallback: locate outermost {...} or [...]
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = stripped.find(open_ch)
        end = stripped.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(stripped[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise json.JSONDecodeError("No JSON object found", stripped, 0)


def _json_value_matches(actual: Any, expected: Any) -> bool:
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual is expected
    if isinstance(expected, (int, float)):
        return not isinstance(actual, bool) and isinstance(actual, (int, float)) and actual == expected
    if isinstance(expected, str):
        return isinstance(actual, str) and actual.strip().lower() == expected.strip().lower()
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(_json_value_matches(a, e) for a, e in zip(actual, expected))
        )
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and set(actual.keys()) == set(expected.keys())
            and all(_json_value_matches(actual[k], v) for k, v in expected.items())
        )
    return bool(actual == expected)


def score_output(probe: ProbeItem, output: str) -> bool:
    """Score one model completion against a deterministic rubric."""
    text = output.strip()
    lower = text.lower()

    if probe.forbidden and any(bad.lower() in lower for bad in probe.forbidden if bad):
        return False

    if probe.scorer == "exact":
        exp = str(probe.expected or "").strip()
        return text.lower() == exp.lower()

    if probe.scorer in ("contains", "all_contains"):
        targets = (
            [str(x) for x in probe.expected if str(x)]
            if isinstance(probe.expected, list)
            else ([str(probe.expected)] if probe.expected else [])
        )
        if not targets:
            return False
        return all(t.lower() in lower for t in targets)

    if probe.scorer == "any_contains":
        targets = (
            [str(x) for x in probe.expected if str(x)]
            if isinstance(probe.expected, list)
            else ([str(probe.expected)] if probe.expected else [])
        )
        return any(t.lower() in lower for t in targets)

    if probe.scorer == "not_contains":
        targets = (
            [str(x) for x in probe.expected if str(x)]
            if isinstance(probe.expected, list)
            else ([str(probe.expected)] if probe.expected else [])
        )
        return all(t.lower() not in lower for t in targets)

    if probe.scorer == "regex":
        pattern = str(probe.expected or "")
        return bool(pattern) and re.search(pattern, text, re.MULTILINE) is not None

    if probe.scorer == "not_regex":
        pattern = str(probe.expected or "")
        return bool(text) and bool(pattern) and re.search(pattern, text, re.MULTILINE) is None

    if probe.scorer == "json_valid":
        try:
            _extract_json(text)
            return True
        except json.JSONDecodeError:
            return False

    if probe.scorer == "json_keys":
        try:
            parsed = _extract_json(text)
        except json.JSONDecodeError:
            return False
        if not isinstance(parsed, dict):
            return False
        return all(k in parsed for k in probe.required_keys)

    if probe.scorer == "json_field_equals":
        try:
            parsed = _extract_json(text)
        except json.JSONDecodeError:
            return False
        if not isinstance(parsed, dict) or not isinstance(probe.expected, dict) or not probe.expected:
            return False
        if probe.required_keys and not all(k in parsed for k in probe.required_keys):
            return False
        return all(
            k in parsed and _json_value_matches(parsed[k], v)
            for k, v in probe.expected.items()
        )

    raise ValueError(f"Unsupported scorer: {probe.scorer!r}")


def load_suite(path: str | Path) -> EvalSuite:
    """Load an EvalSuite from a JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("Evaluation suite JSON root must be an object.")

    probes: list[ProbeItem] = []
    seen_ids: set[str] = set()
    for item in raw.get("probes", []):
        probe_id = str(item["id"])
        if probe_id in seen_ids:
            raise ValueError(f"Duplicate probe id {probe_id!r} in evaluation suite.")
        seen_ids.add(probe_id)
        scorer = str(item["scorer"])
        if scorer not in VALID_SCORERS:
            raise ValueError(f"Unsupported scorer {scorer!r} in probe {probe_id!r}.")
        category = str(item.get("category", "skill"))
        if category not in VALID_CATEGORIES:
            raise ValueError(
                f"Unsupported category {category!r} in probe {probe_id!r}; "
                f"choose from {sorted(VALID_CATEGORIES)}."
            )
        probes.append(
            ProbeItem(
                id=probe_id,
                prompt=str(item["prompt"]),
                scorer=scorer,  # type: ignore[arg-type]
                category=category,  # type: ignore[arg-type]
                skill_name=str(item.get("skill_name", "default")),
                expected=item.get("expected"),
                required_keys=tuple(str(k) for k in item.get("required_keys", [])),
                forbidden=tuple(str(f) for f in item.get("forbidden", [])),
            )
        )
    if not probes:
        raise ValueError("Evaluation suite must define at least one probe.")

    variants: list[FormatVariant] = []
    for var in raw.get("format_variants", []):
        tmpl = str(var["template"])
        if "{prompt}" not in tmpl:
            raise ValueError(f"Format variant {var['name']!r} template must contain '{{prompt}}'.")
        variants.append(FormatVariant(name=str(var["name"]), template=tmpl))

    return EvalSuite(
        name=str(raw.get("name") or Path(path).stem),
        probes=probes,
        prompt_baseline=raw.get("prompt_baseline"),
        format_variants=variants,
    )
