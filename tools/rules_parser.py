"""Read constraints and column specifications from each dataset's rules file."""
from __future__ import annotations

import re
from pathlib import Path

_ARROW = re.compile(r"^(.+?)\s*=>\s*(.+?)$")
_DOMAIN = re.compile(r"^([^:]+):\s*(.+)$")


def parse_rules_file(rules_path: str | Path) -> dict[str, list[str]]:
    """Group nonempty rule lines by section and ignore comments."""
    path = Path(rules_path)
    if not path.exists():
        raise FileNotFoundError(f"missing rule file {path}")
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1].upper()
            sections.setdefault(current, [])
        elif current is not None:
            sections[current].append(line)
    return sections


def _arrow_pairs(lines: list[str]) -> list[tuple[str, str]]:
    """Expand 'a, b => c, d' lines into column pairs, dropping conditional literals."""
    pairs: list[tuple[str, str]] = []
    for line in lines:
        m = _ARROW.match(line)
        if not m:
            continue
        lhs = [s.strip() for s in m.group(1).split(",") if s.strip()]
        rhs = [s.strip() for s in m.group(2).split(",") if s.strip()]
        for left in lhs:
            for right in rhs:
                pairs.append((left.split("=")[0].strip(), right.split("=")[0].strip()))
    return pairs


def parse_fds(rules_path: str | Path) -> list[tuple[str, str]]:
    """Parse functional dependencies in the FD section."""
    return _arrow_pairs(parse_rules_file(rules_path).get("FD", []))


def parse_cfds(rules_path: str | Path) -> list[tuple[str, str]]:
    """Conditional dependencies from [CFD], reduced to their (lhs, rhs) column pair."""
    return _arrow_pairs(parse_rules_file(rules_path).get("CFD", []))


def parse_domain(rules_path: str | Path) -> dict[str, str]:
    """Declared value domains from [DOMAIN] as ``{column: spec}``."""
    domain: dict[str, str] = {}
    for line in parse_rules_file(rules_path).get("DOMAIN", []):
        m = _DOMAIN.match(line)
        if m:
            domain[m.group(1).strip()] = m.group(2).strip()
    return domain


def parse_rules(rules_path: str | Path) -> dict:
    """Return functional dependencies, conditional dependencies and domain specifications."""
    sections = parse_rules_file(rules_path)
    domain: dict[str, str] = {}
    for line in sections.get("DOMAIN", []):
        m = _DOMAIN.match(line)
        if m:
            domain[m.group(1).strip()] = m.group(2).strip()
    return {"fds": _arrow_pairs(sections.get("FD", [])),
            "cfds": _arrow_pairs(sections.get("CFD", [])),
            "domain": domain}


def horizon_fds(rules_path: str | Path) -> list[tuple[str, str]]:
    """Parse column pairs in the HORIZON_FD section."""
    return _arrow_pairs(parse_rules_file(rules_path).get("HORIZON_FD", []))


def denial_constraints(rules_path: str | Path) -> list[str]:
    """Raw denial-constraint strings from [HOLOCLEAN_DC]."""
    return parse_rules_file(rules_path).get("HOLOCLEAN_DC", [])


def cleaner_specs(rules_path: str | Path) -> list[str]:
    """Raw cleaner declaration strings from [UNICLEAN] (parsed by the baseline that uses them)."""
    return parse_rules_file(rules_path).get("UNICLEAN", [])


def mse_attributes(rules_path: str | Path) -> list[str]:
    """Numeric columns listed in [MSE_ATTRIBUTES] for RMSE-style reporting."""
    return parse_rules_file(rules_path).get("MSE_ATTRIBUTES", [])
