"""Extract identifiers, standards and numbers-with-units so BM25 can match them exactly.

Each hit emits the original token plus normalised variants (no punctuation, bare number)."""
from __future__ import annotations

import re

_PATTERNS = {
    # ASME Y14.5-2018, ASME Y14.1M-2012, MIL-STD-100, ISO 2768-1, DOD 5220.22-M, KSC-GP-435
    "standard": re.compile(
        r"\b(ASME|ANSI|ISO|IEC|MIL(?:-STD|-PRF|-DTL|-HDBK)?|DOD|DoD|NASA|KSC|ASTM|IEEE|SAE|AWS|NIST|AIA|NAS|UFC|UFGS|AEC|CAD|NCS)"
        r"[- ]?([A-Z]{0,3}\d+[A-Z]?(?:[.\-]\d+)*[A-Z]?(?:-\d{4})?)\b"
    ),
    # drawing / part numbers: 79K12345, 82K-12345, SK12345, 1234-567-89 (three groups, not phone numbers)
    "drawing_number": re.compile(r"\b(\d{2}K-?\d{4,6}|[A-Z]{1,3}-?\d{5,}|\d{3,}-\d{3,}-\d+)\b"),
    # numbers with unambiguous units (any number) ...
    "measure": re.compile(
        r"\b(\d+(?:\.\d+)?)\s?(mm|cm|inch|inches|ft|µm|um|µin|N[·.]?m|Nm|lbf|psi|ksi|MPa|GPa|kPa|kg|°[CF]?|deg|degrees|%|rad|Hz|kHz|MHz|kW)\b"
    ),
    # ... and ambiguous short units only when the number has a decimal point (0.005 in, 2.5 m)
    "measure_short": re.compile(r"\b(\d+\.\d+)\s?(in|m|g|lb|Pa|V|A|W)\b"),
    # thread callouts: M10x1.5, 1/4-20, 3/8-16 UNC
    "thread": re.compile(r"\b(M\d{1,3}(?:[xX]\d+(?:\.\d+)?)?|\d/\d{1,2}-\d{1,2}(?:\s?UN[CF]?)?)\b"),
    # sheet sizes / scales: "D size", "ANSI D", "1:2", "1/4\" = 1'-0\""
    "sheet": re.compile(r"\b(?:ANSI\s)?([A-E])[- ]size\b|\b(\d{1,2}:\d{1,3})\b", re.IGNORECASE),
    # figure / table references so the referring sentence lands in BM25
    "ref": re.compile(r"\b((?:Figure|Fig\.|Table|Section|Sheet|Dwg\.?|Drawing)\s?\d+(?:[.\-]\d+)*)\b"),
    # tolerances like ±0.005, +0.010/-0.000
    "tolerance": re.compile(r"(±\s?\d+(?:\.\d+)?|\+\d+(?:\.\d+)?/-\d+(?:\.\d+)?)"),
}


def _variants(token: str) -> list[str]:
    """Deterministic order (original, squashed, alnum-only, bare number) so embed_text is stable across runs."""
    token = token.strip()
    cands = [token, re.sub(r"[\s\-_/]", "", token), re.sub(r"[^\w.]", "", token)]
    num = re.findall(r"\d+(?:\.\d+)?", token)
    if num:
        cands.append(num[0])
    out: list[str] = []
    for v in cands:
        if len(v) >= 2 and v not in out:
            out.append(v)
    return out


def extract_keywords(text: str, max_keywords: int = 60) -> list[str]:
    if not text:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for name, pat in _PATTERNS.items():
        for m in pat.finditer(text):
            token = m.group(0) if name != "sheet" else (m.group(0))
            for v in _variants(token):
                key = v.lower()
                if key not in seen:
                    seen.add(key)
                    found.append(v)
            if len(found) >= max_keywords:
                return found
    return found


def extract_standards(text: str) -> list[str]:
    return sorted({m.group(0).strip() for m in _PATTERNS["standard"].finditer(text or "")})


def extract_drawing_numbers(text: str) -> list[str]:
    return sorted({m.group(0).strip() for m in _PATTERNS["drawing_number"].finditer(text or "")})


def numeric_tokens(text: str) -> list[str]:
    """All numbers in a text, used for the docling-vs-vision table check."""
    return re.findall(r"\d+(?:\.\d+)?", text or "")
