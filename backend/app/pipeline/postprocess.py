import re
from pathlib import Path

import yaml

_DIGIT_TRANSLATION = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)
_ARABIC_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_ALLOWED_PLATE_CHARS = re.compile(r"[^A-Z0-9\u0621-\u064A\.\-]")


def load_profiles() -> list[dict]:
    path = Path("config.yaml")
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle).get("plate_profiles", [])


def normalize_text(raw: str) -> str:
    cleaned = raw.translate(_DIGIT_TRANSLATION).upper()
    cleaned = _ARABIC_DIACRITICS.sub("", cleaned)
    # Remove whitespace, underscores, special punctuation but keep allowed chars
    return _ALLOWED_PLATE_CHARS.sub("", cleaned)


def postprocess(
    raw_text: str,
    chars: list[dict] | None = None,
    confidence: float = 0.0,
    allowed_profiles: set[str] | None = None,
) -> dict:
    """Normalise et valide un texte OCR. ``allowed_profiles`` restreint les profils testés
    (ex. {"tunisie_standard"} avec le CRNN, entraîné uniquement sur ce format)."""
    normalized = normalize_text(raw_text)
    profiles = load_profiles()
    if allowed_profiles is not None:
        profiles = [p for p in profiles if p.get("name") in allowed_profiles]
    for profile in profiles:
        pattern = re.compile(profile["regex"])
        candidate = normalized
        reverse_pattern = re.compile(profile["reverse_regex"]) if profile.get("reverse_regex") else None
        if reverse_pattern:
            reversed_match = reverse_pattern.fullmatch(candidate)
            if reversed_match:
                if len(reversed_match.groups()) == 2:
                    candidate = f"{reversed_match.group(2)}تونس{reversed_match.group(1)}"
                elif len(reversed_match.groups()) == 1:
                    # e.g. number followed by prefix
                    prefix = reversed_match.group(1)
                    num = candidate.replace(prefix, "")
                    candidate = f"{prefix}{num}"

        # Handle RS reverse (e.g. 123456RS -> RS123456)
        if profile.get("name") == "tunisie_regime_suspensif_rs" and candidate.endswith("RS"):
            candidate = "RS" + candidate[:-2]

        for source, target in profile.get("confusion_map", {}).items():
            for index, char in enumerate(candidate):
                if char == source:
                    trial = candidate[:index] + target + candidate[index + 1:]
                    if pattern.fullmatch(trial):
                        candidate = trial
        if pattern.fullmatch(candidate):
            return {
                "raw_text": raw_text,
                "text": candidate,
                "valid_format": True,
                "matched_profile": profile["name"],
                "confidence": confidence,
                "chars": chars or [{"c": char, "conf": confidence} for char in candidate],
                "variant": "enhanced_light",
            }
    return {
        "raw_text": raw_text,
        "text": normalized,
        "valid_format": False,
        "matched_profile": None,
        "confidence": confidence,
        "chars": chars or [{"c": char, "conf": confidence} for char in normalized],
        "variant": "enhanced_light",
    }
