"""Mapping between ISO 639-1 codes (used by clients and LiveKit) and the language
names Qwen3-ASR uses in its prompt and output."""

from __future__ import annotations

CODE_TO_NAME = {
    "ar": "Arabic",
    "cs": "Czech",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fa": "Persian",
    "fi": "Finnish",
    "fil": "Filipino",
    "fr": "French",
    "hi": "Hindi",
    "hu": "Hungarian",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "mk": "Macedonian",
    "ms": "Malay",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "sv": "Swedish",
    "th": "Thai",
    "tr": "Turkish",
    "vi": "Vietnamese",
    "yue": "Cantonese",
    "zh": "Chinese",
}
NAME_TO_CODE = {name.lower(): code for code, name in CODE_TO_NAME.items()}


def to_model_language(value: str | None) -> str | None:
    """Accept 'en', 'en-US' or 'English' and return the name the model expects."""
    if not value:
        return None
    v = value.strip()
    if v.lower() in NAME_TO_CODE:
        return CODE_TO_NAME[NAME_TO_CODE[v.lower()]]
    base = v.split("-")[0].lower()
    if base in CODE_TO_NAME:
        return CODE_TO_NAME[base]
    raise ValueError(f"unsupported language {value!r}")


def to_code(model_language: str | None) -> str:
    """Model output such as 'English' or 'Hindi,English' -> 'en' / 'hi'. Unknown -> 'und'."""
    if not model_language:
        return "und"
    first = model_language.split(",")[0].strip().lower()
    return NAME_TO_CODE.get(first, "und")
