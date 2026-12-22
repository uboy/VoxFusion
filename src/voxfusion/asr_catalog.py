"""Catalog metadata for ASR models and language compatibility."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LanguageInfo:
    """User-facing language metadata."""

    code: str | None
    label: str


@dataclass(frozen=True)
class ASRModelInfo:
    """Metadata for a selectable ASR model."""

    id: str
    name: str
    engine: str
    description: str
    accuracy_score: float
    speed_score: float
    supported_languages: tuple[str, ...]
    supports_language_selection: bool = True
    supports_translation: bool = False
    recommended: bool = False
    supports_live_capture: bool = True
    # Top-level packages that must be importable for this model to work.
    # Empty tuple means always available (uses only core deps).
    requires_packages: tuple[str, ...] = ()


_WHISPER_LANGUAGE_ROWS: tuple[tuple[str, str], ...] = (
    ("af", "Afrikaans"),
    ("am", "Amharic"),
    ("ar", "Arabic"),
    ("as", "Assamese"),
    ("az", "Azerbaijani"),
    ("ba", "Bashkir"),
    ("be", "Belarusian"),
    ("bg", "Bulgarian"),
    ("bn", "Bengali"),
    ("bo", "Tibetan"),
    ("br", "Breton"),
    ("bs", "Bosnian"),
    ("ca", "Catalan"),
    ("cs", "Czech"),
    ("cy", "Welsh"),
    ("da", "Danish"),
    ("de", "German"),
    ("el", "Greek"),
    ("en", "English"),
    ("es", "Spanish"),
    ("et", "Estonian"),
    ("eu", "Basque"),
    ("fa", "Persian"),
    ("fi", "Finnish"),
    ("fo", "Faroese"),
    ("fr", "French"),
    ("gl", "Galician"),
    ("gu", "Gujarati"),
    ("ha", "Hausa"),
    ("haw", "Hawaiian"),
    ("he", "Hebrew"),
    ("hi", "Hindi"),
    ("hr", "Croatian"),
    ("ht", "Haitian Creole"),
    ("hu", "Hungarian"),
    ("hy", "Armenian"),
    ("id", "Indonesian"),
    ("is", "Icelandic"),
    ("it", "Italian"),
    ("ja", "Japanese"),
    ("jw", "Javanese"),
    ("ka", "Georgian"),
    ("kk", "Kazakh"),
    ("km", "Khmer"),
    ("kn", "Kannada"),
    ("ko", "Korean"),
    ("la", "Latin"),
    ("lb", "Luxembourgish"),
    ("ln", "Lingala"),
    ("lo", "Lao"),
    ("lt", "Lithuanian"),
    ("lv", "Latvian"),
    ("mg", "Malagasy"),
    ("mi", "Maori"),
    ("mk", "Macedonian"),
    ("ml", "Malayalam"),
    ("mn", "Mongolian"),
    ("mr", "Marathi"),
    ("ms", "Malay"),
    ("mt", "Maltese"),
    ("my", "Myanmar"),
    ("ne", "Nepali"),
    ("nl", "Dutch"),
    ("nn", "Nynorsk"),
    ("no", "Norwegian"),
    ("oc", "Occitan"),
    ("pa", "Punjabi"),
    ("pl", "Polish"),
    ("ps", "Pashto"),
    ("pt", "Portuguese"),
    ("ro", "Romanian"),
    ("ru", "Russian"),
    ("sa", "Sanskrit"),
    ("sd", "Sindhi"),
    ("si", "Sinhala"),
    ("sk", "Slovak"),
    ("sl", "Slovenian"),
    ("sn", "Shona"),
    ("so", "Somali"),
    ("sq", "Albanian"),
    ("sr", "Serbian"),
    ("su", "Sundanese"),
    ("sv", "Swedish"),
    ("sw", "Swahili"),
    ("ta", "Tamil"),
    ("te", "Telugu"),
    ("tg", "Tajik"),
    ("th", "Thai"),
    ("tk", "Turkmen"),
    ("tl", "Tagalog"),
    ("tr", "Turkish"),
    ("tt", "Tatar"),
    ("uk", "Ukrainian"),
    ("ur", "Urdu"),
    ("uz", "Uzbek"),
    ("vi", "Vietnamese"),
    ("yi", "Yiddish"),
    ("yo", "Yoruba"),
    ("zh", "Chinese"),
)

AUTO_LANGUAGE = LanguageInfo(code=None, label="Auto Detect")
DEFAULT_LANGUAGE_CODE = "ru"

LANGUAGE_CATALOG: tuple[LanguageInfo, ...] = (
    AUTO_LANGUAGE,
    *(LanguageInfo(code=code, label=label) for code, label in _WHISPER_LANGUAGE_ROWS),
)

_LANGUAGE_BY_CODE = {language.code: language for language in LANGUAGE_CATALOG}
_LANGUAGE_BY_LABEL = {language.label: language for language in LANGUAGE_CATALOG}
_WHISPER_LANGUAGE_CODES = tuple(code for code, _label in _WHISPER_LANGUAGE_ROWS)

ASR_MODEL_CATALOG: tuple[ASRModelInfo, ...] = (
    ASRModelInfo(
        id="tiny",
        name="Whisper Tiny",
        engine="faster-whisper",
        description="Fastest model, lowest accuracy.",
        accuracy_score=0.35,
        speed_score=0.98,
        supported_languages=_WHISPER_LANGUAGE_CODES,
        supports_translation=True,
    ),
    ASRModelInfo(
        id="base",
        name="Whisper Base",
        engine="faster-whisper",
        description="Very fast with improved baseline quality.",
        accuracy_score=0.50,
        speed_score=0.90,
        supported_languages=_WHISPER_LANGUAGE_CODES,
        supports_translation=True,
    ),
    ASRModelInfo(
        id="small",
        name="Whisper Small",
        engine="faster-whisper",
        description="Balanced default for local transcription.",
        accuracy_score=0.68,
        speed_score=0.78,
        supported_languages=_WHISPER_LANGUAGE_CODES,
        supports_translation=True,
        recommended=True,
    ),
    ASRModelInfo(
        id="medium",
        name="Whisper Medium",
        engine="faster-whisper",
        description="Higher accuracy with moderate CPU cost.",
        accuracy_score=0.80,
        speed_score=0.58,
        supported_languages=_WHISPER_LANGUAGE_CODES,
        supports_translation=True,
    ),
    ASRModelInfo(
        id="large-v3",
        name="Whisper Large v3",
        engine="faster-whisper",
        description="Best quality among current built-in models, but slower.",
        accuracy_score=0.90,
        speed_score=0.34,
        supported_languages=_WHISPER_LANGUAGE_CODES,
        supports_translation=True,
    ),
    # GigaAM v4 — Zapformer architecture (November 2026), Russian + English.
    # Loaded from ai-sage/GigaAM-v4 with `revision="rnnt"` or `"ctc"`.
    ASRModelInfo(
        id="gigaam-v4-rnnt",
        name="GigaAM v4 RNN-T (latest)",
        engine="gigaam",
        description=(
            "Latest GigaAM v4 (Zapformer, RU+EN) with dual-head CTC/RNN-T, "
            "automatic punctuation, and built-in VAD."
        ),
        accuracy_score=0.97,
        speed_score=0.72,
        supported_languages=("ru", "en"),
        supports_translation=False,
        supports_live_capture=False,
        recommended=True,
        requires_packages=(
            "transformers",
            "torch",
            "torchaudio",
            "sentencepiece",
            "omegaconf",
            "hydra",
            "pyannote.audio",
        ),
    ),
    ASRModelInfo(
        id="gigaam-v4-ctc",
        name="GigaAM v4 CTC",
        engine="gigaam",
        description=(
            "GigaAM v4 CTC head (Zapformer, RU+EN) with automatic punctuation "
            "and faster inference than RNN-T."
        ),
        accuracy_score=0.93,
        speed_score=0.80,
        supported_languages=("ru", "en"),
        supports_translation=False,
        supports_live_capture=False,
        recommended=False,
        requires_packages=(
            "transformers",
            "torch",
            "torchaudio",
            "sentencepiece",
            "omegaconf",
            "hydra",
            "pyannote.audio",
        ),
    ),
    # GigaAM v3 — Russian-optimised, trained on 700k h, 4k h ASR fine-tuning.
    # All variants load from ai-sage/GigaAM-v3 with a different `revision` branch.
    # WER on open Russian benchmarks (lower is better):
    #   e2e_rnnt ~2.6 %  e2e_ctc ~3.0 %  rnnt ~2.6 %  ctc ~3.0 %
    ASRModelInfo(
        id="gigaam-v3-e2e-rnnt",
        name="GigaAM v3 E2E (best)",
        engine="gigaam",
        description=(
            "Best Russian ASR: end-to-end RNN-T with automatic punctuation and "
            "text normalisation. ~2.6 % WER, 70:30 win vs Whisper-large-v3."
        ),
        accuracy_score=0.95,
        speed_score=0.60,
        supported_languages=("ru",),
        supports_translation=False,
        supports_live_capture=False,
        recommended=True,
        requires_packages=(
            "transformers",
            "torch",
            "torchaudio",
            "sentencepiece",
            "omegaconf",
            "hydra",
            "pyannote.audio",
        ),
    ),
    ASRModelInfo(
        id="gigaam-v3-e2e-ctc",
        name="GigaAM v3 E2E CTC",
        engine="gigaam",
        description=(
            "End-to-end CTC with automatic punctuation and text normalisation. "
            "~3.0 % WER. Slightly faster inference than the RNN-T variant. "
            "Supports live capture via draft+finalize mode."
        ),
        accuracy_score=0.92,
        speed_score=0.70,
        supported_languages=("ru",),
        supports_translation=False,
        supports_live_capture=True,
        recommended=False,
        requires_packages=(
            "transformers",
            "torch",
            "torchaudio",
            "sentencepiece",
            "omegaconf",
            "hydra",
            "pyannote.audio",
        ),
    ),
    ASRModelInfo(
        id="gigaam-v3-rnnt",
        name="GigaAM v3 RNN-T",
        engine="gigaam",
        description=(
            "RNN-T decoder, no punctuation/normalisation. ~2.6 % WER. "
            "Good choice when downstream post-processing handles punctuation."
        ),
        accuracy_score=0.90,
        speed_score=0.65,
        supported_languages=("ru",),
        supports_translation=False,
        supports_live_capture=False,
        recommended=False,
        requires_packages=(
            "transformers",
            "torch",
            "torchaudio",
            "sentencepiece",
            "omegaconf",
            "hydra",
            "pyannote.audio",
        ),
    ),
    ASRModelInfo(
        id="gigaam-v3-ctc",
        name="GigaAM v3 CTC",
        engine="gigaam",
        description=(
            "CTC decoder, no punctuation/normalisation. ~3.0 % WER. "
            "Fastest GigaAM variant; suitable for bulk/high-throughput transcription."
        ),
        accuracy_score=0.87,
        speed_score=0.80,
        supported_languages=("ru",),
        supports_translation=False,
        supports_live_capture=False,
        recommended=False,
        requires_packages=(
            "transformers",
            "torch",
            "torchaudio",
            "sentencepiece",
            "omegaconf",
            "hydra",
            "pyannote.audio",
        ),
    ),
    ASRModelInfo(
        id="parakeet-tdt-0.6b-v3",
        name="Parakeet V3",
        engine="parakeet",
        description="Fast and accurate. Supports 25 European languages incl. Russian/Ukrainian. File transcription only. Requires model download.",
        accuracy_score=0.80,
        speed_score=0.85,
        supported_languages=(
            "bg",
            "hr",
            "cs",
            "da",
            "nl",
            "en",
            "et",
            "fi",
            "fr",
            "de",
            "el",
            "hu",
            "it",
            "lv",
            "lt",
            "mt",
            "pl",
            "pt",
            "ro",
            "sk",
            "sl",
            "es",
            "sv",
            "ru",
            "uk",
        ),
        supports_language_selection=False,
        supports_translation=False,
        supports_live_capture=False,
        recommended=True,
        requires_packages=("nemo",),
    ),
    ASRModelInfo(
        id="breeze-asr",
        name="Breeze ASR",
        engine="breeze",
        description="Whisper-based multilingual model. File transcription only. Requires model download.",
        accuracy_score=0.85,
        speed_score=0.35,
        supported_languages=_WHISPER_LANGUAGE_CODES,
        supports_translation=False,
        supports_live_capture=False,
        requires_packages=("transformers", "torch"),
    ),
    # FunASR Paraformer-large — best Chinese ASR, ~3-4% CER (vs Whisper ~8-10%).
    ASRModelInfo(
        id="funasr-paraformer-zh",
        name="FunASR Paraformer (Chinese)",
        engine="funasr",
        description=(
            "Best Chinese ASR: Paraformer-large, ~3-4% CER. "
            "Batch file transcription only. Requires model download."
        ),
        accuracy_score=0.95,
        speed_score=0.70,
        supported_languages=("zh",),
        supports_translation=False,
        supports_live_capture=False,
        recommended=True,
        requires_packages=("funasr", "torch", "torchaudio"),
    ),
)

# ---------------------------------------------------------------------------
# Quality presets
# These are merged into the ASR config overrides at transcription time.
# Keys match ASRConfig field names; vad_parameters is a nested dict.
# Only faster-whisper reads these fields; other engines ignore them silently.
# ---------------------------------------------------------------------------

#: Human-readable labels in the order shown in the UI dropdown.
QUALITY_PRESET_LABELS: tuple[str, ...] = ("Fast", "Balanced", "Quality")

#: Maps lowercase preset key → ASRConfig override dict.
QUALITY_PRESETS: dict[str, dict[str, object]] = {
    "fast": {
        # Speed-optimised: greedy decoding, aggressive VAD, int8 quantisation.
        "compute_type": "int8",
        "beam_size": 1,
        "best_of": 1,
        "vad_filter": True,
        "vad_parameters": {"threshold": 0.6, "min_silence_duration_ms": 1000},
    },
    "balanced": {
        # Default: good accuracy/speed tradeoff.
        "compute_type": "int8_float32",
        "beam_size": 5,
        "best_of": 5,
        "vad_filter": True,
        "vad_parameters": {"threshold": 0.5, "min_silence_duration_ms": 2000},
    },
    "quality": {
        # Best accuracy: full-precision, wider beam, permissive VAD.
        "compute_type": "float32",
        "beam_size": 10,
        "best_of": 5,
        "vad_filter": True,
        "vad_parameters": {"threshold": 0.3, "min_silence_duration_ms": 500},
    },
}

#: Map label → key (e.g. "Balanced" → "balanced").
_PRESET_LABEL_TO_KEY: dict[str, str] = {label: label.lower() for label in QUALITY_PRESET_LABELS}


def get_quality_preset(label_or_key: str) -> dict[str, object]:
    """Return the ASRConfig overrides dict for *label_or_key*.

    Accepts either a display label (``"Balanced"``) or a lowercase key
    (``"balanced"``).  Falls back to ``"balanced"`` for unknown values.
    """
    key = _PRESET_LABEL_TO_KEY.get(label_or_key, label_or_key.lower())
    return dict(QUALITY_PRESETS.get(key, QUALITY_PRESETS["balanced"]))


# Maps catalog model-id (and the bare "gigaam" shorthand) → HuggingFace branch
# for the ai-sage/GigaAM-v3 repository.  The "gigaam" key is a convenience
# alias that resolves to the best available variant (e2e_rnnt).
GIGAAM_REVISIONS: dict[str, str] = {
    "gigaam": "e2e_rnnt",  # shorthand → best v3 variant
    "gigaam-v4": "rnnt",
    "gigaam-v4-rnnt": "rnnt",
    "gigaam-v4-ctc": "ctc",
    "gigaam-v3-ctc": "ctc",
    "gigaam-v3-rnnt": "rnnt",
    "gigaam-v3-e2e-ctc": "e2e_ctc",
    "gigaam-v3-e2e-rnnt": "e2e_rnnt",
}

# Maps an engine name to the install extra that provides its required packages,
# used to build actionable error messages when a model's deps are missing.
# Engines absent from this map (e.g. "breeze") have no dedicated extra; in that
# case the missing package names are reported directly.
_ENGINE_INSTALL_EXTRA: dict[str, str] = {
    "gigaam": "gigaam",
    "parakeet": "parakeet",
    "funasr": "chinese",
}

_MODEL_BY_ID = {model.id: model for model in ASR_MODEL_CATALOG}


def get_model_catalog() -> tuple[ASRModelInfo, ...]:
    """Return the ordered ASR model catalog."""
    return ASR_MODEL_CATALOG


def get_model_info(model_id: str | None) -> ASRModelInfo:
    """Return catalog metadata for *model_id* or the default model."""
    if model_id and model_id in _MODEL_BY_ID:
        return _MODEL_BY_ID[model_id]
    return _MODEL_BY_ID["small"]


def list_model_ids() -> tuple[str, ...]:
    """Return selectable model ids."""
    return tuple(model.id for model in ASR_MODEL_CATALOG)


def list_languages_for_model(model_id: str | None) -> tuple[LanguageInfo, ...]:
    """Return the language options supported by *model_id*."""
    model = get_model_info(model_id)
    if not model.supports_language_selection:
        return (AUTO_LANGUAGE,)
    languages = [AUTO_LANGUAGE]
    for code in model.supported_languages:
        info = _LANGUAGE_BY_CODE.get(code)
        if info is not None:
            languages.append(info)
    return tuple(languages)


def normalize_language_for_model(model_id: str | None, language_code: str | None) -> str | None:
    """Return a model-compatible language code, falling back to auto."""
    if language_code in (None, "", "auto"):
        return None
    model = get_model_info(model_id)
    if not model.supports_language_selection:
        return None
    if language_code in model.supported_languages:
        return language_code
    return None


def get_language_label(language_code: str | None, model_id: str | None = None) -> str:
    """Return a user-facing label for *language_code* within *model_id*."""
    normalized = normalize_language_for_model(model_id, language_code)
    info = _LANGUAGE_BY_CODE.get(normalized)
    return info.label if info is not None else AUTO_LANGUAGE.label


def get_language_code(label: str, model_id: str | None = None) -> str | None:
    """Resolve a label back to a compatible language code."""
    info = _LANGUAGE_BY_LABEL.get(label)
    if info is None:
        return None
    return normalize_language_for_model(model_id, info.code)


def is_known_model(model_id: str | None) -> bool:
    """Return True only when *model_id* is an exact id in the catalog."""
    return bool(model_id) and model_id in _MODEL_BY_ID


def _is_importable(package: str) -> bool:
    """Return True if *package* can be located by the import system.

    ``importlib.util.find_spec`` returns ``None`` only for a missing *top-level*
    module; for a dotted name (e.g. ``"pyannote.audio"``) it imports the parent
    first and raises ``ModuleNotFoundError`` when the parent is absent. Treat
    that as "not importable" rather than letting it propagate.
    """
    import importlib.util

    try:
        return importlib.util.find_spec(package) is not None
    except ModuleNotFoundError:
        return False


def get_missing_packages(model_id: str | None) -> tuple[str, ...]:
    """Return required packages for *model_id* that cannot be imported.

    An empty tuple means every required package is importable (or the model
    has no extra requirements).
    """
    model = get_model_info(model_id)
    return tuple(pkg for pkg in model.requires_packages if not _is_importable(pkg))


def is_model_available(model_id: str | None) -> bool:
    """Return False when the model requires packages missing in the current runtime."""
    return not get_missing_packages(model_id)


def validate_model_selection(model_id: str) -> None:
    """Validate an explicitly requested ASR model id.

    Raises:
        ValueError: if *model_id* is not a supported model, or if it is
            supported but its required packages are not installed. The message
            is user-facing and includes the valid ids or an install hint.
    """
    if not is_known_model(model_id):
        valid = ", ".join(list_model_ids())
        raise ValueError(f"Unknown ASR model '{model_id}'. Supported models: {valid}.")

    missing = get_missing_packages(model_id)
    if missing:
        engine = _MODEL_BY_ID[model_id].engine
        extra = _ENGINE_INSTALL_EXTRA.get(engine)
        hint = (
            f" Install it with: pip install -e .[{extra}]"
            if extra
            else f" Install the required package(s): {', '.join(missing)}."
        )
        raise ValueError(
            f"ASR model '{model_id}' requires package(s) not installed in this "
            f"environment: {', '.join(missing)}.{hint}"
        )


def get_available_model_catalog() -> tuple[ASRModelInfo, ...]:
    """Return only the models available in the current runtime environment."""
    return tuple(m for m in ASR_MODEL_CATALOG if is_model_available(m.id))


def get_default_model_id(*, for_live_capture: bool = False) -> str:
    """Return the best default model id for the current runtime environment.

    Specialty backends (gigaam, parakeet, breeze) are preferred over Whisper
    when their packages are installed. Within each group models are ranked by
    accuracy_score descending. For live capture, Whisper remains the default
    even if other live-capable backends exist, because it is the lowest-risk
    baseline for interactive use.
    """
    available = get_available_model_catalog()
    if for_live_capture:
        available = tuple(m for m in available if m.supports_live_capture)
        whisper_live = sorted(
            (m for m in available if m.engine == "faster-whisper"),
            key=lambda m: (-m.accuracy_score, m.id),
        )
        if whisper_live:
            return whisper_live[0].id
    if not available:
        return "small"

    specialty = sorted(
        (m for m in available if m.engine != "faster-whisper"),
        key=lambda m: (-m.accuracy_score, m.id),
    )
    whisper = sorted(
        (m for m in available if m.engine == "faster-whisper"),
        key=lambda m: (-m.accuracy_score, m.id),
    )
    ordered = specialty + whisper
    return ordered[0].id
