import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]


def _read_env_file(path):
    values = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip("'\"")
    return values


_ENV_FILE_VALUES = _read_env_file(BASE_DIR / ".env")


def _get_env(name, default=""):
    return os.environ.get(name, _ENV_FILE_VALUES.get(name, default))


VOICE_DATASET_ROOT = Path(
    _get_env("VOICE_DATASET_DIR", str(BASE_DIR / "voice_features_dataset"))
).expanduser().resolve()

VOICE_DATASETS = {
    "aliyun": {
        "train": VOICE_DATASET_ROOT / "ALiYun/ALiYun_train_asr.csv",
        "test": VOICE_DATASET_ROOT / "ALiYun/ALiYun_test_asr.csv",
    },
    "tencent": {
        "train": VOICE_DATASET_ROOT / "Tencent/Tencent_train_asr.csv",
        "test": VOICE_DATASET_ROOT / "Tencent/Tencent_test_asr.csv",
    },
    "xunfei": {
        "train": VOICE_DATASET_ROOT / "Xunfei/xunfei_train_asr.csv",
        "test": VOICE_DATASET_ROOT / "Xunfei/xunfei_test_asr.csv",
    },
}

VOICE_ID_COLUMN = "id"
VOICE_TARGET_COLUMN = "ad"
VOICE_TARGET_SR = 16000

VOICE_PROBABILITY_THRESHOLD = 0.5
VOICE_POSITIVE_LABEL_THRESHOLD = 0.6
VOICE_PRIMARY_PROVIDER = _get_env("VOICE_PRIMARY_PROVIDER", "xunfei").strip().lower()
VOICE_DROP_COLUMNS = {VOICE_ID_COLUMN, VOICE_TARGET_COLUMN, "CTP_MFCC", "CTP_TF-IDF"}
VOICE_OPTIONAL_FORM_COLUMNS = ["age", "sex", "mmse"]

VOICE_MODEL_FEATURE_COLUMNS = [
    "CTP_adv_ratio",
    "CTP_noun_ratio",
    "CTP_RST(-/s)",
    "CTP_Voiced Rate(1/s)",
    "CTP_Noun No Phrase Rate",
    "CTP_HS",
    "CTP_Word Rate(-/s)",
    "CTP_Pronouns_ratio",
    "CTP_unique_IU_efficiency",
    "CTP_num_unique_IU",
    "CTP_keyword_to_non_keyword_ratio",
    "CTP_verb_num",
    "CTP_total_IU_density",
    "CTP_num_unique_keywords",
]
VOICE_MODEL_REQUIRED_COLUMNS = list(VOICE_MODEL_FEATURE_COLUMNS)

VOICE_PROBABILITY_FLOOR = 0.35
VOICE_PROBABILITY_CEILING = 0.65
VOICE_MIN_RELIABILITY_FOR_DECISION = 0.22
VOICE_MAX_OUTLIER_RATE_FOR_DECISION = 0.55
VOICE_MIN_DURATION_SECONDS = 8.0
VOICE_RECOMMENDED_DURATION_SECONDS = 20.0
VOICE_MIN_TRANSCRIPT_WORDS = 8
VOICE_DEBUG_FEATURES = _get_env("VOICE_DEBUG_FEATURES", "1").strip().lower() in {"1", "true", "yes", "on"}

VOICE_ENSEMBLE_PATH = BASE_DIR / "ml/voice/artifacts/voice_ensemble/metadata.json"


# Gate defaults are calibrated against the ADReSS-IS2020 test corpus the
# deployed Xunfei model was trained and evaluated on. Cookie Theft recordings
# are mostly silence -- the interviewer's turns are stripped and the task
# itself has long pauses -- so across those 48 files the median silence ratio
# is 0.85 and the median voiced span is 10.2s, with a long lower tail. The
# earlier 0.80 / 6.0s cut-offs rejected 32 of the 48, i.e. a clinician
# replaying a sample from the validation corpus was refused two times in
# three. 0.92 / 3.0s admits the corpus while still catching a silent or
# failed capture.
@dataclass
class VoiceConfig:
    gate_enabled: bool = field(default_factory=lambda: _get_env("VOICE_GATE_ENABLED", "1").strip().lower() in {"1", "true", "yes", "on"})
    gate_require_transcript: bool = field(default_factory=lambda: _get_env("VOICE_GATE_REQUIRE_TRANSCRIPT", "1").strip().lower() in {"1", "true", "yes", "on"})
    gate_require_mmse: bool = field(default_factory=lambda: _get_env("VOICE_GATE_REQUIRE_MMSE", "1").strip().lower() in {"1", "true", "yes", "on"})

    gate_min_duration: float = field(default_factory=lambda: float(_get_env("VOICE_GATE_MIN_DURATION_SECONDS", "29")))
    gate_max_duration: float = field(default_factory=lambda: float(_get_env("VOICE_GATE_MAX_DURATION_SECONDS", "137")))
    gate_min_voiced: float = field(default_factory=lambda: float(_get_env("VOICE_GATE_MIN_VOICED_SECONDS", "3")))
    gate_min_snr_db: float = field(default_factory=lambda: float(_get_env("VOICE_GATE_MIN_SNR_DB", "8.0")))
    gate_max_clipping: float = field(default_factory=lambda: float(_get_env("VOICE_GATE_MAX_CLIPPING_RATIO", "0.03")))
    gate_max_silence: float = field(default_factory=lambda: float(_get_env("VOICE_GATE_MAX_SILENCE_RATIO", "0.92")))
    gate_min_words: int = field(default_factory=lambda: int(_get_env("VOICE_GATE_MIN_TRANSCRIPT_WORDS", "21")))

    gate_age_min: float = field(default_factory=lambda: float(_get_env("VOICE_GATE_AGE_MIN", "50")))
    gate_age_max: float = field(default_factory=lambda: float(_get_env("VOICE_GATE_AGE_MAX", "79")))
    gate_mmse_min: float = field(default_factory=lambda: float(_get_env("VOICE_GATE_MMSE_MIN", "1")))
    gate_mmse_max: float = field(default_factory=lambda: float(_get_env("VOICE_GATE_MMSE_MAX", "30")))

    xf_app_id: str = field(default_factory=lambda: _get_env("XF_APP_ID", "").strip())
    xf_api_key: str = field(default_factory=lambda: _get_env("XF_API_KEY", "").strip())
    xf_api_secret: str = field(default_factory=lambda: _get_env("XF_API_SECRET", "").strip())
    xf_upload_url: str = field(default_factory=lambda: _get_env("XF_UPLOAD_URL", "https://sgw-gp.xf-yun.com/api/v1/spost").strip())
    xf_create_url: str = field(default_factory=lambda: _get_env("XF_CREATE_URL", "https://ost-api-sg.xf-yun.com/v2/ost/create").strip())
    xf_query_url: str = field(default_factory=lambda: _get_env("XF_QUERY_URL", "https://ost-api-sg.xf-yun.com/v2/ost/query").strip())
    xf_task_type: str = field(default_factory=lambda: _get_env("XF_TASK_TYPE", "iflyrec_voice_cn_10m_ed").strip())
    xf_poll_timeout: float = field(default_factory=lambda: float(_get_env("XF_POLL_TIMEOUT_SECONDS", "120")))
    xf_poll_interval: float = field(default_factory=lambda: float(_get_env("XF_POLL_INTERVAL_SECONDS", "2.5")))
    xf_transcribe_mode: str = field(default_factory=lambda: _get_env("XF_TRANSCRIBE_MODE", "iat_ws").strip().lower())
    xf_iat_ws_url: str = field(default_factory=lambda: _get_env("XF_IAT_WS_URL", "wss://iat-api-sg.xf-yun.com/v2/iat").strip())
    xf_iat_language: str = field(default_factory=lambda: _get_env("XF_IAT_LANGUAGE", "en_us").strip())
    xf_iat_domain: str = field(default_factory=lambda: _get_env("XF_IAT_DOMAIN", "iat").strip())
    xf_iat_accent: str = field(default_factory=lambda: _get_env("XF_IAT_ACCENT", "mandarin").strip())

    xf_upload_query: dict = field(default_factory=lambda: {"get_link": "true", "link_ttl": "3600", "split_host": "true"})
    xf_max_small_upload_bytes: int = 30 * 1024 * 1024


CFG = VoiceConfig()
