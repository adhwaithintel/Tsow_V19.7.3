"""V19.7 configuration. Edit the project-root .env file to switch model endpoints/settings."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / '.env'

# Small dependency-free .env reader: KEY=VALUE, optional quotes, ignores comments.
def _load_env(path=ENV_FILE):
    if not path.exists():
        return
    for raw in path.read_text(encoding='utf-8').splitlines():
        line = raw.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        key, value = key.strip(), value.strip()
        if value.startswith(('"', "'")) and value.endswith(('"', "'")) and len(value) >= 2:
            value = value[1:-1]
        os.environ.setdefault(key, value)

_load_env()

def env_int(key, default):
    try: return int(os.getenv(key, default))
    except (TypeError, ValueError): return int(default)

def env_float(key, default):
    try: return float(os.getenv(key, default))
    except (TypeError, ValueError): return float(default)

RUNS_DIR = ROOT / 'runs'
ASSETS = Path(__file__).resolve().parent / 'assets'
PPTX_TEMPLATE = ASSETS / 'tsow_template.pptx'
PDF_TEMPLATE = ASSETS / 'tsow_template.pdf'
SOURCE_PRIORITY = ['user_prompt', 'questionnaire', 'transcript']
SOURCE_LABELS = {'user_prompt': 'User Prompt', 'questionnaire': 'Questionnaire', 'transcript': 'Meeting Transcript'}

LLM_BASE_URL = os.getenv('LLM_BASE_URL', 'http://127.0.0.1:8100/v1').rstrip('/')
LLM_API_KEY = os.getenv('LLM_API_KEY', 'not-needed')
LLM_MODEL = os.getenv('LLM_MODEL', 'Qwen/Qwen3-4B-Instruct-2507')
LLM_TEMPERATURE = env_float('LLM_TEMPERATURE', 0.1)
LLM_MAX_OUTPUT_TOKENS = env_int('LLM_MAX_OUTPUT_TOKENS', 4096)
LLM_CONTEXT_LENGTH = env_int('LLM_CONTEXT_LENGTH', 16384)  # client-side safety estimate only; server owns actual context
LLM_TIMEOUT = env_int('LLM_TIMEOUT', 300)
LLM_PARALLEL_CALLS = max(1, min(3, env_int('LLM_PARALLEL_CALLS', 1)))

# Hard limits supplied by the template owner. Exceeding values are flagged, never truncated.
FIELD_CHAR_LIMITS = {
    'use_case': 189,
    'value_proposition': 1014,
    'performance_metrics': 160,
    'success_criteria': 276,
    'dependencies': 140,
}

# --- V19.7 switches (all optional; defaults shown)
EXTRACTION_PROFILE = os.getenv('EXTRACTION_PROFILE', '4B')
# Which field guide goes into the prompt: profile (compact, recommended) | full (long reference) | both (needs a large context)
FIELD_GUIDE_MODE = os.getenv('FIELD_GUIDE_MODE', 'profile').strip().lower()
# Performance Metrics must be the metric names that appear in Success Criteria.
METRICS_FOLLOW_SUCCESS_CRITERIA = os.getenv('METRICS_FOLLOW_SUCCESS_CRITERIA', '1').strip().lower() not in ('0', 'false', 'no')
# Pre-fill the final value with an approved Python default when no source value exists (reviewer can still reject it).
DEFAULTS_PREFILL = os.getenv('DEFAULTS_PREFILL', '1').strip().lower() not in ('0', 'false', 'no')

# --- V19.7.2
# If the model leaves BU empty and the source is a FORM (questionnaire), infer it from the deployment answers (labelled as inferred).
BU_PYTHON_FALLBACK = os.getenv('BU_PYTHON_FALLBACK', '1').strip().lower() not in ('0', 'false', 'no')
# Extra model call for the long narrative field (Value Proposition) so a small model writes it in full. 1 = on.
SPLIT_NARRATIVE_CALL = os.getenv('SPLIT_NARRATIVE_CALL', '0').strip().lower() in ('1', 'true', 'yes')
