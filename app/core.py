import re
import json
import unicodedata
from functools import lru_cache
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# ── Settings & Configuration ──────────────────────────────────────

class Settings(BaseSettings):
    llm_provider: str = Field(default="", validation_alias=AliasChoices("LLM_PROVIDER"))
    llm_api_key: str = Field(default="", validation_alias=AliasChoices("LLM_API_KEY"))
    llm_api_url: str = Field(
        default="",
        validation_alias=AliasChoices("LLM_API_URL", "OPENAI_BASE_URL", "OPENROUTER_BASE_URL"),
    )
    llm_model: str = Field(
        default="gpt-4o-mini",
        validation_alias=AliasChoices("LLM_MODEL", "OPENAI_MODEL", "OPENROUTER_MODEL"),
    )
    llm_temperature: float = Field(default=0.2, validation_alias=AliasChoices("LLM_TEMPERATURE"))
    llm_max_tokens: int = Field(default=512, validation_alias=AliasChoices("LLM_MAX_TOKENS"))
    llm_timeout_seconds: int = Field(default=30, validation_alias=AliasChoices("LLM_TIMEOUT_SECONDS"))
    llm_extra_headers_json: str = Field(default="{}", validation_alias=AliasChoices("LLM_EXTRA_HEADERS_JSON"))
    max_pipeline_iterations: int = Field(
        default=3,
        validation_alias=AliasChoices("MAX_PIPELINE_ITERATIONS", "MAX_AGENT_ITERATIONS"),
    )

    # Production Security & Scalability
    api_key_system: str = Field(default="", validation_alias=AliasChoices("API_KEY_SYSTEM"))
    rate_limit_per_minute: int = Field(default=60, validation_alias=AliasChoices("RATE_LIMIT_PER_MINUTE"))
    cache_ttl_seconds: int = Field(default=3600, validation_alias=AliasChoices("CACHE_TTL_SECONDS"))

    app_title: str = "Product Description Generator"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @property
    def llm_extra_headers(self) -> dict[str, str]:
        try:
            parsed = json.loads(self.llm_extra_headers_json or "{}")
        except json.JSONDecodeError:
            return {}
        return {str(k): str(v) for k, v in parsed.items()} if isinstance(parsed, dict) else {}

    @property
    def resolved_provider(self) -> str:
        prov = (self.llm_provider or "").strip().lower()
        if prov: return prov
        key = (self.llm_api_key or "").strip()
        if key.startswith("sk-or-v1-"): return "openrouter"
        if key.startswith("gsk_"): return "groq"
        if key.startswith("pplx-"): return "perplexity"
        return ""

    @property
    def resolved_llm_api_url(self) -> str:
        if self.llm_api_url.strip(): return self.llm_api_url.strip()
        defaults = {
            "openai": "https://api.openai.com/v1",
            "openrouter": "https://openrouter.ai/api/v1",
            "groq": "https://api.groq.com/openai/v1",
            "together": "https://api.together.xyz/v1",
            "fireworks": "https://api.fireworks.ai/inference/v1",
            "perplexity": "https://api.perplexity.ai",
            "deepseek": "https://api.deepseek.com/v1",
            "xai": "https://api.x.ai/v1",
        }
        return defaults.get(self.resolved_provider, "")

    @property
    def resolved_llm_model(self) -> str:
        model = (self.llm_model or "").strip() or "gpt-4o-mini"
        provider = self.resolved_provider
        if provider == "openrouter":
            if model.startswith("openrouter/"): return model
            return f"openrouter/{'openai/' if '/' not in model else ''}{model}"
        if "/" in model: return model
        prefixes = {"openai": "openai", "anthropic": "anthropic", "gemini": "gemini", 
                    "deepseek": "deepseek", "groq": "groq", "together": "together_ai"}
        return f"{prefixes[provider]}/{model}" if provider in prefixes else model

@lru_cache
def get_settings() -> Settings:
    return Settings()

# ── Text Sanitization ──────────────────────────────────────────────

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u2060\ufeff]")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_NON_ALNUM_RE = re.compile(r"[^a-zA-Z0-9]+")

def sanitize_user_text(text: str, *, preserve_newlines: bool, max_length: int) -> str:
    value = unicodedata.normalize("NFKC", str(text or ""))
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = _ZERO_WIDTH_RE.sub("", _CONTROL_CHARS_RE.sub("", value))
    if preserve_newlines:
        lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in value.split("\n")]
        value = _MULTI_NEWLINE_RE.sub("\n\n", "\n".join(line for line in lines if line))
    else:
        value = re.sub(r"\s+", " ", value).strip()
    return value[:max_length].rstrip()

def is_meaningful_text(text: str, *, min_alnum_chars: int = 3) -> bool:
    return len(_NON_ALNUM_RE.sub("", text or "")) >= min_alnum_chars
