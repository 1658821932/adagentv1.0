"""Stable AdAgent entry points; native retrieval remains framework-independent."""
import os
from pathlib import Path

from mcp_servers.runtime import runtime_task, current_run
from api_config import get_profile
from common.llm_audit import audited_json_call
from ..core.api_settings import bind_profiles

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ALLOWED_TOKENS_FILE = PROJECT_ROOT / "configs" / "train_base_tokens_632.txt"
ALLOWED_TOKENS_ENV_VAR = "ADAGENT_ALLOWED_SCENE_TOKENS_FILE"


def _load_allowed_scene_tokens() -> set[str] | None:
    """Load canonical training base-scene allowlist; fail closed unless explicitly disabled via env."""
    raw_env = os.environ.get(ALLOWED_TOKENS_ENV_VAR)
    if raw_env is not None:
        raw_env = raw_env.strip()
        if raw_env.lower() in ("none", "off", "false", "0"):
            return None
        if not raw_env:
            raise ValueError(
                f"{ALLOWED_TOKENS_ENV_VAR} is empty; pass a valid token file path or explicitly set 'off'/'none' to disable."
            )
        path = Path(raw_env).expanduser().resolve()
    else:
        path = DEFAULT_ALLOWED_TOKENS_FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"Required allowed scene tokens file not found: {path} "
            f"(set {ALLOWED_TOKENS_ENV_VAR}=off only if intentionally disabling allowlist filtering)"
        )
    tokens: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            tok = line.split()[0].split("-")[-1].strip()
            if tok:
                tokens.add(tok)
    if not tokens:
        raise ValueError(f"Allowed scene tokens file contains no valid tokens: {path}")
    return tokens


def retrieve_video(input_data: dict) -> dict:
    from .client import retrieve_video as call
    return call(input_data)


@runtime_task("sentry_video_search", "search_local")
def search_local(requirement, config=None, *, excluded_scene_tokens=()):
    from ..core.config import SearchConfig
    from ..core.service import search_local as search
    from ..core.workspace import bind_run
    from .scene_binding import bind_scene, source_scene_token

    config = config or SearchConfig()
    excluded = {str(t).strip().split("-")[-1] for t in excluded_scene_tokens if str(t).strip()}
    allowed = _load_allowed_scene_tokens()

    def eligible(source):
        try:
            tok = source_scene_token(source)
        except (FileNotFoundError, ValueError, KeyError, TypeError, AttributeError):
            return False
        if allowed is not None and tok not in allowed:
            return False
        return tok not in excluded

    use_filter = bool(excluded) or (allowed is not None)
    extra_results = len(excluded) * config.search_results

    run = current_run("sentry_video_search")
    with bind_run(run), bind_profiles(get_profile, request_audit=audited_json_call):
        return search(
            requirement, config,
            bind_source=lambda source: bind_scene(source, run.output),
            source_filter=eligible if use_filter else None,
            extra_search_results=extra_results,
        )


@runtime_task("sentry_video_search", "index_local")
def index_local(path, config=None):
    from ..core.config import SearchConfig
    from ..core.service import index_local as index
    from ..core.workspace import bind_run
    with bind_run(current_run("sentry_video_search")), bind_profiles(get_profile, request_audit=audited_json_call):
        return index(path, config or SearchConfig())


@runtime_task("sentry_video_search", "search_internet")
def search_internet(requirement, config=None):
    from ..core.config import SearchConfig
    from ..core.service import search_internet as search
    from ..core.workspace import bind_run
    with bind_run(current_run("sentry_video_search")), bind_profiles(get_profile, request_audit=audited_json_call):
        return search(requirement, config or SearchConfig())
