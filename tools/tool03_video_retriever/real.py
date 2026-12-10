"""Agent tool contract for video_retriever; backend execution lives in its adapter."""

import os

from common.scene_pool import EXCLUDE_ENV_VAR, record_used_scene_token
from mcp_servers.sentry_video_search.adapter.service import retrieve_video


def run(input_data: dict) -> dict:
    result = retrieve_video(input_data)
    # Echo the originating tool02 candidate so tool04 can verify that the plan and
    # the retrieved scene describe the same variant.
    if isinstance(result, dict) and input_data.get("candidate_id"):
        result = dict(result, candidate_id=input_data["candidate_id"])
    pool_file = (os.environ.get(EXCLUDE_ENV_VAR) or "").strip()
    scene_tok = ((result or {}).get("scene_ref") or {}).get("scene_token") if isinstance(result, dict) else None
    if pool_file and scene_tok:
        record_used_scene_token(pool_file, scene_tok, metadata={"reserved_by": "video_retriever"})
    return {
        "status": "success",
        "tool": "video_retriever",
        "result": result,
    }
