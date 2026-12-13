"""Agent tool contract for video_retriever; backend execution lives in its adapter."""

import os

from mcp_servers.sentry_video_search.adapter.service import retrieve_video


def run(input_data: dict) -> dict:
    result = retrieve_video(input_data)
    if isinstance(result, dict):
        result = dict(result)
        if input_data.get("candidate_id"):
            result["candidate_id"] = input_data["candidate_id"]

        # Non-blocking M1 SceneMemory enrichment: attach road/ego facts + edit/rescue history
        # to every Top-4 reranked candidate so the Main Agent can autonomously choose the best base.
        from memory.scene_memory import SceneMemory, is_scene_memory_enabled
        if is_scene_memory_enabled():
            sm = SceneMemory()
            top_cands = result.get("top_candidates")
            if isinstance(top_cands, list) and top_cands:
                enriched = []
                for cand in top_cands:
                    c = dict(cand)
                    tok = str(c.get("scene_token") or (c.get("scene_ref") or {}).get("scene_token") or "")
                    if tok:
                        c["scene_memory"] = sm.lookup_for_selection(tok)
                    enriched.append(c)
                result["top_candidates"] = enriched
            top_tok = str((result.get("scene_ref") or {}).get("scene_token") or "")
            if top_tok:
                result["scene_memory"] = sm.lookup_for_selection(top_tok)

    return {
        "status": "success",
        "tool": "video_retriever",
        "result": result,
    }
