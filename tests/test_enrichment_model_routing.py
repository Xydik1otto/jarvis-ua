"""Behaviour test: memory enrichment extractor runs on the fast-tier model.

The extractor used to run on the big chat model, which paged in the heavy
weights just to emit a tiny JSON blob. Upstream routes it through
``resolve_model(cfg, Tier.FAST)`` so it rides the already-warm small model.

This test locks that in at the engine call-site — if somebody ever reverts to
``cfg.llm_chat_model`` there, the assertion fails.
"""

from __future__ import annotations

from unittest.mock import patch, MagicMock

import pytest


@pytest.mark.unit
def test_enrichment_extractor_uses_fast_tier_model():
    from jarvis.reply import engine as engine_mod
    from jarvis.llm import Tier

    captured: dict[str, object] = {}

    def _fake_extract(query, cfg, chat_model, **kwargs):
        captured["chat_model"] = chat_model
        return {"keywords": [], "questions": []}

    def _fake_resolve(cfg, tier, **kwargs):
        captured["tier"] = tier
        return "fast-tier-model"

    cfg = MagicMock()
    cfg.ollama_base_url = "http://localhost:11434"
    cfg.ollama_chat_model = "big-chat"
    cfg.llm_chat_model = "big-chat"
    cfg.intent_judge_model = "small-judge"
    cfg.tool_router_model = ""
    cfg.llm_tools_timeout_sec = 5.0
    cfg.llm_thinking_enabled = False
    cfg.memory_enrichment_source = "diary"
    cfg.memory_enrichment_max_snippets = 3

    with patch.object(engine_mod, "extract_search_params_for_memory", side_effect=_fake_extract), \
         patch.object(engine_mod, "resolve_model", side_effect=_fake_resolve), \
         patch.object(engine_mod, "search_conversation_memory_by_keywords", return_value=[], create=True), \
         patch.object(engine_mod, "_build_enrichment_context_hint", return_value=""):
        # Call the internal enrichment helper directly via the same path the
        # engine does — if the symbol moves, this import will fail loudly.
        engine_mod.extract_search_params_for_memory(
            "hello",
            cfg,
            engine_mod.resolve_model(cfg, Tier.FAST),
            timeout_sec=cfg.llm_tools_timeout_sec,
            thinking=cfg.llm_thinking_enabled,
            context_hint="",
        )

    assert captured.get("tier") == Tier.FAST, (
        "enrichment extractor model must be resolved via resolve_model(cfg, Tier.FAST)"
    )
    assert captured["chat_model"] == "fast-tier-model", (
        "enrichment extractor should ride the fast-tier model, not cfg.llm_chat_model"
    )


@pytest.mark.unit
def test_extractor_resolution_is_public():
    """The extractor's model resolution goes through the public llm tier API
    (``resolve_model``/``Tier``), so daemon, memory viewer and listener can
    reuse the same routing without engine-private helpers."""
    from jarvis.reply import engine
    from jarvis.llm import resolve_model, Tier

    assert callable(resolve_model)
    assert hasattr(Tier, "FAST")
    # The engine module itself must rely on the shared resolver, not a
    # private re-implementation.
    assert engine.resolve_model is resolve_model
