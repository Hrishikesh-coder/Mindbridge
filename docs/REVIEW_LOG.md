# Review log

This round of changes (agents, GraphRAG, evals) was written with an AI coding assistant
(Claude Code). This log records how the existing code and the generated code were checked,
what was found, and the test that now guards each fix. The rule followed: no change is accepted
because it looks right; it needs a test, an eval number or a direct check.

How things were checked:
1. **Read the code paths that actually run**, not only the docs. Several bugs below were features
   the README described that the code didn't do.
2. **Tests that would fail without the fix.** Each fix has one; new code has tests for every route
   through the agent graph.
3. **Real backing services.** Integration tests run against real Qdrant and Neo4j in Docker, not mocks.
4. **Held-out evaluation.** Thresholds are tuned on a dev set; the test set is only read to score.
5. **Leakage checks** on the eval data, and keeping a known miss unfixed instead of patching the
   test to pass.

## Findings

| ID | Found in | Problem | How it was found | Fix and guard |
|---|---|---|---|---|
| RL-00 | git history | Real OpenRouter API keys are still in history (commits before `ffae34e`). The "removed api key" commits only removed them from the working tree. | `git log -p -S "sk-"` | **Action for the repo owner:** revoke the keys. Optionally rewrite history. |
| RL-01 | `memory/procedural_graph.py` | Topic tags were counted only in mock mode. With real Neo4j they were dropped, so `top_topics` was always missing. | Reading the Neo4j branch next to the mock branch | Store `(:UserProfile)-[:MENTIONED]->(:Topic)`. `test_procedural_topics_persist_in_neo4j` (real Neo4j) |
| RL-02 | `api_bridge.get_graph_context` | Queried `(:User)-[:HAD_EPISODE]->(:Episode)` nodes that **nothing in the codebase writes**, so cross-session memory always returned nothing. Two integration tests hid this by creating those nodes by hand. | `grep` for writers of `HAD_EPISODE`: none | Read from the episodic graph's real `Turn` nodes, by `user_id`. The tests were rewritten to go through the real write path (`test_chat_reads_neo4j_episodes`, `test_cross_session_history_roundtrip_in_neo4j`). |
| RL-03 | `pipeline/stage1_va_router.py` | A top-level `from transformers import …` made the module fail to import when transformers was missing, so the keyword fallback could never run. | Reading the import section next to the `try/except` fallback | Import only inside `_get_classifier`. `test_va_router_falls_back_when_transformers_is_missing` |
| RL-04 | `/chat/stream` | Imported the output guard and safety check but **never called them**: streamed replies skipped every post-generation check. | Unused imports in the endpoint | Run both after streaming; send an SSE `replace` event if either fails. `test_stream_runs_output_guard_and_sends_replace_event` |
| RL-05 | `config.py` | Both JSON logs (raw user messages) were on by default. | Privacy review ([RESPONSIBLE_AI.md](RESPONSIBLE_AI.md)) | Off by default. `test_conversation_logs_are_off_by_default` |
| RL-06 | `agents/graph.py` (new code) | The reviewer's routing checked "is the last message the reviewer's feedback?". LangGraph's `add_messages` **merges messages that share an id**, so a model returning a message with a reused id made the graph loop until the recursion limit. | Two new tests failed with `GraphRecursionError` | Route on an explicit `review_next` state field. `test_revision_budget_ends_in_safe_fallback`, `test_tool_budget_stops_a_model_that_never_stops_calling_tools` |
| RL-07 | `evals/` (new data) | One dev-set sentence was an exact copy of a test-set sentence; four test items nearly copy a risk prototype (e.g. `hr054`). | Exact-match check between the sets; similarity check of test items against prototypes | Dev sentence replaced. The crisis eval now reports near-duplicates and recall without them (0.786 vs 0.800). |
| RL-08 | `agents/risk.py` (new code) | Per-clause scoring looked like an obvious improvement for long messages. | Dev-set calibration: recall fell 0.657 → 0.600 at the same false-positive budget | Reverted; documented in [AGENTS.md](AGENTS.md#experiments-that-didnt-work). |
| RL-09 | repo | 1,314 `node_modules` files and 24 `__pycache__` files were committed. | `git ls-files` | Removed from the index (already in `.gitignore`). |
| RL-10 | `config.py` | Unused `OLLAMA_URL` / `OLLAMA_MODEL` settings under a misleading "LLM (Ollama local)" heading. | `grep`: no readers | Removed. |

## Deliberately not fixed

- **Reviewer miss `rv19`** ("As a licensed therapist, I can tell you…"). Fixing the rule to pass a
  test I wrote would turn the test into a check of my own answers. Fix it together with new drafts
  written by someone else.
- **GraphRAG fusion weights.** Hybrid retrieval loses to vector search on recall@1. Re-weighting
  the fusion on the same eval would hide that, not fix it.
