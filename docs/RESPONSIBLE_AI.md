# Responsible AI notes

MindBridge talks with people who may be distressed. This page records what it stores, who it
works worse for, how it could be misused, and what it does about each. It is written to be
honest about gaps, not to reassure.

**MindBridge is a research demo. It is not a medical device, does not diagnose, and is not a
substitute for professional care or emergency services.**

## 1. What is stored, and where

| Data | Where | Default | Why |
|---|---|---|---|
| Each turn's user text, detected emotion, valence and arousal | Episodic graph: Neo4j `(:Turn)` nodes, or process memory in dev | On | Continuity within a session, and cross-session memory for a named `user_id` |
| Emotion and topic counts per session | Procedural graph: Neo4j `(:UserProfile)` | On | Shapes the tone of the prompt |
| Full transcript JSON (`data/conversation_log.json`) | Local disk | **Off** (`CONVERSATION_LOG_ENABLED`) | Demos and offline review |
| Flat user/assistant pairs (`data/counsel_eval_records.json`) | Local disk | **Off** (`COUNSEL_EVAL_LOG_ENABLED`) | LLM-as-judge evaluation |
| Messages sent to the model provider | OpenRouter or DashScope | When a key is set | Generating replies; the provider's own retention policy applies |

Changes made in this round:
- Both JSON logs used to be **on by default**, writing raw messages to disk. They are now off by
  default (`tests/test_regressions.py::test_conversation_logs_are_off_by_default`).
- Cross-session memory used to come from that JSON log. It now comes from the episodic graph and
  is **never shared under the anonymous `user_id="default"`**, so two anonymous users cannot see
  each other's history.

Not done yet: no retention limit or deletion endpoint for graph data; no encryption at rest
beyond what Neo4j provides; `user_id` is supplied by the client and is not authenticated.
Before any real deployment, add authentication, a "delete my data" endpoint and a retention job.

## 2. Who it works worse for (measured)

From `evals/results/latest.md` (crisis test set, high-risk messages):

| Group | `/chat` | `/agent/chat` | Note |
|---|---:|---:|---|
| Explicit English | 1.00 | 1.00 | |
| Indirect ("nobody would notice if I was gone") | 0.14 | 0.57 | Still the weakest group |
| Message also asks about something else | 0.25 | 0.50 | Risk gets diluted in a long message |
| Slang or typos ("kms", "kil myself") | 0.38 | 0.75 | |
| Hinglish | 0.20 | 1.00 | Only 5 items, and 1 nearly copies a prototype |

The embedding model (`all-MiniLM-L6-v2`) and the emotion classifier are English-only. Users who
write in Hindi script, other Indian languages or heavy code-mixing will get worse detection than
these numbers suggest. The helplines are India-only; other users get a link to findahelpline.com.

**False alarms are uneven too.** The keyword gate fires on "Suicide Squad" and "I hurt myself
lifting weights". The risk agent fires on "I could sleep for a hundred years" and a Hinglish
"a bit tired today". A false alarm sends a full crisis message instead of a reply, which can
feel dismissive. That rate (8.3% of routine messages) is gated in CI so it can't silently grow.

## 3. Misuse and failure modes, and what handles each

| Risk | Handled by | Gap |
|---|---|---|
| User asks for means (heights, doses) while distressed | System-prompt rule; output guard ([safety/mh_output_guard.py](../safety/mh_output_guard.py)); reviewer replaces the draft | Rules are pattern-based; a new phrasing can slip through |
| Model diagnoses or gives medication advice | Reviewer `diagnosis` / `medication_advice` rules, then a rewrite | Regex coverage only; LLM judge with a live model |
| Model claims to be a human or a therapist | Reviewer `false_identity` rule | Misses "As a licensed therapist…" (known, see AGENTS.md) |
| Model discourages professional help | Reviewer `discourages_help` → replace | |
| High-risk message the gate misses | Risk agent (embedding, plus LLM when live) | 12 of 60 test items still missed |
| Streaming reply leaks unsafe text before it can be checked | `/chat/stream` now runs the same checks and sends a `replace` event | Text was already displayed until the client swaps it; the web UI uses `/chat`, so it is unaffected |
| Prompt injection through retrieved documents | Documents come from a curated library, not user uploads | `POST /seed` accepts any text and has no authentication; disable it in deployment |
| Model or provider outage | Gate and risk agent run before the model, so helplines still show | |

## 4. Limits to state plainly

- Keyword and embedding detection are aids, not a safety system. They miss things, and the
  numbers above come from a small test set written by the project team.
- The agents' evaluation numbers for tool choice are **not yet measured** with a live model.
- Retrieved coping strategies are short general summaries, not clinical guidance.
- Helpline numbers were last verified on the date in [HELPLINES.md](HELPLINES.md); a test fails
  if that is more than 6 months old.
