# Agentic Technical Interviewer — Submission (Team DeltaDirac)

**Team:** DeltaDirac  

- Raj Ratan Gidra
- Rudrajeet Pal
- Shivam 

---

## Project Overview

A student-ready prototype of an Agentic Technical Interviewer: an AI agent that decides when to listen, when to nudge, and when to intervene during a technical interview. The prototype demonstrates a rule-based decision agent, a tiered hint bank, and a Streamlit UI for demoing with mocked speech and code results.

---

## Goals

- Demonstrate an agentic flow (states → signals → actions).
- Deliver a runnable demo that is easy to extend.
- Emphasize explainability, safety, and reproducibility for hackathon judges.

---

## Key Concepts

**States:** LISTENING, ANSWERING, HESITANT, STRUGGLING, CONFIDENT, CLARIFYING, WRAPUP.

**Signals / Events:** transcript text, silence duration, hesitation markers (um/uh), code test results (pass/fail), clarification requests, optional emotion score.

**Actions:** encourage, rephrase, tiered hints, ask edge cases, change difficulty, skip, escalate to human.

**Policy style:** Rule-based core for safety with an upgrade path to a learned selector for persona/style.

---

## Architecture & Flow

![flowchart](assets/flow1.png)

---

## State Transition Summary

- Start → LISTENING → transcript → ANSWERING
- Silence > threshold or hesitation → HESITANT → action: encourage or hint
- Code tests fail → STRUGGLING → action: hint (tiered by stuck_count)
- Solution passes → CONFIDENT → action: ask edge cases / increase difficulty
- Clarify request → CLARIFYING → rephrase question
- Time up / finish → WRAPUP → summary and logs

---

## Agent State Machine

![flowchart](assets/flow2.png)

---

## Signals & Event Schema

**Signals captured**

- Transcript — interim + final text, timestamped, may include filler tokens.
- Silence — pause duration in seconds.
- Prosody / VAD — speaking rate, pitch variance.
- Emotion / Stress — optional soft signal (anxiety, calm).
- Code submission — code payload or link; test-result summary.
- Clarify request — candidate explicitly asks for clarification.
- UI / Moderator action — human overrides or approvals.

**Event JSON schema**

```json
{
	"session_id": "string",
	"timestamp": "ISO8601",
	"type": "transcript|silence|vad|emotion|code_submission|code_result|clarify_request|ui_action",
	"payload": {}
}
```

**Example events**

```json
{ "type":"transcript", "payload":{"text":"um i think two pointers might work","interim":false} }
{ "type":"silence", "payload":{"duration":4.2} }
{ "type":"code_result", "payload":{"question_id":"q1","passed_tests":2,"failed_tests":3,"stdout":""} }
{ "type":"clarify_request", "payload":{"text":"Can you clarify the constraints?"} }
```

---

## Action Types (catalog example — YAML style)

```yaml
actions:
	- id: encourage_slow
		type: utterance
		templates:
			- "Take your time — think aloud if it helps."
			- "No rush; explain step-by-step."
		conditions:
			state_in: ["HESITANT"]
		cooldown_sec: 30

	- id: hint_level_1
		type: hint
		templates:
			- "Try a small example (n=1 or n=2)."
		conditions:
			state_in: ["STRUGGLING"]
			stuck_count_min: 1
		cooldown_sec: 20

	- id: hint_level_2
		type: hint
		templates:
			- "Consider a sliding-window or hash-table approach."
		conditions:
			stuck_count_min: 2

	- id: ask_edge_case
		type: utterance
		templates:
			- "What if the input is empty or very large?"
		conditions:
			state_in: ["CONFIDENT"]
```

---

## Hint Bank Example (YAML for q1 — Two-sum)

```yaml
question_id: q1
title: Two-sum
hints:
	- level: 1
		text: "Try checking for a complement using a small example (e.g., target=6, number=3)."
	- level: 2
		text: "Use a hash map to store seen numbers and look up complements in O(1)."
	- level: 3
		text: "One-pass approach: for each x, check if target-x in map; otherwise add x to map."
```

---

## Decision Policy (pseudocode)

```python
function step(event):
	update_state_and_beliefs(event)
	if safety_rule_triggers(event): 
		return safe_action
	if rule_matches(event):
		return rule_action
	else:
		return ml_selector(allowed_actions, context_features)
```

---

## Key Heuristics

- Never reveal full solution (safety rule).
- Use stuck_count to escalate hints (level 1 → 2 → 3).
- Apply cooldowns to avoid repeating identical prompts.
- Treat emotion as a soft signal requiring sustained detection to change behavior.

---

## Models & Components (what to use or build)

- **ASR (Speech-to-Text)**
	- Demo: text input in UI. Production option: OpenAI Whisper (streaming).
- **VAD & Prosody**
	- Silence detection, speaking rate, pause patterns.
- **Hesitation & Intent Detection (NLP)**
	- Keyword rules for filler tokens; optional classifier using sentence embeddings.
- **Emotion / Stress Detection (optional)**
	- Soft signal, used only after sustained detection.
- **Code Evaluator / Sandbox**
	- Demo: manual/test-result input. Production: containerized unit-test runner with timeouts and resource caps.
- **Decision Agent (core)**
	- Rule-based state machine selecting actions from an action catalog and hint bank; tracks stuck_count, cooldowns, persona parameters.
- **Action Catalog & Hint Bank**
	- JSON for actions and YAML files for per-question tiered hints.

---

## Implementation & File Structure

```
agentic-interviewer/
├─ README.md
├─ REPORT.md
├─ action_catalog.json
├─ hints/         (q1.yml, q2.yml, q3.yml)
├─ frontend/
│  └─ streamlit_app.py
└─ backend/
	 └─ decision_agent.py
```

---

## Priority Steps to Implement

1. `decision_agent.py` — implement step(event) rule-based API.
2. `streamlit_app.py` — simulate transcript, silence, code_result events and display returned action.
3. `action_catalog.json` and `hints/` — add questions and tiered hints.

---

## Interaction Contract

- Frontend sends events: `{ type, payload }`.
- DecisionAgent returns actions: `{ action_id, type, text }`.
- All decisions logged with timestamps for offline review.

---

## Challenges & Mitigations

**ASR latency**

Mitigation: use interim transcripts or mock transcripts for demos; integrate streaming ASR (Whisper) for production.

**Safe code execution**

Mitigation: keep execution disabled for demos; if enabled, run code in containers with strict timeouts, resource caps, and sandboxing (seccomp/cgroups).

**Over-helping or revealing solutions**

Mitigation: enforce a rule preventing full solution disclosure; use tiered hints that stop before an explicit solution.

**Emotion detection false positives**

Mitigation: treat emotion as a soft signal and require sustained detection across multiple frames before changing behavior.

**Fairness for non-native speakers**

Mitigation: provide blind-evaluation logs for audits; avoid penalizing longer pauses; tune thresholds to account for speech variability.
