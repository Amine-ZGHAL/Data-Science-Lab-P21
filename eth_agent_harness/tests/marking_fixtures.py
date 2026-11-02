"""Neutral point-reading fixtures for tests focused on grader votes."""

import json

from eth_harness.pdf_marking import MARKING_SYSTEM


def is_marking(messages):
    return messages[0]["content"] == MARKING_SYSTEM


def neutral_marking(messages):
    content = messages[1]["content"]
    texts = [content] if isinstance(content, str) else [part["text"] for part in content if part["type"] == "text"]
    payload = next(json.loads(text) for text in texts if text.startswith("{"))
    return {"questions": [{"question_id": item["question_id"], "max_points": None,
                           "evidence": "", "marking_instructions": ""} for item in payload["questions"]],
            "problem_max_points": None, "problem_evidence": "", "marking_instructions": "",
            "supported": True, "reason": "No printed allocations in the invented fixture."}
