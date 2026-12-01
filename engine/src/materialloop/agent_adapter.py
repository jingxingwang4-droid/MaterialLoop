import json
import re
import sys
import time

from .common import ROOT, read_json, relative, run_logged, write_json
from .policies import CUSTOM, TEMPERATURES, legal_names, rule_request, validate_action


def strict_json(text):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicated JSON object key")
        return result
    return json.loads(text, object_pairs_hook=unique)


def extract_tool(raw):
    bodies = re.findall(r"<tool_call>(.*?)</tool_call>", raw, re.DOTALL)
    if len(bodies) == 1 and raw.count("<tool_call>") == 1:
        return strict_json(bodies[0].strip())
    if not bodies and raw.strip().startswith("{"):
        return strict_json(raw.strip())
    raise ValueError("Return exactly one complete tool call")


def tools_for(state):
    descriptions = {
        "explore": "Redesign the complete allowed interface.",
        "exploit": "Redesign a small chosen subset around a high-scoring parent.",
        "interface_repair": "Redesign a small subset of parent repair_positions.",
        "backbone_preserve": "Use only the predefined 4 Å core mask and preserve all other sites.",
        "restart": "Return to the reference sequences for a fresh complete-interface design.",
    }
    tools = []
    for name in legal_names(state):
        low, high = TEMPERATURES[name]
        props = {"temperature": {"type": "number", "minimum": low, "maximum": high}}
        if name != "restart" and state["round"] > 1:
            props["parent_id"] = {"type": "string", "enum": list(state["parents"])}
        if name in CUSTOM:
            props["positions"] = {"type": "object", "properties": {
                key: {"type": "array", "items": {"type": "integer"}} for key in "AB"
            }, "additionalProperties": False}
        tools.append({"type": "function", "function": {"name": name, "description": descriptions[name],
                     "parameters": {"type": "object", "properties": props, "required": list(props),
                                    "additionalProperties": False}}})
    return tools


def decide(state, directory, settings):
    directory.mkdir(parents=True, exist_ok=True)
    payload = directory / "input.json"
    raw_artifact = directory / "output.json"
    telemetry = directory / "gpu.json"
    log = directory / "protocycle.log"
    write_json(payload, {"state": state, "tools": tools_for(state), "settings": settings})
    command = [sys.executable, ROOT / "scripts/gpu_worker.py", ROOT / "scripts/protocycle_worker.py",
               telemetry, payload, raw_artifact]
    start = time.monotonic()
    proc = run_logged(command, log)
    result = read_json(raw_artifact) if raw_artifact.exists() else {"attempts": []}
    decision = {"attempts": result["attempts"], "inference_seconds": time.monotonic() - start, "controller": "agent",
                "decision_log": relative(log), "gpu": read_json(telemetry) if telemetry.exists() else None}
    if proc.returncode == 0 and result.get("request") is not None:
        decision.update(request=result["request"], resolved=validate_action(result["request"], state), fallback=False)
    else:
        fallback = rule_request(state, settings)
        decision.update(request=fallback, resolved=validate_action(fallback, state), fallback=True,
                        inference_error=f"Local model exit {proc.returncode}" if proc.returncode else "Two invalid tool calls")
    return decision
