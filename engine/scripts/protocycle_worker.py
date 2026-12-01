"""One isolated decision session using the official model and tokenizer."""

import json
from pathlib import Path
import re
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, StoppingCriteria

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from materialloop.agent_adapter import extract_tool
from materialloop.common import write_json
from materialloop.policies import validate_action


class EndToolCall(StoppingCriteria):
    def __init__(self, tokenizer, initial_length):
        self.tokenizer = tokenizer
        self.initial_length = initial_length

    def __call__(self, input_ids, scores, **kwargs):
        tail = input_ids[0, max(self.initial_length, input_ids.shape[-1] - 20):]
        return "</tool_call>" in self.tokenizer.decode(tail, skip_special_tokens=False)


def decide_case(data, tokenizer, model, max_new_tokens):
    state, tools = data["state"], data["tools"]
    parents = list(state["parents"])
    system = (
        "You are the decision planner in a local protein material geometry benchmark. "
        "Choose exactly one allowed design action. Do not generate a sequence. "
        "Use only the observed results, legal parent IDs, editable indices and remaining budget in the state. "
        "If you write a plan, keep it to one brief sentence, then output the function call. "
        "For a subset choose 1 to 12 positions total. Favor high Q and consider lost contacts, "
        "relative pose error and alternative search actions."
    )
    if state["round"] == 1:
        system += ' Example syntax: <tool_call>{"name":"explore","arguments":{"temperature":0.25}}</tool_call>.'
    elif parents:
        system += (
            f" Exact legal parent_id strings: {json.dumps(parents)}. "
            "Whenever a tool requires parent_id, copy one exact quoted string from that list. "
            "A null parent_id is forbidden. Only the restart tool may use the original reference, "
            "and its arguments consist of temperature alone. Use exactly the argument keys required for the selected tool."
        )
    displayed = dict(state)
    if displayed.get("last_action") is not None and displayed["last_action"]["parent_id"] is None:
        displayed["last_action"] = {key: value for key, value in displayed["last_action"].items() if key != "parent_id"}
        displayed["last_action"]["parent_source"] = "initial reference in the previous round"
    attempts = []
    retry = ""
    for _ in range(2):
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": json.dumps(displayed, separators=(",", ":")) + retry}]
        inputs = tokenizer.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        ).to(model.device)
        length = inputs.input_ids.shape[-1]
        start = time.monotonic()
        with torch.inference_mode():
            tokens = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, stopping_criteria=[EndToolCall(tokenizer, length)],
            )[0, length:]
        torch.cuda.synchronize()
        raw = tokenizer.decode(tokens, skip_special_tokens=False).removesuffix(tokenizer.eos_token).strip()
        tool_texts = re.findall(r"<tool_call>(.*?)</tool_call>", raw, re.DOTALL)
        if raw.strip().startswith("{") and not tool_texts:
            tool_texts = [raw.strip()]
        entry = {"seconds": time.monotonic() - start, "input_tokens": length, "new_tokens": len(tokens),
                 "tool_requests": [item[:1600] for item in tool_texts]}
        attempts.append(entry)
        try:
            proposed = extract_tool(raw)
            validate_action(proposed, state)
        except (ValueError, TypeError) as error:
            entry.update(valid=False, error=str(error)[:300])
            retry = f"\nPrevious output was invalid: {entry['error']}. Output exactly one legal <tool_call> now."
            if parents:
                retry += f" Use a quoted parent_id from {json.dumps(parents)} for a parent-based action."
        else:
            entry.update(valid=True)
            return {"request": proposed, "attempts": attempts}
    return {"request": None, "attempts": attempts}


def main():
    payload, output = map(Path, sys.argv[1:])
    data = json.loads(payload.read_text(encoding="utf-8"))
    cache = ROOT / "models/protocycle"
    tokenizer = AutoTokenizer.from_pretrained(cache, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        cache, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16,
        device_map={"": "cuda:0"}, attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    ).eval()
    max_new_tokens = data["settings"]["max_new_tokens"]
    if "cases" in data:
        outcomes = [{"test_id": case["test_id"], **decide_case(case, tokenizer, model, max_new_tokens)}
                    for case in data["cases"]]
        write_json(output, {"test_cases": outcomes, "isolated_test_only": True})
    else:
        write_json(output, decide_case(data, tokenizer, model, max_new_tokens))


if __name__ == "__main__":
    main()
