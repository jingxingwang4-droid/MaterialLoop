from math import isfinite


TEMPERATURES = {
    "explore": (0.20, 0.30),
    "exploit": (0.10, 0.20),
    "interface_repair": (0.10, 0.20),
    "backbone_preserve": (0.10, 0.20),
    "restart": (0.10, 0.30),
}
CUSTOM = {"exploit", "interface_repair"}


def legal_names(state):
    if state["round"] == 1:
        return ["explore"]
    if not state["parents"]:
        return ["restart"]
    names = ["explore", "exploit", "backbone_preserve", "restart"]
    if any(any(values for values in parent["repair_positions"].values()) for parent in state["parents"].values()):
        names.append("interface_repair")
    return names


def validate_action(request, state):
    if type(request) is not dict or set(request) != {"name", "arguments"}:
        raise ValueError("Expected an object with name and arguments only")
    name, args = request["name"], request["arguments"]
    if type(name) is not str or name not in legal_names(state) or type(args) is not dict:
        raise ValueError("Action unavailable in the current state")
    has_parent = name != "restart" and state["round"] > 1
    required = {"temperature"}
    required |= {"parent_id"} if has_parent else set()
    required |= {"positions"} if name in CUSTOM else set()
    if set(args) != required:
        raise ValueError(f"Required argument keys: {sorted(required)}")
    temperature = args["temperature"]
    low, high = TEMPERATURES[name]
    if type(temperature) not in (float, int) or not isfinite(temperature) or not low <= temperature <= high:
        raise ValueError(f"Temperature must be in [{low}, {high}]")
    parent_id = args.get("parent_id")
    if has_parent and (type(parent_id) is not str or parent_id not in state["parents"]):
        raise ValueError("Choose an existing parent_id from the state")
    if name in CUSTOM:
        allowed = state["parents"][parent_id]["repair_positions"] if name == "interface_repair" else state["allowed_positions"]
        positions = args["positions"]
        if type(positions) is not dict or not positions or set(positions) - {"A", "B"}:
            raise ValueError("positions must use group keys A and B")
        total = 0
        for group, values in positions.items():
            if type(values) is not list or any(type(value) is not int for value in values):
                raise ValueError("positions must contain lists of contiguous integer indices")
            if len(set(values)) != len(values) or set(values) - set(allowed[group]):
                raise ValueError(f"Invalid editable positions for {group}")
            total += len(values)
        cap = min(12, sum(map(len, state["allowed_positions"].values())) - 1)
        if not 1 <= total <= cap:
            raise ValueError(f"Choose 1 to {cap} editable positions total")
        positions = {group: sorted(positions.get(group, [])) for group in "AB"}
    elif name == "backbone_preserve":
        positions = state["core_positions"]
    else:
        positions = state["allowed_positions"]
    if state["remaining_budget"] < 1:
        raise ValueError("Prediction budget exhausted")
    return {"name": name, "parent_id": parent_id, "temperature": temperature, "positions": positions}


def request(name, temperature, **kwargs):
    return {"name": name, "arguments": {"temperature": temperature, **kwargs}}


def rule_request(state, settings):
    if state["round"] == 1:
        return request("explore", settings["initial_temperature"])
    if not state["parents"]:
        return request("restart", settings["initial_temperature"])
    parent_id, parent = next(iter(state["parents"].items()))
    feedback = parent["repair_positions"]
    if parent["contact_f1"] < settings["repair_f1"] and any(feedback.values()):
        return request("interface_repair", settings["refine_temperature"], parent_id=parent_id,
                       positions={g: values[:4] for g, values in feedback.items()})
    if parent["rmsd_b_angstrom"] > settings["preserve_rmsd"]:
        return request("backbone_preserve", settings["refine_temperature"], parent_id=parent_id)
    alternatives = {group: list(reversed(values))[:4] for group, values in state["allowed_positions"].items()}
    return request("exploit", settings["refine_temperature"], parent_id=parent_id, positions=alternatives)


def decide_baseline(strategy, state, settings):
    if strategy == "fixed":
        proposed = request("explore" if state["round"] == 1 else "restart", settings["initial_temperature"])
    else:
        proposed = rule_request(state, settings)
    return {"request": proposed, "resolved": validate_action(proposed, state), "fallback": False, "controller": strategy}
