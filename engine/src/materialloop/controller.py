import csv
import json
import statistics
from itertools import combinations

from . import agent_adapter, boltz_adapter, mpnn_adapter
from .common import ROOT, read_json, relative, sequence_hash, write_csv, write_json, write_text
from .policies import decide_baseline


RESULTS = ROOT / "results"
STRATEGIES = ("fixed", "rule", "agent")
LABELS = ("confirmed_assembly", "not_confirmed_in_screen")


def numerical_seed(seed, round_number, slot=0):
    return seed * 1_000_003 + round_number * 1009 + slot


def candidate_rank(row):
    return (-row["q"], row["candidate_id"])


def ranked_candidates(slots):
    unique = {}
    for row in sorted((item for item in slots if item.get("q") is not None), key=candidate_rank):
        unique.setdefault(row["sequence_hash"], row)
    return list(unique.values())


def make_state(scaffold, round_number, remaining, slots, decisions):
    summaries = {}
    for row in ranked_candidates(slots)[:5]:
        summary = {field: row[field] for field in ("q", "contact_f1", "rmsd_b_angstrom", "plddt",
                                                     "interface_iptm", "clash_pairs", "round")}
        repair = {}
        for group, allowed in scaffold["allowed_positions"].items():
            observed = set(row["missing_contact_positions"][group]) | set(row["low_confidence_positions"][group])
            repair[group] = sorted(set(allowed) & observed)
        summary.update(repair_positions=repair, lost_positions=row["missing_contact_positions"],
                       low_confidence_positions=row["low_confidence_positions"])
        summaries[row["candidate_id"]] = summary
    rounds = {}
    for row in slots:
        values = rounds.setdefault(row["round"], {"slots": 0, "valid": 0, "best_q": None, "failures": {}})
        values["slots"] += 1
        if row.get("q") is None:
            status = row.get("evaluation_status") or row.get("prediction_status")
            values["failures"][status] = values["failures"].get(status, 0) + 1
        else:
            values["valid"] += 1
            values["best_q"] = max(row["q"], values["best_q"] or 0)
    return {
        "scaffold_id": scaffold["design_id"], "round": round_number, "remaining_budget": remaining,
        "parents": summaries, "allowed_positions": scaffold["allowed_positions"],
        "core_positions": scaffold["core_positions"], "previous_rounds": rounds,
        "historical_diversity": diversity(scaffold, slots),
        "last_action": decisions[-1]["resolved"] if decisions else None,
        "last_action_fallback": decisions[-1]["fallback"] if decisions else None,
    }


def diversity(scaffold, slots):
    valid = [row for row in slots if row.get("sequences") and row.get("logical_prediction")]
    unique = {row["sequence_hash"]: row["sequences"] for row in valid}
    masks = scaffold["allowed_positions"]
    denominator = sum(map(len, masks.values()))
    distances = [
        sum(a[group][i - 1] != b[group][i - 1] for group, positions in masks.items() for i in positions) / denominator
        for a, b in combinations(unique.values(), 2)
    ]
    return {"unique_sequences": len(unique), "submitted_sequences": len(valid),
            "unique_fraction": len(unique) / len(valid) if valid else None,
            "mean_pairwise_mutable_fraction": statistics.mean(distances) if distances else None}


def choose_sequences(generated, prior_hashes, start_hash, limit):
    seen = set(prior_hashes) | {start_hash}
    eligible = sorted((row for row in generated if row.get("generation_status") == "valid"),
                      key=lambda row: (row["mpnn_score"] if row["mpnn_score"] is not None else float("inf"), row["sample"]))
    selected = []
    for row in eligible:
        fingerprint = row["sequence_hash"]
        if fingerprint in seen:
            row["selection_status"] = "duplicate"
        else:
            seen.add(fingerprint)
            if len(selected) < limit:
                selected.append(row)
                row["selection_status"] = "selected"
            else:
                row["selection_status"] = "outside_budget"
    return selected


def predict_cached(scaffold, row, seed, directory, cache, config):
    cache_file = cache / scaffold["design_id"] / str(seed) / f"{row['sequence_hash']}.json"
    if cache_file.is_file():
        found = read_json(cache_file)
        return dict(found, physical_prediction=False, reused_prediction_seconds=found["prediction_seconds"], prediction_seconds=0)
    predicted = boltz_adapter.predict(scaffold, row["sequences"], seed, directory, config)
    if predicted["prediction_status"] == "succeeded":
        write_json(cache_file, predicted)
    return predicted


def run_episode(scaffold, strategy, seed, directory, cache, config):
    plan = config["experiment"]
    round_limit = plan["rounds"]
    generated_count = plan["generated_per_round"]
    slots_per_round = plan["predicted_per_round"]
    decisions, slots, generated_all = [], [], []
    for round_number in range(1, round_limit + 1):
        remaining = round_limit * slots_per_round - len(slots)
        stage_dir = directory / f"round_{round_number:02}"
        state = make_state(scaffold, round_number, remaining, slots, decisions)
        state_file = stage_dir / "state.json"
        if state_file.is_file() and read_json(state_file) != json.loads(json.dumps(state)):
            raise RuntimeError(f"Historical state changed, use a new experiment ID: {state_file}")
        write_json(state_file, state)
        decision_file = stage_dir / "decision.json"
        if decision_file.is_file():
            decision = read_json(decision_file)
        else:
            decision = (agent_adapter.decide(state, stage_dir / "agent", config["policy"]) if strategy == "agent"
                        else decide_baseline(strategy, state, config["policy"]))
            write_json(decision_file, decision)
        action = decision["resolved"]
        raw_file = stage_dir / "generated.json"
        common = {"scaffold": scaffold["design_id"], "strategy": strategy, "seed": seed, "round": round_number,
                  "action": action["name"], "parent_candidate_id": action["parent_id"],
                  "temperature": action["temperature"], "fallback": decision["fallback"]}
        if raw_file.is_file():
            raw = read_json(raw_file)
            generated, mpnn = raw["candidates"], raw["resources"]
            picked = sorted((row for row in generated if row.get("slot")), key=lambda row: row["slot"])
        else:
            parent = next((row["sequences"] for row in slots if row["candidate_id"] == action["parent_id"]),
                          scaffold["sequences"])
            command_seed = numerical_seed(seed, round_number)
            try:
                entries, mpnn = mpnn_adapter.generate(scaffold, parent, action["positions"], action["temperature"], command_seed,
                                                      generated_count, stage_dir / "mpnn", config["mpnn"])
            except (ValueError, FileNotFoundError) as error:
                entries, mpnn = [], {"error": str(error)}
            if not entries:
                entries = [{"generation_status": "failed", "generation_error": mpnn["error"]} for _ in range(generated_count)]
            generated = [dict(row, **common, sample=i, candidate_id=f"r{round_number:02}c{i:02}", generation_seed=command_seed,
                              selection_status="ineligible") for i, row in enumerate(entries, 1)]
            for row in generated:
                if "sequences" in row:
                    fasta = stage_dir / "fasta" / f"{row['candidate_id']}.fasta"
                    mpnn_adapter.write_fasta(fasta, row["sequences"], row["candidate_id"])
                    row["fasta_path"] = relative(fasta)
            picked = choose_sequences(generated, [row.get("sequence_hash") for row in slots],
                                      sequence_hash(scaffold["sequences"]), slots_per_round)
            for slot, row in enumerate(picked, 1):
                row["slot"] = slot
            write_json(raw_file, {"candidates": generated, "resources": mpnn})
        generated_all.extend(generated)
        round_slots = []
        for slot in range(1, slots_per_round + 1):
            slot_file = stage_dir / f"slot_{slot:02}.json"
            if slot_file.is_file():
                result = read_json(slot_file)
            elif slot <= len(picked):
                row = picked[slot - 1]
                prediction = predict_cached(scaffold, row, numerical_seed(seed, round_number, slot),
                                            stage_dir / "predictions" / f"slot_{slot:02}", cache, config)
                result = dict(row, logical_prediction=True, **prediction)
                write_json(slot_file, result)
            else:
                result = dict(common, candidate_id=f"r{round_number:02}empty{slot:02}", slot=slot,
                              generation_status="unfilled", prediction_status="unfilled",
                              evaluation_status="not_evaluated", logical_prediction=True, physical_prediction=False)
                write_json(slot_file, result)
            slots.append(result)
            round_slots.append(result)
            print(f"{scaffold['design_id']} {strategy} seed={seed} round={round_number} slot={slot} "
                  f"{result['evaluation_status']} Q={result.get('q')}", flush=True)
        decisions.append(dict(decision, **common, state=state, observed=round_slots, mpnn=mpnn))
    return slots, decisions, generated_all


def target_scaffold(row):
    return read_json((ROOT / row["structure_path"]).with_name("scaffold_map.json"))


def freeze_configuration(directory, config):
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / "resolved_configuration.json"
    if lock.is_file() and read_json(lock) != config:
        raise RuntimeError(f"Configuration differs from {lock}; choose a new experiment ID")
    write_json(lock, config)


def run_benchmark(selection, stage, config):
    directory = ROOT / "experiments" / "runs" / config["experiment_id"]
    freeze_configuration(directory, config)
    if stage == "benchmark" and not config.get("formal_frozen"):
        raise RuntimeError("Complete the feasibility run and freeze the formal configuration first")
    cache = directory / "prediction_cache"
    slots, decisions, generated = [], [], []
    for row in selection["selected"][:config["scaffold_count"]]:
        scaffold = target_scaffold(row)
        for seed in config["experiment"]["seeds"]:
            for strategy in STRATEGIES if stage == "benchmark" else ("agent",):
                branch = directory / scaffold["design_id"] / str(seed) / strategy
                output = run_episode(scaffold, strategy, seed, branch, cache, config)
                slots.extend(output[0])
                decisions.extend(output[1])
                generated.extend(output[2])
                export_results(config["experiment_id"], slots, decisions, generated, canonical=stage == "benchmark")
    return slots


def export_results(experiment, slots, decisions, generated, canonical=False):
    folder = RESULTS if canonical else RESULTS / experiment
    single_fields = ["scaffold", "strategy", "seed", "round", "slot", "candidate_id", "parent_candidate_id", "action",
                     "temperature", "fallback", "sequence_hash", "generation_seed", "generation_status", "mpnn_score",
                     "logical_prediction", "physical_prediction", "prediction_seed", "prediction_status",
                     "evaluation_status", "prediction_error", "evaluation_error", "interface_iptm", "global_iptm",
                     "plddt", "interface_plddt", "contact_precision", "contact_recall", "contact_f1",
                     "rmsd_b_angstrom", "clash_pairs", "q", "prediction_seconds", "reused_prediction_seconds",
                     "fasta_path", "structure_path", "confidence_path", "pae_path", "prediction_log"]
    write_csv(folder / "metrics.csv", slots, single_fields)
    write_csv(folder / "generated.csv", generated, [key for key in dict.fromkeys(k for row in generated for k in row)
                                                    if key != "sequences"])
    write_text(folder / "trajectories.jsonl", "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in decisions))
    write_json(folder / "complete_records.json", slots)


def retrospective_selection(config, manifest):
    eligible = [row for row in manifest if row["primary_screen"] == "1" and row["structure_path"]
                and row["sequence_matches_table_s2"] == "True" and row["experimental_status"] in LABELS]
    by_family = {}
    for row in eligible:
        by_family.setdefault(row["scaffold_id"], []).append(row)
    pairs = []
    for rows in by_family.values():
        options = [(a, b) for a in rows for b in rows if a["experimental_status"] == LABELS[0]
                   and b["experimental_status"] == LABELS[1]]
        if options:
            pairs.append(min(options, key=lambda ab: (abs(token_count(ab[0]) - token_count(ab[1])),
                                                       sum(map(token_count, ab)), ab[0]["design_id"], ab[1]["design_id"])))
    pairs.sort(key=lambda ab: (max(map(token_count, ab)), sum(map(token_count, ab)), ab[0]["design_id"]))
    size = config["retrospective"]["pairs"]
    return [row for pair in pairs[:size] for row in pair]


def token_count(row):
    return int(row["length_a"]) + int(row["length_b"])


def run_retrospective(selection, config):
    experiment = ROOT / "experiments/runs" / (config["experiment_id"] + "_public")
    freeze_configuration(experiment, config)
    with (ROOT / "data/manifests/t33_manifest.csv").open(encoding="utf-8", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    selected = retrospective_selection(config, manifest)
    base = [dict(row, kind="start_reference") for row in selection["selected"][:config["scaffold_count"]]]
    external = [dict(row, kind="published_case") for row in selected]
    write_json(experiment / "selected_cases.json", {"selection": "Primary screen and verified sequences; one confirmed/unconfirmed pair per family, prioritized by local length.",
                                                    "cases": base + external})
    rows = []
    for record in base + external:
        case_id = record["design_id"]
        scaffold = target_scaffold(record)
        sequence_key = sequence_hash(scaffold["sequences"])
        loc = experiment / record["kind"] / case_id
        result = loc / "evaluation.json"
        if result.is_file():
            output = read_json(result)
        else:
            summary = boltz_adapter.predict(scaffold, scaffold["sequences"], config["retrospective"]["seed"], loc, config)
            output = dict(summary, design_id=case_id, scaffold=record["scaffold_id"], kind=record["kind"],
                          experimental_status=record["experimental_status"], crystal=record["pdb_experimental"],
                          sequence_hash=sequence_key)
            write_json(result, output)
        rows.append(output)
        print(f"public {case_id} {output['evaluation_status']} Q={output.get('q')}", flush=True)
        write_json(RESULTS / "public_cases.json", rows)
        fields = ["design_id", "scaffold", "kind", "experimental_status", "crystal", "sequence_hash",
                  "prediction_status", "evaluation_status", "q", "interface_iptm", "plddt", "interface_plddt",
                  "contact_f1", "rmsd_b_angstrom", "clash_pairs", "prediction_seconds", "structure_path"]
        write_csv(RESULTS / "public_cases.csv", rows, fields)
    return rows
