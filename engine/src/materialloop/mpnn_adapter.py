import json
import re
import sys
import time

from .common import ROOT, read_json, relative, run_logged, sequence_hash, write_json, write_text
from .geometry import AA3, read_chains, write_pdb


def verify_generated(chains, groups, parent, allowed):
    by_group = {}
    for group, labels in groups.items():
        amino = chains[labels[0]]
        if any(chains[label] != amino for label in labels):
            raise ValueError(f"Tied chains diverge in component {group}")
        if len(amino) != len(parent[group]) or set(amino) - AA3.keys():
            raise ValueError(f"Invalid generated sequence length or alphabet for component {group}")
        edited = set(allowed[group])
        if any(base != derived and index not in edited
               for index, (base, derived) in enumerate(zip(parent[group], amino, strict=True), 1)):
            raise ValueError(f"Preserved site changed in component {group}")
        by_group[group] = amino
    return by_group


def parse_fasta(path):
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    if not lines or len(lines) % 2 or any(not line.startswith(">") for line in lines[::2]):
        raise ValueError(f"Unexpected ProteinMPNN FASTA format in {path}")
    return [(header, amino) for header, amino in zip(lines[::2], lines[1::2])]


def generate(scaffold, parent, positions, temperature, seed, count, directory, config):
    directory.mkdir(parents=True, exist_ok=True)
    groups = scaffold["groups"]
    labels = sorted(label for members in groups.values() for label in members)
    chain_parent = {label: parent[group] for group, members in groups.items() for label in members}
    chain_mask = {label: set(positions[group]) for group, members in groups.items() for label in members}
    reference = read_chains(ROOT / scaffold["reference"])
    pdb = directory / "parent.pdb"
    write_pdb(pdb, reference, sequences=chain_parent, backbone_only=True)
    fixed = {label: sorted(set(range(1, len(chain_parent[label]) + 1)) - chain_mask[label]) for label in labels}
    tied = [dict.fromkeys(members, [position]) for group, members in groups.items()
            if len(members) > 1 for position in positions[group]]
    write_text(directory / "fixed.jsonl", json.dumps({pdb.stem: fixed}) + "\n")
    write_text(directory / "tied.jsonl", json.dumps({pdb.stem: tied}) + "\n")
    write_json(directory / "mask.json", {"temperature": temperature, "seed": seed, "editable_positions": positions,
                                         "reference": scaffold["reference"], "parent_sha256": sequence_hash(parent)})
    prefix = ROOT / ".tools/ProteinMPNN"
    log = directory / "proteinmpnn.log"
    telemetry = directory / "gpu.json"
    command = [
        sys.executable, ROOT / "scripts/gpu_worker.py", prefix / "protein_mpnn_run.py", telemetry,
        "--pdb_path", pdb, "--pdb_path_chains", " ".join(labels), "--fixed_positions_jsonl", directory / "fixed.jsonl",
        "--tied_positions_jsonl", directory / "tied.jsonl", "--out_folder", directory,
        "--model_name", config["model_name"], "--sampling_temp", str(temperature),
        "--num_seq_per_target", count, "--batch_size", config["batch_size"], "--seed", seed,
    ]
    write_json(directory / "command.json", [str(arg) for arg in command])
    start = time.monotonic()
    proc = run_logged(command, log)
    resources = dict(read_json(telemetry) if telemetry.exists() else {}, wall_seconds=time.monotonic() - start)
    if proc.returncode:
        return [], dict(resources, error=f"ProteinMPNN exit {proc.returncode}", log=relative(log))
    records = parse_fasta(directory / "seqs" / "parent.fa")
    header, amino = records[0]
    names = re.search(r"designed_chains=\[([^\]]+)\]", header)
    chain_order = re.findall(r"'([^']+)'", names.group(1)) if names else []
    if chain_order != labels or amino.split("/") != [chain_parent[label] for label in labels]:
        raise ValueError("Official ProteinMPNN input chain or sequence confirmation failed")
    if len(records) != count + 1:
        raise ValueError("ProteinMPNN emitted an unexpected number of candidates")
    generated = []
    for entry, amino in records[1:]:
        try:
            assembled = dict(zip(chain_order, amino.split("/"), strict=True))
            sequences = verify_generated(assembled, groups, parent, positions)
            scores = dict((k, float(v)) for k, v in re.findall(r"(score|global_score|seq_recovery)=([\d.eE+-]+)", entry))
            generated.append({"sequences": sequences, "sequence_hash": sequence_hash(sequences),
                              "mpnn_score": scores.get("score"), "mpnn_global_score": scores.get("global_score"),
                              "mpnn_sequence_recovery": scores.get("seq_recovery"), "generation_status": "valid"})
        except ValueError as error:
            generated.append({"generation_status": "invalid", "generation_error": str(error)})
    return generated, dict(resources, log=relative(log))


def write_fasta(path, sequences, candidate_id):
    write_text(path, "".join(f">{candidate_id}_component_{group}\n{amino}\n" for group, amino in sequences.items()))
