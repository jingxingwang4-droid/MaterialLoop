import os
import sys
import time

import yaml

from .common import ROOT, read_json, relative, run_logged, write_json, write_text
from .evaluator import evaluate


def predict(scaffold, sequences, seed, directory, config):
    directory.mkdir(parents=True, exist_ok=True)
    model_input = directory / "candidate.yaml"
    groups = scaffold["groups"]
    write_text(model_input, yaml.safe_dump({"version": 1, "sequences": [
        {"protein": {"id": labels, "sequence": sequences[group], "msa": "empty"}}
        for group, labels in groups.items()
    ]}, sort_keys=False))
    log = directory / "boltz.log"
    telemetry = directory / "gpu.json"
    cache = ROOT / "models/boltz"
    parameters = config["boltz"]
    command = [
        sys.executable, ROOT / "scripts/gpu_worker.py", "boltz", telemetry, "predict", model_input,
        "--cache", cache, "--out_dir", directory, "--model", "boltz2", "--devices", "1",
        "--accelerator", "gpu", "--recycling_steps", parameters["recycling_steps"],
        "--sampling_steps", parameters["sampling_steps"], "--diffusion_samples", "1",
        "--max_parallel_samples", "1", "--output_format", "mmcif", "--num_workers", "0",
        "--preprocessing-threads", "1", "--seed", seed, "--write_full_pae", "--override",
    ]
    if not parameters["kernels"]:
        command.append("--no_kernels")
    write_json(directory / "command.json", [str(arg) for arg in command])
    start = time.monotonic()
    proc = run_logged(command, log, env=dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="2"))
    output = directory / "boltz_results_candidate"
    prediction_dir = output / "predictions" / "candidate"
    structure = prediction_dir / "candidate_model_0.cif"
    confidence = prediction_dir / "confidence_candidate_model_0.json"
    pae = prediction_dir / "pae_candidate_model_0.npz"
    record = output / "processed" / "records" / "candidate.json"
    metrics = {"prediction_seconds": time.monotonic() - start, "prediction_seed": seed,
               "prediction_log": relative(log), "physical_prediction": True}
    if telemetry.exists():
        metrics["prediction_gpu"] = read_json(telemetry)
    if proc.returncode or not all(path.is_file() for path in (structure, confidence, pae, record)):
        return dict(metrics, prediction_status="failed", evaluation_status="not_evaluated",
                    prediction_error=f"Boltz exit {proc.returncode}, structures and confidence/PAE/record are required")
    metrics.update({"prediction_status": "succeeded", "structure_path": relative(structure),
                    "confidence_path": relative(confidence), "pae_path": relative(pae)})
    try:
        model_chain_index = {chain["chain_name"]: chain["chain_id"] for chain in read_json(record)["chains"]}
        metrics.update(evaluate(ROOT / scaffold["reference"], structure, confidence, groups["A"], groups["B"],
                                sequences, model_chain_index, config["evaluation"]))
    except (ValueError, KeyError, TypeError) as error:
        metrics.update({"evaluation_status": "failed", "evaluation_error": str(error)})
    return metrics
