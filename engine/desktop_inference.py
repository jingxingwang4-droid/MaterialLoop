"""Run an isolated user design with the offline Windows engine. No installation step."""
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ENGINE = Path(__file__).resolve().parent
sys.path[:0] = [str(ENGINE), str(ENGINE / "src")]
from design_protocol import validate
for stream in (sys.stdout,sys.stderr):
    if hasattr(stream,"reconfigure"):
        stream.reconfigure(encoding="utf-8",errors="replace",line_buffering=True)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def design(folder):
    import yaml
    from materialloop import common, mpnn_adapter, boltz_adapter, agent_adapter, controller
    request = json.loads((folder/"request.json").read_text(encoding="utf-8"))
    plan = validate(request["plan"])
    workspace = Path(request["workspace"]).resolve()
    run_id = folder.name
    run = workspace/"experiments/runs"/run_id
    directory = run/plan["scaffold"]/str(plan["seed"])/plan["mode"]
    def portable_path(path):
        p = Path(path).resolve()
        return p.relative_to(workspace if p.is_relative_to(workspace) else ENGINE).as_posix()
    def native_logged(command,log,*,env=None):
        log.parent.mkdir(parents=True,exist_ok=True)
        with log.open("wb") as output:
            return subprocess.run([str(arg) for arg in command],cwd=ENGINE,env=env,stdin=subprocess.DEVNULL,
                stdout=output,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    for module in (common, mpnn_adapter, boltz_adapter, agent_adapter, controller):
        module.relative = portable_path
    for module in (common, mpnn_adapter, boltz_adapter, agent_adapter):
        module.run_logged = native_logged
    controller.RESULTS = workspace/"results"
    config = yaml.safe_load((ENGINE/"configs/smoke.yaml").read_text(encoding="utf-8"))
    config["experiment_id"] = run_id
    config["experiment"].update(rounds=plan["rounds"], generated_per_round=plan["generated"],
                                predicted_per_round=plan["predicted"], seeds=[plan["seed"]])
    config["mpnn"]["batch_size"] = math.gcd(plan["generated"],config["mpnn"]["batch_size"])
    selection = common.read_json(ENGINE/"data/manifests/selection_hexamer.json")
    entry = next(e for e in selection["selected"] if e["design_id"] == plan["scaffold"])
    scaffold = controller.target_scaffold(entry)
    mapping = Path(entry["structure_path"]).with_name("scaffold_map.json")
    # The viewer resolves each user's predicted structure and its symmetry map together.
    (workspace/mapping.parent).mkdir(parents=True, exist_ok=True)
    if not (workspace/mapping).exists():
        shutil.copyfile(ENGINE/mapping, workspace/mapping)
    provenance = common.read_json(ENGINE/"engine.json")
    provenance.update(started=datetime.now(timezone.utc).isoformat(), engine="native Windows", run=run_id)
    save(run/"design.json", {"plan":plan, "provenance":provenance})
    controller.freeze_configuration(run,config)
    required = plan["generated"] * plan["rounds"]
    print(f"{plan['title']} | {plan['scaffold']} | {plan['mode']} | seed={plan['seed']}", flush=True)
    if plan["mode"] == "sequence":
        os.environ["MATERIALLOOP_DEVICE"] = "cpu"
        stage = directory/"round_01"
        state = controller.make_state(scaffold,1,0,[],[])
        action = {"name":"fixed_interface","positions":scaffold["allowed_positions"],"parent_id":None,
                  "temperature":config["policy"]["initial_temperature"]}
        decision = {"controller":"sequence","request":None,"resolved":action,"fallback":False}
        common.write_json(stage/"state.json",state)
        common.write_json(stage/"decision.json",decision)
        seed = controller.numerical_seed(plan["seed"],1)
        records, resources = mpnn_adapter.generate(scaffold,scaffold["sequences"],action["positions"],
            action["temperature"],seed,plan["generated"],stage/"mpnn",config["mpnn"])
        rows = []
        for i, sample in enumerate(records,1):
            row = dict(sample, scaffold=scaffold["design_id"], strategy="sequence", seed=plan["seed"],
                       round=1, sample=i, candidate_id=f"r01c{i:02}", action=action["name"],
                       generation_seed=seed, prediction_status="not_requested", evaluation_status="sequence_only")
            if row.get("sequences"):
                fasta = stage/"fasta"/(row["candidate_id"]+".fasta")
                mpnn_adapter.write_fasta(fasta,row["sequences"],row["candidate_id"])
                row["fasta_path"] = portable_path(fasta)
            rows.append(row)
        common.write_json(stage/"generated.json",{"candidates":rows,"resources":resources})
        if not rows:
            raise RuntimeError(resources.get("error","ProteinMPNN did not generate a sequence") + " · " + str(stage/"mpnn/proteinmpnn.log"))
        controller.export_results(run_id, [], [], rows)
        scored, fallbacks = 0, 0
    else:
        os.environ["MATERIALLOOP_DEVICE"] = "cuda"
        slots, decisions, rows = controller.run_episode(scaffold,plan["mode"],plan["seed"],directory,
                                                       run/"cache",config)
        controller.export_results(run_id, slots, decisions, rows)
        scored = sum(row.get("q") is not None for row in slots)
        fallbacks = sum(bool(row.get("fallback")) for row in decisions)
    generated = sum(row.get("generation_status")=="valid" for row in rows)
    expected = plan["rounds"]*plan["predicted"]
    status = ("failed" if not generated else "partial" if generated<required or scored<expected or fallbacks else "completed")
    summary = {"status":status,"run":run_id,"generated":generated,"expected_sequences":required,
               "scored":scored,"expected_scores":expected,"fallbacks":fallbacks}
    save(run/"summary.json",summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    return summary


def stop_tree(process):
    import psutil
    try:
        parent = psutil.Process(process.pid)
        tree = parent.children(recursive=True)+[parent]
        for node in reversed(tree):
            try:
                node.kill()
            except psutil.NoSuchProcess:
                pass
        psutil.wait_procs(tree,timeout=10)
    except psutil.NoSuchProcess:
        pass


def supervise(folder):
    child = None
    outcome = {"status":"failed"}
    try:
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
                   OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="2", HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled")
        cache = folder.parent.parent/"cache"
        env.update(HF_HOME=str(cache/"hf"), TORCH_HOME=str(cache/"torch"),
                   NUMBA_CACHE_DIR=str(cache/"numba"),MPLCONFIGDIR=str(cache/"matplotlib"),
                   XDG_CACHE_HOME=str(cache),HF_HUB_DISABLE_SYMLINKS_WARNING="1")
        child = subprocess.Popen([sys.executable,"-B","-u",str(Path(__file__).resolve()),"compute",str(folder)],
                                 cwd=folder,env=env,stdin=subprocess.DEVNULL,
                                 creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        while child.poll() is None:
            if (folder/"cancel").is_file():
                stop_tree(child)
                outcome = {"status":"cancelled"}
                break
            time.sleep(.35)
        else:
            if child.returncode == 0 and (folder/"result.json").is_file():
                outcome = json.loads((folder/"result.json").read_text(encoding="utf-8"))
            else:
                outcome = {"status":"failed","exit":child.returncode,"error":"详情见本次运行日志"}
    except BaseException as exc:
        if child and child.poll() is None:
            stop_tree(child)
        outcome = {"status":"failed","error":str(exc)}
        traceback.print_exc()
    finally:
        save(folder/"outcome.json",outcome)


if __name__ == "__main__":
    operation, folder = sys.argv[1:]
    if operation == "supervise":
        supervise(Path(folder))
    elif operation == "compute":
        save(Path(folder)/"result.json",design(Path(folder)))
    else:
        raise SystemExit("Unknown desktop operation")
