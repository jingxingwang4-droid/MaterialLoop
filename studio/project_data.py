"""A bounded, read-only index of the MaterialLoop project's public outputs."""

from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time

from structures import inside, read_json


STAGES = {
    "probe": ("可行性探针", "smoke", "验证一条候选的生成与结构预测", "GPU"),
    "agent-format": ("Agent 格式验证", "smoke", "验证本地 Agent 的工具调用格式", "GPU"),
    "smoke": ("闭环试运行", "smoke", "执行小规模的三策略对照", "GPU"),
    "benchmark": ("正式基准", "main", "按冻结配置执行三策略对照", "GPU"),
    "retrospective": ("公开案例回顾", "main", "运行项目配置中的公开对照案例", "GPU"),
    "review": ("候选复核", "main", "重新预测正式记录中的入选候选", "GPU"),
    "crystal": ("晶体对照", "main", "由实验坐标重新计算晶体参考指标", "CPU"),
    "report": ("生成图表", "main", "从项目已有结果生成报告图表", "CPU"),
}


def key_for(value):
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:20]


def date_at(path):
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
    except OSError:
        return None


def tail(path, limit=18000):
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        if size > limit:
            stream.seek(size - limit)
            stream.readline()
        else:
            stream.seek(0)
        raw = stream.read(limit)
    text = raw.decode("utf-16-le" if raw[:200].count(b"\x00") > 30 else "utf-8", "replace")
    return re.sub(r"\x1b\[[0-9;?]*[a-zA-Z]", "", text).replace("\r", "\n").strip()


class Project:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.lock = threading.RLock()
        self.updated = -100.0
        self.snapshot_data = None
        self.specs, self.logs = {}, {}
        self.cached_gpu, self.gpu_time = None, -100.0

    def gpu(self):
        if time.monotonic() - self.gpu_time > 7:
            self.gpu_time = time.monotonic()
            try:
                standard = Path(os.environ.get("ProgramFiles",r"C:\Program Files"))/"NVIDIA Corporation/NVSMI/nvidia-smi.exe"
                exe = shutil.which("nvidia-smi") or (str(standard) if standard.is_file() else "nvidia-smi")
                command = [exe, "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"]
                result = subprocess.run(command, capture_output=True, text=True, timeout=2,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                name, used, total, util = [x.strip() for x in result.stdout.splitlines()[0].split(",")]
                self.cached_gpu = dict(name=name, used=int(used), total=int(total), utilization=int(util))
            except (OSError, ValueError, IndexError, subprocess.SubprocessError):
                self.cached_gpu = None
        return self.cached_gpu

    def snapshot(self, refresh=False):
        with self.lock:
            if self.snapshot_data and not refresh and time.monotonic() - self.updated < 2.5:
                return self.snapshot_data
            root = self.root
            manifests = root / "data/manifests"
            selection = read_json(manifests / "selection_hexamer.json", {})
            crystals = read_json(root / "results/crystal_reference.json", [])
            specs, logs, scaffolds, decisions, candidates = {}, {}, [], [], {}
            for s in selection.get("selected", []):
                design = s["design_id"]
                map_path = f"data/scaffolds/hexamer/{design}/scaffold_map.json"
                mapping = read_json(root / map_path, {})
                scaffold = dict(id=design, lengthA=s.get("length_a"), lengthB=s.get("length_b"),
                                contacts=len(mapping.get("target_contacts", [])), sequences=mapping.get("sequences", {}),
                                groups=mapping.get("groups", {}), allowed=mapping.get("allowed_positions", {}),
                                core=mapping.get("core_positions", {}), source=s.get("source"))
                scaffolds.append(scaffold)
                for kind, path, member in [("local", s["structure_path"], None),
                                           ("assembly", "data/raw/t33_8278877.zip", s.get("archive_member"))]:
                    if (kind == "assembly" and not member) or not inside(root, path).is_file():
                        continue
                    sid = f"{kind}.{design}"
                    specs[sid] = dict(id=sid, label=design, kind=kind, path=path, member=member,
                                      format="pdb", map=map_path)
            for item in crystals:
                sid = "crystal." + item["pdb"]
                if inside(root, item["structure"]).is_file():
                    specs[sid] = dict(id=sid, label=item["pdb"], kind="crystal", path=item["structure"],
                                      format="cif", anchors={"A": item["crystal_a"], "B": item["crystal_b"]})

            receipts = {key: (root / f"experiments/{key}_downloads.json").is_file() for key in ("data", "boltz", "protocycle")}
            mpnn = (root / ".tools/ProteinMPNN/vanilla_model_weights/v_48_020.pt").is_file()
            summary_path = root / "results/comparison_summary.json"
            tools = [{"name": "ProteinMPNN", "role": "序列生成", "ready": mpnn},
                     {"name": "Boltz-2", "role": "结构预测", "ready": receipts["boltz"]},
                     {"name": "ProtoCycle", "role": "Agent 决策", "ready": receipts["protocycle"]}]
            experiments = root / "experiments"
            run_root = experiments / "runs"
            relative = lambda p: p.relative_to(root).as_posix()

            def add_log(path):
                if path.is_file():
                    name = relative(path)
                    logs[key_for(name)] = dict(key=key_for(name), name=name, updated=date_at(path), size=path.stat().st_size)

            def add_row(record, run, fallback=None):
                if not isinstance(record, dict):
                    return
                row = {**(fallback or {}), **record}
                identity = (run, row.get("scaffold"), row.get("strategy"), row.get("seed"),
                            row.get("round"), row.get("candidate_id"))
                uid = key_for(identity)
                cols = ("scaffold", "strategy", "seed", "round", "candidate_id", "generation_status",
                        "prediction_status", "evaluation_status", "q", "interface_iptm", "contact_f1", "plddt",
                        "rmsd_b_angstrom", "mpnn_score", "sequences", "action", "slot",
                        "sequence_hash", "generation_seed", "fallback", "prediction_error", "evaluation_error")
                clean = candidates.setdefault(uid, dict(key=uid, run=run))
                clean.update({k: row[k] for k in cols if k in row})
                structure = row.get("structure_path")
                if structure:
                    try:
                        structure_path = inside(root, structure)
                    except ValueError:
                        return
                    if structure_path.is_file() and structure_path.suffix.lower() in (".pdb", ".cif"):
                        sid = "prediction." + uid
                        specs[sid] = dict(id=sid, kind="prediction", label=row.get("candidate_id") or "probe",
                                          path=relative(structure_path), format=structure_path.suffix[1:].lower(),
                                          map=f"data/scaffolds/hexamer/{row.get('scaffold')}/scaffold_map.json",
                                          mapping=row.get("mapping") or {})
                        clean["view"] = sid

            for path in experiments.glob("*.log"):
                add_log(path)
            for path in (root / "tests/local_agent_format").glob("*.log"):
                add_log(path)
            for run in sorted(run_root.iterdir()) if run_root.is_dir() else []:
                if not run.is_dir():
                    continue
                probe = read_json(run / "evaluation.json")
                if probe:
                    add_row(probe, run.name, {"candidate_id": "probe", "strategy": "probe"})
                for pattern in ("*.log", "mpnn/*.log", "boltz*/*.log", "boltz/*/*.log",
                                "start_reference/*/*.log","published_case/*/*.log","matched_control/*/*.log",
                                "*/*/*/rank_*/*.log"):
                    for path in run.glob(pattern):
                        add_log(path)
                for rd in sorted(run.glob("*/*/*/round_*")):
                    design, seed, strategy = rd.relative_to(run).parts[:3]
                    round_num = int(rd.name[6:]) if rd.name[6:].isdigit() else rd.name
                    base = dict(scaffold=design, seed=int(seed) if seed.isdigit() else seed, strategy=strategy, round=round_num)
                    state = read_json(rd / "state.json", {})
                    decision = read_json(rd / "decision.json", {})
                    if state or decision:
                        decisions.append(dict(**base, run=run.name, action=decision.get("resolved"),
                                              fallback=decision.get("fallback"), controller=decision.get("controller"),
                                              remaining=state.get("remaining_budget"),requested=decision.get("request"),
                                              attempts=decision.get("attempts"),error=decision.get("inference_error"),
                                              updated=date_at(rd / ("decision.json" if decision else "state.json"))))
                    for row in read_json(rd / "generated.json", {}).get("candidates", []):
                        add_row(row, run.name, base)
                    for path in sorted(rd.glob("slot_*.json")):
                        add_row(read_json(path), run.name, base)
                    for pattern in ("agent/*.log", "mpnn/*.log", "predictions/*/*.log"):
                        for path in rd.glob(pattern):
                            add_log(path)
            main_config = self.config("main")
            for row in read_json(root / "results/complete_records.json", []):
                add_row(row, main_config.get("experiment_id", "formal"))
            linked_panels = {}
            for panel, filename in (("public", "public_cases.json"), ("review", "review.json")):
                linked_panels[panel] = []
                for row in read_json(root / "results" / filename, []):
                    item = dict(row)
                    name = row.get("design_id") or row.get("scaffold") or ""
                    stored = row.get("structure_path")
                    if stored and name:
                        path = inside(root, stored)
                        if path.is_file() and path.suffix.lower() in (".pdb", ".cif"):
                            sid = panel + "." + key_for(stored)
                            label = name if panel == "public" else name + " · " + str(row.get("candidate_id", ""))
                            specs[sid] = dict(id=sid, kind="prediction", label=label, path=relative(path),
                                              format=path.suffix[1:].lower(), map=f"data/scaffolds/hexamer/{name}/scaffold_map.json",
                                              mapping=row.get("mapping") or {})
                            item["view"] = sid
                    linked_panels[panel].append(item)
            log_entries = sorted(logs.values(), key=lambda x: x["updated"] or "", reverse=True)
            decisions.sort(key=lambda x: x["updated"] or "", reverse=True)
            limits = [self.config(key) for key in ("smoke", "main")]
            stages = []
            for sid, (label, config, details, device) in STAGES.items():
                reason = ""
                if not (root / "scripts/run.py").is_file() or (os.name != "nt" and not (root / ".venv/bin/python").is_file()):
                    reason = "未找到项目运行入口或环境"
                elif device == "GPU" and not (mpnn and receipts["data"] and receipts["boltz"]):
                    reason = "等待模型与数据就绪"
                elif sid in ("agent-format", "smoke", "benchmark") and not receipts["protocycle"]:
                    reason = "等待 ProtoCycle 权重回执"
                elif sid == "benchmark" and main_config.get("formal_frozen") != "true":
                    reason = "等待正式配置冻结"
                elif sid == "review" and not (root / "results/complete_records.json").is_file():
                    reason = "等待正式候选记录"
                elif sid == "report" and not ((root / "results/complete_records.json").is_file() or any(run_root.glob("*_probe/evaluation.json"))):
                    reason = "等待探针或正式结果"
                stages.append(dict(id=sid, label=label, config=config, details=details, device=device, reason=reason))
            self.specs, self.logs = specs, logs
            self.snapshot_data = dict(scaffolds=scaffolds, crystals=crystals,
                scenes=[{k: s[k] for k in ("id", "label", "kind")} for s in specs.values()],
                counts={"archive": selection.get("archived_designs"), "eligible": selection.get("eligible_designs")},
                tools=tools, decisions=decisions, candidates=list(candidates.values()), logs=log_entries,
                configs=limits, stages=stages, gpu=self.gpu(), summary=read_json(summary_path),
                public=linked_panels["public"], review=linked_panels["review"],
                updated=datetime.now(timezone.utc).isoformat())
            self.updated = time.monotonic()
            return self.snapshot_data

    def config(self, label):
        path = self.root / f"configs/{label}.yaml"
        if not path.is_file():
            return {"label": label}
        pairs = re.findall(r"^\s*(experiment_id|formal_frozen|rounds|generated_per_round|predicted_per_round|seeds|scaffold_count):\s*([^#\r\n]+)", path.read_text(encoding="utf-8"), re.M)
        return {"label": label, **{k: v.strip() for k, v in pairs}}


class DesktopProject:
    """A read-only reference catalog plus a writable, user-owned collection of designs."""
    def __init__(self, root, workspace, engine):
        self.root = Path(root).resolve()
        self.workspace = Path(workspace).resolve()
        self.engine = Path(engine).resolve()
        self.catalog = Project(self.root)
        self.designs = Project(self.workspace)
        self.designs.gpu = lambda: None
        self.specs, self.logs = {}, {}

    def snapshot(self, refresh=False):
        baseline = self.catalog.snapshot(refresh)
        current = self.designs.snapshot(refresh)
        self.specs = dict(self.catalog.specs)
        self.specs.update({k:dict(v, user_design=True) for k,v in self.designs.specs.items()})
        merged = dict(baseline)
        for field in ("decisions","candidates","scenes"):
            merged[field] = list(current[field]) + list(baseline[field])
        merged["logs"] = [dict(e,user_design=True) for e in current["logs"]] + list(baseline["logs"])
        idx = self.engine/"models/protocycle/model.safetensors.index.json"
        shards = set((read_json(idx,{}) or {}).get("weight_map",{}).values())
        ready = [(self.engine/".tools/ProteinMPNN/vanilla_model_weights/v_48_020.pt").is_file(),
                 (self.engine/"models/boltz/boltz2_conf.ckpt").is_file(),
                 bool(shards) and all((idx.parent/p).is_file() for p in shards)]
        merged["tools"] = [dict(t,ready=r) for t,r in zip(baseline["tools"], ready)]
        return merged

    def base_for(self, entry):
        return self.workspace if entry.get("user_design") else self.root
