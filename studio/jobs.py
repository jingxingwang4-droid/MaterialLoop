"""Run and supervise only tasks explicitly launched by this desktop window."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import secrets
import subprocess
import threading
import psutil

from structures import read_json

HERE = Path(__file__).resolve().parent

def persist(path,record):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(record,ensure_ascii=False),encoding="utf-8")
    temp.replace(path)

def supervisor_alive(job):
    try:return abs(psutil.Process(job['pid']).create_time()-job['birth'])<.05
    except psutil.AccessDenied:return True
    except (psutil.NoSuchProcess,KeyError):return False


def linux_path(path):
    path = Path(path).resolve()
    if os.name != "nt":
        return str(path)
    return "/mnt/" + path.drive[0].lower() + path.as_posix()[2:]


class Jobs:
    def __init__(self, project, folder):
        self.project, self.folder = project, folder
        self.processes = {}
        self.lock = threading.RLock()

    def list(self):
        with self.lock:
            rows = []
            for meta in sorted(self.folder.glob("*/job.json"), reverse=True):
                job = read_json(meta, {})
                if not job:
                    continue
                folder = meta.parent
                outcome = read_json(folder / "outcome.json")
                proc = self.processes.get(job["id"])
                if not outcome and proc and proc.poll() is not None:
                    outcome = {"status": "failed", "exit": proc.returncode}
                    persist(folder / "outcome.json",outcome)
                elif not outcome and proc is None and not supervisor_alive(job):
                    outcome = {"status":"interrupted","error":"工作台任务的监督进程已经结束"}
                    persist(folder / "outcome.json",outcome)
                job.update(outcome or {"status": "stopping" if (folder / "cancel").exists() else "running"})
                if job.get("stage") == "design" and not outcome:
                    job["progress"] = self.design_progress(job)
                rows.append(job)
            return rows

    def design_progress(self, job):
        plan = job["plan"]
        run = self.project.workspace/"experiments/runs"/job["id"]/plan["scaffold"]/str(plan["seed"])/plan["mode"]
        rounds = sorted(run.glob("round_*"))
        if not rounds:
            return "正在载入本地模型"
        rd = rounds[-1]
        num = int(rd.name[6:])
        if not (rd/"decision.json").exists():
            phase = "Agent 决策"
        elif not (rd/"generated.json").exists():
            phase = "ProteinMPNN 生成序列"
        else:
            done = len(list(rd.glob("slot_*.json")))
            phase = f"Boltz-2 结构预测 {done}/{plan['predicted']}" if plan["predicted"] else "整理候选"
        return f"第 {num}/{plan['rounds']} 轮 · {phase}"

    def start_design(self, plan):
        from design_protocol import validate
        plan = validate(plan)
        with self.lock:
            if any(j["status"] in ("running","stopping") for j in self.list()):
                raise ValueError("已有设计在运行，可在工作台任务中查看或停止。")
            engine = self.project.engine
            python = engine/"python/python.exe"
            script = engine/"desktop_inference.py"
            if not all(p.is_file() for p in (python,script,engine/"engine.json")):
                raise ValueError("未找到包内的计算引擎。请完整解压 ZIP，再从同一目录打开 MaterialLoop Studio.exe。")
            if plan["mode"] != "sequence" and not self.project.catalog.gpu():
                raise ValueError("此电脑未识别到 NVIDIA 显卡。可选择 CPU 序列设计，或安装适配显卡的 NVIDIA 驱动。")
            now = datetime.now(timezone.utc)
            uid = "d" + now.strftime("%y%m%d-%H%M%S")+"-"+secrets.token_hex(3)
            folder = self.folder/uid
            folder.mkdir(parents=True)
            persist(folder/"request.json", {"plan":plan,"workspace":str(self.project.workspace)})
            job = dict(id=uid,stage="design",label=plan["title"],plan=plan,created=now.isoformat())
            env = {k:v for k,v in os.environ.items() if not k.upper().startswith(
                ("_PYI","PYINSTALLER","PYTHON","QT_","QML","CONDA","VIRTUAL_ENV","WSL","CUDA_PATH"))}
            windows=Path(os.environ.get("SYSTEMROOT",r"C:\Windows"))
            env["PATH"]=os.pathsep.join(map(str,[python.parent,windows/"System32",windows]))
            # A frozen Qt GUI modifies the Windows DLL search directory. Reset it only
            # while creating this child, which has its own CPython, numpy and Qt-free DLLs.
            import ctypes
            frozen = os.name=="nt" and getattr(__import__("sys"),"frozen",False)
            if frozen:
                ctypes.windll.kernel32.SetDllDirectoryW(None)
            try:
                with (folder/"output.log").open("wb") as output:
                    proc = subprocess.Popen([str(python),"-B","-u",str(script),"supervise",str(folder)],
                        cwd=folder,env=env,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,
                        creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                self.processes[uid] = proc
                job.update(pid=proc.pid,birth=psutil.Process(proc.pid).create_time())
                persist(folder/"job.json",job)
            except (OSError,psutil.Error) as exc:
                if "proc" in locals() and proc.poll() is None:
                    (folder/"cancel").touch()
                persist(folder/"job.json",job)
                persist(folder/"outcome.json",{"status":"failed","error":str(exc)})
                raise ValueError(f"计算引擎启动失败：{exc}") from exc
            finally:
                if frozen:
                    ctypes.windll.kernel32.SetDllDirectoryW(str(__import__("sys")._MEIPASS))
            return job

    def start(self, stage):
        with self.lock:
            option = next((s for s in self.project.snapshot(refresh=True)["stages"] if s["id"] == stage), None)
            if option is None:
                raise ValueError("未知任务")
            if option["reason"]:
                raise ValueError(option["reason"])
            if any(j["status"] in ("running", "stopping") for j in self.list()):
                raise ValueError("工作台已有任务运行中")
            now = datetime.now(timezone.utc)
            uid = now.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
            folder = self.folder / uid
            folder.mkdir(parents=True)
            root = self.project.root
            args = [linux_path(root / ".venv/bin") + "/python", linux_path(HERE / "task_runner.py"),
                    linux_path(folder), f"configs/{option['config']}.yaml", stage]
            if os.name == "nt":
                args = ["wsl.exe", "-d", "Ubuntu", "--cd", linux_path(root), "--exec", *args]
            job = {"id": uid, "stage": stage, "label": option["label"], "created": now.isoformat()}
            persist(folder / "job.json",job)
            try:
                with (folder / "output.log").open("wb") as log:
                    self.processes[uid] = subprocess.Popen(args, cwd=root, stdin=subprocess.DEVNULL, stdout=log,
                        stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                child = self.processes[uid]
                try:
                    job.update(pid=child.pid,birth=psutil.Process(child.pid).create_time())
                    persist(folder / "job.json",job)
                except psutil.NoSuchProcess:
                    pass
            except OSError as exc:
                persist(folder / "outcome.json",{"status": "failed", "error": str(exc)})
                raise ValueError("启动失败，请检查项目的 WSL Ubuntu 环境") from exc
            return job

    def cancel(self, uid):
        with self.lock:
            job = next((j for j in self.list() if j["id"] == uid), None)
            if not job or job["status"] != "running":
                raise ValueError("该工作台任务当前不可停止")
            (self.folder / uid / "cancel").touch()
            return {"status": "stopping"}
