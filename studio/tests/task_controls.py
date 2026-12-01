"""Run the real WSL supervision path with a temporary CPU-only fixture CLI."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from jobs import Jobs,linux_path
from project_data import Project


def main():
    with tempfile.TemporaryDirectory(prefix=".native-task-test-",dir=HERE) as tmp:
        fixture=Path(tmp);root=fixture/"fixture";out=fixture/"jobs"
        for folder in ("scripts","configs",".venv/bin"):
            (root/folder).mkdir(parents=True)
        cli=root/"scripts/run.py"
        cli.write_text("from pathlib import Path\nimport sys,time\nprint('native task-control fixture', flush=True)\n"
                       "assert sys.argv[1:]==['--config','configs/main.yaml','--stage','crystal']\n"
                       "time.sleep(12 if Path('linger').exists() else 0.12)\n",encoding="utf-8")
        (root/"configs/main.yaml").write_text("experiment_id: fixture\n",encoding="utf-8")
        python=root/".venv/bin/python"
        if os.name=="nt":
            subprocess.run(["wsl.exe","-d","Ubuntu","--exec","ln","-s","/usr/bin/python3",linux_path(python)],check=True)
        else:python.symlink_to(sys.executable)
        manager=Jobs(Project(root),out)
        def wait_for(predicate,timeout=20):
            end=time.monotonic()+timeout
            while time.monotonic()<end:
                if predicate():return
                time.sleep(.1)
            raise TimeoutError([(p.name,p.read_text("utf-8",errors="replace")[-250:]) for p in out.glob("*/*.log")])
        job=manager.start("crystal");state=lambda uid:next(j['status'] for j in manager.list() if j['id']==uid)
        wait_for(lambda:state(job['id'])=="completed")
        (root/'linger').touch()
        other=manager.start("crystal");log=out/other['id']/'output.log'
        wait_for(lambda:log.is_file() and b'fixture' in log.read_bytes())
        reopened=Jobs(Project(root),out)
        assert any(j['id']==other['id'] and j['status']=='running' for j in reopened.list())
        reopened.cancel(other['id'])
        wait_for(lambda:state(other['id'])=="cancelled")
        print("Isolated CPU CLI completed, and a second task was recovered and cancelled through the WSL supervisor.")


if __name__=="__main__":main()
