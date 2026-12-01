"""Drive the shipped EXE via Windows UI Automation, without using its Python API."""
import argparse
import builtins
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile
import psutil
from PIL import ImageGrab
from pywinauto import Desktop
from pywinauto.keyboard import send_keys


def wait(check,seconds=60):
    until=time.monotonic()+seconds
    while time.monotonic()<until:
        result=check()
        if result:return result
        time.sleep(.3)
    raise TimeoutError(getattr(check,"__name__",str(check)))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("exe",type=Path)
    parser.add_argument("evidence",type=Path)
    parser.add_argument("--mode",choices=["inspect","sequence","agent","rule"],default="inspect")
    parser.add_argument("--seed",type=int,default=627)
    parser.add_argument("--scaffold",choices=["T33-16.1","T33-17.1"],default="T33-16.1")
    parser.add_argument("--rounds",type=int,default=1)
    parser.add_argument("--reopen",action="store_true")
    opt=parser.parse_args()
    exe=opt.exe.resolve()
    out=opt.evidence.resolve()
    out.mkdir(parents=True,exist_ok=True)
    work=out/"user/MaterialLoop Studio/workspace"
    env={k:v for k,v in os.environ.items() if not k.upper().startswith(("PYTHON","QT_","CUDA","CONDA","VIRTUAL_ENV","WSL",
                                                                      "MATERIALLOOP","_PYI","__COMPAT_LAYER"))}
    windows_root=os.environ.get("SYSTEMROOT",r"C:\Windows")
    env.update(PATH=str(Path(windows_root)/"System32")+";"+windows_root,LOCALAPPDATA=str(out/"user"),
               QT_ACCESSIBILITY="1", PYINSTALLER_RESET_ENVIRONMENT="1")
    command=[sys.executable,"-B",str(exe)] if exe.suffix==".py" else [str(exe)]
    proc=subprocess.Popen(command,cwd=out,env=env)
    desktop=Desktop(backend="uia")
    def windows():
        pids={proc.pid}|{p.pid for p in psutil.Process(proc.pid).children(recursive=True)}
        return [w for w in desktop.windows() if w.process_id() in pids]
    def top(title):
        return next((w for w in windows() if title in w.window_text()),None)
    def elem(w,name,kind=None):
        return next((e for e in w.descendants() if e.element_info.name==name and
                     (not kind or e.element_info.control_type==kind)),None)
    def hit(w,name):
        e=wait(lambda:elem(w,name,"Button") or elem(w,name,"CheckBox") or elem(w,name),15)
        try:
            e.iface_invoke.Invoke()
        except Exception:
            e.click_input()
    def grab(w,name):
        w.set_focus()
        time.sleep(.35)
        hwnd=w.handle or w.element_info.handle
        ImageGrab.grab(window=hwnd,include_layered_windows=True).save(out/name)
    def modal(mainwin,title):
        return top(title) or next((e for e in mainwin.descendants() if e.window_text()==title and e.element_info.control_type=="Window"),None)
    try:
        mainwin=wait(lambda:top("MaterialLoop Studio"),60)
        wait(lambda:elem(mainwin,"新建设计"),30)
        time.sleep(3)
        grab(mainwin,"结构图谱.png")
        if opt.reopen:
            hit(mainwin,"Agent")
            tab=wait(lambda:elem(mainwin,"工作台任务","TabItem"))
            tab.iface_selection_item.Select()
        else:
            hit(mainwin,"新建设计")
            dlg=wait(lambda:modal(mainwin,"新建设计"),20)
            grab(dlg,"新建设计.png")
            (out/"controls.txt").write_text("\n".join(e.element_info.control_type+" | "+e.window_text() for e in dlg.descendants()),encoding="utf-8")
            if opt.mode=="inspect":
                hit(dlg,"取消")
                return
            if opt.mode!="agent":
                hit(dlg,"CPU · 序列设计" if opt.mode=="sequence" else "GPU · 规则反馈")
            if opt.scaffold!="T33-16.1":
                hit(dlg,opt.scaffold)
            for key,val in (("每轮生成",2),("轮数",opt.rounds),("每轮预测",1),("随机种子",opt.seed)):
                spin=elem(dlg,key,"Spinner")
                if spin and spin.is_enabled():
                    spin.iface_range_value.SetValue(float(val))
            title=elem(dlg,"设计名称","Edit")
            title.set_edit_text("GUI "+opt.mode+" "+str(opt.seed))
            grab(dlg,"设计参数.png")
            hit(dlg,"开始设计")
        req=wait(lambda:next(work.glob("jobs/*/request.json"),None),25)
        plan=json.loads(req.read_text(encoding="utf-8"))["plan"]
        assert plan["mode"]==opt.mode and plan["seed"]==opt.seed and plan["generated"]==2 and plan["scaffold"]==opt.scaffold,plan
        print("GUI plan",plan,flush=True)
        result_path=req.with_name("outcome.json")
        wait(result_path.exists,2400 if opt.mode!="sequence" else 240)
        summary=json.loads(result_path.read_text(encoding="utf-8"))
        print("Engine result",summary,flush=True)
        assert summary["status"] in ("completed","partial") and summary.get("generated"),summary
        hit(mainwin,"Agent")
        tab=wait(lambda:elem(mainwin,"工作台任务","TabItem"))
        tab.iface_selection_item.Select()
        wait(lambda:elem(mainwin,"已完成","DataItem") or elem(mainwin,"部分完成","DataItem"),22)
        grab(mainwin,"任务结果.png")
        hit(mainwin,"查看本次候选")
        time.sleep(.6)
        grab(mainwin,"本次候选.png")
        hit(mainwin,"导出设计包")
        save=wait(lambda:modal(mainwin,"导出设计包"),15)
        export=out/("GUI-candidate-reopened.zip" if opt.reopen else "GUI-candidate.zip")
        fields=[e for e in save.descendants(control_type="Edit") if e.is_enabled()]
        filename=next((e for e in fields if e.element_info.automation_id in ("1001","fileNameEdit")
                       or "文件名" in e.element_info.name or "file name" in e.element_info.name.lower()),fields[-1])
        filename.set_edit_text(str(export))
        save_button=next(b for b in save.descendants(control_type="Button")
                         if b.element_info.name.startswith(("保存","Save")))
        save_button.iface_invoke.Invoke()
        wait(export.exists,15)
        with zipfile.ZipFile(export) as z:
            assert z.testzip() is None
            assert {"candidate.fasta","candidate.json","design.json"}<=set(z.namelist())
            data=json.loads(z.read("candidate.json"))
            assert data["run"]==req.parent.name and data["scaffold"]==plan["scaffold"] and data["seed"]==opt.seed
            dist=exe.parent/"发布/MaterialLoop Studio" if exe.suffix==".py" else exe.parent
            source=dist/"engine/data/scaffolds/hexamer"/plan["scaffold"]/"scaffold_map.json"
            base=json.loads(source.read_text(encoding="utf-8"))
            lines=z.read("candidate.fasta").decode().splitlines()
            sequences={header.split("component_")[-1]:seq for header,seq in zip(lines[::2],lines[1::2])}
            changed={g:[i for i,(old,new) in enumerate(zip(base["sequences"][g],seq,strict=True),1) if old!=new]
                     for g,seq in sequences.items()}
            assert set(changed)=={"A","B"} and any(changed.values())
            assert all(set(positions)<=set(base["allowed_positions"][g]) for g,positions in changed.items())
            if opt.mode=="sequence":
                assert data.get("q") is None and data["structure_file"] is None and data.get("mpnn_score") is not None
            else:
                assert data.get("q") is not None and data["structure_file"] in z.namelist()
        if opt.mode!="sequence":
            hit(mainwin,"查看预测结构")
            wait(lambda:elem(mainwin,"来源  本地候选结构预测"),30)
            grab(mainwin,"预测结构.png")
        (out/"receipt.json").write_text(json.dumps({"mode":opt.mode,"plan":plan,"summary":summary,"export":data,
              "residue_changes_from_reference":{g:len(v) for g,v in changed.items()},
              "launcher":str(exe),"environment_path":env["PATH"],"gui_automation":"Windows UI Automation"},
              indent=2,ensure_ascii=False),encoding="utf-8")
    except Exception:
        try:
            (out/"windows.txt").write_text("\n\n".join(w.window_text()+"\n"+"\n".join(
                e.element_info.control_type+" | "+e.window_text() for e in w.descendants()[:230]) for w in windows()),encoding="utf-8")
        except Exception:pass
        raise
    finally:
        try:
            w=top("MaterialLoop Studio")
            if w:w.close()
            proc.wait(timeout=10)
        except Exception:
            if proc.poll() is None:
                tree=psutil.Process(proc.pid).children(recursive=True)
                # Only retire the GUI instances created by this test.
                for p in tree:
                    if p.name()==exe.name:p.terminate()
                proc.terminate()


if __name__=="__main__": main()
