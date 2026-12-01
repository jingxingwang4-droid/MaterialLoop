"""Prepare the local inference engine. Model weights come from their pinned upstream releases."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request


ROOT = Path(__file__).resolve().parent
FILES = json.loads((ROOT / "model-files.json").read_text(encoding="utf-8"))
CPU_PACKAGES = ["numpy==1.26.4", "scipy==1.13.1", "gemmi==0.6.5", "PyYAML==6.0.2", "psutil==7.2.2"]


def valid(path, item):
    if not path.is_file() or path.stat().st_size != item["bytes"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == item["sha256"]


def fetch(item):
    path = (ROOT / item["path"]).resolve()
    path.relative_to(ROOT)
    if valid(path, item):
        print("已校验", path.name, flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    if partial.exists() and partial.stat().st_size >= item["bytes"]:
        if valid(partial, item):
            partial.replace(path)
            return
        partial.unlink()
    start = partial.stat().st_size if partial.exists() else 0
    headers = {"Accept-Encoding": "identity", "User-Agent": "MaterialLoop-Studio/1"}
    if start:
        headers["Range"] = f"bytes={start}-"
    url = item["url"]
    endpoint = os.environ.get("HF_ENDPOINT", "").rstrip("/")
    if endpoint.startswith("https://") and url.startswith("https://huggingface.co/"):
        url = endpoint + url[len("https://huggingface.co"):]
    request = urllib.request.Request(url, headers=headers)
    print("下载", path.name, f"({item['bytes']/1024**2:.1f} MiB)", flush=True)
    with urllib.request.urlopen(request, timeout=90) as src:
        append = start and src.status == 206
        if append and not src.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
            raise ValueError(f"上游返回了错误的续传范围：{path.name}")
        with partial.open("ab" if append else "wb") as out:
            last = time.monotonic()
            while block := src.read(2 * 1024**2):
                out.write(block)
                if time.monotonic() - last >= 5:
                    print(f"  {path.name}  {out.tell()/item['bytes']:.0%}", flush=True)
                    last = time.monotonic()
    if not valid(partial, item):
        if partial.stat().st_size >= item["bytes"]:
            partial.unlink()
        raise ValueError(f"文件校验失败：{path.name}。可以重试。")
    partial.replace(path)


def install_packages(mode):
    pip = [sys.executable, "-B", "-m", "pip", "install", "--no-cache-dir", "--disable-pip-version-check"]
    if (ROOT / "wheels").is_dir():
        pip.extend(["--find-links", str(ROOT / "wheels")])
    # Keep an existing CUDA build when someone subsequently selects CPU mode.
    version = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"],
                             text=True, capture_output=True).stdout.strip()
    build = "cpu" if mode == "cpu" else "cu128"
    if version != "2.8.0+cu128" and version != "2.8.0+" + build:
        url = f"https://download.pytorch.org/whl/{build}/torch-2.8.0%2B{build}-cp311-cp311-win_amd64.whl"
        subprocess.run(pip + [url], check=True)
    packages = CPU_PACKAGES if mode == "cpu" else ["-r", str(ROOT / "requirements-windows.txt")]
    subprocess.run(pip + packages, check=True)
    imports = "import torch, numpy, yaml, gemmi, scipy, psutil"
    if mode == "gpu":
        imports += ", boltz, transformers, accelerate, bitsandbytes"
    subprocess.run([sys.executable, "-B", "-c", imports], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cpu", "gpu"))
    parser.add_argument("--verify-only", action="store_true", help="Check model files without downloading or installing")
    args = parser.parse_args()
    files = [f for f in FILES if args.mode == "gpu" or f["component"] == "sequence"]
    if args.verify_only:
        missing = [f["path"] for f in files if not valid(ROOT / f["path"], f)]
        if missing:
            raise SystemExit("缺少或校验失败：" + ", ".join(missing))
        print(f"{len(files)} 个模型文件校验通过。")
        return
    import msvcrt
    with (ROOT / ".setup.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit("本目录已有安装任务正在运行。")
        print("准备 Python 运行依赖……", flush=True)
        install_packages(args.mode)
        for item in files:
            fetch(item)
        (ROOT / (".ready-" + args.mode)).write_text("ready\n", encoding="ascii")
        print("计算环境已就绪。现在可以开始设计。", flush=True)


if __name__ == "__main__":
    main()
