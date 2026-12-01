"""Native model subprocess for the bundled T33 design engine."""
import json
import os
from pathlib import Path
import runpy
import socket
import sys
import time


def offline(event, args):
    if event == "socket.connect":
        sock, address = args
        if sock.family not in (socket.AF_INET, socket.AF_INET6):
            return
        host = address[0]
    elif event == "socket.getaddrinfo":
        host = args[0]
    else:
        return
    if host not in ("localhost", "127.0.0.1", "::1", None):
        raise PermissionError("This local inference worker is offline")


def boltz_predict():
    from boltz import main
    from boltz.data import const
    def local_assets(cache):
        cache = Path(cache)
        if not (cache/"boltz2_conf.ckpt").is_file() or any(not (cache/"mols"/(r+".pkl")).is_file() for r in const.canonical_tokens):
            raise FileNotFoundError("Incomplete Boltz-2 offline weights or CCD dictionary")
    main.download_boltz2 = local_assets
    main.cli(standalone_mode=False)


def main():
    for stream in (sys.stdout,sys.stderr):
        if hasattr(stream,"reconfigure"):
            stream.reconfigure(encoding="utf-8",errors="replace",line_buffering=True)
    task, telemetry, *arguments = sys.argv[1:]
    engine=Path(__file__).resolve().parents[1]
    if task!="boltz" and Path(task).resolve() not in (engine/".tools/ProteinMPNN/protein_mpnn_run.py",engine/"scripts/protocycle_worker.py"):
        raise ValueError("Unknown desktop model stage")
    if Path(task).name=="protein_mpnn_run.py":
        # The official runner derives the PDB id by scanning for '/'. Forward
        # slashes are valid on Windows and preserve the stable FASTA parent id.
        for option in ("--pdb_path","--fixed_positions_jsonl","--tied_positions_jsonl","--out_folder"):
            if option in arguments:
                pos=arguments.index(option)+1
                arguments[pos]=Path(arguments[pos]).as_posix()
        arguments += ["--path_to_model_weights",(engine/".tools/ProteinMPNN/vanilla_model_weights").as_posix()]
    cpu = os.environ.get("MATERIALLOOP_DEVICE") == "cpu"
    if cpu:
        if Path(task).name != "protein_mpnn_run.py":
            raise ValueError("CPU sequence mode only runs ProteinMPNN")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled",
                      TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1", TOKENIZERS_PARALLELISM="false")
    sys.addaudithook(offline)
    import torch
    import psutil
    if not cpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check NVIDIA driver or choose CPU sequence mode.")
    start = time.monotonic()
    if cpu:
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    else:
        torch.cuda.reset_peak_memory_stats()
    sys.argv = [task, *arguments]
    try:
        if task == "boltz":
            boltz_predict()
        else:
            sys.path.insert(0,str(Path(task).resolve().parent))
            runpy.run_path(task,run_name="__main__")
    finally:
        mem = psutil.Process().memory_info()
        data = {"seconds_after_torch_import":time.monotonic()-start,
                "peak_allocated_mib":None if cpu else torch.cuda.max_memory_allocated()/2**20,
                "peak_reserved_mib":None if cpu else torch.cuda.max_memory_reserved()/2**20,
                "peak_process_rss_mib":getattr(mem,"peak_wset",mem.rss)/2**20,
                "device":"CPU" if cpu else torch.cuda.get_device_name(), "torch":torch.__version__,
                "cuda":torch.version.cuda, "network":"offline"}
        Path(telemetry).write_text(json.dumps(data,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
