"""Package the Windows interface and the bootstrap interpreter, excluding model weights."""
import argparse
import hashlib
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "engine"
ALLOWED = (
    "*.py", "*.json", "requirements-windows.txt", "scripts/*.py", "src/materialloop/*.py",
    "configs/*.yaml", "data/manifests/*", "data/scaffolds/hexamer/*/*.pdb",
    "data/scaffolds/hexamer/*/*.json", ".tools/ProteinMPNN/*.py", ".tools/ProteinMPNN/LICENSE",
    "models/boltz/mols/*.pkl", "models/boltz/hf_metadata.json", "models/protocycle/hf_metadata.json",
)
WHEEL_PROJECTS = {"antlr4_python3_runtime", "boltz", "dm_tree", "fairscale", "modelcif"}


def create(args):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".partial")
    exe = ROOT / "studio/发布/MaterialLoop Studio/MaterialLoop Studio.exe"
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as out:
        out.write(exe, "MaterialLoop Studio/MaterialLoop Studio.exe")
        out.write(ROOT / "使用说明.txt", "MaterialLoop Studio/使用说明.txt")
        for path in (ROOT / "licenses").glob("*.txt"):
            out.write(path, "MaterialLoop Studio/Licenses/" + path.name)
        for pattern in ALLOWED:
            for path in sorted(ENGINE.glob(pattern)):
                if path.is_file():
                    out.write(path, "MaterialLoop Studio/engine/" + path.relative_to(ENGINE).as_posix())
        prefix = "MaterialLoop Studio/engine/python/"
        with zipfile.ZipFile(args.python_zip) as runtime:
            for name in runtime.namelist():
                if name == "python311._pth":
                    out.writestr(prefix + name, "python311.zip\n.\nLib/site-packages\nimport site\n")
                else:
                    out.writestr(prefix + name, runtime.read(name))
        for folder in [args.pip_site / "pip", *args.pip_site.glob("pip-*.dist-info")]:
            if not folder.is_dir():
                raise FileNotFoundError(folder)
            for path in sorted(folder.rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                    out.write(path, prefix + "Lib/site-packages/" + path.relative_to(args.pip_site).as_posix())
        for path in sorted(args.wheels.glob("*.whl")):
            if path.name.split("-")[0] in WHEEL_PROJECTS:
                out.write(path, "MaterialLoop Studio/engine/wheels/" + path.name)
        if args.redist:
            existing = set(out.namelist())
            for path in args.redist.glob("*140*.dll"):
                if prefix + path.name not in existing:
                    out.write(path, prefix + path.name)
    with zipfile.ZipFile(temp) as result:
        if result.testzip() is not None:
            raise ValueError("Archive CRC check failed")
    temp.replace(args.output)
    with args.output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    args.output.with_suffix(".sha256").write_text(f"{digest}  {args.output.name}\n", encoding="ascii")
    print(args.output, args.output.stat().st_size, digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python-zip", type=Path, required=True, help="Official CPython 3.11.9 embeddable x64 ZIP")
    parser.add_argument("--pip-site", type=Path, required=True, help="site-packages directory providing pip")
    parser.add_argument("--wheels", type=Path, required=True, help="Directory of compatible prebuilt wheels")
    parser.add_argument("--redist", type=Path, help="Directory of redistributable runtime DLLs")
    parser.add_argument("--output", type=Path, default=ROOT / "dist/MaterialLoop-Studio-Windows-x64.zip")
    create(parser.parse_args())
