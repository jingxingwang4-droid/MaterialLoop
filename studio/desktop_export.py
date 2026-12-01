import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import zipfile

from structures import coordinate_source, read_json


def export_candidate(project, candidate, path):
    sequences = candidate.get("sequences")
    if not sequences:
        raise ValueError("该记录没有可导出的候选序列")
    name = candidate["candidate_id"]
    root = project.workspace/"experiments/runs"/candidate["run"]
    plan = read_json(root/"design.json")
    specimen = project.specs.get(candidate.get("view"))
    metadata = {k:v for k,v in candidate.items() if k not in ("view","key","sequences")}
    metadata.update(source="user_design" if plan else "archived_project",
                    structure_file=("prediction."+specimen["format"] if specimen else None))
    data = {"candidate.json":json.dumps(metadata,ensure_ascii=False,indent=2),
            "candidate.fasta":"".join(f">{name} component_{group}\n{seq}\n" for group,seq in sequences.items())}
    if plan:
        data["design.json"] = json.dumps(plan,ensure_ascii=False,indent=2)
        recipe=plan["plan"]
        round_no=int(candidate["round"])
        stage=root/recipe["scaffold"]/str(recipe["seed"])/recipe["mode"]/f"round_{round_no:02}"
        for artifact, filename in ((root/"resolved_configuration.json","configuration.json"),
                                  (stage/"state.json","round-state.json"),(stage/"decision.json","decision.json")):
            if artifact.is_file():data[filename]=artifact.read_bytes()
        generated=read_json(stage/"generated.json",{})
        if generated.get("resources"):
            data["sequence-resources.json"]=json.dumps(generated["resources"],ensure_ascii=False,indent=2)
    else:
        data["source.txt"] = f"MaterialLoop archived project result\nrun={candidate['run']}\n"
    if specimen:
        data[metadata["structure_file"]] = coordinate_source(project.base_for(specimen),specimen)
    path=Path(path)
    with NamedTemporaryFile(prefix=".materialloop-",dir=path.parent,delete=False) as f:
        temp=Path(f.name)
    try:
        with zipfile.ZipFile(temp,"w",zipfile.ZIP_DEFLATED) as archive:
            for filename,content in data.items():
                archive.writestr(filename,content)
        os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)
