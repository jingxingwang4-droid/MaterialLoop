"""Read only the T33 coordinate files catalogued by the attached project."""

from collections import OrderedDict
from functools import lru_cache
import json
from pathlib import Path
import shlex
from zipfile import ZipFile


AMINO = dict(zip(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(),
    "ARNDCQEGHILKMFPSTWYV",
))


def read_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, UnicodeError):
        return default


def inside(root, relative):
    path = (root / str(relative)).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("坐标文件超出了项目目录")
    return path


def pdb_rows(lines):
    for line in lines:
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM  ") or line[16] not in " A1":
            continue
        name = line[12:16].strip()
        yield (line[21].strip(), "", line[22:26].strip() + line[26].strip(), line[17:20].strip(),
               name, line[76:78].strip() or name[0], float(line[30:38]), float(line[38:46]), float(line[46:54]))


def cif_rows(lines):
    headers = []
    indexes = None
    for line in lines:
        line = line.strip()
        if line.startswith("_atom_site."):
            headers.append(line.split()[0][11:])
            continue
        if not headers:
            continue
        if not line or line.startswith("#") or line == "loop_" or line.startswith("_"):
            if indexes is not None:
                break
            continue
        if indexes is None:
            indexes = {name: index for index, name in enumerate(headers)}
        fields = line.split()
        if len(fields) != len(headers):
            fields = shlex.split(line, posix=True)
        if len(fields) != len(headers):
            continue
        def pick(*names, default=""):
            for name in names:
                i = indexes.get(name)
                if i is not None and fields[i] not in (".", "?"):
                    return fields[i].strip("'\u0022")
            return default
        if pick("group_PDB") != "ATOM" or pick("label_alt_id") not in ("", "A", "1"):
            continue
        if pick("pdbx_PDB_model_num", default="1") != "1":
            continue
        yield (pick("auth_asym_id", "label_asym_id"), pick("label_entity_id"),
               pick("auth_seq_id", "label_seq_id") + pick("pdbx_PDB_ins_code"),
               pick("label_comp_id"), pick("label_atom_id"), pick("type_symbol"),
               float(pick("Cartn_x")), float(pick("Cartn_y")), float(pick("Cartn_z")))


def pack_coordinates(lines, kind, groups, anchors, contacts):
    chains = OrderedDict()
    entities = {}
    for chain, entity, index, residue, atom, element, x, y, z in (cif_rows if kind == "cif" else pdb_rows)(lines):
        if element.upper() in ("H", "D") or residue not in AMINO:
            continue
        entities[chain] = entity
        residues = chains.setdefault(chain, OrderedDict())
        if index not in residues:
            residues[index] = [residue, {}]
        residues[index][1].setdefault(atom, [atom, element.upper(), round(x, 3), round(y, 3), round(z, 3)])
    if anchors:
        for group, author in anchors.items():
            anchor = author if author in chains else author.rstrip("0123456789")
            if anchor in entities:
                groups[group] = [chain for chain in chains if entities[chain] == entities[anchor]]
    output = []
    for chain, residues in chains.items():
        group = next((g for g, members in groups.items() if chain in members), "X")
        packed = [[index, name, list(atoms.values())] for index, (name, atoms) in residues.items() if "CA" in atoms]
        if packed:
            output.append(dict(id=chain, group=group, residues=packed))
    if not output:
        raise ValueError("尚未读取到可显示的蛋白质原子")
    return {"chains": output, "contacts": contacts}


def coordinate_source(project, spec):
    path = inside(project, spec["path"])
    if spec.get("member"):
        with ZipFile(path) as archive:
            return archive.read(spec["member"])
    return path.read_bytes()


@lru_cache(maxsize=9)
def packed(project, descriptor, stamp):
    spec = json.loads(descriptor)
    raw = coordinate_source(project, spec)
    groups, contacts = {}, []
    map_path = spec.get("map")
    if map_path:
        mapping = read_json(inside(project, map_path), {})
        groups = mapping.get("assembly_groups" if spec["kind"] == "assembly" else "groups", {})
        if spec["kind"] == "local":
            contacts = mapping.get("target_contacts", [])
        if spec["kind"] == "prediction" and spec.get("mapping"):
            if not groups and set(spec["mapping"]) == set("ABCDEF"):
                groups = {"A": list("ABC"), "B": list("DEF")}
            groups = {g: [spec["mapping"].get(c, c) for c in members] for g, members in groups.items()}
    geometry = pack_coordinates(raw.decode("ascii", "replace").splitlines(), spec["format"], groups,
                                spec.get("anchors"), contacts)
    geometry.update(id=spec["id"], label=spec["label"], kind=spec["kind"])
    return json.dumps(geometry, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def coordinates(project, spec):
    source = inside(project, spec["path"])
    return packed(project, json.dumps(spec, sort_keys=True), source.stat().st_mtime_ns)
