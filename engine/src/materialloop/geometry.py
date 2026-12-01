from dataclasses import dataclass

import gemmi
import numpy as np
from scipy.spatial import cKDTree, distance


AA3 = dict(zip("ACDEFGHIKLMNPQRSTVWY", "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split()))
AA1 = {value: key for key, value in AA3.items()}


@dataclass
class Residue:
    amino: str
    original: str
    atoms: dict
    occupancy: dict
    b_factors: dict
    elements: dict


def read_chains(path, *, structure=None):
    structure = gemmi.read_structure(str(path)) if structure is None else structure
    if len(structure) != 1:
        raise ValueError(f"Expected a single coordinate model: {path}")
    chains = {}
    for chain in structure[0]:
        residues = []
        for item in chain:
            if item.name not in AA1:
                continue
            atoms, occupancy, b_factors, elements = {}, {}, {}, {}
            for atom in item:
                name = atom.name.strip()
                if atom.element.name in {"H", "D"} or occupancy.get(name, -1) >= atom.occ:
                    continue
                atoms[name] = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=float)
                occupancy[name] = atom.occ
                b_factors[name] = atom.b_iso
                elements[name] = atom.element.name
            if not {"N", "CA", "C", "O"}.issubset(atoms):
                raise ValueError(f"Incomplete backbone {chain.name}:{item.seqid}: {path}")
            if not np.isfinite(np.asarray(list(atoms.values()))).all():
                raise ValueError(f"Non-finite coordinate: {path}")
            residues.append(Residue(AA1[item.name], str(item.seqid), atoms, occupancy, b_factors, elements))
        if residues:
            if chain.name in chains:
                raise ValueError(f"Duplicated chain {chain.name}: {path}")
            identifiers = [residue.original for residue in residues]
            if len(set(identifiers)) != len(identifiers):
                raise ValueError(f"Duplicated residue number in {chain.name}: {path}")
            chains[chain.name] = residues
    if not chains:
        raise ValueError(f"No protein chains in {path}")
    return chains


def sequence(residues):
    return "".join(residue.amino for residue in residues)


def points(residues, atom):
    if atom == "CB":
        return np.array([residue.atoms["CA" if residue.amino == "G" else "CB"] for residue in residues])
    return np.array([residue.atoms[atom] for residue in residues])


def contact_pairs(a, b):
    close = distance.cdist(points(a, "CB"), points(b, "CB")) <= 8.0
    return {(int(i) + 1, int(j) + 1) for i, j in np.argwhere(close)}


def heavy_atoms(residues):
    atoms, owners = [], []
    for index, residue in enumerate(residues, 1):
        atoms.extend(residue.atoms.values())
        owners.extend([index] * len(residue.atoms))
    return np.array(atoms), np.array(owners)


def cross_distances(a, b, cutoff):
    atoms_a, ids_a = heavy_atoms(a)
    atoms_b, ids_b = heavy_atoms(b)
    neighbors = cKDTree(atoms_a).query_ball_tree(cKDTree(atoms_b), r=cutoff)
    return [(int(ids_a[i]), int(ids_b[j])) for i, match in enumerate(neighbors) for j in match]


def superpose(moving, fixed):
    translated = moving - moving.mean(axis=0)
    target = fixed - fixed.mean(axis=0)
    left, _, right = np.linalg.svd(translated.T @ target)
    sign = np.linalg.det(left @ right)
    rotation = left @ np.diag([1.0, 1.0, sign]) @ right
    shift = fixed.mean(axis=0) - moving.mean(axis=0) @ rotation
    return rotation, shift


def rmsd(a, b):
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def write_pdb(path, chains, *, sequences=None, backbone_only=False, transforms=None):
    from .common import write_text

    lines = []
    serial = 1
    for label, residues in chains.items():
        amino = sequences[label] if sequences else sequence(residues)
        if len(amino) != len(residues):
            raise ValueError(f"Sequence length mismatch in {label}")
        rotation, shift = transforms[label] if transforms else (np.eye(3), np.zeros(3))
        for index, (residue, symbol) in enumerate(zip(residues, amino, strict=True), 1):
            names = ("N", "CA", "C", "O") if backbone_only else residue.atoms
            for name in names:
                x, y, z = residue.atoms[name] @ rotation + shift
                element = residue.elements[name]
                lines.append(f"ATOM  {serial:5d} {name:^4s} {AA3[symbol]:3s} {label}{index:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{1:6.2f}{residue.b_factors[name]:6.2f}          {element:>2s}")
                serial += 1
        lines.append("TER")
    lines.append("END")
    write_text(path, "\n".join(lines) + "\n")
