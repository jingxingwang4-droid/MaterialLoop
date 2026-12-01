from itertools import combinations, permutations, product
from math import exp, isfinite

import numpy as np

from .common import read_json
from .geometry import contact_pairs, cross_distances, points, read_chains, rmsd, sequence, superpose


def contact_metrics(reference, observed):
    overlap = len(reference & observed)
    precision = overlap / len(observed) if observed else 0.0
    recall = overlap / len(reference)
    return precision, recall, 2 * overlap / (len(reference) + len(observed))


def geometry(reference, predicted, groups_a, groups_b):
    target = {(a, i, b, j) for a, b in product(groups_a, groups_b)
              for i, j in contact_pairs(reference[a], reference[b])}
    if not target:
        raise ValueError("Reference has no intercomponent Cβ contacts")
    observed_pairs = {(a, b): contact_pairs(predicted[a], predicted[b])
                      for a, b in product(groups_a, groups_b)}
    ref_a = np.concatenate([points(reference[a], "CA") for a in groups_a])
    ref_b = np.concatenate([points(reference[b], "CA") for b in groups_b])
    geometry_by_mapping = []
    for perm_a, perm_b in product(permutations(groups_a), permutations(groups_b)):
        mapping = dict(zip(groups_a + groups_b, perm_a + perm_b, strict=True))
        pred_a = np.concatenate([points(predicted[a], "CA") for a in perm_a])
        pred_b = np.concatenate([points(predicted[b], "CA") for b in perm_b])
        rotation, shift = superpose(pred_a, ref_a)
        b_deviation = rmsd(pred_b @ rotation + shift, ref_b)
        observed = {(a, i, b, j) for a, b in product(groups_a, groups_b)
                    for i, j in observed_pairs[mapping[a], mapping[b]]}
        precision, recall, f1 = contact_metrics(target, observed)
        score = 0.4 * f1 + 0.25 * exp(-b_deviation / 5)
        geometry_by_mapping.append((score, b_deviation, mapping, rotation, shift, observed, precision, recall, f1))
    _, d, mapping, rotation, shift, observed, precision, recall, f1 = max(
        geometry_by_mapping, key=lambda result: (result[0], -result[1])
    )
    return {
        "mapping": mapping, "align_rotation": rotation.tolist(), "align_shift": shift.tolist(),
        "rmsd_b_angstrom": d, "contact_precision": precision, "contact_recall": recall, "contact_f1": f1,
        "target_contacts": sorted(target), "lost_contacts": sorted(target - observed),
        "observed_contacts": len(observed),
    }


def contact_feedback(geom, predicted, group_a, group_b, threshold):
    missing, low = {"A": set(), "B": set()}, {"A": set(), "B": set()}
    for a, i, b, j in geom["lost_contacts"]:
        missing["A"].add(i)
        missing["B"].add(j)
    residues = set()
    for a, i, b, j in geom["target_contacts"]:
        residues.update(((a, i), (b, j)))
    values = []
    for label, index in residues:
        confidence = predicted[geom["mapping"][label]][index - 1].b_factors["CA"] / 100
        if confidence < threshold:
            low["A" if label in group_a else "B"].add(index)
        values.append(confidence)
    return float(np.mean(values)), {k: sorted(v) for k, v in missing.items()}, {k: sorted(v) for k, v in low.items()}


def pair_confidence(confidence, targets, mapping, model_chain_index):
    matrix = confidence["pair_chains_iptm"]
    pairs = sorted({(a, b) for a, _, b, _ in targets})
    values = []
    for a, b in pairs:
        idx_a, idx_b = (str(model_chain_index[mapping[label]]) for label in (a, b))
        values.extend((float(matrix[idx_a][idx_b]), float(matrix[idx_b][idx_a])))
    return float(np.mean(values))


def evaluate(reference_file, output_file, confidence_file, group_a, group_b, sequences, model_chain_index, settings):
    reference = read_chains(reference_file)
    predicted = read_chains(output_file)
    expected = {label: sequences[group] for group, labels in (("A", group_a), ("B", group_b)) for label in labels}
    if {label: sequence(residues) for label, residues in predicted.items()} != expected:
        raise ValueError("Predicted chains or residue sequences differ from prediction input")
    if set(model_chain_index) != set(predicted):
        raise ValueError("Model chain confidence indexes do not cover exactly the output chains")
    geom = geometry(reference, predicted, group_a, group_b)
    confidence = read_json(confidence_file)
    iptm = float(confidence["iptm"])
    global_plddt = float(confidence["complex_plddt"])
    if settings["iptm_metric"] == "target_chain_pairs":
        interface_iptm = pair_confidence(confidence, geom["target_contacts"], geom["mapping"], model_chain_index)
    else:
        interface_iptm = iptm
    interface_plddt, lost, low = contact_feedback(geom, predicted, group_a, group_b, settings["low_plddt"])
    for value in (iptm, global_plddt, interface_iptm, interface_plddt):
        if not isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Confidence out of range: {value}")
    clash = sum(len(cross_distances(a, b, settings["clash_distance_angstrom"]))
                for a, b in combinations(predicted.values(), 2))
    valid = clash <= settings["max_clash_pairs"]
    q = 0.35 * interface_iptm + 0.40 * geom["contact_f1"] + 0.25 * exp(-geom["rmsd_b_angstrom"] / 5)
    return {
        **geom, "interface_iptm": interface_iptm, "global_iptm": iptm, "plddt": global_plddt,
        "interface_plddt": interface_plddt, "clash_pairs": clash, "q": q if valid else None,
        "evaluation_status": "valid" if valid else "severe_clash",
        "missing_contact_positions": lost, "low_confidence_positions": low,
    }
