"""Derive a clean training panel without mutating simulator renders or the historical scorer."""
import argparse
import csv
import json
from pathlib import Path

from prepare_cf_queries import parse_bddl, sha256

LOCATIONS = {
    "main_table_between_plate_ramekin_region": "between the plate and the ramekin",
    "main_table_next_to_ramekin_region": "next to the ramekin",
    "main_table_next_to_plate_region": "next to the plate",
    "main_table_next_to_box_region": "next to the box",
    "main_table_table_center": "in the center of the table",
    "wooden_cabinet_1_top_region": "in the top drawer of the wooden cabinet",
    "wooden_cabinet_1_top_side": "on top of the wooden cabinet",
    "cookies_1": "on the cookie box",
    "glazed_rim_porcelain_ramekin_1": "on the ramekin",
    "flat_stove_1_cook_region": "on the stove",
}


def prompt_for(row, role, init):
    target = row["target_object"]
    member = row["pair_member"]
    if row["kernel"] == "Place":
        # The camera can appear mirrored. The task defines left/right in the scene.
        if (row["suite"], row["task_index"]) != ("libero_cf_long", 4):
            raise ValueError("Unreviewed Place role")
        side = ("left", "right")[member]
        if target != f"plate_{member + 1}" or init[target] != f"living_room_table_plate_{side}_region":
            raise ValueError("Plate identity disagrees with the task coordinate frame")
        return f"put the yellow and white mug on the {side} plate"
    label = role[("faithful_condition", "biased_condition")[member]]
    if target != label.split()[1]:
        raise ValueError("Condition subject and rendered identity differ")
    if member == 0:
        return role["instruction"]
    if target == "akita_black_bowl_1" and row["suite"] in ("libero_cf_spatial", "libero_cf_ood"):
        location = LOCATIONS[init[target]]
        return f"pick up the black bowl {location} and place it on the plate"
    if row["suite"] == "libero_cf_long":
        return {0: "put the black bowl in the bottom drawer of the cabinet",
                2: "put the alphabet soup in the basket", 3: "put the cream cheese in the basket",
                5: "pick up the black book and place it in the back compartment of the caddy",
                7: "put the black bowl on the plate", 9: "put the wine bottle on top of the cabinet"}[row["task_index"]]
    return row["prompt"]


def retain(row):
    if row["suite"] == "libero_cf_long":
        if row["task_index"] == 4:
            return row["kernel"] == "Place"
        if row["task_index"] == 1 and row["kernel"] == "Place":
            return False
    return True


def main():
    import numpy as np
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "bddl", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    a = parser.parse_args()
    m = json.loads((a.raw / "manifest.json").read_text())
    panel = json.loads((a.raw / "panel.json").read_text())
    if m["metadata"]["panel_sha256"] != sha256(a.raw / "panel.json"):
        raise ValueError("Panel mismatch")
    mapping = Path(__file__).resolve().parents[2] / "results/libero_cf_baseline/per_task_metrics.csv"
    if sha256(mapping) != panel["role_mapping_sha256"]:
        raise ValueError("Role mapping changed")
    with mapping.open(encoding="utf-8-sig") as stream:
        roles = {("libero_cf_" + x["suite"], int(x["task_id_1based"])-1): x for x in csv.DictReader(stream)}
    panel["records"] = [r for r in panel["records"] if retain(r)]
    assets = {(r["suite"], r["task_index"], r["kernel"]): r for r in panel["records"]}
    clean = []
    updates = []
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "queries").mkdir()
    for row in m["localization_samples"]:
        if not retain(row):
            continue
        key = row["suite"], row["task_index"]
        record = assets[key + (row["kernel"],)]
        bddl = a.bddl / record["task_file"]
        source = a.raw / row["path"]
        if sha256(bddl) != row["bddl_sha256"] or sha256(source) != row["sha256"]:
            raise ValueError("Source changed")
        init = {v[1]: v[2] for v in parse_bddl(bddl.read_text())[":init"]
                if len(v) == 3 and v[0].lower() in ("in","on")}
        prompt = prompt_for(row, roles[key], init)
        with np.load(source, allow_pickle=False) as data:
            arrays = dict(data)
        if row["prompt"] != prompt:
            updates.append([row["path"], row["prompt"], prompt])
        arrays["prompt"] = prompt
        dest = a.output / row["path"]
        np.savez_compressed(dest, **arrays)
        clean.append(dict(row, prompt=prompt, sha256=sha256(dest), original_sha256=row["sha256"],
                          instruction_source="fixed task role and BDDL instance relation"))
    panel["label_rules"] = "Long5 Place only, no Long2 Place alias. Resolve spatial instances via :init."
    (a.output / "panel.json").write_text(json.dumps(panel, indent=2) + "\n")
    (a.output / "prompt_changes.json").write_text(json.dumps(updates, indent=2) + "\n")
    m["localization_samples"] = clean
    m["metadata"].update(views=len(clean)//2, paired_queries=len(clean),
                         panel_sha256=sha256(a.output/"panel.json"),
                         raw_manifest_sha256=sha256(a.raw/"manifest.json"))
    (a.output / "manifest.json").write_text(json.dumps(m, indent=2) + "\n")
    print("queries", len(clean), "revised prompts", len(updates))


if __name__ == "__main__":
    main()
