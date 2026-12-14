"""
Export the TensorBoard logs of one or more runs to CSV.

For every run folder this writes into <run folder>/data/:
    - one CSV per scalar tag (training_step, value), e.g. charts_episodic_return.csv
    - hyperparameters.csv  (param, value) and hyperparameters.json (typed values)

Usage:
    python result_analyzer.py                         # uses LOG_DIRS below
    python result_analyzer.py run_folder_1 run_folder_2
"""
import json
import os
import sys

import pandas as pd
from tensorboard.backend.event_processing import event_accumulator

#for all results of python
LOG_DIRS = ["InvertedDoublePendulum-v4/python_ppo_0.05_layers_3_mini_bs_512_seed_1","InvertedDoublePendulum-v4/python_ppo_0.05_layers_3_mini_bs_512_seed_2","InvertedDoublePendulum-v4/python_ppo_0.05_layers_3_mini_bs_512_seed_3","InvertedDoublePendulum-v4/python_ppo_0.05_layers_3_mini_bs_512_seed_4","InvertedDoublePendulum-v4/python_ppo_0.05_layers_3_mini_bs_512_seed_5","InvertedDoublePendulum-v4/python_spo_0.05_layers_3_mini_bs_512_seed_1","InvertedDoublePendulum-v4/python_spo_0.05_layers_3_mini_bs_512_seed_2","InvertedDoublePendulum-v4/python_spo_0.05_layers_3_mini_bs_512_seed_3","InvertedDoublePendulum-v4/python_spo_0.05_layers_3_mini_bs_512_seed_4","InvertedDoublePendulum-v4/python_spo_0.05_layers_3_mini_bs_512_seed_5"]

# main.py logs the hyperparameters as a markdown table under this text tag
HPARAM_TAG = "Hyperparameter/text_summary"


def parse_value(text):
    """Turn the logged string back into int / float / bool / None where possible."""
    if text in ("True", "False"):
        return text == "True"
    if text == "None":
        return None
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def extract_hyperparameters(ea):
    """
    Read the hyperparameter table written by main.py:
        writer.add_text('Hyperparameter', '|param|value|\\n|-|-|\\n|policy_layers|3|...')
    Returns a dict {param: value}, or {} if the run has no hyperparameter entry.
    """
    if HPARAM_TAG not in ea.Tags().get("tensors", []):
        return {}

    events = ea.Tensors(HPARAM_TAG)
    # A folder with several event files (e.g. a re-run notebook cell) can hold several tables; use the last one
    table = events[-1].tensor_proto.string_val[0].decode("utf-8")
    if len(events) > 1:
        tables = {e.tensor_proto.string_val[0] for e in events}
        if len(tables) > 1:
            print(f"  warning: {len(events)} different hyperparameter tables found, using the last one")

    hparams = {}
    for line in table.splitlines()[2:]:  # skip the '|param|value|' header and '|-|-|' separator
        cells = line.strip().strip("|").split("|")
        if len(cells) != 2:
            continue
        key, value = (c.strip() for c in cells)
        hparams[key] = parse_value(value)
    return hparams


def export_run(log_dir):
    print(f"Reading {log_dir}")
    # size_guidance 0 = keep every event (the default keeps only a sample of scalars/tensors)
    ea = event_accumulator.EventAccumulator(
        log_dir,
        size_guidance={event_accumulator.SCALARS: 0, event_accumulator.TENSORS: 0},
    )
    ea.Reload()

    
    os.makedirs(log_dir, exist_ok=True)

    # Scalars
    for tag in ea.Tags()["scalars"]:
        df = pd.DataFrame([
            {"training_step": event.step, "value": event.value}
            for event in ea.Scalars(tag)
        ])
        df.to_csv(os.path.join(log_dir, tag.replace("/", "_") + ".csv"), index=False)

    # Hyperparameters
    hparams = extract_hyperparameters(ea)
    if hparams:
        pd.DataFrame(list(hparams.items()), columns=["param", "value"]).to_csv(
            os.path.join(log_dir, "hyperparameters.csv"), index=False
        )
        with open(os.path.join(log_dir, "hyperparameters.json"), "w", encoding="utf-8") as f:
            json.dump(hparams, f, indent=2)
        print(f"  {len(ea.Tags()['scalars'])} scalar tags, {len(hparams)} hyperparameters "
              f"(algo={hparams.get('algo')}, env={hparams.get('env_id')}, "
              f"epsilon={hparams.get('epsilon')}, seed={hparams.get('seed')})")
    else:
        print(f"  {len(ea.Tags()['scalars'])} scalar tags, no hyperparameters found")

    return hparams


if __name__ == "__main__":
    for log_dir in sys.argv[1:] or LOG_DIRS:
        export_run(log_dir)
    print("All results exported!")