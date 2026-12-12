"""Check the rolling-retrain windows on the real data (no metrics computed).

- every test step t gets train 1..t-6, validation t-5..t-1 and score t,
  with no transaction in two windows;
- at t = 35 the windows equal the static train and validation graphs, so
  the first rolling result can match the static one.
"""

import torch

from src.data import load_graphs, prepare_edges
from src.reproducibility import DEFAULT_SEEDS
from src.shift import TEST_STEPS, load_steps, rolling_windows, step_window

FIELDS = ("x", "edge_index", "y", "tx_id", "time_step", "labeled_mask")


def main():
    graph = load_steps("data/elliptic", "local", last_step=max(TEST_STEPS))
    for t in TEST_STEPS:
        ranges = rolling_windows(t)
        assert ranges["train"] == (1, t - 6) and ranges["validation"] == (t - 5, t - 1)
        windows = {name: step_window(graph, *bounds) for name, bounds in ranges.items()}
        seen = set()
        for name, window in windows.items():
            first, last = ranges[name]
            assert int(window.time_step.min()) == first and int(window.time_step.max()) == last
            ids = set(window.tx_id.tolist())
            assert not ids & seen, f"step {t}: {name} shares transactions"
            seen |= ids
            source, target = window.edge_index
            assert torch.equal(window.time_step[source], window.time_step[target])
    print("Windows: correct steps and disjoint for every test step.")

    static = load_graphs("data/elliptic", "local", splits=("train", "validation"))
    ranges = rolling_windows(TEST_STEPS[0])
    for name in ("train", "validation"):
        window = step_window(graph, *ranges[name])
        for mode in ("real", "shuffled", "none"):
            rolled = prepare_edges(window, mode, DEFAULT_SEEDS[0])
            fixed = prepare_edges(static[name], mode, DEFAULT_SEEDS[0])
            for field in FIELDS:
                assert torch.equal(rolled[field], fixed[field]), (name, mode, field)
    print("t = 35: windows equal the static split for real, shuffled and no edges.")
    print("All shift checks passed.")


if __name__ == "__main__":
    main()
