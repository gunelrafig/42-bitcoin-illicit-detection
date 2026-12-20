"""Download Elliptic and verify the training/validation data pipeline."""

import argparse
from src.data import load_graphs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/elliptic")
    args = parser.parse_args()
    graphs = load_graphs(args.root, splits=("train", "validation"))
    for name, graph in graphs.items():
        print(f"{name}: {graph.num_nodes} nodes, {graph.num_edges} edges, "
              f"{graph.num_node_features} features, {int(graph.labeled_mask.sum())} labelled")


if __name__ == "__main__":
    main()
