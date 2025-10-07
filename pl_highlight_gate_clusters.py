import argparse
import torch
from sklearn.cluster import KMeans

from pseudo_linear import PseudoLinearGemma3

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", type=str, help="Path to the input file")
    args = parser.parse_args()
    input_file = args.input_file
    with open(input_file, "r") as f:
        document = f.read()

    pseudo = PseudoLinearGemma3.from_document(document)
    colors = ["31", "32", "33", "34", "35", "36", "37", "31;1", "32;1", "33;1", "34;1", "35;1", "36;1", "37;1"]
    for layer in range(pseudo.n_layers):
        print(f"\33[m===== Layer {layer} =====")
        gate = pseudo.gate[layer,:,:]
        clusters = KMeans(n_clusters=14).fit_predict(gate)

        prev_cluster = None
        for i, token in enumerate(pseudo.token_strings):
            cluster = clusters[i].item()
            if cluster != prev_cluster:
                print(f"\33[{colors[cluster]}m", end="")
                prev_cluster = cluster
            print(token, end="")
        print("\33[m")

if __name__ == "__main__":
    main()