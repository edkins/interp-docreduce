import argparse
import torch
from sklearn.cluster import BisectingKMeans

from pseudo_linear import PseudoLinearGemma3

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", type=str, help="Path to the input file")
    parser.add_argument("--all", action="store_true", help="Show all layers together")
    args = parser.parse_args()
    input_file = args.input_file
    with open(input_file, "r") as f:
        document = f.read()

    pseudo = PseudoLinearGemma3.from_document(document)
    colors = ["31;1", "31", "33", "33;1", "32;1", "32",
              "36", "36;1", "37;1", "37", "35", "35;1", "34;1", "34"]
    
    n_displays = pseudo.n_layers if not args.all else 1
    for layer in range(n_displays):
        if args.all:
            gate = pseudo.gate[:,:,:].permute(1,0,2).reshape(pseudo.n_tokens, pseudo.n_layers * pseudo.intermediate_size)
        else:
            print(f"\33[m===== Layer {layer} =====")
            gate = pseudo.gate[layer,:,:]
        clusterer = BisectingKMeans(n_clusters=14, random_state=0)
        clusters = clusterer.fit_predict(gate.numpy())
        
        # for i in range(100):
        #     print(f"Cluster {i}: ", end="")
        #     # find parent
        #     for j, (left, right) in enumerate(agglom.children_):
        #         if clusters[left] == i or clusters[right] == i:
        #             parent = max(clusters[left], clusters[right])
        #             print(f"parent {parent}", end=" ")
        #             break

        prev_cluster = None
        for i, token in enumerate(pseudo.token_strings):
            cluster = clusters[i].item()
            if cluster != prev_cluster:
                print(f"\33[0;{colors[cluster]}m", end="")
                prev_cluster = cluster
            print(token, end="")
        print("\33[m")

if __name__ == "__main__":
    main()