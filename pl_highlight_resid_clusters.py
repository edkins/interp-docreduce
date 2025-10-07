import argparse
import torch
from sklearn.cluster import KMeans

from pseudo_linear import PseudoLinearGemma3

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", type=str, help="Path to the input file")
    parser.add_argument("--layer", type=int, default=10, help="Layer number to analyze")
    args = parser.parse_args()
    input_file = args.input_file
    with open(input_file, "r") as f:
        document = f.read()

    pseudo = PseudoLinearGemma3.from_document(document)
    resid = pseudo.resid[args.layer,:,:]
    clusters = KMeans(n_clusters=7).fit_predict(resid)

    prev_cluster = None
    for i, token in enumerate(pseudo.token_strings):
        cluster = clusters[i].item()
        if cluster != prev_cluster:
            print(f"\33[{31+cluster}m", end="")
            prev_cluster = cluster
        print(token, end="")
    print("\33[m")

if __name__ == "__main__":
    main()