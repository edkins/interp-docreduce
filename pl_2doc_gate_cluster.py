import argparse
import numpy as np
import torch
from matplotlib import pyplot as plt
from sklearn.cluster import KMeans

from pseudo_linear import PseudoLinearGemma3

# Interesting tokens in documents/stackoverflow.txt:
# 381
# 519
# 769

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", type=str, help="Path to the input file")
    parser.add_argument("input_file2", type=str, help="Path to the second input file")
    parser.add_argument("--layer", type=int, default=10, help="Layer number to analyze")
    args = parser.parse_args()
    with open(args.input_file, "r") as f:
        pseudo = PseudoLinearGemma3.from_document(f.read())
        gate = pseudo.gate[args.layer,:,:]
        pseudo = None
    with open(args.input_file2, "r") as f:
        pseudo2 = PseudoLinearGemma3.from_document(f.read())
        gate2 = pseudo2.gate[args.layer,:,:]
        pseudo2 = None

    fig, ax = plt.subplots(1, 1, squeeze=False, figsize=(20, 20))

    k = 6
    clusters = KMeans(n_clusters=k).fit_predict(gate.T)
    cluster_ordering = np.argsort(clusters)
    clusters2 = KMeans(n_clusters=k).fit_predict(gate2.T)
    cluster_ordering2 = np.argsort(clusters2)
    hist = np.histogram2d(clusters, clusters2, bins=(k, k), range=[[0, k], [0, k]])[0]
    ax[0,0].imshow(hist, aspect=1, interpolation="nearest", extent=[0, k, 0, k])

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()