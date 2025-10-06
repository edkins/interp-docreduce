import argparse
import numpy as np
import torch
from matplotlib import pyplot as plt
from sklearn.manifold import TSNE
from umap import UMAP
from sklearn.datasets import make_blobs
from sklearn.decomposition import PCA

from pseudo_linear import PseudoLinearGemma3

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", type=str, help="Path to the input file")
    parser.add_argument("--layer", type=int, default=10, help="Layer to visualize")
    args = parser.parse_args()
    input_file = args.input_file
    with open(input_file, "r") as f:
        document = f.read()
    layer = args.layer

    pseudo = PseudoLinearGemma3.from_document(document)

    # fig, ax = plt.subplots(1, 1, squeeze=False, figsize=(20, 20), subplot_kw={"projection": "3d"})
    fig, ax = plt.subplots(1, 1, squeeze=False, figsize=(20, 20))

    reducer = TSNE(n_components=2, verbose=2, perplexity=50, max_iter=2000)
    # reducer = UMAP(n_components=3, random_state=42)
    # X = torch.cat((pseudo.up_weight[layer, :, :], pseudo.gate_weight[layer, :, :]), dim=0)
    X = pseudo.up_weight[layer, :, :].numpy()
    Xblob = make_blobs(n_samples=X.shape[0], n_features=X.shape[1], centers=1, random_state=42)[0]
    print(X.shape)
    X_reduced = reducer.fit_transform(X)
    print(X_reduced.shape)

    # X_reduced2 = PCA(n_components=3).fit_transform(X)

    # ax[0, 0].scatter(X_reduced[:,0], X_reduced[:,1], X_reduced[:,2], c=X.norm(dim=1), cmap="viridis")
    ax[0, 0].scatter(X_reduced[:,0], X_reduced[:,1], c=np.linalg.norm(X, axis=1), cmap="viridis")

    # hist = np.linalg.norm(X, axis=1)
    # ax[0, 1].hist(hist, bins=30, color="gray", alpha=0.7, range=(0, 3))

    # histblob = np.linalg.norm(Xblob / 200, axis=1)
    # print(X.shape, Xblob.shape)
    # ax[0, 1].hist(histblob, bins=30, color="blue", alpha=0.3, range=(0, 3))
    plt.show()

if __name__ == "__main__":
    main()