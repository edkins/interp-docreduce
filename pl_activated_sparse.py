import argparse
import numpy as np
import torch
from matplotlib import pyplot as plt
from sklearn.decomposition import SparsePCA

from pseudo_linear import PseudoLinearGemma3

# Interesting tokens in documents/stackoverflow.txt:
# 381
# 519
# 769

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", type=str, help="Path to the input file")
    args = parser.parse_args()
    input_file = args.input_file
    with open(input_file, "r") as f:
        document = f.read()

    pseudo = PseudoLinearGemma3.from_document(document, dump=True)

    # fig, ax = plt.subplots(1, 1, squeeze=False, figsize=(20, 20), subplot_kw={"projection": "3d"})
    fig, ax = plt.subplots(6, 1, squeeze=False, figsize=(30, 20))

    for i,layer in enumerate(range(6, 12)):
        X = pseudo.activated[layer]
        pca = SparsePCA(n_components=10, verbose=1)
        X_pca = pca.fit_transform(X.numpy())
        ax[i,0].set_title(f"Layer {layer} Activations projected to first 10 PCA components")
        ax[i,0].imshow(np.abs(X_pca.T), aspect=5, vmin=0, vmax=3, interpolation="nearest")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()