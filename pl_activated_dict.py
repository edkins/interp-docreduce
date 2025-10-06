import argparse
import numpy as np
import torch
from matplotlib import pyplot as plt
from sklearn.decomposition import MiniBatchDictionaryLearning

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

    for i,layer in enumerate(range(12, 18)):
        X = pseudo.activated[layer]
        dictionary = MiniBatchDictionaryLearning(n_components=10, batch_size=6)
        X_dict = dictionary.fit_transform(X.numpy())
        # print(torch.tensor(dictionary.components_).topk(10, dim=1).values)
        ax[i,0].set_title(f"Layer {layer} Activations - Dictionary Components")
        ax[i,0].imshow(X_dict.T, aspect=5, vmin=-3, vmax=3, interpolation="nearest", cmap="coolwarm")
        # ax[i,0].imshow(dictionary.components_, aspect=5, interpolation="nearest", cmap="coolwarm")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()