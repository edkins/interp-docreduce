import argparse
from nnsight import LanguageModel
import numpy as np
import torch
from matplotlib import pyplot as plt
from sklearn.decomposition import PCA

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Process some documents.")
    parser.add_argument("input_file", type=str, help="Path to the input file")
    args = parser.parse_args()

    with open(args.input_file, "r") as file:
        document = file.read()

    model = LanguageModel("google/gemma-3-1b-pt", device_map="auto")
    mlp_output = []
    n_layers = 26
    with model.trace(document[:2000]):
        for layer in range(n_layers):
            mlp_output.append(model.model.layers[layer].mlp.output[0].save())

    # print(model)
    print(mlp_output[0].shape)
    n_tokens = mlp_output[0].shape[0]
    d_model = mlp_output[0].shape[1]
    X = np.zeros((n_layers, n_tokens, d_model))
    Xfit = np.zeros((n_layers, n_tokens, d_model))
    for i in range(1, n_layers):
        X[i,:,:] = mlp_output[i].to(torch.float32).cpu().numpy()
        Xfit[i,:,:] = X[i,:,:] - np.mean(X[i,:,:], axis=0, keepdims=True)

    pca = PCA(n_components=3)
    pca.fit(Xfit.reshape(-1, d_model))
    X = pca.transform(Xfit.reshape(-1, d_model)).reshape(n_layers, n_tokens, 3)

    print(X.shape)

    fig, ax = plt.subplots(1, 1, figsize=(10, 6), squeeze=False)
    var = np.var(X, axis=(0,1), keepdims=True)
    print(var)
    X = np.clip(0.5 + X / (var + 1e-5), 0, 1)
    ax[0,0].imshow(X, aspect="auto")
    ax[0,0].set_xlabel("Token position")
    ax[0,0].set_ylabel("Layer")
    ax[0,0].set_title("Attention norms")
    plt.tight_layout()
    plt.show()
    

if __name__ == "__main__":
    main()