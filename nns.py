import argparse
from nnsight import LanguageModel
import numpy as np
import torch
from matplotlib import pyplot as plt

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Process some documents.")
    parser.add_argument("input_file", type=str, help="Path to the input file")
    args = parser.parse_args()

    with open(args.input_file, "r") as file:
        document = file.read()

    model = LanguageModel("google/gemma-3-1b-pt", device_map="auto")
    attn_output = []
    mlp_output = []
    n_layers = 26
    with model.trace(document[:2000]):
        for layer in range(n_layers):
            attn_output.append(model.model.layers[layer].self_attn.output[0].save())
            mlp_output.append(model.model.layers[layer].mlp.output[0].save())

    print(attn_output[0].shape)
    print(mlp_output[0].shape)
    n_tokens = attn_output[0].shape[1]
    X = np.zeros((n_layers, n_tokens, 3))
    for i in range(n_layers):
        X[i,:,0] = torch.norm(attn_output[i][0], dim=1).to(torch.float32).cpu().numpy()
        X[i,:,1] = torch.norm(mlp_output[i], dim=1).to(torch.float32).cpu().numpy()
    
    print(X.shape)

    fig, ax = plt.subplots(1, 1, figsize=(10, 6), squeeze=False)
    max = X.max(axis=(0,1), keepdims=True)
    print(max)
    X = np.clip(np.sqrt(X / (max + 1e-5)), 0, 1)
    ax[0,0].imshow(X, aspect='auto')
    ax[0,0].set_xlabel("Token position")
    ax[0,0].set_ylabel("Layer")
    ax[0,0].set_title("Attention and MLP output norms")
    plt.tight_layout()
    plt.show()
    

if __name__ == "__main__":
    main()