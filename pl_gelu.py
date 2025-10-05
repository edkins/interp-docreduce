import argparse
import torch
from matplotlib import pyplot as plt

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

    fig, ax = plt.subplots(1, 1, squeeze=False, figsize=(30, 20))

    layer_min = 8
    layer_max = 9

    xrange = torch.arange(-1.5, 0.5, 0.01)
    ax[0, 0].plot(xrange, torch.nn.functional.gelu(xrange, approximate="tanh"), label="GELU", color="black", alpha=0.1)
    colors = plt.colormaps["tab10"]
    dashes = [(None, None), (5, 2), (2, 2), (1, 2)]
    for j, token in enumerate([381, 382]):
        for i, layer in enumerate(range(layer_min, layer_max)):
            d = dashes[j]
            hist0 = torch.histogram(pseudo.mlp_inp[layer, token, :], bins=200, range=(-1.5, 0.5))
            ax[0, 0].plot(hist0.bin_edges[:-1], hist0.hist / 300, label=f"Layer {layer} token {token} mlp_inp histogram", color=colors(0), dashes=d)
            hist1 = torch.histogram(pseudo.gate[layer, token, :], bins=50, range=(-1.5, 0.5))
            ax[0, 0].plot(hist1.bin_edges[:-1], hist1.hist / 3000, label=f"Layer {layer} token {token} gate histogram", color=colors(1), dashes=d)
            hist2 = torch.histogram(pseudo.activated[layer, token, :], bins=2000, range=(-1.5, 0.5))
            ax[0, 0].plot(hist2.bin_edges[:-1], hist2.hist / 1000, label=f"Layer {layer} token {token} activated histogram", color=colors(2), dashes=d)
            # hist3 = torch.histogram(pseudo.down[:, token, :].mean(dim=0), bins=200, range=(-1.5, 0.5))
            # ax[0, 0].plot(hist3.bin_edges[:-1], hist3.hist / 1000, label=f"Layer {layer} token {token} down mean histogram", color=colors(3), dashes=d)
    plt.legend(loc="upper right")
    plt.ylim(-0.2, 0.5)
    plt.show()

if __name__ == "__main__":
    main()