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

    fig, ax = plt.subplots(1, 1, squeeze=False, figsize=(20, 20))

    sample_neurons = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1038]
    layer = 10
    for neuron in sample_neurons:
        ax[0, 0].plot(torch.sort(pseudo.down_weight[layer, :, neuron]).values, label=f"Layer {layer}, neuron {neuron}")

    ax[0,0].legend(loc="upper left")
    # ax[0,0].set_yscale("log")
    plt.show()

if __name__ == "__main__":
    main()