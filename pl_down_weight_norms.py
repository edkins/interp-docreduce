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

    layer_min = 8
    layer_max = 20
    ax[0, 0].set_title(f"Down weight norms {layer_min}:{layer_max}")

    k = 10
    topk = pseudo.down_weight[layer_min:layer_max, :, :].abs().topk(k, dim=1).values.norm(dim=1).mean(dim=0)
    l1 = pseudo.down_weight[layer_min:layer_max, :, :].abs().sum(dim=1).mean(dim=0)

    norms = pseudo.down_weight[layer_min:layer_max, :, :].norm(dim=1).mean(dim=0)
    sort = torch.sort(norms)
    ax[0, 0].plot(sort.values, label="norms")
    # ax[0, 0].plot(topk[sort.indices], label=f"top {k}")
    ax[0, 0].plot(l1[sort.indices] / 100, label=f"l1 norms / 100")
    ax[0, 0].plot(sort.indices.tolist().index(1038), norms[1038], 'ro', label="Neuron 1038")
    ax[0, 0].legend(loc="upper left")
    print(sort.indices[-5:])
    # ax[0, 0].set_yscale("log")
    plt.show()

if __name__ == "__main__":
    main()