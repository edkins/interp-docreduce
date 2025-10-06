import argparse
import torch
from matplotlib import pyplot as plt

from pseudo_linear import PseudoLinearGemma3

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", type=str, help="Path to the input file")
    parser.add_argument("token", type=int, help="Token index to visualize")
    parser.add_argument("--layer", type=int, default=10, help="Layer to visualize")
    args = parser.parse_args()
    input_file = args.input_file
    with open(input_file, "r") as f:
        document = f.read()

    pseudo = PseudoLinearGemma3.from_document(document)

    layer = args.layer
    token = args.token
    
    gate = pseudo.gate[layer, token, :]
    up = pseudo.up[layer, token, :]

    fig, ax = plt.subplots(1, 1, squeeze=False, figsize=(30, 20))
    curves = []
    for gelu in [gate, torch.nn.functional.gelu(gate, approximate="tanh")]:
        sum = 0.5 * (gelu + up)
        dif = 0.5 * (gelu - up)
        activated = sum ** 2 - dif ** 2
        print(activated)
        print(pseudo.activated[layer, token, :])

        down1 = torch.matmul(sum ** 2, pseudo.down_weight[layer])
        down2 = torch.matmul(dif ** 2, pseudo.down_weight[layer])
        print(down1 - down2)
        print(pseudo.down[layer, token, :])

        curves.append(down1 - down2)
    ax[0,0].scatter(curves[0], curves[1], s=1)
    ax[0,0].scatter(curves[0][1038], curves[1][1038], s=10, c="red")
    plt.show()

if __name__ == "__main__":
    main()