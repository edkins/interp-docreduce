import argparse
import numpy as np
import torch
from matplotlib import pyplot as plt

from pseudo_linear import PseudoLinearGemma3

# Interesting tokens in documents/stackoverflow.txt:
# 381
# 519
# 769
#
# In truncated.json:
# 229
# 346
# 473
# 589
# 773
#
#
# Interesting activations:
# Layer  5: 492
# Layer  6: 6646
# Layer  7: 4603
# Layer  8: 2352 or 6778
# Layer  9: 5623
# Layer 10: 4318
# Layer 11: 6668
# Layer 12: 110
# Layer 13: 1582
# Layer 14: 2978
# Layer 15: 1129
# Layer 16: 4115 or 3634
# Layer 17: 4018
# Layer 18: 1182 or 1316
# Layer 19: 1685?

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", type=str, help="Path to the input file")
    parser.add_argument("tokens", nargs="+", type=int, help="Token index to visualize")
    args = parser.parse_args()
    input_file = args.input_file
    with open(input_file, "r") as f:
        document = f.read()

    pseudo = PseudoLinearGemma3.from_document(document)

    # fig, ax = plt.subplots(1, 1, squeeze=False, figsize=(20, 20), subplot_kw={"projection": "3d"})
    fig, ax = plt.subplots(len(args.tokens), 1, squeeze=False, figsize=(30, 20))

    layers = torch.arange(5, 20)
    tokens = torch.tensor(args.tokens)
    activated = pseudo.activated[layers][:, tokens, :]
    contribution = activated * pseudo.down_weight[layers][:, None, :, 1038]
    down = pseudo.down[layers][:, tokens, 1038]
    ratio = contribution / down[:,:,None]
    # order = contribution.abs().sum(dim=1).argsort(dim=1)
    # order = ratio.max(dim=1).values.argsort(dim=1)
    order = ratio.clip(0,1).max(dim=1).values.argsort(dim=1)
    n_keep = 10
    order_grid = order[:, -n_keep:]
    layer_grid = torch.arange(0, len(layers))[:, None].expand(-1, n_keep)
    ims = (ratio[layer_grid, :, order_grid]).permute(2,1,0)
    print(ims.shape)
    for i in range(len(tokens)):
        ax[i,0].imshow(ims[i], aspect='auto', cmap='coolwarm', vmin=-1, vmax=1, extent=[layers[0]-0.5, layers[-1]+0.5, 0, n_keep])

    for i, layer in enumerate(layers):
        print(f"Layer {layer:2}: {order[i, -1].item()}")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()