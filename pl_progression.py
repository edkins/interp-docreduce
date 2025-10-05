import argparse
import torch
from matplotlib import pyplot as plt

from pseudo_linear import PseudoLinearGemma3

# Interesting tokens in documents/stackoverflow.txt:
# 381
# 519
# 769

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", type=str, help="Path to the input file")
    parser.add_argument("tokens", nargs="+", type=int, help="Token indices to visualize")
    args = parser.parse_args()
    input_file = args.input_file
    with open(input_file, "r") as f:
        document = f.read()

    pseudo = PseudoLinearGemma3.from_document(document)

    fig, ax = plt.subplots(1, 1, squeeze=False, figsize=(20, 20))
    # ax[0,0].plot(torch.arange(26)*2+1, pseudo.post_ff_layernorm_weight.norm(dim=-1) * scale, label="post_ff_layernorm_weight norm")
    colors = plt.colormaps["tab10"]
    dashes = [(None, None), (5, 2), (2, 2), (1, 2)]
    not_1038 = [i for i in range(pseudo.d_model) if i != 1038]
    for i, token in enumerate(args.tokens):
        ax[0, 0].plot(torch.arange(52), pseudo.alternating_resid[:, token, :].norm(dim=-1), label=f"Token {token}", color=colors(0), dashes=dashes[i % len(dashes)])
        ax[0, 0].plot(torch.arange(52), pseudo.alternating_resid[:, token, not_1038].norm(dim=-1), label=f"Token {token}, ~1038", color=colors(1), dashes=dashes[i % len(dashes)])

        # ax[0, 0].plot(torch.arange(26) * 2 + 1, pseudo.down[:,token,:].norm(dim=-1), label=f"Token {token}, down", color=colors(4), dashes=dashes[i % len(dashes)])

        ax[0, 0].plot(torch.arange(26) * 2 + 1, pseudo.mlp_inp[:,token,:].norm(dim=-1), label=f"Token {token}, mlp_inp", color=colors(2), dashes=dashes[i % len(dashes)])

        # ax[0, 0].plot(torch.arange(26) * 2 + 1, pseudo.down[:,token,[1038]].norm(dim=-1), label=f"Token {token}, down 1038", color=colors(3), dashes=dashes[i % len(dashes)])
        # ax[0, 0].plot(torch.arange(26) * 2 + 1, pseudo.post_ff_layernorm_rsqrt[:,token], label=f"Token {token}, post_ff_layernorm_rsqrt", color=colors(4), dashes=dashes[i % len(dashes)])

        # ax[0, 0].plot(torch.arange(26) * 2 + 1, pseudo.pre_ff_layernorm_rsqrt[:,token] * pseudo.post_ff_layernorm_rsqrt[:,token], label=f"Token {token}, pre*post sqrt", color=colors(3), dashes=dashes[i % len(dashes)])

        ax[0, 0].plot(torch.arange(51), (pseudo.alternating_resid[1:, token, :] - pseudo.alternating_resid[:-1, token, :])[:,not_1038].norm(dim=-1), label=f"Token {token}, delta resid ~1038", color=colors(4), dashes=dashes[i % len(dashes)])
    # ax[0,0].plot(torch.arange(26)*2+1, pseudo.post_ff_layernorm_weight.norm(dim=-1), label="post_ff_layernorm_weight norm", color=colors(6))

    ax[0,0].legend()
    ax[0,0].set_yscale("log")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()