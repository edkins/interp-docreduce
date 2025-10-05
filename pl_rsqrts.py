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

    fig, ax = plt.subplots(8, 1, squeeze=False, figsize=(20, 20))
    ax[0, 0].set_title("input")
    ax[0, 0].imshow(pseudo.input_layernorm_rsqrt)
    ax[1, 0].set_title("qnorm")
    ax[1, 0].imshow(pseudo.qnorm_rsqrt.reshape(pseudo.n_layers * pseudo.n_kv * pseudo.n_heads_per_kv, pseudo.n_tokens))
    ax[2, 0].set_title("knorm")
    ax[2, 0].imshow(pseudo.knorm_rsqrt.reshape(pseudo.n_layers * pseudo.n_kv, pseudo.n_tokens))
    ax[3, 0].set_title("post_attn")
    ax[3, 0].imshow(pseudo.post_attn_layernorm_rsqrt)
    ax[4, 0].set_title("pre_ff")
    ax[4, 0].imshow(pseudo.pre_ff_layernorm_rsqrt)
    ax[5, 0].set_title("post_ff")
    ax[5, 0].imshow(pseudo.post_ff_layernorm_rsqrt)
    
    ax[6, 0].set_title("residual stream norms")
    ax[6, 0].imshow(pseudo.resid.norm(dim=-1))
    ax[7, 0].set_title("inverse down norms")
    ax[7, 0].imshow(1 / (1e-5 + pseudo.down.norm(dim=-1)))
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()