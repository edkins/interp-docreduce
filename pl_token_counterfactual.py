import argparse
import torch
from matplotlib import pyplot as plt

from pseudo_linear import PseudoLinearGemma3

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", type=str, help="Path to the input file")
    parser.add_argument("tokens", nargs="+", type=int, help="Token index to visualize")
    parser.add_argument("--layer", type=int, default=10, help="Layer to visualize")
    args = parser.parse_args()
    input_file = args.input_file
    with open(input_file, "r") as f:
        document = f.read()

    pseudo = PseudoLinearGemma3.from_document(document)

    layer = args.layer
    fig, ax = plt.subplots(1, 1, squeeze=False, figsize=(30, 20))
    counters = torch.exp(torch.linspace(-10, 10, 100))
    for token in args.tokens:
        graphs = torch.zeros((len(counters), 1152))
        for i,counter in enumerate(counters):
            ff_inp = pseudo.mlp_inp[layer, token, :] * counter
            gate = torch.matmul(ff_inp, pseudo.gate_weight[layer])
            up = torch.matmul(ff_inp, pseudo.up_weight[layer])
            activated = torch.nn.functional.gelu(gate, approximate="tanh") * up
            down = torch.matmul(activated, pseudo.down_weight[layer])

            graphs[i] = down

        for neuron in [100,200,300,400,500,600,700,800,900,1038]:
            ax[0, 0].plot(counters, graphs[:,neuron], label=f"token {token}, neuron {neuron}")

    ax[0,0].legend(loc="lower right")
    ax[0,0].set_xscale("log")
    ax[0,0].set_yscale("symlog", linthresh=1e-11)
    # ax[0,0].set_xlim(-2,2)
    # ax[0,0].set_ylim(-2,2)
    plt.show()

if __name__ == "__main__":
    main()