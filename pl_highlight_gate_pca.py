import argparse
import torch
from sklearn.decomposition import PCA

from pseudo_linear import PseudoLinearGemma3

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", type=str, help="Path to the input file")
    parser.add_argument("--all", action="store_true", help="Show all layers together")
    args = parser.parse_args()
    input_file = args.input_file
    with open(input_file, "r") as f:
        document = f.read()

    pseudo = PseudoLinearGemma3.from_document(document)
    
    n_displays = pseudo.n_layers if not args.all else 1
    for layer in range(n_displays):
        if args.all:
            gate = pseudo.gate[:,:,:].permute(1,0,2).reshape(pseudo.n_tokens, pseudo.n_layers * pseudo.intermediate_size)
        else:
            print(f"\33[m===== Layer {layer} =====")
            gate = pseudo.gate[layer,:,:]
        x5s = PCA(n_components=5).fit_transform(gate.numpy())
        
        # for i in range(100):
        #     print(f"Cluster {i}: ", end="")
        #     # find parent
        #     for j, (left, right) in enumerate(agglom.children_):
        #         if clusters[left] == i or clusters[right] == i:
        #             parent = max(clusters[left], clusters[right])
        #             print(f"parent {parent}", end=" ")
        #             break

        prev_color_string = None
        for i, token in enumerate(pseudo.token_strings):
            value = x5s[i]
            color = 30
            if value[0] > 0:
                color += 2
            if value[1] > 0:
                color += 1
            if value[2] > 0:
                color += 4
            color_string = str(color)
            if value[3] > 0:
                color_string += ";1"
            if value[4] > 0:
                color_string += ";3"
            if color_string != prev_color_string:
                print(f"\33[0;{color_string}m", end="")
                prev_color_string = color_string
            print(token, end="")
        print("\33[m")

if __name__ == "__main__":
    main()