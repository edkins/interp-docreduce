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
    v_output = []
    n_layers = 26
    with model.trace(document[:2000]):
        for layer in range(n_layers):
            v_output.append(model.model.layers[layer].self_attn.o_proj.input[0].save())

    # print(model)
    # print(v_output[0].shape)
    n_tokens = v_output[0].shape[0]
    X = np.zeros((n_layers, n_tokens, 4))
    blocks = torch.zeros((4, 1024))    # ck
    blocks[0,0:256] = 1
    blocks[1,256:512] = 1
    blocks[2,512:768] = 1
    blocks[3,768:1024] = 1
    blocks = blocks.to(model.device)
    for i in range(n_layers):
        v_out = v_output[i]   # hk
        # print("v_out", v_out.shape)
        c_v_out = torch.einsum("hk,ck->chk", v_out, blocks)
        # print("c_v_out", c_v_out.shape)
        c_out = model.model.layers[i].self_attn.o_proj(c_v_out)
        # print("c_out", c_out.shape)
        c_norms = c_out.norm(dim=2)
        X[i,:,:] = c_norms.T.to(torch.float32).cpu().numpy()

    print(X.shape)
    print(model.model.config.num_attention_heads)

    fig, ax = plt.subplots(1, 1, figsize=(10, 6), squeeze=False)
    max = X.max()
    print(max)
    X = np.clip(np.sqrt(X / (max + 1e-5)), 0, 1)
    ax[0,0].imshow(X[:,:,:3], aspect="auto")
    ax[0,0].set_xlabel("Token position")
    ax[0,0].set_ylabel("Layer")
    ax[0,0].set_title("Attention norms")
    plt.tight_layout()
    print(model)
    plt.show()
    

if __name__ == "__main__":
    main()