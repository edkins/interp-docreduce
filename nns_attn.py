import argparse
from nnsight import LanguageModel
import numpy as np
import torch
from matplotlib import pyplot as plt
from transformers import Gemma3Config, PretrainedConfig

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Process some documents.")
    parser.add_argument("input_file", type=str, help="Path to the input file")
    args = parser.parse_args()

    with open(args.input_file, "r") as file:
        document = file.read()

    model = LanguageModel("google/gemma-3-1b-pt", device_map="auto")
    model.config._attn_implementation = "eager"
    tokens = model.tokenizer(document, return_tensors="pt")["input_ids"][:,:500]  # type: ignore
    n_tokens = tokens.shape[1]
    n_layers = 26
    d_model = model.model.config.hidden_size
    n_heads = 4
    attn_matrices = torch.zeros((n_layers, n_heads, n_tokens, n_tokens))
    print(attn_matrices.shape)
    print(model)
    with model.trace(tokens, attention="eager", output_attentions=True):
        attn_tuple = model.output.attentions.save()
        for layer in range(n_layers):
            attn_matrices[layer,:,:,:] = attn_tuple[layer][0]
    
    chosen_layer = 0
    X = attn_matrices[chosen_layer].transpose(0, 1).reshape(n_tokens, n_heads * n_tokens)
    fig, ax = plt.subplots(1, 1, figsize=(10, 6), squeeze=False)
    ax[0,0].imshow(np.log10(X + 1e-5), aspect="auto")
    ax[0,0].set_xlabel("Token position")
    plt.tight_layout()
    plt.show()
    

if __name__ == "__main__":
    main()