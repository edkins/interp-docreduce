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
    tokens = model.tokenizer(document, return_tensors="pt")["input_ids"][:,:500]  # type: ignore
    n_tokens = tokens.shape[1]
    print(n_tokens)
    n_layers = 26
    d_model = model.model.config.hidden_size
    outputs = torch.zeros((n_layers, 2, n_tokens, d_model))
    print(outputs.shape)
    with model.trace(tokens):
        n_tokens = model.model.layers[0].input[0].shape[0]
        for layer in [6]:
            a = model.model.layers[layer].input[0].save()
            # print(model.model.layers[layer].self_attn.output[0][0][:3,:3].save())
            # print(model.model.layers[layer].post_attention_layernorm.input[0].save()[:3,:3])
            print(model.model.layers[layer].post_attention_layernorm.output[0].save()[:3,:3])
            b = model.model.layers[layer].pre_feedforward_layernorm.input[0].save()

            print((b - a)[:3,:3])
            # outputs[layer,2,:,:] = model.model.layers[layer].output[0][0].save()

    # print(model.tokenizer.decode(tokens[0, 392:398]))

    outputs = outputs.reshape(n_layers*2, n_tokens, d_model)
    diffs = outputs[1:,:,:] - outputs[:-1,:,:]

    X = outputs.norm(dim=2)
    # X = torch.layer_norm(X, normalized_shape=(n_tokens,)).cpu().numpy()
    fig, ax = plt.subplots(1, 1, figsize=(10, 6), squeeze=False)
    ax[0,0].imshow(X, aspect="auto")
    ax[0,0].set_xlabel("Token position")
    plt.tight_layout()
    plt.show()
    

if __name__ == "__main__":
    main()