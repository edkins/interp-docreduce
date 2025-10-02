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
    final_outputs = torch.zeros((n_tokens, d_model))
    with model.trace(tokens):
        n_tokens = model.model.layers[0].input[0].shape[0]
        for layer in range(n_layers):
            outputs[layer,0,:,:] = model.model.layers[layer].input[0].save()
            outputs[layer,1,:,:] = model.model.layers[layer].pre_feedforward_layernorm.input[0].save()
            # outputs[layer,2,:,:] = model.model.layers[layer].output[0][0].save()
        final_outputs[:,:] = model.model.layers[-1].output[0][0].save()

    rmsw = model.model.norm.weight.unsqueeze(0).cpu()
    print(rmsw.shape)

    outputs *= 1 + rmsw.unsqueeze(0).unsqueeze(0)
    final_outputs *= 1 + rmsw
    # print(model.tokenizer.decode(tokens[0, 392:398]))

    outputs = outputs.reshape(n_layers*2, n_tokens, d_model)
    outputs = torch.cat([outputs, final_outputs.unsqueeze(0)], dim=0)
    # zero out every second layernorm output to make the plot clearer
    for layer in range(n_layers + 1):
        outputs[layer*2,0,:] = 0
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