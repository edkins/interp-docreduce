import argparse
from nnsight import LanguageModel
import numpy as np
import torch
from matplotlib import pyplot as plt
from sklearn.manifold import TSNE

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

    # print(model.tokenizer.decode(tokens[0, 392:398]))
    cseq = ["red","grey","black","grey","black","grey","black","grey",
            "green","grey","black","grey","black","grey","black","grey",
            "yellow","grey","black","grey","black","grey","black","grey",
            "blue","grey","black","grey","black","grey","black","grey",
            "magenta","grey","black","grey","black","grey","black","grey",
            "cyan","grey","black","grey","black","grey","black","grey",
            "orange","grey","black","grey","purple"]
    print(len(cseq), n_layers*2+1)

    outputs = outputs.reshape(n_layers*2, n_tokens, d_model)
    outputs = torch.cat([outputs, final_outputs.unsqueeze(0)], dim=0)
    reducer = TSNE(n_components=2, verbose=2)
    xy = reducer.fit_transform(outputs.reshape(-1, d_model).numpy())
    colors = []
    for i in range(n_layers):
        for _ in range(n_tokens):
            colors.append(cseq[2*i])
        for _ in range(n_tokens):
            colors.append(cseq[2*i+1])
    for _ in range(n_tokens):
        colors.append(cseq[-1])

    fig, ax = plt.subplots(1, 1, figsize=(10, 6), squeeze=False)
    ax[0,0].scatter(xy[:,0], xy[:,1], c=colors)
    plt.tight_layout()
    plt.show()
    

if __name__ == "__main__":
    main()