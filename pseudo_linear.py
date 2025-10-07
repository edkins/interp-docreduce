import argparse
from dataclasses import dataclass
from typing import Self
import torch
from transformers import Gemma3ForCausalLM
from transformers.models.gemma3.modeling_gemma3 import Gemma3DecoderLayer, eager_attention_forward
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
import transformers
from nnsight import LanguageModel

class MLPForwardResult:
    mlp_inp: torch.Tensor  # (n_tokens, d_model)
    gate: torch.Tensor  # (n_tokens, intermediate_size)
    up: torch.Tensor  # (n_tokens, intermediate_size)
    down: torch.Tensor  # (n_tokens, d_model)
    activated: torch.Tensor  # (n_tokens, intermediate_size)
    post_ff: torch.Tensor  # (n_tokens, d_model)
    resid_post_ff: torch.Tensor  # (n_tokens, d_model)

class PseudoLinearGemma3:
    tokens: torch.Tensor       # (n_tokens) int64
    token_strings: list[str]

    embedding: torch.Tensor    # (vocab_size, d_model)
    embed_scale: torch.Tensor  # scalar

    position_embeddings_global_cos: torch.Tensor  # (n_tokens, d_head)
    position_embeddings_global_sin: torch.Tensor  # (n_tokens, d_head)
    position_embeddings_local_cos: torch.Tensor   # (n_tokens, d_head)
    position_embeddings_local_sin: torch.Tensor   # (n_tokens, d_head)

    full_attn_mask: torch.Tensor  # (n_tokens, n_tokens) -inf or 0
    sliding_attn_mask: torch.Tensor  # (n_tokens, n_tokens) -inf or 0

    resid: torch.Tensor        # (n_layers + 1, n_tokens, d_model)

    input_layernorm_weight: torch.Tensor  # (n_layers, d_model)
    input_layernorm_rsqrt: torch.Tensor   # (n_layers, n_tokens)

    qnorm_weight: torch.Tensor  # (n_layers, d_head)
    knorm_weight: torch.Tensor  # (n_layers, d_head)
    qnorm_rsqrt: torch.Tensor  # (n_layers, n_kv, n_heads_per_kv, n_tokens)
    knorm_rsqrt: torch.Tensor  # (n_layers, n_kv, n_tokens)
    wq: torch.Tensor        # (n_layers, n_kv, n_heads_per_kv, d_model, d_head)
    wk: torch.Tensor        # (n_layers, n_kv, d_model, d_head)
    wv: torch.Tensor        # (n_layers, n_kv, d_model, d_head)
    wo: torch.Tensor        # (n_layers, n_kv, n_heads_per_kv, d_head, d_model)
    q_proj: torch.Tensor  # (n_layers, n_kv, n_heads_per_kv, n_tokens, d_head)
    k_proj: torch.Tensor  # (n_layers, n_kv, n_tokens, d_head)
    v_proj: torch.Tensor  # (n_layers, n_kv, n_tokens, d_head)
    attn_weights: torch.Tensor  # (n_layers, n_kv, n_heads_per_kv, n_tokens, n_tokens)

    post_attn_layernorm_weight: torch.Tensor  # (n_layers, d_model)
    post_attn_layernorm_rsqrt: torch.Tensor  # (n_layers, n_tokens)
    post_attn_resid: torch.Tensor  # (n_layers, n_tokens, d_model)

    pre_ff_layernorm_weight: torch.Tensor  # (n_layers, d_model)
    pre_ff_layernorm_rsqrt: torch.Tensor  # (n_layers, n_tokens)
    gate_weight: torch.Tensor  # (n_layers, d_model, intermediate_size)
    up_weight: torch.Tensor  # (n_layers, d_model, intermediate_size)
    down_weight: torch.Tensor  # (n_layers, intermediate_size, d_model)
    mlp_inp: torch.Tensor  # (n_layers, n_tokens, d_model)
    gate: torch.Tensor  # (n_layers, n_tokens, intermediate_size)
    down: torch.Tensor  # (n_layers, n_tokens, d_model)
    up: torch.Tensor  # (n_layers, n_tokens, intermediate_size)
    activated: torch.Tensor  # (n_layers, n_tokens, intermediate_size)
    post_ff_layernorm_weight: torch.Tensor  # (n_layers, d_model)
    post_ff_layernorm_rsqrt: torch.Tensor  # (n_layers, n_tokens)

    def __init__(self, gemma: Gemma3ForCausalLM, tokens: torch.Tensor, token_strings: list[str]):
        assert len(tokens.shape) == 1, f"Expected 1D tensor, got {tokens.shape}"
        assert tokens.dtype == torch.int64, f"Expected int64 tensor, got {tokens.dtype}"
        self.tokens = tokens
        self.token_strings = token_strings

        self.embedding = gemma.model.embed_tokens.weight
        self.embed_scale = getattr(gemma.model.embed_tokens, "embed_scale").float().cpu()

        # set up some empty per-layer tensors that will be filled in later
        self.resid = torch.zeros((self.n_layers + 1, self.n_tokens, self.d_model))
        self.input_layernorm_weight = torch.zeros((self.n_layers, self.d_model))
        self.input_layernorm_rsqrt = torch.zeros((self.n_layers, self.n_tokens))
        self.wq = torch.zeros((self.n_layers, self.n_kv, self.n_heads_per_kv, self.d_model, self.d_head))
        self.wk = torch.zeros((self.n_layers, self.n_kv, self.d_model, self.d_head))
        self.wv = torch.zeros((self.n_layers, self.n_kv, self.d_model, self.d_head))
        self.wo = torch.zeros((self.n_layers, self.n_kv, self.n_heads_per_kv, self.d_head, self.d_model))
        self.q_proj = torch.zeros((self.n_layers, self.n_kv, self.n_heads_per_kv, self.n_tokens, self.d_head))
        self.k_proj = torch.zeros((self.n_layers, self.n_kv, self.n_heads_per_kv, self.n_tokens, self.d_head))
        self.v_proj = torch.zeros((self.n_layers, self.n_kv, self.n_heads_per_kv, self.n_tokens, self.d_head))
        self.qnorm_weight = torch.ones((self.n_layers, self.d_head))
        self.knorm_weight = torch.ones((self.n_layers, self.d_head))
        self.qnorm_rsqrt = torch.ones((self.n_layers, self.n_kv, self.n_heads_per_kv, self.n_tokens))
        self.knorm_rsqrt = torch.ones((self.n_layers, self.n_kv, self.n_tokens))
        self.attn_weights = torch.zeros((self.n_layers, self.n_kv, self.n_heads_per_kv, self.n_tokens, self.n_tokens))
        self.post_attn_layernorm_weight = torch.zeros((self.n_layers, self.d_model))
        self.post_attn_layernorm_rsqrt = torch.zeros((self.n_layers, self.n_tokens))
        self.post_attn_resid = torch.zeros((self.n_layers, self.n_tokens, self.d_model))
        self.pre_ff_layernorm_weight = torch.zeros((self.n_layers, self.d_model))
        self.pre_ff_layernorm_rsqrt = torch.zeros((self.n_layers, self.n_tokens))
        self.gate_weight = torch.zeros((self.n_layers, self.d_model, self.intermediate_size))
        self.up_weight = torch.zeros((self.n_layers, self.d_model, self.intermediate_size))
        self.down_weight = torch.zeros((self.n_layers, self.intermediate_size, self.d_model))
        self.mlp_inp = torch.zeros((self.n_layers, self.n_tokens, self.d_model))
        self.gate = torch.zeros((self.n_layers, self.n_tokens, self.intermediate_size))
        self.down = torch.zeros((self.n_layers, self.n_tokens, self.d_model))
        self.up = torch.zeros((self.n_layers, self.n_tokens, self.intermediate_size))
        self.activated = torch.zeros((self.n_layers, self.n_tokens, self.intermediate_size))
        self.post_ff_layernorm_weight = torch.zeros((self.n_layers, self.d_model))
        self.post_ff_layernorm_rsqrt = torch.zeros((self.n_layers, self.n_tokens))

        full_attn_mask = torch.triu(torch.full((self.n_tokens, self.n_tokens), -torch.inf, dtype=torch.bfloat16, device=tokens.device), diagonal=1)
        sliding_attn_mask = torch.full((self.n_tokens, self.n_tokens), -torch.inf, dtype=torch.bfloat16, device=tokens.device)
        for i in range(self.n_tokens):
            sliding_attn_mask[i, max(0, i+1 - self.sliding_window):i + 1] = 0
        self.full_attn_mask = full_attn_mask.float().cpu()
        self.sliding_attn_mask = sliding_attn_mask.float().cpu()

        resid = self.embedding[tokens] * self.embed_scale

        # rotary embeddings
        global_cos, global_sin = gemma.model.rotary_emb(resid.unsqueeze(0), torch.arange(self.n_tokens, device=tokens.device).unsqueeze(0))
        global_cos = global_cos[0]
        global_sin = global_sin[0]
        self.position_embeddings_global_cos = global_cos.cpu()
        self.position_embeddings_global_sin = global_sin.cpu()
        local_cos, local_sin = gemma.model.rotary_emb_local(resid.unsqueeze(0), torch.arange(self.n_tokens, device=tokens.device).unsqueeze(0))
        local_cos = local_cos[0]
        local_sin = local_sin[0]
        self.position_embeddings_local_cos = local_cos.cpu()
        self.position_embeddings_local_sin = local_sin.cpu()

        for layer_idx, layer in enumerate(gemma.model.layers):
            assert isinstance(layer, Gemma3DecoderLayer)
            self.resid[layer_idx] = resid
            # input_layernorm
            self.input_layernorm_weight[layer_idx,:] = layer.input_layernorm.weight
            attn_inp = resid.float()
            rsqrt = torch.rsqrt(attn_inp.pow(2).mean(-1, keepdim=False) + self.rms_norm_eps)
            self.input_layernorm_rsqrt[layer_idx,:] = rsqrt
            attn_inp = (attn_inp * rsqrt.unsqueeze(-1)) * (1.0 + layer.input_layernorm.weight.float())
            attn_inp = attn_inp.to(torch.bfloat16)

            is_sliding = self.full_attention[layer_idx] == 0

            # q_proj, k_proj and v_proj
            wq = layer.self_attn.q_proj.weight.reshape(self.n_kv, self.n_heads_per_kv, self.d_head, self.d_model).permute(0, 1, 3, 2)
            wk = layer.self_attn.k_proj.weight.reshape(self.n_kv, self.d_head, self.d_model).permute(0, 2, 1)
            wv = layer.self_attn.v_proj.weight.reshape(self.n_kv, self.d_head, self.d_model).permute(0, 2, 1)
            wo = layer.self_attn.o_proj.weight.reshape(self.d_model, self.n_kv, self.n_heads_per_kv, self.d_head).permute(1, 2, 3, 0)
            self.wq[layer_idx,:,:,:,:] = wq.float().cpu()
            self.wk[layer_idx,:,:,:] = wk.float().cpu()
            self.wv[layer_idx,:,:,:] = wv.float().cpu()
            self.wo[layer_idx,:,:,:,:] = wo.float().cpu()

            q_states = torch.einsum("td,hpdm->hptm", attn_inp, wq)
            k_states = torch.einsum("td,kdm->ktm", attn_inp, wk)
            v_states = torch.einsum("td,vdm->vtm", attn_inp, wv)

            self.q_proj[layer_idx,:,:,:] = q_states
            self.k_proj[layer_idx,:,:,:] = k_states
            self.v_proj[layer_idx,:,:,:] = v_states

            # q_norm and k_norm (no v_norm)
            self.qnorm_weight[layer_idx] = layer.self_attn.q_norm.weight
            self.knorm_weight[layer_idx] = layer.self_attn.k_norm.weight
            q_states = q_states.float()
            k_states = k_states.float()
            qnorm_rsqrt = torch.rsqrt(q_states.pow(2).mean(-1, keepdim=False) + self.rms_norm_eps)
            knorm_rsqrt = torch.rsqrt(k_states.pow(2).mean(-1, keepdim=False) + self.rms_norm_eps)
            self.qnorm_rsqrt[layer_idx] = qnorm_rsqrt
            self.knorm_rsqrt[layer_idx] = knorm_rsqrt
            q_states = (q_states * qnorm_rsqrt.unsqueeze(-1)) * (1.0 + layer.self_attn.q_norm.weight.float())
            k_states = (k_states * knorm_rsqrt.unsqueeze(-1)) * (1.0 + layer.self_attn.k_norm.weight.float())
            q_states = q_states.to(torch.bfloat16)
            k_states = k_states.to(torch.bfloat16)

            # apply rotary embeddings to k and q
            if is_sliding:
                q_states = (q_states * local_cos) + (rotate_half(q_states) * local_sin)
                k_states = (k_states * local_cos) + (rotate_half(k_states) * local_sin)
                attention_mask = sliding_attn_mask
            else:
                q_states = (q_states * global_cos) + (rotate_half(q_states) * global_sin)
                k_states = (k_states * global_cos) + (rotate_half(k_states) * global_sin)
                attention_mask = full_attn_mask

            # attention weights
            attn_weights = torch.einsum("hpqd,hkd->hpqk", q_states, k_states) * self.attn_scaling + attention_mask
            attn_weights = torch.softmax(attn_weights, dim=-1, dtype=torch.float32).to(torch.bfloat16)
            self.attn_weights[layer_idx,:,:,:,:] = attn_weights
            
            # attention output
            # attn_output = torch.einsum("hpqk,hkd->hpqd", attn_weights, v_states)  # what we meant to do
            attn_output = torch.einsum("Hqk,Hkd->Hqd", attn_weights.reshape(self.n_kv * self.n_heads_per_kv, self.n_tokens, self.n_tokens), v_states.repeat_interleave(self.n_heads_per_kv, dim=0)).reshape(self.n_kv, self.n_heads_per_kv, self.n_tokens, self.d_head)  # numerically closer to what huggingface uses

            # attn_output, attn_weights2 = eager_attention_forward(
            #     module = layer.self_attn,
            #     query = q_states.unsqueeze(0),
            #     key = k_states.unsqueeze(0),
            #     value = torch.zeros((1, self.n_kv, self.n_tokens, self.d_head), device=q_states.device, dtype=q_states.dtype),
            #     attention_mask = attention_mask.unsqueeze(0).unsqueeze(0),
            # )

            # self.temp = attn_output.permute(0,2,1,3).reshape(self.n_kv, self.n_tokens, self.d_head * self.n_heads_per_kv)

            # attn_output = torch.einsum("hpqd,hpdm->qm")
            attn_output = torch.einsum("Hqd,Hdm->qm", attn_output.reshape(self.n_kv * self.n_heads_per_kv, self.n_tokens, self.d_head), wo.reshape(self.n_kv * self.n_heads_per_kv, self.d_head, self.d_model))
            # self.temp = v_states
            # self.temp = attn_weights


            # post-attention layernorm
            self.post_attn_layernorm_weight[layer_idx,:] = layer.post_attention_layernorm.weight
            attn_output = attn_output.float()
            rsqrt = torch.rsqrt(attn_output.pow(2).mean(-1, keepdim=False) + self.rms_norm_eps)
            self.post_attn_layernorm_rsqrt[layer_idx] = rsqrt
            attn_output = (attn_output * rsqrt.unsqueeze(-1)) * (1.0 + layer.post_attention_layernorm.weight.float())
            attn_output = attn_output.to(torch.bfloat16)

            # add attention output back into residual stream
            resid = resid + attn_output
            self.post_attn_resid[layer_idx,:,:] = resid

            # pre-feedforward layernorm
            self.pre_ff_layernorm_weight[layer_idx,:] = layer.pre_feedforward_layernorm.weight
            ff_inp = resid.float()
            rsqrt = torch.rsqrt(ff_inp.pow(2).mean(-1, keepdim=False) + self.rms_norm_eps)
            self.pre_ff_layernorm_rsqrt[layer_idx] = rsqrt
            ff_inp = (ff_inp * rsqrt.unsqueeze(-1)) * (1.0 + layer.pre_feedforward_layernorm.weight.float())
            ff_inp = ff_inp.to(torch.bfloat16)
            self.mlp_inp[layer_idx,:,:] = ff_inp

            # mlp
            self.gate_weight[layer_idx,:,:] = layer.mlp.gate_proj.weight.T
            self.up_weight[layer_idx,:,:] = layer.mlp.up_proj.weight.T
            self.down_weight[layer_idx,:,:] = layer.mlp.down_proj.weight.T
            gate = torch.matmul(ff_inp, layer.mlp.gate_proj.weight.T)
            self.gate[layer_idx,:,:] = gate
            up = torch.matmul(ff_inp, layer.mlp.up_proj.weight.T)
            activated = torch.nn.functional.gelu(gate, approximate="tanh") * up
            down = torch.matmul(activated, layer.mlp.down_proj.weight.T)
            self.activated[layer_idx,:,:] = activated
            self.down[layer_idx,:,:] = down
            self.up[layer_idx,:,:] = up

            # post-feedforward layernorm
            self.post_ff_layernorm_weight[layer_idx,:] = layer.post_feedforward_layernorm.weight
            down = down.float()
            rsqrt = torch.rsqrt(down.pow(2).mean(-1, keepdim=False) + self.rms_norm_eps)
            self.post_ff_layernorm_rsqrt[layer_idx,:] = rsqrt
            down = (down * rsqrt.unsqueeze(-1)) * (1.0 + layer.post_feedforward_layernorm.weight.float())
            down = down.to(torch.bfloat16)

            # add feedforward output back into residual stream
            resid = resid + down
            # self.temp = resid
        self.resid[self.n_layers,:,:] = resid

    @property
    def n_tokens(self) -> int:
        return self.tokens.shape[0]
    
    @property
    def vocab_size(self) -> int:
        return 262144

    @property
    def d_model(self) -> int:
        return 1152
    
    @property
    def d_head(self) -> int:
        return 256
    
    @property
    def n_layers(self) -> int:
        return 26
    
    @property
    def n_heads_per_kv(self) -> int:
        return 4
    
    @property
    def n_kv(self) -> int:
        return 1
    
    @property
    def rms_norm_eps(self) -> float:
        return 1e-6
    
    @property
    def full_attention(self) -> list[int]:
        return [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0]
    
    @property
    def sliding_window(self) -> int:
        return 512
    
    @property
    def attn_scaling(self) -> float:
        return 0.0625
    
    @property
    def intermediate_size(self) -> int:
        return 6912
    
    @property
    def alternating_resid(self) -> torch.Tensor:
        return torch.stack([self.resid[:-1,None,:], self.post_attn_resid[:,None,:]], dim=1).reshape(self.n_layers * 2, self.n_tokens, self.d_model)
    
    @classmethod
    def from_document(cls, document: str, dump: bool = False) -> Self:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            "google/gemma-3-1b-pt",
            device_map="auto",
            dtype="auto",
        )
        model.config._attn_implementation = "eager"
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            "google/gemma-3-1b-pt",
        )
        assert isinstance(model, Gemma3ForCausalLM)
        tokens = tokenizer(document, return_tensors="pt").input_ids[0,:].to(model.device)

        if dump:
            line_start = 0
            line = ""
            for i, token in enumerate(tokens):
                t = tokenizer.decode(token.item())
                if t == "\n":
                    print(f"{line_start:4}{line}")
                    line = ""
                    line_start = i
                elif len(line) > 70:
                    line += t
                    print(f"{line_start:4}{line}")
                    line = ""
                    line_start = i
                else:
                    line += t

        token_strings = [tokenizer.decode(t.item()) for t in tokens]
        return cls(model, tokens, token_strings)

    def mlp_forward(self, layer_idx: int, resid_post_attn: torch.Tensor) -> MLPForwardResult:
        result = MLPForwardResult()

        # pre-feedforward layernorm
        ff_inp = resid_post_attn
        rsqrt = torch.rsqrt(ff_inp.pow(2).mean(-1, keepdim=False) + self.rms_norm_eps)
        ff_inp = (ff_inp * rsqrt.unsqueeze(-1)) * (1.0 + self.pre_ff_layernorm_weight[layer_idx])
        result.mlp_inp = ff_inp

        # mlp
        result.gate = torch.matmul(result.mlp_inp, self.gate_weight[layer_idx,:,:])
        result.up = torch.matmul(result.mlp_inp, self.up_weight[layer_idx,:,:])
        result.activated = torch.nn.functional.gelu(result.gate, approximate="tanh") * result.up
        result.down = torch.matmul(result.activated, self.down_weight[layer_idx,:,:])

        # post-feedforward layernorm
        rsqrt = torch.rsqrt(result.down.pow(2).mean(-1, keepdim=False) + self.rms_norm_eps)
        result.post_ff = (result.down * rsqrt.unsqueeze(-1)) * (1.0 + self.post_ff_layernorm_weight[layer_idx])

        # add feedforward output back into residual stream
        result.resid_post_ff = resid_post_attn + result.post_ff
        return result

def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def print_comparison(tokens, for_comparison: torch.Tensor):
    model = LanguageModel("google/gemma-3-1b-pt", device_map="auto", dtype="bfloat16")
    setattr(model.config, "_attn_implementation", "eager")
    values = []
    with model.trace(tokens, output_attentions=True):  # type: ignore
        # value = model.model.layers[1].input_layernorm.input.save()
        # value = model.output.attentions[0].save()
        for i in range(26):
            values.append(model.model.layers[i].input_layernorm.input.save())
        # value = model.model.layers[25].post_feedforward_layernorm.output.save()

    # div = for_comparison.to(value.device) / value
    # print("min", torch.nan_to_num(div,1).min().item(), "max", torch.nan_to_num(div,1).max().item())

    for i,value in enumerate(values):
        # print(value)
        if for_comparison is not None:
            # print(for_comparison)
            # print(value.shape, for_comparison[i].shape)
            div = for_comparison[i].to(value.device) / value
            # print(div)
            print(i, "min", torch.nan_to_num(div,1).min().item(), "max", torch.nan_to_num(div,1).max().item())

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Process some documents.")
    parser.add_argument("input_file", type=str, help="Path to the input file")
    args = parser.parse_args()
    with open(args.input_file, "r") as file:
        document_text = file.read()
    model = transformers.AutoModelForCausalLM.from_pretrained(
        "google/gemma-3-1b-pt",
        device_map="auto",
        dtype="auto",
    )
    model.config._attn_implementation = "eager"
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        "google/gemma-3-1b-pt",
    )
    assert isinstance(model, Gemma3ForCausalLM)

    tokens = tokenizer(document_text, return_tensors="pt").input_ids[0,:].to(model.device)
    pseudo = PseudoLinearGemma3(model, tokens, [tokenizer.decode(t.item()) for t in tokens])

    # comparison = model(input_ids=tokens.unsqueeze(0), output_hidden_states=True, output_attentions=True)
    print_comparison(tokens, for_comparison=pseudo.resid)


if __name__ == "__main__":
    main()