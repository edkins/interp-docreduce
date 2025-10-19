from dataclasses import dataclass
import re
from typing import Callable, Literal
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Gemma3ForCausalLM
from transformers.models.gemma3.modeling_gemma3 import Gemma3DecoderLayer, apply_rotary_pos_emb

# N_TOKENS=643619
VOCAB_SIZE=262144
D_MODEL=1152
D_HEAD=256
N_LAYERS=26
N_HEADS_PER_KV=4
N_KV=1
RMS_NORM_EPS=1e-6
FULL_ATTN=(0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0)
SLIDING_WINDOW=512
ATTN_SCALING=0.0625
INTERMEDIATE_SIZE=6912

Status=Literal["full","partial","break"]

@dataclass
class Node:
    name: str
    parents: tuple[str, ...]
    shape: tuple[str, ...]
    calc: Callable[[tuple[torch.Tensor, ...]], torch.Tensor] | None   # none for global inputs
    full_calc: bool = False
    dtype: torch.dtype = torch.bfloat16

def layernorm(inp: torch.Tensor, layernorm_weight: torch.Tensor):
    inpf = inp.float()
    rsqrt = torch.rsqrt(inpf.pow(2).mean(-1, keepdim=True) + RMS_NORM_EPS)
    inpf = (inpf * rsqrt) * (1.0 + layernorm_weight.float())
    return inpf.to(torch.bfloat16)

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def attn(query: torch.Tensor, key: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    assert query.dim() == 4
    assert key.dim() == 3
    n_tokens = query.shape[-2]
    assert key.shape[-2] == n_tokens
    a = torch.matmul(query.reshape(1, -1, query.shape[-2], query.shape[-1]), key.unsqueeze(0).transpose(2, 3))
    return torch.softmax(a * ATTN_SCALING + mask, dim=-1, dtype=torch.float32).reshape(N_KV, N_HEADS_PER_KV, n_tokens, n_tokens).to(torch.bfloat16)

def full_graph() -> list[Node]:
    result = [
        Node(name="w_embedding", parents=(), calc=None, shape=("vocab_size", "d_model")),
        Node(name="w_embed_scale", parents=(), calc=None, shape=()),

        Node(name="tokens", parents=(), calc=None, shape=("n_tokens",), dtype=torch.int64),
        Node(
            name="resid0",
            parents=("tokens","w_embedding","w_embed_scale"),
            shape=("n_tokens", "d_model"),
            calc=lambda inp: (inp[1][inp[0]] * inp[2])
        ),

        Node(name="local_cos", parents=(), calc=None, shape=("n_tokens", "d_head")),
        Node(name="local_sin", parents=(), calc=None, shape=("n_tokens", "d_head")),
        Node(name="local_attn_mask", parents=(), calc=None, shape=("n_tokens", "n_tokens"), dtype=torch.float32),
        Node(name="global_cos", parents=(), calc=None, shape=("n_tokens", "d_head")),
        Node(name="global_sin", parents=(), calc=None, shape=("n_tokens", "d_head")),
        Node(name="global_attn_mask", parents=(), calc=None, shape=("n_tokens", "n_tokens")),
    ]
    for i, full_attn in enumerate(FULL_ATTN):
        locality = "global" if full_attn == 1 else "local"

        result.extend([
            # weights
            Node(name=f"w_input_layernorm{i}", parents=(), calc=None, shape=("d_model",)),
            Node(name=f"w_qnorm{i}", parents=(), calc=None, shape=("d_head",)),
            Node(name=f"w_knorm{i}", parents=(), calc=None, shape=("d_head",)),
            Node(name=f"wq{i}", parents=(), calc=None, shape=("n_kv", "n_heads_per_kv", "d_model", "d_head")),
            Node(name=f"wk{i}", parents=(), calc=None, shape=("n_kv", "d_model", "d_head")),
            Node(name=f"wv{i}", parents=(), calc=None, shape=("n_kv", "d_model", "d_head")),
            Node(name=f"wo{i}", parents=(), calc=None, shape=("n_kv", "n_heads_per_kv", "d_head", "d_model")),
            Node(name=f"pa_layernorm{i}", parents=(), calc=None, shape=("d_model",)),
            Node(name=f"w_pre_ff_layernorm{i}", parents=(), calc=None, shape=("d_model",)),
            Node(name=f"w_gate{i}", parents=(), calc=None, shape=("d_model", "intermediate_size")),
            Node(name=f"w_up{i}", parents=(), calc=None, shape=("d_model", "intermediate_size")),
            Node(name=f"w_down{i}", parents=(), calc=None, shape=("intermediate_size", "d_model")),
            Node(name=f"w_post_ff_layernorm{i}", parents=(), calc=None, shape=("d_model",)),

            # pre-attention
            Node(name=f"attn_in{i}", parents=(f"resid{i}", f"w_input_layernorm{i}"), shape=("n_tokens", "d_model"), calc=lambda inp: layernorm(inp[0], inp[1])),
            Node(name=f"q_proj{i}", parents=(f"attn_in{i}",f"wq{i}"), shape=("n_kv", "n_heads_per_kv", "n_tokens", "d_head"), calc=lambda inp: torch.einsum("td,hpdm->hptm", inp[0], inp[1])),
            Node(name=f"k_proj{i}", parents=(f"attn_in{i}",f"wk{i}"), shape=("n_kv", "n_tokens", "d_head"), calc=lambda inp: torch.einsum("td,kdm->ktm", inp[0], inp[1])),
            Node(name=f"v_proj{i}", parents=(f"attn_in{i}",f"wv{i}"), shape=("n_kv", "n_tokens", "d_head"), calc=lambda inp: torch.einsum("td,vdm->vtm", inp[0], inp[1])),
            Node(name=f"q_norm{i}", parents=(f"q_proj{i}", f"w_qnorm{i}"), shape=("n_kv", "n_heads_per_kv", "n_tokens", "d_head"), calc=lambda inp: layernorm(inp[0], inp[1])),
            Node(name=f"k_norm{i}", parents=(f"k_proj{i}", f"w_knorm{i}"), shape=("n_kv", "n_tokens", "d_head"), calc=lambda inp: layernorm(inp[0], inp[1])),
            Node(
                name=f"q_rotated{i}",
                parents=(f"q_norm{i}", f"{locality}_cos", f"{locality}_sin"),
                shape=("n_kv", "n_heads_per_kv", "n_tokens", "d_head"),
                calc=lambda inp: (inp[0] * inp[1]) + (rotate_half(inp[0]) * inp[2])),
            Node(
                name=f"k_rotated{i}",
                parents=(f"k_norm{i}", f"{locality}_cos", f"{locality}_sin"),
                shape=("n_kv", "n_tokens", "d_head"),
                calc=lambda inp: (inp[0] * inp[1]) + (rotate_half(inp[0]) * inp[2])),
            # attention
            Node(
                name=f"attn_weights{i}",
                parents=(f"q_rotated{i}", f"k_rotated{i}", f"{locality}_attn_mask"),
                shape=("n_kv", "n_heads_per_kv", "n_tokens", "n_tokens"),
                calc=lambda inp: attn(inp[0], inp[1], inp[2]),
                full_calc=True,
            ),
            Node(
                name=f"attn_v{i}",
                parents=(f"attn_weights{i}", f"v_proj{i}"),
                shape=("n_kv", "n_heads_per_kv", "n_tokens", "d_head"),
                calc=lambda inp: torch.einsum("Hqk,Hkd->Hqd", inp[0].reshape(N_KV * N_HEADS_PER_KV, inp[0].shape[-2], inp[0].shape[-1]), inp[1].repeat_interleave(N_HEADS_PER_KV, dim=0)).reshape(N_KV, N_HEADS_PER_KV, inp[1].shape[-2], D_HEAD),
                full_calc=True,
            ),
            Node(
                name=f"attn_out{i}",
                parents=(f"attn_v{i}", f"wo{i}"),
                shape=("n_tokens", "d_model"),
                calc=lambda inp: torch.einsum("Hqd,Hdm->qm", inp[0].reshape(N_KV * N_HEADS_PER_KV, inp[0].shape[-2], D_HEAD), inp[1].reshape(N_KV * N_HEADS_PER_KV, D_HEAD, D_MODEL)),
            ),
            # post-attention
            Node(
                name=f"attn_norm{i}",
                parents=(f"attn_out{i}", f"pa_layernorm{i}"),
                shape=("n_tokens", "d_model"),
                calc=lambda inp: layernorm(inp[0], inp[1]),
            ),
            Node(name=f"resid_pa{i}", parents=(f"resid{i}", f"attn_norm{i}"), shape=("n_tokens", "d_model"), calc=lambda inp: inp[0] + inp[1]),
            # feedforward
            Node(name=f"ff_in{i}", parents=(f"resid_pa{i}", f"w_pre_ff_layernorm{i}"), shape=("n_tokens", "d_model"), calc=lambda inp: layernorm(inp[0], inp[1])),
            Node(name=f"gate{i}", parents=(f"ff_in{i}", f"w_gate{i}"), shape=("n_tokens", "intermediate_size"), calc=lambda inp: torch.matmul(inp[0], inp[1])),
            Node(name=f"up{i}", parents=(f"ff_in{i}", f"w_up{i}"), shape=("n_tokens", "intermediate_size"), calc=lambda inp: torch.matmul(inp[0], inp[1])),
            Node(name=f"activated{i}", parents=(f"gate{i}", f"up{i}"), shape=("n_tokens", "intermediate_size"), calc=lambda inp: torch.nn.functional.gelu(inp[0], approximate="tanh") * inp[1]),
            Node(name=f"down{i}", parents=(f"activated{i}", f"w_down{i}"), shape=("n_tokens", "d_model"), calc=lambda inp: torch.matmul(inp[0], inp[1])),
            Node(name=f"ff_out{i}", parents=(f"down{i}", f"w_post_ff_layernorm{i}"), shape=("n_tokens", "d_model"), calc=lambda inp: layernorm(inp[0], inp[1])),
            Node(name=f"resid{i+1}", parents=(f"resid_pa{i}", f"ff_out{i}"), shape=("n_tokens", "d_model"), calc=lambda inp: inp[0] + inp[1]),
        ])
    return result

def extract_weight_from_model(gemma: Gemma3ForCausalLM, name: str, tokens: torch.Tensor) -> torch.Tensor:
    pattern = re.compile(r'([a-z_]+)(\d*)')
    m = pattern.match(name)
    if not m:
        raise ValueError(f"Invalid name format: {name}")
    group1, group2 = m.groups()
    n_tokens, = tokens.shape
    if group2 == "":
        # no layer idx
        match group1:
            case "tokens":
                return tokens
            case "w_embedding":
                return gemma.model.embed_tokens.weight
            case "w_embed_scale":
                return getattr(gemma.model.embed_tokens, "embed_scale")
            case "local_cos":
                dummy = torch.zeros((), dtype=torch.bfloat16, device=tokens.device)
                return gemma.model.rotary_emb_local(dummy, torch.arange(n_tokens, device=tokens.device).unsqueeze(0))[0][0]
            case "local_sin":
                dummy = torch.zeros((), dtype=torch.bfloat16, device=tokens.device)
                return gemma.model.rotary_emb_local(dummy, torch.arange(n_tokens, device=tokens.device).unsqueeze(0))[1][0]
            case "local_attn_mask":
                result = torch.full((n_tokens, n_tokens), -torch.inf, dtype=torch.float32, device=tokens.device)
                for i in range(n_tokens):
                    result[i, max(0, i+1 - SLIDING_WINDOW):i + 1] = 0
                return result
            case "global_cos":
                dummy = torch.zeros((), dtype=torch.bfloat16, device=tokens.device)
                return gemma.model.rotary_emb(dummy, torch.arange(n_tokens, device=tokens.device).unsqueeze(0))[0][0]
            case "global_sin":
                dummy = torch.zeros((), dtype=torch.bfloat16, device=tokens.device)
                return gemma.model.rotary_emb(dummy, torch.arange(n_tokens, device=tokens.device).unsqueeze(0))[1][0]
            case "global_attn_mask":
                return torch.triu(torch.full((n_tokens, n_tokens), -torch.inf, dtype=torch.bfloat16, device=tokens.device), diagonal=1)
            case _:
                raise ValueError(f"Unknown global parameter name: {name}")
    # Use the extracted groups to get the weight tensor from the model
    i = int(group2)
    layer = gemma.model.layers[i]
    assert isinstance(layer, Gemma3DecoderLayer)
    match group1:
        case "w_input_layernorm":
            return layer.input_layernorm.weight
        case "w_qnorm":
            return layer.self_attn.q_norm.weight
        case "w_knorm":
            return layer.self_attn.k_norm.weight
        case "wq":
            return layer.self_attn.q_proj.weight.reshape(N_KV, N_HEADS_PER_KV, D_HEAD, D_MODEL).permute(0, 1, 3, 2)
        case "wk":
            return layer.self_attn.k_proj.weight.reshape(N_KV, D_HEAD, D_MODEL).permute(0, 2, 1)
        case "wv":
            return layer.self_attn.v_proj.weight.reshape(N_KV, D_HEAD, D_MODEL).permute(0, 2, 1)
        case "wo":
            return layer.self_attn.o_proj.weight.reshape(D_MODEL, N_KV, N_HEADS_PER_KV, D_HEAD).permute(1, 2, 3, 0)
        case "pa_layernorm":
            return layer.post_attention_layernorm.weight
        case "w_pre_ff_layernorm":
            return layer.pre_feedforward_layernorm.weight
        case "w_gate":
            return layer.mlp.gate_proj.weight.T
        case "w_up":
            return layer.mlp.up_proj.weight.T
        case "w_down":
            return layer.mlp.down_proj.weight.T
        case "w_post_ff_layernorm":
            return layer.post_feedforward_layernorm.weight
        case _:
            raise ValueError(f"Unknown layer parameter name: {name}")

def get_shape(shape_names: tuple[str, ...], n_tokens: int) -> tuple[int, ...]:
    shape_map = {
        "vocab_size": VOCAB_SIZE,
        "n_tokens": n_tokens,
        "d_model": D_MODEL,
        "d_head": D_HEAD,
        "n_kv": N_KV,
        "n_heads_per_kv": N_HEADS_PER_KV,
        "intermediate_size": INTERMEDIATE_SIZE,
    }
    return tuple(shape_map[name] for name in shape_names)

@torch.no_grad()
def naive_calc(document: str):
    from nnsight import LanguageModel
    re_probe = re.compile(r'attn_weights(\d+)')
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-3-1b-pt")
    model = AutoModelForCausalLM.from_pretrained("google/gemma-3-1b-pt", device_map="auto", dtype="bfloat16")
    nnsight = LanguageModel("google/gemma-3-1b-pt", device_map="auto", dtype="bfloat16")
    setattr(nnsight.config, "_attn_implementation", "eager")
    assert isinstance(model, Gemma3ForCausalLM)
    tokens = tokenizer(document, return_tensors="pt").input_ids[0,:].to(model.device)
    model.config._attn_implementation = "eager"
    # output = model(input_ids=tokens.unsqueeze(0), output_hidden_states=True, output_attentions=True)

    graph = full_graph()
    values:dict[str,torch.Tensor] = {}
    
    with nnsight.trace(tokens.unsqueeze(0), output_attentions=True):
        cos, sin = nnsight.model.rotary_emb_local.output.save()
        for node in graph:
            if node.calc is None:
                values[node.name] = extract_weight_from_model(model, node.name, tokens)
            else:
                inp = tuple(values[parent] for parent in node.parents)
                values[node.name] = node.calc(inp)
            assert values[node.name].shape == get_shape(node.shape, len(tokens)), f"Shape mismatch for {node.name}: expected {get_shape(node.shape, len(tokens))}, got {values[node.name].shape}"
            assert values[node.name].dtype == node.dtype, f"Dtype mismatch for {node.name}: expected {node.dtype}, got {values[node.name].dtype}"

            m = re_probe.match(node.name)
            if m:
                layer_idx = int(m.group(1))
                if layer_idx < N_LAYERS:
                    # query_states = nnsight.model.layers[layer_idx].self_attn.q_norm.output.save()
                    # key_states = nnsight.model.layers[layer_idx].self_attn.k_norm.output.save()
                    # _, their_value = apply_rotary_pos_emb(query_states, key_states, cos, sin)
                    their_value = nnsight.model.layers[layer_idx].self_attn.output[1].save().unsqueeze(0)
                    our_value = values[node.name].unsqueeze(0)
                    # if not torch.allclose(hidden_state, resid_value, atol=1e-2, rtol=1e-2):
                    #     raise ValueError(f"Resid mismatch at layer {layer_idx}: model vs calculated")
                    assert their_value.shape == our_value.shape, f"Shape mismatch for k_norm at layer {layer_idx}: expected {our_value.shape}, got {their_value.shape}"
                    if (their_value != our_value).any():
                        position = torch.nonzero(their_value != our_value, as_tuple=False)[0]
                        print(position)
                        print(nnsight)
                        raise ValueError(f"Resid mismatch at layer {layer_idx}:\nmodel   {their_value}\nvs calc {our_value}, position {position}, values {their_value[*position]} vs {our_value[*position]}\nLayer {layer_idx}")

            # m = re_attn.match(node.name)
            # if m:
            #     layer_idx = int(m.group(1))
            #     if layer_idx < N_LAYERS: 
            #         output_attn = output.attentions[layer_idx][0].unsqueeze(0)
            #         our_attn = values[f"attn_weights{layer_idx}"]
            #         assert output_attn.shape == our_attn.shape, f"Shape mismatch for attention weights at layer {layer_idx}: expected {our_attn.shape}, got {output_attn.shape}"
            #         if (output_attn != our_attn).any():
            #             position = torch.nonzero(output_attn != our_attn, as_tuple=False)[0]
            #             print(position)
            #             raise ValueError(f"Attention weights mismatch at layer {layer_idx}:\nmodel   {output_attn}\nvs calc {our_attn}, position {position}, values {output_attn[*position]} vs {our_attn[*position]}")
            
if __name__ == "__main__":
    doc = "In a distant future, humanity has spread across the stars, colonizing countless planets and establishing a vast interstellar civilization. Amidst this backdrop of technological marvels and cosmic wonders, a young explorer named Aria embarks on a journey that will change her life forever. Aria, driven by an insatiable curiosity and a desire to uncover the mysteries of the universe, sets out aboard her sleek starship, the Celestial Voyager. Her mission: to chart unexplored regions of space and document the wonders she encounters along the way."
    naive_calc(doc)