from dataclasses import dataclass
import re
from typing import Callable, Literal, Self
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

@dataclass
class Node:
    name: str
    parents: tuple[str, ...]
    shape: tuple[str, ...]
    calc: Callable[[tuple[torch.Tensor, ...]], torch.Tensor] | None   # none for global inputs
    full_calc: bool = False
    dtype: torch.dtype = torch.bfloat16
    require_full: bool = False
    require_partial: bool = False
    output_name: str | None = None

    @property
    def has_n_tokens_dim(self) -> bool:
        return "n_tokens" in self.shape

    def spinoff(self) -> "Node":
        dims = tuple(i for i, s in enumerate(self.shape) if s == "n_tokens")
        assert len(dims) > 0
        return Node(
            name=f"{self.name}.partial",
            parents=(self.name, "required_token_indices"),
            shape=tuple(s if s != "n_tokens" else "n_tokens_partial" for s in self.shape),
            calc=lambda inp: spinoff(inp[0], inp[1], dims),
            dtype=self.dtype,
        )

    def partial(self, partial_parents: list[str]) -> "Node":
        assert not self.full_calc
        return Node(
            name=f"{self.name}.partial",
            parents=tuple(f"{p}.partial" if p in partial_parents else p for p in self.parents),
            shape=tuple(s if s != "n_tokens" else "n_tokens_partial" for s in self.shape),
            calc=self.calc,
            dtype=self.dtype,
        )
    
def spinoff(tensor: torch.Tensor, token_indices: torch.Tensor, dims: tuple[int, ...]) -> torch.Tensor:
    for dim in dims:
        tensor = tensor.index_select(dim, token_indices)
    return tensor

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

        Node(name="tokens", parents=(), calc=None, shape=("n_tokens",), dtype=torch.int64, full_calc=True),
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

def extract_weight_from_model(gemma: Gemma3ForCausalLM, name: str, tokens: torch.Tensor, required_token_indices: torch.Tensor|None) -> torch.Tensor:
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
            case "required_token_indices":
                assert required_token_indices is not None
                return required_token_indices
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

def get_shape(shape_names: tuple[str, ...], n_tokens: int, n_required_tokens: int) -> tuple[int, ...]:
    shape_map = {
        "vocab_size": VOCAB_SIZE,
        "n_tokens": n_tokens,
        "n_tokens_partial": n_required_tokens,
        "d_model": D_MODEL,
        "d_head": D_HEAD,
        "n_kv": N_KV,
        "n_heads_per_kv": N_HEADS_PER_KV,
        "intermediate_size": INTERMEDIATE_SIZE,
    }
    return tuple(shape_map[name] for name in shape_names)

def required_graph(require_full: bool, required_nodes: list[str], require_exact: bool) -> list[Node]:
    """
    
    This will take some explaining. We have a selection of nodes which we want to retrieve, and it's assumed (if require_full is False) that we only need those nodes sampled at certain token positions.

    However, we can't calculate the entire graph partially. Some nodes in the attention mechanism (those with full_calc=True) exchange information between tokens, so they must be calculated fully (and by implication, their ancestors too).

    We want to make sure however that if we calculate a node fully, and the node is a required output, that we still output the partial version of that node (i.e., sampled at the required token positions).

    On a per-node basis there are four possibilities:

    "none" - node is not calculated at all (e.g. it's downstream of all the things we need)
    "full" - node is calculated fully, and any child nodes require the full version
    "spinoff" - node is calculated fully, but we also output a partial version (and either output it directly and/or pass it to child nodes in "partial" mode)
    "partial" - node is calculated partially. This can only be done if the node does not have full_calc=True, and in particular it requires that all information stays in per-token "swimlanes". This means the same calculator can be used but with inputs and outputs sampled at the required token positions.
    
    "partial" mode is disabled if require_exact is True. This is because it will cause different kernels to be executed (the matrices are different sizes) which can lead to small numerical differences. Thus, if `require_exact` is True, you will get a trunk of fully computed nodes, and any required nodes will be spinoffs from that.

    As an added complication, some nodes don't have per-token information (basically, the weights). These are always calculated fully, if they're needed at all, because there's nothing to sample.

    Which combinations make sense
    -----------------------------

    full_calc is the nodes with full_calc=True
    weight    is the nodes without has_n_tokens_dim=False
    swimlane  is assumed to be everything else

    Node type | Calculation strategy | Valid?
    ----------+----------------------+-------
    any       | none                 | yes
    swimlane  | partial              | yes (calculator is just given sampled inputs, and produces sampled outputs)
    swimlane  | full                 | yes (calculator is given full inputs, produces full outputs)
    swimlane  | spinoff              | yes
    full_calc | partial              | no (full_calc nodes exchange information between tokens, so can't be calculated partially)
    full_calc | full                 | yes
    full_calc | spinoff              | yes (if you explicitly ask for this node, and require_full is False)
    weight    | partial              | no (weights have no per-token dimension)
    weight    | full                 | yes
    weight    | spinoff              | no (weights have no per-token dimension)

    How the calculation works
    -------------------------

    We traverse the graph in reverse order (from outputs to inputs). It's assumed that when we reach a node, we've correctly flagged whether it needs to be calculated fully and/or partially based on its children and `required_nodes`.

    Once we've determined the calculation strategy for the current node, we then flag its parents as needing to be calculated fully or partially as appropriate.

    Finally we build the output graph in reverse order, appending either:
    - the original node (for "full" calculations)
    - a partial version of the node (for "partial" calculations). This is basically the original node but with ".partial" appended to its name, and its size adjusted accordingly
    - both the original node and a partial "spinoff" version of the node (for "spinoff" calculations). This one is calculated differently - we still do the full calculation, and then afterwards we sample out the required token positions to produce the partial output.
    - (if the calculation strategy is "none" we do nothing)

    Finally we reverse the output list to restore the original order.

    Note that if require_full is True, nothing should end up using the "partial" or "spinoff" strategy, because everything should either be calculated fully or not at all.

    """
    graph = full_graph()

    for node in required_nodes:
        if node not in (n.name for n in graph):
            raise ValueError(f"Required node {node} not in graph")

    results:list[Node] = []

    for node in reversed(graph):
        if node.name in required_nodes:
            if require_full or not node.has_n_tokens_dim:
                node.require_full = True
            else:
                node.require_partial = True

        if node.require_partial and node.full_calc:
            node.require_full = True

        assert not (node.require_partial and not node.has_n_tokens_dim)

        if (node.require_full or require_exact) and node.require_partial:
            assert not require_full
            calc_strategy = "spinoff"
        elif node.require_full and not node.require_partial:
            calc_strategy = "full"
        elif node.require_partial:
            assert not node.full_calc
            assert not node.require_full
            assert not require_full
            assert not require_exact
            calc_strategy = "partial"
        else:
            calc_strategy = "none"

        parent_names = []
        for parent_name in node.parents:
            parent_node = next(n for n in graph if n.name == parent_name)
            if calc_strategy in ("full", "spinoff"):
                parent_node.require_full = True
            elif calc_strategy == "partial":
                if parent_node.has_n_tokens_dim:
                    parent_node.require_partial = True
                    parent_names.append(parent_name)
                else:
                    parent_node.require_full = True
            else:
                assert calc_strategy == "none"

        if calc_strategy == "spinoff":
            assert node.has_n_tokens_dim
            results.append(node.spinoff())
            if node.name in required_nodes:
                results[-1].output_name = node.name
            results.append(node)
        elif calc_strategy == "partial":
            assert node.has_n_tokens_dim
            assert not node.full_calc
            assert not require_exact
            results.append(node.partial(parent_names))
            if node.name in required_nodes:
                results[-1].output_name = node.name
        elif calc_strategy == "full":
            results.append(node)
            if node.name in required_nodes:
                results[-1].output_name = node.name
        else:
            assert calc_strategy == "none"

    if not require_full:
        results.append(Node(
            name="required_token_indices",
            parents=(),
            shape=("n_tokens_partial",),
            calc=None,
            dtype=torch.int64,
        ))

    results.reverse()
    return results

def print_graph(graph: list[Node]):
    for node in graph:
        print(f"Node: {node.name}")
        print(f"  Parents: {node.parents}")
        print(f"  Shape: {node.shape}")
        if node.output_name:
            print(f"  Output as: {node.output_name}")
        print()

@torch.no_grad()
def calc(
    model: Gemma3ForCausalLM,
    tokens: torch.Tensor,
    required_token_indices: torch.Tensor | None,
    required_nodes: list[str],
) -> dict[str, torch.Tensor]:
    if required_token_indices is not None:
        assert required_token_indices.dtype == torch.int64   # not bool, please

    graph = required_graph(require_full=required_token_indices is None, required_nodes=required_nodes, require_exact=True)
    # print_graph(graph)
    values:dict[str,torch.Tensor] = {}
    
    for node in graph:
        if node.calc is None:
            values[node.name] = extract_weight_from_model(model, node.name, tokens, required_token_indices)
        else:
            inp = tuple(values[parent] for parent in node.parents)
            values[node.name] = node.calc(inp)
        expected_shape = get_shape(node.shape, len(tokens), len(required_token_indices) if required_token_indices is not None else 0)
        assert values[node.name].shape == expected_shape, f"Shape mismatch for {node.name}: expected {expected_shape}, got {values[node.name].shape}"
        assert values[node.name].dtype == node.dtype, f"Dtype mismatch for {node.name}: expected {node.dtype}, got {values[node.name].dtype}"

    outputs:dict[str,torch.Tensor] = {}
    for node in graph:
        if node.output_name:
            outputs[node.output_name] = values[node.name]
    return outputs

@torch.no_grad()
def naive_calc(document: str):
    re_resid = re.compile(r'resid(\d+)')
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-3-1b-pt")
    model = AutoModelForCausalLM.from_pretrained("google/gemma-3-1b-pt", device_map="auto", dtype="bfloat16")
    assert isinstance(model, Gemma3ForCausalLM)
    tokens = tokenizer(document, return_tensors="pt").input_ids[0,:].to(model.device)
    model.config._attn_implementation = "eager"
    output = model(input_ids=tokens.unsqueeze(0), output_hidden_states=True, output_attentions=True)

    graph = full_graph()
    values:dict[str,torch.Tensor] = {}
    
    for node in graph:
        if node.calc is None:
            values[node.name] = extract_weight_from_model(model, node.name, tokens, None)
        else:
            inp = tuple(values[parent] for parent in node.parents)
            values[node.name] = node.calc(inp)
        assert values[node.name].shape == get_shape(node.shape, len(tokens), len(tokens)), f"Shape mismatch for {node.name}: expected {get_shape(node.shape, len(tokens), len(tokens))}, got {values[node.name].shape}"
        assert values[node.name].dtype == node.dtype, f"Dtype mismatch for {node.name}: expected {node.dtype}, got {values[node.name].dtype}"

        m = re_resid.match(node.name)
        if m:
            layer_idx = int(m.group(1))
            if layer_idx < N_LAYERS:
                print(f"checking layer {layer_idx}")
                # query_states = nnsight.model.layers[layer_idx].self_attn.q_norm.output.save()
                # key_states = nnsight.model.layers[layer_idx].self_attn.k_norm.output.save()
                # _, their_value = apply_rotary_pos_emb(query_states, key_states, cos, sin)
                their_value = output.hidden_states[layer_idx]
                our_value = values[node.name].unsqueeze(0)
                # if not torch.allclose(hidden_state, resid_value, atol=1e-2, rtol=1e-2):
                #     raise ValueError(f"Resid mismatch at layer {layer_idx}: model vs calculated")
                assert their_value.shape == our_value.shape, f"Shape mismatch for k_norm at layer {layer_idx}: expected {our_value.shape}, got {their_value.shape}"
                if layer_idx == 1:
                    print(their_value)
                    print(our_value)
                if (their_value != our_value).any():
                    position = torch.nonzero(their_value != our_value, as_tuple=False)[0]
                    print(position)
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

@torch.no_grad()
def main():            
    doc = "In a distant future, humanity has spread across the stars, colonizing countless planets and establishing a vast interstellar civilization. Amidst this backdrop of technological marvels and cosmic wonders, a young explorer named Aria embarks on a journey that will change her life forever. Aria, driven by an insatiable curiosity and a desire to uncover the mysteries of the universe, sets out aboard her sleek starship, the Celestial Voyager. Her mission: to chart unexplored regions of space and document the wonders she encounters along the way."

    # naive_calc(doc)

    tokenizer = AutoTokenizer.from_pretrained("google/gemma-3-1b-pt")
    model = AutoModelForCausalLM.from_pretrained("google/gemma-3-1b-pt", device_map="auto", dtype="bfloat16")
    setattr(model.config, '_attn_implementation', 'eager')
    assert isinstance(model, Gemma3ForCausalLM)
    tokens = tokenizer(doc, return_tensors="pt").input_ids[0,:].to(model.device)

    required_indices = torch.tensor([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100], dtype=torch.int64, device=model.device)
    # required_indices = torch.arange(len(tokens), dtype=torch.int64, device=model.device)
    layer = 5
    results = calc(
        model=model,
        tokens=tokens,
        required_token_indices=required_indices,
        required_nodes=[f"resid{layer}"],
    )
    their_results = model(input_ids=tokens.unsqueeze(0), output_hidden_states=True)

    their_resid = their_results.hidden_states[layer][0, required_indices, :]
    our_resid = results[f"resid{layer}"]
    assert their_resid.shape == our_resid.shape, f"Shape mismatch for resid: expected {our_resid.shape}, got {their_resid.shape}"
    if (their_resid != our_resid).any():
        position = torch.nonzero(their_resid != our_resid, as_tuple=False)[0]
        print(position)
        raise ValueError(f"Resid mismatch:\nmodel   {their_resid}\nvs calc {our_resid}, position {position}, values {their_resid[*position]} vs {our_resid[*position]}")
    else:
        print(f"Resid {layer} match!")

    # print_graph(required_graph(require_full=False, required_nodes=["gate0"]))

if __name__ == "__main__":
    main()
