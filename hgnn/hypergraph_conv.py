import torch
import torch.nn.functional as F
from torch import nn

try:
    from torch import Tensor
    from torch.nn import Parameter
    from torch_scatter import scatter_add
    from torch_geometric.nn.conv import MessagePassing
    from torch_geometric.nn.dense.linear import Linear
    from torch_geometric.nn.inits import glorot, zeros
    from torch_geometric.utils import softmax
    _PYG_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - only hit when legacy deps are absent.
    Tensor = torch.Tensor
    Parameter = nn.Parameter
    MessagePassing = nn.Module
    Linear = None
    scatter_add = None
    glorot = None
    zeros = None
    softmax = None
    _PYG_IMPORT_ERROR = exc


MIN_INCIDENCE = 1e-3


def discourse_incidence(H0, sentence_ids, node_id_map, window, weight):
    """Scheme 5 (--hg_discourse_edges) core: inject same-/adjacent-sentence edges.

    Pure-tensor helper (no model deps) so it is unit-testable in isolation.

    Reads each merged node's sentence-id set from ``sentence_ids`` (indexed by
    event mention) via ``node_id_map`` (event mention -> merged node id). For any
    node pair (u, v) with sentences within ``window`` of each other, add v to u's
    anchor column and u to v's anchor column (symmetric member edges,
    H[member_row, anchor_col] = weight), establishing the anchor self-loop when
    the column is still empty. Only originally-zero positions are written, so
    existing PES/injected edges are never overwritten.

    Args:
        H0 (torch.Tensor): Dense incidence [N, N].
        sentence_ids (Sequence[int]): Per-event-mention sentence numbers.
        node_id_map (torch.Tensor): Event-mention -> merged node id [E].
        window (int): Max sentence-id distance (0 = same sentence only).
        weight (float): Incidence value written for each discourse edge.

    Returns:
        (H_aug, added): augmented incidence and count of new off-diagonal entries.
    """
    H_aug = H0.clone()
    num_nodes = int(H0.size(0))
    if num_nodes == 0 or not sentence_ids:
        return H_aug, 0.0
    node_id_map = node_id_map.long()
    node_sents = [set() for _ in range(num_nodes)]
    max_events = min(len(sentence_ids), int(node_id_map.numel()))
    for event_idx in range(max_events):
        node_idx = int(node_id_map[event_idx].item())
        if 0 <= node_idx < num_nodes:
            try:
                node_sents[node_idx].add(int(sentence_ids[event_idx]))
            except (TypeError, ValueError):
                continue
    window = int(window)
    weight = float(weight)
    added = 0
    for u in range(num_nodes):
        su = node_sents[u]
        if not su:
            continue
        for v in range(u + 1, num_nodes):
            sv = node_sents[v]
            if not sv:
                continue
            if not any(abs(a - b) <= window for a in su for b in sv):
                continue
            if H_aug[u, u] <= MIN_INCIDENCE:
                H_aug[u, u] = 1.0
            if H_aug[v, v] <= MIN_INCIDENCE:
                H_aug[v, v] = 1.0
            if H_aug[v, u] <= MIN_INCIDENCE:
                H_aug[v, u] = weight
                added += 1
            if H_aug[u, v] <= MIN_INCIDENCE:
                H_aug[u, v] = weight
                added += 1
    return H_aug, float(added)


def llm_causal_incidence(H0, pairs, chains, node_id_map, weight, chain_hyperedge=False):
    """--hg_llm_causal_edges core: inject LLM-proposed causal edges into H0.

    Pure-tensor helper (no model deps) so it is unit-testable in isolation.

    When ``chain_hyperedge`` is True (--hg_llm_causal_hyperedge), each LLM causal
    chain is injected as ONE genuine multi-member hyperedge: a single anchor
    column (the lowest mapped node id in the chain) receives every other chain
    member. This is the higher-order hypergraph form (one size-k hyperedge per
    chain) as opposed to the default pairwise clique expansion (which produces k
    redundant identical hyperedges, one anchored at each member). ``pairs`` are
    always written pairwise (a 2-member relation has no higher-order structure).

    ``pairs`` is a list of ``[i, j, conf]`` (i/j are event-mention ids; conf is
    ignored -- every accepted edge gets the same ``weight``). ``chains`` is a
    list of mention-id groups; each chain is expanded to all unordered
    within-chain mention pairs. Every mention id is mapped to its merged node via
    ``node_id_map`` (event-mention -> merged node id). For each resulting node
    pair (u, v) with u != v, add v to u's anchor column and u to v's anchor
    column (symmetric member edges, H[member_row, anchor_col] = weight),
    establishing the anchor self-loop when the column is still empty. Only
    originally-zero positions are written, so existing PES / previously-injected
    edges are never overwritten. Out-of-range / non-integer mention ids and
    self-pairs are skipped.

    Args:
        H0 (torch.Tensor): Dense incidence [N, N].
        pairs (Sequence): LLM causal pairs, each ``[i, j, ...]``.
        chains (Sequence): LLM causal chains, each a list of mention ids.
        node_id_map (torch.Tensor): Event-mention -> merged node id [E].
        weight (float): Incidence value written for each injected member edge.

    Returns:
        (H_aug, added): augmented incidence and count of new off-diagonal entries.
    """
    H_aug = H0.clone()
    num_nodes = int(H0.size(0))
    if num_nodes == 0:
        return H_aug, 0.0
    node_id_map = node_id_map.long()
    n_events = int(node_id_map.numel())
    weight = float(weight)

    def to_node(mention_id):
        try:
            mention_id = int(mention_id)
        except (TypeError, ValueError):
            return -1
        if mention_id < 0 or mention_id >= n_events:
            return -1
        node_idx = int(node_id_map[mention_id].item())
        if 0 <= node_idx < num_nodes:
            return node_idx
        return -1

    node_pairs = set()

    def add_pair(a, b):
        u = to_node(a)
        v = to_node(b)
        if u < 0 or v < 0 or u == v:
            return
        node_pairs.add((u, v) if u < v else (v, u))

    for item in pairs or []:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        add_pair(item[0], item[1])

    if not chain_hyperedge:
        for chain in chains or []:
            if not isinstance(chain, (list, tuple)):
                continue
            members = list(chain)
            for p in range(len(members)):
                for q in range(p + 1, len(members)):
                    add_pair(members[p], members[q])

    added = 0
    for u, v in node_pairs:
        if H_aug[u, u] <= MIN_INCIDENCE:
            H_aug[u, u] = 1.0
        if H_aug[v, v] <= MIN_INCIDENCE:
            H_aug[v, v] = 1.0
        if H_aug[v, u] <= MIN_INCIDENCE:
            H_aug[v, u] = weight
            added += 1
        if H_aug[u, v] <= MIN_INCIDENCE:
            H_aug[u, v] = weight
            added += 1

    # --hg_llm_causal_hyperedge: each chain becomes ONE multi-member hyperedge
    # anchored at its lowest node id (single column carries all chain members),
    # instead of the pairwise clique above. Only zero positions are written.
    if chain_hyperedge:
        for chain in chains or []:
            if not isinstance(chain, (list, tuple)):
                continue
            valid = []
            for m in chain:
                nd = to_node(m)
                if nd >= 0 and nd not in valid:
                    valid.append(nd)
            if len(valid) < 2:
                continue
            anchor = min(valid)
            if H_aug[anchor, anchor] <= MIN_INCIDENCE:
                H_aug[anchor, anchor] = 1.0
            for nd in valid:
                if nd == anchor:
                    continue
                if H_aug[nd, anchor] <= MIN_INCIDENCE:
                    H_aug[nd, anchor] = weight
                    added += 1
    return H_aug, float(added)


def hyperedge_quality(incidence, pair_prob_matrix):
    """Scheme 6 (--hg_hyperedge_quality) core: per-hyperedge PES-confidence weight.

    Pure-tensor helper (no model deps) so it is unit-testable in isolation.

    quality[a] = mean of ``pair_prob_matrix[member, a]`` over the non-diagonal
    members of column a (``incidence[member, a] != 0``). Empty / self-only columns
    get 1.0 (neutral). Clamped to [0.1, 1.0] so a low-confidence hyperedge is
    down-weighted but never zeroed (a zero W entry would drop the hyperedge from
    propagation). Uses the incidence as given (i.e. the post-HSL non-zero pattern
    when called on H_hat).

    Args:
        incidence (torch.Tensor): Dense incidence [N, E].
        pair_prob_matrix (torch.Tensor): PES pair probabilities aligned with
            (member_row, anchor_col) [N, E].

    Returns:
        torch.Tensor: Per-hyperedge weights [E], in [0.1, 1.0].
    """
    num_nodes = int(incidence.size(0))
    num_edges = int(incidence.size(1))
    ppm = pair_prob_matrix.to(device=incidence.device, dtype=incidence.dtype)
    active = incidence > MIN_INCIDENCE
    if num_nodes == num_edges:
        eye = torch.eye(num_nodes, dtype=torch.bool, device=incidence.device)
        member_mask = active & (~eye)
    else:
        member_mask = active
    member_prob = torch.where(member_mask, ppm, torch.zeros_like(ppm))
    member_count = member_mask.sum(dim=0).to(dtype=incidence.dtype)
    prob_sum = member_prob.sum(dim=0)
    quality = torch.ones_like(prob_sum)
    has_member = member_count > 0
    quality = torch.where(has_member, prob_sum / member_count.clamp_min(1.0), quality)
    return quality.clamp(0.1, 1.0)


class LegacyHypergraphConv(MessagePassing):
    """Original NCHM/PyG-style sparse hypergraph convolution.

    This is the org implementation path:

        X' = D^{-1} H W B^{-1} H^T X Theta

    It intentionally depends on torch_geometric + torch_scatter and should only
    be used for the original NCHM baseline. HSL/support modes need the dense
    weighted ``HypergraphConv`` below because they pass learned incidence
    weights from H_hat/M_e/M_v/delta_H.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        use_attention=False,
        heads=1,
        concat=True,
        negative_slope=0.2,
        dropout=0,
        bias=True,
        **kwargs,
    ):
        if _PYG_IMPORT_ERROR is not None:
            raise ImportError(
                "LegacyHypergraphConv requires torch_geometric and torch_scatter. "
                "Install the original NCHM graph dependencies or run an HSL/dense mode."
            ) from _PYG_IMPORT_ERROR

        kwargs.setdefault("aggr", "add")
        super().__init__(flow="source_to_target", node_dim=0, **kwargs)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_attention = use_attention

        if self.use_attention:
            self.heads = heads
            self.concat = concat
            self.negative_slope = negative_slope
            self.dropout = dropout
            self.lin = Linear(in_channels, heads * out_channels, bias=False, weight_initializer="glorot")
            self.att = Parameter(torch.Tensor(1, heads, 2 * out_channels))
        else:
            self.heads = 1
            self.concat = True
            self.lin = Linear(in_channels, out_channels, bias=False, weight_initializer="glorot")

        if bias and concat:
            self.bias = Parameter(torch.Tensor(heads * out_channels))
        elif bias and not concat:
            self.bias = Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        self.lin.reset_parameters()
        if self.use_attention:
            glorot(self.att)
        zeros(self.bias)

    def forward(self, x: Tensor, hyperedge_index: Tensor, hyperedge_weight=None, hyperedge_attr=None, **kwargs) -> Tensor:
        del kwargs
        if hyperedge_index.numel() == 0:
            out = self.lin(x)
        else:
            num_nodes, num_edges = x.size(0), 0
            if hyperedge_index.numel() > 0:
                num_edges = int(hyperedge_index[1].max()) + 1

            if hyperedge_weight is None:
                hyperedge_weight = x.new_ones(num_edges)

            x = self.lin(x)

            alpha = None
            if self.use_attention:
                assert hyperedge_attr is not None
                x = x.view(-1, self.heads, self.out_channels)
                hyperedge_attr = self.lin(hyperedge_attr)
                hyperedge_attr = hyperedge_attr.view(-1, self.heads, self.out_channels)
                x_i = x[hyperedge_index[0]]
                x_j = hyperedge_attr[hyperedge_index[1]]
                alpha = (torch.cat([x_i, x_j], dim=-1) * self.att).sum(dim=-1)
                alpha = F.leaky_relu(alpha, self.negative_slope)
                alpha = softmax(alpha, hyperedge_index[0], num_nodes=x.size(0))
                alpha = F.dropout(alpha, p=self.dropout, training=self.training)

            D = scatter_add(hyperedge_weight[hyperedge_index[1]], hyperedge_index[0], dim=0, dim_size=num_nodes)
            D = 1.0 / D
            D[D == float("inf")] = 0

            B = scatter_add(x.new_ones(hyperedge_index.size(1)), hyperedge_index[1], dim=0, dim_size=num_edges)
            B = 1.0 / B
            B[B == float("inf")] = 0

            out = self.propagate(hyperedge_index, x=x, norm=B, alpha=alpha, size=(num_nodes, num_edges))
            out = self.propagate(hyperedge_index.flip([0]), x=out, norm=D, alpha=alpha, size=(num_edges, num_nodes))

            if self.concat is True:
                out = out.view(-1, self.heads * self.out_channels)
            else:
                out = out.mean(dim=1)

        if self.bias is not None:
            out = out + self.bias

        return out

    def message(self, x_j: Tensor, norm_i: Tensor, alpha: Tensor) -> Tensor:
        out = norm_i.view(-1, 1, 1) * x_j.view(-1, self.heads, self.out_channels)

        if alpha is not None:
            out = alpha.view(-1, self.heads, 1) * out

        return out


class HypergraphConv(nn.Module):
    """Pure PyTorch hypergraph convolution matching NCHM paper Eq.(2).

    This layer implements the symmetric non-attention hypergraph convolution
    used by both the NCHM paper and the Feng-2019 HGNN paper:

        X' = D^{-1/2} H W B^{-1} H^T D^{-1/2} X Theta

    where:
    - ``H`` is the node-hyperedge incidence matrix [num_nodes, num_edges]
    - ``W`` is the diagonal hyperedge weight matrix [num_edges]
    - ``D`` is the node degree matrix induced by ``H`` and ``W``
    - ``B`` is the hyperedge degree matrix induced by ``H``

    Args:
        in_channels (int): Input node feature size.
        out_channels (int): Output node feature size.
        use_attention (bool): Kept for API compatibility. Attention is not used.
        heads (int): Kept for API compatibility.
        concat (bool): Kept for API compatibility.
        negative_slope (float): Kept for API compatibility.
        dropout (float): Kept for API compatibility.
        bias (bool): Whether to learn an additive bias.

    Shapes:
        x: [num_nodes, in_channels]
        hyperedge_index: [2, nnz]
        hyperedge_weight: [num_edges] or None
        output: [num_nodes, out_channels]
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        use_attention=False,
        heads=1,
        concat=True,
        negative_slope=0.2,
        dropout=0,
        bias=True,
        edge_interaction=False,
        sheaf=False,
        sheaf_hidden=64,
        heterophily=False,
        **kwargs,
    ):
        super().__init__()
        del heads, concat, negative_slope, dropout, kwargs
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_attention = use_attention
        self.lin = nn.Linear(in_channels, out_channels, bias=False)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter("bias", None)

        # --- Scheme 2: --hg_edge_interaction. Learnable residual gate over one
        # hyperedge line-graph message-passing step. Init 0 => initial behavior
        # is exactly the original propagation. Params only exist when enabled so
        # the state_dict is unchanged when the switch is off.
        self.edge_interaction = bool(edge_interaction)
        if self.edge_interaction:
            self.edge_interaction_alpha = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("edge_interaction_alpha", None)

        # --- Scheme 3: --hg_sheaf. Diagonal (per-dim) restriction maps for the
        # up (node->edge) and down (edge->node) legs, predicted per node by a
        # small MLP. Last layer zero-init => sigmoid(0)*2 == 1 => identity at
        # init (initial behavior == original propagation).
        self.sheaf = bool(sheaf)
        if self.sheaf:
            self.sheaf_mlp = nn.Sequential(
                nn.Linear(in_channels, sheaf_hidden),
                nn.ReLU(),
                nn.Linear(sheaf_hidden, 2 * out_channels),
            )
        else:
            self.sheaf_mlp = None

        # --- Scheme 4: --hg_heterophily. High-pass channel X_high = (Theta x) -
        # X_smoothed added with learnable scalar beta, init 0 => identity at init.
        self.heterophily = bool(heterophily)
        if self.heterophily:
            self.heterophily_beta = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("heterophily_beta", None)

        self.reset_parameters()

    def reset_parameters(self):
        """Reset learnable parameters."""
        nn.init.xavier_uniform_(self.lin.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
        # Scheme 3 (--hg_sheaf): zero-init the MLP output layer so restriction
        # logits are 0 at init => sigmoid(0)*2 == 1 => restriction maps are the
        # identity and propagation is byte-for-byte the original path at init.
        if getattr(self, "sheaf_mlp", None) is not None:
            last = self.sheaf_mlp[-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, x, hyperedge_index, hyperedge_weight=None, hyperedge_attr=None, incidence_weight=None):
        """Apply hypergraph convolution with the original NCHM propagation rule.

        Args:
            x (torch.Tensor): Node feature matrix [N, F_in].
            hyperedge_index (torch.Tensor): Sparse incidence indices [2, nnz].
            hyperedge_weight (torch.Tensor or None): Hyperedge weights [M].
            hyperedge_attr (torch.Tensor or None): Unused, kept for API compatibility.
            incidence_weight (torch.Tensor or None): Optional sparse incidence
                values aligned with ``hyperedge_index`` [nnz]. When omitted, all
                incidences are treated as binary 1.

        Returns:
            torch.Tensor: Updated node features [N, F_out].
        """
        del hyperedge_attr
        if self.use_attention:
            raise NotImplementedError(
                "Attention mode is intentionally disabled in this project. "
                "This layer implements the original non-attention NCHM formula."
            )

        out = self.lin(x)
        if hyperedge_index.numel() == 0:
            if self.bias is not None:
                out = out + self.bias
            return out

        node_ids = hyperedge_index[0].long()
        edge_ids = hyperedge_index[1].long()
        num_nodes = out.size(0)
        num_edges = int(edge_ids.max().item()) + 1

        if hyperedge_weight is None:
            hyperedge_weight = out.new_ones(num_edges)
        else:
            hyperedge_weight = hyperedge_weight.to(device=out.device, dtype=out.dtype)
            if hyperedge_weight.numel() < num_edges:
                padding = out.new_ones(num_edges - hyperedge_weight.numel())
                hyperedge_weight = torch.cat((hyperedge_weight, padding), dim=0)
            elif hyperedge_weight.numel() > num_edges:
                hyperedge_weight = hyperedge_weight[:num_edges]
        if incidence_weight is None:
            incidence_weight = out.new_ones(node_ids.size(0))
        else:
            incidence_weight = incidence_weight.to(device=out.device, dtype=out.dtype)

        incidence = out.new_zeros((num_nodes, num_edges))
        incidence[node_ids, edge_ids] = incidence_weight

        # B^{-1}: reciprocal hyperedge cardinality.
        edge_degree = incidence.sum(dim=0)
        edge_degree_inv = torch.zeros_like(edge_degree)
        valid_edge = edge_degree > MIN_INCIDENCE
        edge_degree_inv[valid_edge] = 1.0 / edge_degree[valid_edge]

        # D^{-1/2}: reciprocal sqrt weighted node degree, applied symmetrically
        # on both sides per NCHM Eq.(2) and Feng-2019 HGNN.
        node_degree = incidence.matmul(hyperedge_weight)
        node_degree_inv_sqrt = torch.zeros_like(node_degree)
        valid_node = node_degree > MIN_INCIDENCE
        node_degree_inv_sqrt[valid_node] = torch.rsqrt(node_degree[valid_node])

        # Scheme 4 (--hg_heterophily): keep the pre-smoothing Theta x (after Θ,
        # before propagation) so the high-pass channel can subtract the smoothed
        # signal in the same feature space.
        theta_x = out if self.heterophily else None

        smoothed = node_degree_inv_sqrt.unsqueeze(-1) * out

        # Scheme 3 (--hg_sheaf): predict per-node up/down diagonal restriction
        # vectors from the ORIGINAL node features and scale the up (node->edge)
        # leg. sigmoid(.)*2 in (0, 2), == 1 at init.
        sheaf_up = None
        sheaf_down = None
        if self.sheaf:
            sheaf_logits = self.sheaf_mlp(x)
            sheaf_up = 2.0 * torch.sigmoid(sheaf_logits[:, : self.out_channels])
            sheaf_down = 2.0 * torch.sigmoid(sheaf_logits[:, self.out_channels:])
            node_up = sheaf_up * smoothed
        else:
            node_up = smoothed

        edge_messages = incidence.transpose(0, 1).matmul(node_up)
        edge_messages = edge_degree_inv.unsqueeze(-1) * edge_messages
        edge_messages = hyperedge_weight.unsqueeze(-1) * edge_messages

        # Scheme 2 (--hg_edge_interaction): one line-graph message-passing step
        # over edges sharing nodes, residually mixed by a learnable scalar gate
        # initialized 0 (init => edge_messages unchanged).
        if self.edge_interaction:
            edge_adj = incidence.transpose(0, 1).matmul(incidence)  # [E, E], shared-node weighted
            edge_deg = edge_adj.sum(dim=1, keepdim=True).clamp_min(MIN_INCIDENCE)
            edge_adj_norm = edge_adj / edge_deg
            edge_interacted = edge_adj_norm.matmul(edge_messages)
            edge_messages = edge_messages + self.edge_interaction_alpha * (edge_interacted - edge_messages)

        node_agg = incidence.matmul(edge_messages)
        # Scheme 3: apply the (asymmetric) down restriction on the edge->node leg.
        if self.sheaf:
            node_agg = sheaf_down * node_agg
        out = node_degree_inv_sqrt.unsqueeze(-1) * node_agg

        # Scheme 4: output = X_low + beta * (Theta x - X_low), beta init 0.
        if self.heterophily:
            out = out + self.heterophily_beta * (theta_x - out)

        if self.bias is not None:
            out = out + self.bias
        return out
