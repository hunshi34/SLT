import torch
import torch.nn as nn
import torch.nn.functional as F


class RoutedLMHead(nn.Module):
    """LM head whose effective weight depends on the per-position compression rate k.

    Instead of materialising one ``[vocab, hidden]`` matrix per expert, we exploit the
    fact that a LoRA delta is additive and low rank::

        logits_i = W h_i + (alpha / r) * B_{k_i} A_{k_i} h_i

    so the shared base projection is a single matmul over every position and each expert
    only contributes a rank-``r`` correction on the positions routed to it.

    ``k = 1`` deliberately carries no expert: it is the bare head, i.e. the fallback to
    explicit CoT. Only ``expert_ks`` (default ``(2, 3)``) own parameters.

    The base weight is registered as a buffer and never receives gradient - the paper
    keeps the vocabulary frozen throughout, and on a tied model this tensor is shared
    with ``embed_tokens``.
    """

    def __init__(self, base_weight: torch.Tensor, expert_ks=(2, 3), r: int = 64, alpha: int = 128):
        super().__init__()
        vocab, hidden = base_weight.shape
        self.vocab, self.hidden = vocab, hidden
        self.expert_ks = tuple(int(k) for k in expert_ks)
        self.r = r
        self.scaling = alpha / r
        # shared, frozen
        self.register_buffer("weight", base_weight.detach(), persistent=False)
        # one rank-r expert per compression rate we want to specialise
        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        for k in self.expert_ks:
            A = nn.Parameter(torch.empty(r, hidden, dtype=base_weight.dtype))
            B = nn.Parameter(torch.zeros(vocab, r, dtype=base_weight.dtype))
            nn.init.kaiming_uniform_(A, a=5 ** 0.5)
            self.lora_A[str(k)] = A
            self.lora_B[str(k)] = B

    def forward(self, x: torch.Tensor, k: torch.Tensor = None) -> torch.Tensor:
        """x: [..., hidden]; k: [...] integer compression rate per position (or None for bare head)."""
        flat = x.reshape(-1, self.hidden)
        logits = F.linear(flat, self.weight)
        if k is not None:
            kf = k.reshape(-1)
            for ek in self.expert_ks:
                idx = (kf == ek).nonzero(as_tuple=True)[0]
                if idx.numel() == 0:
                    continue
                xe = flat.index_select(0, idx)
                delta = F.linear(F.linear(xe, self.lora_A[str(ek)]), self.lora_B[str(ek)])
                logits.index_add_(0, idx, delta * self.scaling)
        return logits.view(*x.shape[:-1], self.vocab)
