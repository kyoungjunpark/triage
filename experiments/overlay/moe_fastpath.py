"""moe_fastpath.py: a faster forward for Qwen3-Omni's sparse-MoE block with bitwise the same output.

HF's block (transformers 4.57) loops over the experts a batch of tokens hits and syncs the host about
twice per expert (`nonzero`, `torch.where`, the ModuleList index). Qwen 30B work is bound by that
loop, not by the GPU. This forward runs the same kernels on the same operands in the same order, so
the output is identical bit for bit; it only removes the syncs and the module-call overhead.

  one token (batch-1 decoding): the selected experts' weights are gathered on the GPU and the three
      projections run as F.linear on the (1, D) input, accumulated with index_add_ in ascending
      expert order, as HF does. No host sync.
  many tokens (prefill): the (slot, token) pairs are stably sorted by expert on the GPU, so each
      expert gets its rows in HF's torch.where order (slot-major). One host sync reads the counts.

install(model) stacks each block's expert weights into one tensor per projection; the experts'
nn.Linear weights become views of it, so no memory is added and HF's own forward still works.
check(model) runs both forwards on the same hidden states and raises on any difference."""
import torch
import torch.nn.functional as F


def _blocks(model):
    return [m for m in model.modules() if type(m).__name__ == 'Qwen3OmniMoeThinkerTextSparseMoeBlock']


def _stack(block):
    for name in ('gate_proj', 'up_proj', 'down_proj'):
        lins = [getattr(ex, name) for ex in block.experts]
        st = torch.stack([l.weight.data for l in lins], 0)          # (E, out, in)
        for i, l in enumerate(lins):
            l.weight.data = st[i]                                    # a view: the old storage is freed
        setattr(block, '_rb_' + name, st)
    block._rb_zero = torch.zeros(1, dtype=torch.long, device=block._rb_gate_proj.device)
    block._rb_act = block.experts[0].act_fn


def fast_forward(self, hidden_states):
    B, S, D = hidden_states.shape
    hs = hidden_states.view(-1, D)
    router_logits = self.gate(hs)
    rw = F.softmax(router_logits, dim=1, dtype=torch.float)
    rw, sel = torch.topk(rw, self.top_k, dim=-1)
    if self.norm_topk_prob:
        rw /= rw.sum(dim=-1, keepdim=True)
    rw = rw.to(hs.dtype)
    T = hs.shape[0]
    final = torch.zeros((T, D), dtype=hs.dtype, device=hs.device)
    G, U, W, act = self._rb_gate_proj, self._rb_up_proj, self._rb_down_proj, self._rb_act
    if T == 1:
        order = torch.argsort(sel[0])                    # HF visits hit experts in ascending id order
        es = sel[0].index_select(0, order)
        gw, uw, dw = G.index_select(0, es), U.index_select(0, es), W.index_select(0, es)
        ws = rw[0].index_select(0, order)
        for k in range(self.top_k):
            y = F.linear(act(F.linear(hs, gw[k])) * F.linear(hs, uw[k]), dw[k])
            final.index_add_(0, self._rb_zero, y * ws[k:k + 1].view(1, 1))
    else:
        flat = sel.t().reshape(-1)                       # (slot, token) pairs, slot-major: k * T + t
        perm = torch.argsort(flat, stable=True)          # grouped by expert, slot-major within each
        counts = torch.bincount(flat, minlength=G.shape[0]).tolist()   # the one host sync
        t_all, k_all = perm % T, perm // T
        off = 0
        for e, c in enumerate(counts):
            if not c:
                continue
            t, kk = t_all[off:off + c], k_all[off:off + c]
            off += c
            cur = hs[t]
            y = F.linear(act(F.linear(cur, G[e])) * F.linear(cur, U[e]), W[e])
            final.index_add_(0, t, y * rw[t, kk, None])
    return final.reshape(B, S, D), router_logits


_ORIG = {}


def install(model):
    bl = _blocks(model)
    if not bl:
        return 0
    cls = type(bl[0])
    for b in bl:
        if not hasattr(b, '_rb_gate_proj'):
            _stack(b)
    torch.cuda.empty_cache()
    _ORIG.setdefault(cls, cls.forward)
    cls.forward = fast_forward
    return len(bl)


def uninstall(model):
    bl = _blocks(model)
    if bl and type(bl[0]) in _ORIG:
        type(bl[0]).forward = _ORIG[type(bl[0])]


@torch.no_grad()
def check(model, sizes=(1, 2, 37, 400), seed=0, layers=(0, 23, 47)):
    """Both forwards on the same random hidden states (scaled like real ones) at several token counts;
    returns the number of comparisons, raises on the first difference."""
    bl = _blocks(model)
    cls = type(bl[0]); orig = _ORIG.get(cls, cls.forward)
    g = torch.Generator(device=bl[0]._rb_gate_proj.device).manual_seed(seed)
    n = 0
    for li in layers:
        b = bl[li]
        D = b.gate.in_features
        for T in sizes:
            x = (torch.randn(1, T, D, generator=g, device=b._rb_gate_proj.device) * 0.5).to(b._rb_gate_proj.dtype)
            y0, r0 = orig(b, x)
            y1, r1 = fast_forward(b, x)
            if not (torch.equal(y0, y1) and torch.equal(r0, r1)):
                d = (y0.float() - y1.float()).abs().max().item()
                raise RuntimeError(f'[moe_fastpath] layer {li} T={T}: outputs differ (max |d| {d:.3g})')
            n += 1
    return n
