"""Exact document index.  A query is a set of row vectors V with weights w and
S(q, d) = sum_i w_i max_j <V_i, D_dj>; a single-vector retriever is the case of one row per side."""
import torch


class DocIndex:
    def __init__(self, doc_ids, vectors, owners=None, device='cpu', block_tokens=400_000):
        """`vectors`: one [n_i, dim] tensor per passage; `owners`: the document of each passage (MaxP)."""
        self.doc_ids = list(doc_ids)
        self.position = {d: i for i, d in enumerate(self.doc_ids)}
        self.owners = list(range(len(vectors))) if owners is None else list(owners)
        assert self.owners == sorted(self.owners) and len(set(self.owners)) == len(self.doc_ids)
        self.device, self.block_tokens = device, block_tokens
        self.lengths = torch.tensor([len(v) for v in vectors])
        self.offsets = torch.cat([torch.zeros(1, dtype=torch.long), self.lengths.cumsum(0)])
        dtype = torch.float16 if str(device).startswith('cuda') else torch.float32
        self.tokens = torch.cat([torch.as_tensor(v) for v in vectors]).to(device=device, dtype=dtype)
        owner = torch.tensor(self.owners)
        self.first_passage = torch.searchsorted(owner, torch.arange(len(self.doc_ids) + 1))
        self.single = bool((self.lengths == 1).all()) and len(vectors) == len(self.doc_ids)

    def __len__(self):
        return len(self.doc_ids)

    def _passages_of(self, docs):
        starts, counts = self.first_passage[docs], self.first_passage[docs + 1] - self.first_passage[docs]
        return _ranges(starts, counts), torch.repeat_interleave(torch.arange(len(docs)), counts)

    def match(self, V, docs=None):
        """[rows, docs] matrix max_j <V_i, D_dj>.  `docs`: CPU LongTensor of document positions, None = all.
        Differentiable in V."""
        docs = torch.arange(len(self)) if docs is None else docs.cpu()
        if self.single:
            return V @ self.tokens[docs.to(self.device)].to(V).T
        passages, group = self._passages_of(docs)
        lengths, blocks, start = self.lengths[passages], [], 0
        ends = lengths.cumsum(0)
        while start < len(passages):            # blocks of at most `block_tokens` document tokens
            used = int(ends[start - 1]) if start else 0
            stop = max(start + 1, int(torch.searchsorted(ends, used + self.block_tokens, right=True)))
            part = passages[start:stop]
            rows = _ranges(self.offsets[part], self.lengths[part])
            segment = torch.repeat_interleave(torch.arange(stop - start), self.lengths[part]).to(V.device)
            sims = V @ self.tokens[rows.to(self.device)].to(V).T
            blocks.append(V.new_full((len(V), stop - start), -torch.inf).scatter_reduce(
                1, segment.expand(len(V), -1), sims, reduce='amax', include_self=False))
            start = stop
        scores = torch.cat(blocks, 1)
        if len(passages) == len(docs):
            return scores
        return V.new_full((len(V), len(docs)), -torch.inf).scatter_reduce(
            1, group.to(V.device).expand(len(V), -1), scores, reduce='amax', include_self=True)

    def score(self, V, w=None, docs=None):
        m = self.match(V, docs)
        return m.sum(0) if w is None else w @ m

    @torch.no_grad()
    def search(self, V, w=None, block=20_000):
        """Scores of every document."""
        return torch.cat([self.score(V, w, torch.arange(a, min(a + block, len(self))))
                          for a in range(0, len(self), block)])


def _ranges(starts, counts):
    """Concatenation of the ranges [start, start + count)."""
    total, shift = int(counts.sum()), counts.cumsum(0) - counts
    return torch.arange(total) + torch.repeat_interleave(starts - shift, counts)


def top_documents(scores, k):
    return scores.topk(min(k, len(scores))).indices
