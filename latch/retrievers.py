"""Frozen retrievers behind one interface.

`encode` returns the token states and token vectors of a batch; the hooks let it (i) return the states
at a chosen layer, (ii) overwrite input embeddings and (iii) transform the states after a layer, which
is all SlotBridge needs.  No parameter of the retriever is ever updated."""
import json
import re
import string
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .index import DocIndex


class Encoded:
    """states [B, n, D], token vectors [B, n, dim] (unit length), rows [B, n] kept in the representation."""

    def __init__(self, states, vectors, rows, pooled=None):
        self.states, self.vectors, self.rows, self.pooled = states, vectors, rows, pooled

    def view(self, b):
        """Query representation: [1, dim] for a single-vector retriever, else the token vectors."""
        return self.vectors[b][self.rows[b]] if self.pooled is None else self.pooled[b:b + 1]


class Retriever:
    single_vector = False

    def __init__(self, spec, backbone, tokenizer, device):
        self.spec, self.backbone, self.tokenizer, self.device = spec, backbone, tokenizer, device
        for p in backbone.parameters():
            p.requires_grad_(False)
        self.layers = backbone.layers if hasattr(backbone, 'layers') else backbone.encoder.layer
        self.n_layers, self.width = len(self.layers), backbone.config.hidden_size
        self.query_length = spec.query_length
        self._taps, self._captured, self._edits, self._embed_edit, self._memory = set(), {}, {}, None, {}
        for i, layer in enumerate(self.layers):
            layer.register_forward_hook(self._layer_hook(i))
        self.embeddings.register_forward_hook(lambda m, i, out: self._embed_edit(out) if self._embed_edit else None)

    # ---- hooks ----
    @property
    def embeddings(self):
        return self.backbone.get_input_embeddings()

    @property
    def bridge_layers(self):
        return self.n_layers // 3, 2 * self.n_layers // 3

    def _layer_hook(self, i):
        def hook(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            if i in self._taps:
                self._captured[i] = h
            if i not in self._edits:
                return None
            h = self._edits[i](h)
            return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
        return hook

    @contextmanager
    def edited(self, embed=None, layers=None):
        self._embed_edit, self._edits = embed, layers or {}
        try:
            yield self
        finally:
            self._embed_edit, self._edits = None, {}

    def encode_with_layer(self, features, layer):
        """(encoded query, hidden states after `layer`), both without gradient."""
        self._taps, self._captured = {layer}, {}
        try:
            with torch.no_grad():
                encoded = self.encode(features)
            return encoded, self._captured[layer].float()
        finally:
            self._taps, self._captured = set(), {}

    # ---- strings ----
    def candidate_memory(self, candidate):
        """m_{j,k}: the frozen encoder's embedding of the candidate string (mean over its sub-words)."""
        if candidate not in self._memory:
            ids = self.tokenizer.encode(candidate, add_special_tokens=False) or [self.tokenizer.unk_token_id or 0]
            self._memory[candidate] = self.embeddings.weight[torch.tensor(ids, device=self.device)].float().mean(0)
        return self._memory[candidate]

    def offsets(self, text, input_ids):
        """Character offsets in `text` of every input id; None for special, prefix and padding tokens."""
        prefix = self.spec.query_prefix
        enc = self.tokenizer(prefix + text, truncation=True, max_length=len(input_ids), return_offsets_mapping=True)
        out, j = [None] * len(input_ids), 0
        for i, token in enumerate(input_ids):
            if j < len(enc['input_ids']) and token == enc['input_ids'][j]:
                a, b = (x - len(prefix) for x in enc['offset_mapping'][j])
                if b > max(a, 0):
                    out[i] = (max(a, 0), b)
                j += 1
        return out

    # ---- to implement ----
    def tokenize(self, texts):
        raise NotImplementedError

    def encode(self, features):
        raise NotImplementedError

    def encode_passages(self, texts, batch_size):
        raise NotImplementedError

    def passages(self, text):
        return [text]

    def prepare_collection(self, texts):
        pass

    def build_index(self, docs, batch_size=64):
        """`docs`: [(doc id, text)]"""
        ids, texts, owners = [], [], []
        for i, (doc_id, text) in enumerate(docs):
            ids.append(doc_id)
            for p in self.passages(text):
                texts.append(p)
                owners.append(i)
        self.prepare_collection(texts)
        return DocIndex(ids, self.encode_passages(texts, batch_size), owners, self.device)

    def _batches(self, texts, batch_size):
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
        for s in range(0, len(order), batch_size):
            ids = order[s:s + batch_size]
            yield ids, [texts[i] for i in ids]

    def _autocast(self):
        return torch.autocast('cuda', dtype=torch.float16, enabled=str(self.device).startswith('cuda'))


# ---------------------------------------------------------------- single-vector (mE5, E5, MiniLM)
class DenseRetriever(Retriever):
    single_vector = True

    def __init__(self, spec, device):
        from transformers import AutoModel, AutoTokenizer
        load = lambda path: AutoModel.from_pretrained(path, attn_implementation='sdpa').to(device).float().eval()
        super().__init__(spec, load(spec.model), AutoTokenizer.from_pretrained(spec.model), device)
        self.doc_backbone = load(spec.doc_model) if spec.doc_model else self.backbone
        self.dim = self.width
        self.register_center(torch.zeros(self.width))

    def register_center(self, mean_state):
        self.center = mean_state.to(self.device)

    @torch.no_grad()
    def fit_center(self, queries, n=1000, batch_size=64):
        """Mean token state over native queries.  Token vectors (the native-expression targets and the
        token-match statistics) are centred by it; the pooled query vector is not."""
        special, total, count = torch.tensor(self.tokenizer.all_special_ids, device=self.device), 0.0, 0
        for s in range(0, min(n, len(queries)), batch_size):
            f = self.tokenize(queries[s:min(s + batch_size, n)])
            keep = f['attention_mask'].bool() & ~torch.isin(f['input_ids'], special)
            total = total + (self.encode(f).states * keep.unsqueeze(-1)).sum((0, 1))
            count += int(keep.sum())
        self.register_center(total / max(count, 1))

    def tokenize(self, texts):
        enc = self.tokenizer([self.spec.query_prefix + t for t in texts], padding=True, truncation=True,
                             max_length=self.query_length, return_tensors='pt')
        return {k: v.to(self.device) for k, v in enc.items()}

    def encode(self, features):
        states = self.backbone(**features).last_hidden_state.float()
        rows = features['attention_mask'].bool()
        return Encoded(states, F.normalize(states - self.center, dim=-1), rows, _mean_pool(states, rows))

    @torch.no_grad()
    def encode_passages(self, texts, batch_size):
        out = [None] * len(texts)
        for ids, batch in self._batches(texts, batch_size):
            enc = self.tokenizer([self.spec.doc_prefix + t for t in batch], padding=True, truncation=True,
                                 max_length=self.spec.doc_length, return_tensors='pt').to(self.device)
            with self._autocast():
                states = self.doc_backbone(**enc).last_hidden_state
            pooled = _mean_pool(states.float(), enc['attention_mask'].bool()).cpu()
            for r, i in enumerate(ids):
                out[i] = pooled[r:r + 1]
        return out


def _mean_pool(states, rows):
    return F.normalize((states * rows.unsqueeze(-1)).sum(1), dim=-1)


# ---------------------------------------------------------------- ColBERT-X / PLAID-X
class ColbertXRetriever(Retriever):
    """XLM-R (or X-MOD) ColBERT.  Queries are padded with <mask> to the query length and every row is kept;
    punctuation is dropped from documents; long documents are split into windows and scored by MaxP."""

    def __init__(self, spec, device, languages=('en',)):
        from transformers import AutoModel, AutoTokenizer
        path = Path(_local_directory(spec.model))
        native = _colbert_metadata(path)
        tok = AutoTokenizer.from_pretrained(path)
        markers = [native.get('query_token_id', '[unused0]'), native.get('doc_token_id', '[unused1]')]
        missing = [t for t in markers if t not in tok.get_vocab()]
        vocab = json.loads((path / 'config.json').read_text(encoding='utf8')).get('vocab_size', 0)
        if missing and spec.marker == 'placeholder' and vocab >= len(tok) + len(missing):
            tok.add_tokens(missing)     # the checkpoint was trained with them; otherwise the marker is <unk>
        backbone = AutoModel.from_pretrained(path)
        if len(tok) > backbone.get_input_embeddings().num_embeddings:
            backbone.resize_token_embeddings(len(tok))
        super().__init__(spec, backbone.to(device).float().eval(), tok, device)
        weight = _projection(path)
        self.linear = nn.Linear(weight.shape[1], weight.shape[0], bias=False).to(device)
        self.linear.weight.data.copy_(weight)
        self.linear.weight.requires_grad_(False)
        self.dim = weight.shape[0]
        self.query_marker, self.doc_marker = tok.convert_tokens_to_ids(markers)
        self.attend_to_mask = bool(native.get('attend_to_mask_tokens', False))
        skip = {ids[0] for s in string.punctuation for ids in
                (tok.encode(s, add_special_tokens=False), tok.encode(s + ' ', add_special_tokens=False)) if ids}
        self.skip = torch.tensor(sorted(skip) if native.get('mask_punctuation', True) else [], dtype=torch.long,
                                 device=device)
        self.adapters = list(getattr(backbone.config, 'languages', []) or []) if hasattr(
            backbone, 'set_default_language') else []
        self.languages, self.doc_language = tuple(languages), 'en'

    def _tokenize(self, texts, query):
        tok, length = self.tokenizer, self.query_length if query else self.spec.doc_length
        marker = self.query_marker if query else self.doc_marker
        insert = self.spec.marker == 'insert'
        enc = tok(list(texts) if insert else ['. ' + t for t in texts], truncation=True, return_tensors='pt',
                  padding='max_length' if query else 'longest', max_length=length - insert)
        ids, mask = enc['input_ids'], enc['attention_mask']
        if insert:
            column = lambda x, v: torch.cat([x[:, :1], torch.full_like(x[:, :1], v), x[:, 1:]], 1)
            ids, mask = column(ids, marker), column(mask, 1)
        else:
            ids[:, 1] = marker
        out = {'input_ids': ids, 'attention_mask': mask, 'expansion': torch.zeros_like(mask, dtype=torch.bool)}
        if query:
            out['expansion'] = ids == tok.pad_token_id
            ids[out['expansion']] = tok.mask_token_id
            if self.attend_to_mask:
                mask[out['expansion']] = 1
        if self.adapters:
            names = [_dominant_language(t, self.languages) if query else self.doc_language for t in texts]
            out['lang_ids'] = torch.tensor([self._adapter(n) for n in names])
        return {k: v.to(self.device) for k, v in out.items()}

    def _adapter(self, language):
        return next(i for i, name in enumerate(self.adapters) if name.split('_')[0] == language)

    def _forward(self, features):
        inputs = {k: features[k] for k in ('input_ids', 'attention_mask', 'lang_ids') if k in features}
        states = self.backbone(**inputs)[0]
        return states, F.normalize(self.linear(states).float(), dim=-1)

    def tokenize(self, texts):
        return self._tokenize(texts, True)

    def encode(self, features):
        states, vectors = self._forward(features)
        return Encoded(states.float(), vectors, features['attention_mask'].bool() | features['expansion'])

    def passages(self, text):
        length, stride = self.spec.windows
        offsets = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                                 verbose=False)['offset_mapping']
        if len(offsets) <= length:
            return [text]
        out = []
        for a in range(0, len(offsets), stride):
            b = min(a + length, len(offsets))
            out.append(text[offsets[a][0]:offsets[b - 1][1]])
            if b == len(offsets):
                break
        return out

    def prepare_collection(self, texts):
        """X-MOD: one adapter for the collection, by majority over a sample."""
        if self.adapters:
            sample = texts[::max(1, len(texts) // 200)][:200]
            language, votes = Counter(_dominant_language(t, self.languages) for t in sample).most_common(1)[0]
            self.doc_language = language if 2 * votes >= len(sample) else 'en'

    @torch.no_grad()
    def encode_passages(self, texts, batch_size):
        out = [None] * len(texts)
        for ids, batch in self._batches(texts, batch_size):
            f = self._tokenize(batch, False)
            if self.adapters:
                _, vectors = self._forward(f)
            else:
                with self._autocast():
                    _, vectors = self._forward(f)
            keep = f['attention_mask'].bool() & ~torch.isin(f['input_ids'], self.skip)
            for r, i in enumerate(ids):
                out[i] = vectors[r][keep[r]].cpu()
        return out


def _local_directory(model):
    if Path(model).is_dir():
        return model
    from huggingface_hub import snapshot_download
    return snapshot_download(model)


def _colbert_metadata(path):
    """query_maxlen, marker tokens, ... from artifact.metadata (nested in some releases)."""
    found, file = {}, path / 'artifact.metadata'

    def walk(node):
        for k, v in (node.items() if isinstance(node, dict) else enumerate(node)):
            if isinstance(v, (dict, list)):
                walk(v)
            else:
                found[k] = v
    if file.is_file():
        walk(json.loads(file.read_text(encoding='utf8')))
    return found


def _projection(path):
    names = ('linear.weight', 'linear.linear.weight')
    if (path / 'model.safetensors').is_file():
        from safetensors import safe_open
        with safe_open(str(path / 'model.safetensors'), framework='pt') as f:
            return f.get_tensor(next(n for n in names if n in f.keys())).float()
    state = torch.load(path / 'pytorch_model.bin', map_location='cpu', weights_only=True)
    return state[next(n for n in names if n in state)].float()


_SCRIPTS = re.compile(r'(?P<kana>[\u3040-\u30ff\u31f0-\u31ff]+)|(?P<han>[\u3400-\u4dbf\u4e00-\u9fff]+)'
                      r'|(?P<ru>[\u0400-\u04ff]+)|(?P<fa>[\u0600-\u06ff\u0750-\u077f]+)|(?P<en>[A-Za-z\u00c0-\u024f]+)')


def _dominant_language(text, languages):
    """Language with the most material; one Han character or two kana count as one word."""
    runs = [(m.lastgroup, m.group()) for m in _SCRIPTS.finditer(text)]
    kana = sum(len(r) for g, r in runs if g == 'kana')
    han = sum(len(r) for g, r in runs if g == 'han')
    japanese = kana / max(kana + han, 1) >= 0.1 or ('ja' in languages and 'zh' not in languages)
    units = Counter()
    for g, r in runs:
        if g == 'han':
            units['ja' if japanese else 'zh'] += len(r)
        elif g == 'kana':
            units['ja'] += 0.5 * len(r)
        else:
            units[g] += 1
    return max(units, key=lambda k: (units[k], k != 'en')) if units else 'en'


# ---------------------------------------------------------------- LateOn (PyLate)
class LateOnRetriever(Retriever):
    def __init__(self, spec, device):
        from pylate import models
        self.model = models.ColBERT(spec.model, query_length=spec.query_length,
                                    document_length=spec.doc_length).to(device).eval()
        first = self.model._first_module()
        first.auto_model.set_attn_implementation('sdpa')
        for p in self.model.parameters():
            p.requires_grad_(False)
        super().__init__(spec, first.auto_model, first.tokenizer, device)
        with torch.no_grad():
            self.dim = self.encode(self.tokenize(['query'])).vectors.shape[-1]

    def tokenize(self, texts):
        """PyLate query encoding; `expansion` marks the [MASK] rows, which are kept in the representation."""
        m, saved = self.model, (self.model.query_length, self.model.do_query_expansion,
                                self.model.attend_to_expansion_tokens)
        m.query_length = self.query_length
        try:
            features = m.tokenize(list(texts), is_query=True)
            m.do_query_expansion, m.attend_to_expansion_tokens = False, False
            typed = m.tokenize(list(texts), is_query=True)['attention_mask'].sum(1)
        finally:
            m.query_length, m.do_query_expansion, m.attend_to_expansion_tokens = saved
        n = features['input_ids'].shape[1]
        expansion = torch.arange(n)[None] >= typed[:, None] if saved[1] else torch.zeros(len(typed), n, dtype=bool)
        out = {k: v for k, v in features.items() if torch.is_tensor(v)}
        out['expansion'] = expansion
        return {k: v.to(self.device) for k, v in out.items()}

    def encode(self, features):
        x, states = {k: v for k, v in features.items() if k != 'expansion'}, None
        for module in self.model._modules.values():
            x = module(x)
            states = x['token_embeddings'].float() if states is None else states
        vectors = F.normalize(x['token_embeddings'].float(), dim=-1)
        return Encoded(states, vectors, features['attention_mask'].bool() | features['expansion'])

    @torch.no_grad()
    def encode_passages(self, texts, batch_size):
        return [torch.as_tensor(v) for v in self.model.encode(texts, is_query=False, batch_size=batch_size,
                                                              show_progress_bar=False)]


def load_retriever(spec, device='cuda', languages=('en',)):
    if spec.kind == 'dense':
        return DenseRetriever(spec, device)
    if spec.kind == 'colbertx':
        return ColbertXRetriever(spec, device, languages)
    return LateOnRetriever(spec, device)
