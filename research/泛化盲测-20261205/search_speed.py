"""Reuse identical public-world recurrent histories within one frozen decision."""

from collections import Counter
from copy import copy
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter
from unittest.mock import patch

import orjson

from observation_copy import install as install_copy


@dataclass
class WarmBank:
    nodes: dict
    pages: tuple
    batches: Counter
    hits: int
    switch_alias_rows: int


class DecisionHistory:
    def __init__(self, original, counts):
        self.original = original
        self.counts = counts
        self.banks = {}

    def prepare(self, cache, opened, view, focal_root=None):
        # The incumbent may continue its nomination cache into confirmation. Leave that path intact.
        if cache.nodes or focal_root is None:
            return self.original(cache, opened, view, focal_root)
        key = sha256(orjson.dumps([opened['focal'], opened['worlds'], view,
                                   focal_root.key, cache.first_page, cache.last_page,
                                   cache.batch, cache.strict_menu])).digest()
        prior = self.banks.get(key)
        start = perf_counter()
        if prior is None:
            result = self.original(cache, opened, view, focal_root)
            self.counts['cold_histories'] += 1
            self.counts['cold_seconds'] += perf_counter() - start
            if cache.nodes and len(self.banks) < 2:
                window = slice(cache.first_page, cache.first_page + len(cache.nodes))
                self.banks[key] = WarmBank(cache.nodes.copy(), tuple(t[:, window].clone() for t in cache.actor.pages),
                                            cache.batches.copy(), cache.hits, cache.switch_alias_rows)
            return result

        # The tensors retain their original page indices and inference batch shapes. Copy the nodes so
        # that the current response profile can re-tag them without touching another profile's nodes.
        window = slice(cache.first_page, cache.first_page + len(prior.nodes))
        for table, saved in zip(cache.actor.pages, prior.pages, strict=True):
            table[:, window].copy_(saved)
        for digest, source in prior.nodes.items():
            node = copy(source)
            node.__dict__.pop('_cross_profile', None)
            node.parent = cache.nodes[source.parent.key] if source.parent else None
            cache.nodes[digest] = node
        cache.batches = prior.batches.copy()
        cache.switch_alias_rows = prior.switch_alias_rows
        # Walk the original warm sequence so its compatible-order selection and profile tags still run.
        result = self.original(cache, opened, view, focal_root)
        if len(cache.nodes) != len(prior.nodes):
            raise RuntimeError('A repeated public-world history produced different neural inputs')
        cache.hits = prior.hits
        self.counts['history_reuses'] += 1
        self.counts['reused_nodes'] += len(prior.nodes)
        self.counts['reuse_seconds'] += perf_counter() - start
        return result


def install(stack):
    import neural_belief_tree
    import paired_response

    original_choose = paired_response.choose
    original_prepare = neural_belief_tree.prepare_histories
    counts = Counter()

    def choose(*args, **kwargs):
        decision = DecisionHistory(original_prepare, counts)
        with patch.object(neural_belief_tree, 'prepare_histories', decision.prepare):
            return original_choose(*args, **kwargs)

    install_copy(stack)
    stack.enter_context(patch.object(paired_response, 'choose', choose))
    return counts
