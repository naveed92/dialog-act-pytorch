"""The speaker graph of a dialogue and a graph convolution layer over it."""

from __future__ import annotations

import torch
import torch.nn as nn


def speaker_edges(speakers):
    """Edges ``(source, target)`` of the speaker graph of one dialogue.

    Every utterance receives one edge, from the most recent utterance of another speaker,
    which is the utterance it most plausibly responds to. Utterances before the first
    change of speaker receive none::

        speakers  A  A  B  B  A
        index     0  1  2  3  4
        edges     (1, 2), (1, 3), (3, 4)
    """
    edges = []
    turn_start = 0
    for i, speaker in enumerate(speakers):
        if i > 0 and speaker != speakers[i - 1]:
            turn_start = i
        if turn_start > 0:
            edges.append((turn_start - 1, i))
    return edges


class GCNLayer(nn.Module):
    """A graph convolution layer (Kipf and Welling, 2017) over directed edges.

    Every node also receives a self-loop. A message along an edge ``j -> i`` is weighted by
    ``1 / sqrt(deg(j) * deg(i))``, where ``deg`` counts incoming edges, the self-loop included.
    """

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x, edge_index):
        """``x`` is ``(n_nodes, in_dim)``, ``edge_index`` is ``(2, n_edges)`` with sources in row 0."""
        loops = torch.arange(x.size(0), device=x.device)
        source = torch.cat([edge_index[0], loops])
        target = torch.cat([edge_index[1], loops])

        degree = torch.zeros(x.size(0), device=x.device).index_add_(0, target, torch.ones_like(target, dtype=x.dtype))
        weight = (degree[source] * degree[target]).rsqrt()

        messages = self.linear(x)[source] * weight.unsqueeze(1)
        out = torch.zeros(x.size(0), messages.size(1), device=x.device, dtype=x.dtype).index_add_(0, target, messages)
        return out + self.bias
