"""
POPS v3 Set-seq ablation (spec/SPEC-setseq-encoder.md): the prefix is encoded as a
sequence of sets (buckets) instead of a graph; the decoder, heads, start embedding and
losses are those of the v3 model (subclass of model_suffix_v3; no v2 import).

Encoder:
    node embedding  act_emb(activity) ‖ ts_start (column tss_index), dropout   (as v3)
    per bucket      sum pool of its node embeddings (counts repeated activities)
                    → Linear(emb + 1, d_model) → LayerNorm
    per prefix      GRU (1 layer, hidden d_model) over the buckets in time order
                    → last hidden state → bn_enc → enc_to_h → decoder
Time between buckets enters only through ts_start in the node features (no edges are
used as features). GATv2 layers and the attention readout of v3 are removed, so
n_gnn_layers and nhead have no effect.

Bucket index per node: nodes are stored in timestamp order and a bucket's nodes are
contiguous; consecutive nodes i-1, i share a bucket iff the intra-bucket edges
(i-1 → i and i → i-1) both exist (inter-bucket edges go one way only).
"""

import torch
import torch.nn as nn
from torch_geometric.nn import global_add_pool
from torch_geometric.utils import to_dense_batch

from model_suffix_v3 import GATv2EncoderGRUDecoderNewBlockV3NoTime


def bucket_index(data):
    """Global bucket id per node (0..n_buckets-1) and the graph of each bucket."""
    n = data.num_nodes
    keys = data.edge_index[0] * n + data.edge_index[1]
    prev = torch.arange(n - 1, device=keys.device)
    same = (torch.isin(prev * n + prev + 1, keys) & torch.isin((prev + 1) * n + prev, keys)
            & (data.batch[1:] == data.batch[:-1]))
    new = torch.cat([same.new_ones(1), ~same])
    return new.long().cumsum(0) - 1, data.batch[new]


class SetSeqEncoderGRUDecoderNewBlockV3(GATv2EncoderGRUDecoderNewBlockV3NoTime):
    """v3 model with the Set-seq encoder (sum pool per bucket, GRU over buckets)."""

    def __init__(self, num_activities: int, *, tss_index: int, d_model: int = 64,
                 dropout: float = 0.2, n_gru_layers: int = 1, nhead: int = 4,
                 n_gnn_layers: int = 2):
        super().__init__(num_activities, tss_index=tss_index, d_model=d_model, dropout=dropout,
                         n_gru_layers=n_gru_layers, nhead=nhead, n_gnn_layers=n_gnn_layers)
        del self.gnn_layers, self.att_pool
        self.bucket_proj = nn.Linear(self.emb_size + 1, d_model)
        self.bucket_norm = nn.LayerNorm(d_model)
        self.bucket_gru  = nn.GRU(d_model, d_model, num_layers=1, batch_first=True)
        self.bn_enc      = nn.BatchNorm1d(d_model)
        self.enc_to_h    = nn.Linear(d_model, d_model * n_gru_layers)

    def _encode(self, data):
        h = torch.cat([self.act_emb(data.cat_x[:, -1]), data.x[:, [self.tss_index]]], dim=-1)
        h = self.dropout(h)
        bucket, bucket_graph = bucket_index(data)
        z = global_add_pool(h, bucket, size=int(bucket[-1]) + 1)                # (n_buckets, emb+1)
        z = self.bucket_norm(self.bucket_proj(z))                                # (n_buckets, d_model)
        dense, mask = to_dense_batch(z, bucket_graph, batch_size=data.num_graphs)  # (B, L, d_model)
        packed = nn.utils.rnn.pack_padded_sequence(
            dense, mask.sum(dim=1).cpu(), batch_first=True, enforce_sorted=False)
        _, h_n = self.bucket_gru(packed)
        return self.bn_enc(h_n[-1])                                              # (B, d_model)
