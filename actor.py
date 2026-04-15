import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import device


class Actor(nn.Module):
    """
    Actor cho VRPTW.

    Input mỗi bước:
    - static:  (B, N+1, 5)
    - dynamic: (B, N+1, 3)
    - cur_pos: (B,)
    - mask:    (B, N+1), True = invalid action
    - hidden:  tuple(h, c) của LSTMCell

    Output:
    - probs:   (B, N+1)
    - hidden:  hidden state mới
    """

    def __init__(self, embed_dim: int = 128, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim

        # static = [x, y, service_time, te, tl]
        self.encoder_static = nn.Linear(5, embed_dim)

        # dynamic = [demand_left, Q_cur, time_cur]
        self.encoder_dynamic = nn.Linear(3, embed_dim)

        # decoder state theo current node embedding
        self.decoder = nn.LSTMCell(embed_dim, hidden_dim)

        # attention scorer
        self.Wa = nn.Linear(2 * embed_dim + hidden_dim, hidden_dim)
        self.va = nn.Linear(hidden_dim, 1, bias=False)

        self.dropout = nn.Dropout(dropout)

    def init_hidden(self, batch_size: int, dev=None):
        dev = dev or device
        h = torch.zeros(batch_size, self.hidden_dim, device=dev)
        c = torch.zeros(batch_size, self.hidden_dim, device=dev)
        return h, c

    def _encode(self, static: torch.Tensor, dynamic: torch.Tensor) -> torch.Tensor:
        s_emb = self.encoder_static(static)
        d_emb = self.encoder_dynamic(dynamic)
        graph_emb = self.dropout(s_emb + d_emb)
        return graph_emb

    @staticmethod
    def _gather_current_embedding(graph_emb: torch.Tensor, cur_pos: torch.Tensor) -> torch.Tensor:
        """
        graph_emb: (B, N+1, D)
        cur_pos:   (B,)
        return:    (B, D)
        """
        B, _, D = graph_emb.size()
        idx = cur_pos.view(B, 1, 1).expand(B, 1, D)
        cur_emb = graph_emb.gather(1, idx).squeeze(1)
        return cur_emb

    def forward(
        self,
        static: torch.Tensor,
        dynamic: torch.Tensor,
        cur_pos: torch.Tensor,
        mask: torch.Tensor,
        hidden=None,
    ):
        B, N1, _ = static.size()

        if hidden is None:
            hidden = self.init_hidden(B, static.device)

        graph_emb = self._encode(static, dynamic)              # (B, N+1, D)
        cur_emb = self._gather_current_embedding(graph_emb, cur_pos)  # (B, D)

        h, c = self.decoder(cur_emb, hidden)                   # (B, H), (B, H)
        query = self.dropout(h)

        cur_expand = cur_emb.unsqueeze(1).expand(B, N1, self.embed_dim)
        query_expand = query.unsqueeze(1).expand(B, N1, self.hidden_dim)

        attn_in = torch.cat([graph_emb, cur_expand, query_expand], dim=-1)
        logits = self.va(torch.tanh(self.Wa(attn_in))).squeeze(-1)  # (B, N+1)

        neg_inf = torch.finfo(logits.dtype).min
        logits = logits.masked_fill(mask, neg_inf)

        probs = F.softmax(logits, dim=-1)
        return probs, (h, c)