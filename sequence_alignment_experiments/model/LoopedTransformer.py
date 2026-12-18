import torch
import torch.nn as nn
from .TropicalAttention import TropicalAttention

class RowAttention(nn.Module):
    """
    Adapter for either ordinary softmax attention or TropicalAttention.

    Both modes return:
        context:    [B, M, hidden_dim]
        attention:  optional attention/predecessor map
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        tropical_attn: bool = False,
    ):
        super().__init__()

        self.tropical_attn = tropical_attn
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim

        if tropical_attn:

            self.attention = TropicalAttention(
                d_model=hidden_dim,
                n_heads=num_heads,
                device=torch.device("cpu"),
                tropical_proj=True,
                tropical_norm=False,
                symmetric=True,
            )
        else:
            self.attention = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )

    def forward(
        self,
        hidden: torch.Tensor,
        causal_allowed_mask: torch.Tensor,
        return_attention: bool = False,
    ):
        """
        hidden:
            [B, M, H]

        causal_allowed_mask:
            [M, M], bool.
            True means source may contribute to target.
        """
        if self.tropical_attn:
            output = self.attention(
                hidden,
                attn_mask=causal_allowed_mask,
                return_attention=return_attention,
            )

            if return_attention:
                context, attention, logits = output
                return {
                    "context": context,
                    "attention": attention,
                    "attention_logits": logits,
                }

            return {
                "context": output,
                "attention": None,
                "attention_logits": None,
            }

        # PyTorch MultiheadAttention uses True = masked/disallowed.
        softmax_mask = ~causal_allowed_mask

        context, attention = self.attention(
            query=hidden,
            key=hidden,
            value=hidden,
            attn_mask=softmax_mask,
            need_weights=return_attention,
            average_attn_weights=False,
        )

        return {
            "context": context,
            "attention": attention if return_attention else None,
            "attention_logits": None,
        }

class LoopedTransformerBlock(nn.Module):
    """
    One tied row-update block.

    Set tropical_attn=True to use Hashemi-style tropical attention.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_heads: int,
        ff_dim: int,
        dropout: float = 0.0,
        tropical_attn: bool = False,
    ):
        super().__init__()

        self.input_proj = nn.Linear(input_dim, hidden_dim)

        self.attention = RowAttention(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            tropical_attn=tropical_attn,
        )

        self.attention_norm = nn.LayerNorm(hidden_dim)

        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, hidden_dim),
        )

        self.ffn_norm = nn.LayerNorm(hidden_dim)

        self.score_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        features: torch.Tensor,
        return_attention: bool = False,
    ):
        """
        features:
            [B, M, input_dim]
        """
        b, m, _ = features.shape
        device = features.device

        hidden = self.input_proj(features)

        # allowed[target, source] = source <= target
        positions = torch.arange(m, device=device)
        causal_allowed_mask = (
            positions[None, :] <= positions[:, None]
        )
        # [M, M]

        attention_output = self.attention(
            hidden=hidden,
            causal_allowed_mask=causal_allowed_mask,
            return_attention=return_attention,
        )

        if attention_output["context"].shape != hidden.shape:
            attention_output["context"] = attention_output["context"].reshape(
                b,
                self.attention.num_heads,
                m,
                self.attention.hidden_dim // self.attention.num_heads,
            )
            attention_output["context"] = attention_output["context"].transpose(1, 2).flatten(start_dim=2)
            # [B, M, d_model]
        hidden = self.attention_norm(
            hidden + attention_output["context"]
        )

        hidden = self.ffn_norm(
            hidden + self.ffn(hidden)
        )

        scores = self.score_head(hidden).squeeze(-1)

        return {
            "scores": scores,
            "hidden": hidden,
            "attention": attention_output["attention"],
            "attention_logits": attention_output["attention_logits"],
            "causal_mask": causal_allowed_mask,
        }

class LoopedTransformer(nn.Module):

    GAP_INDEX = 0

    def __init__(
        self,
        vocab_size: int,
        max_length: int,
        embed_dim: int = 32,
        hidden_dim: int = 64,
        num_heads: int = 4,
        ff_dim: int = 128,
        dropout: float = 0.0,
        tropical_attn: bool = False,
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.max_length = max_length
        self.tropical_attn = tropical_attn

        self.embedding = nn.Embedding(vocab_size, embed_dim)

        self.row_position = nn.Embedding(
            max_length + 1,
            embed_dim,
        )

        self.column_position = nn.Embedding(
            max_length + 1,
            embed_dim,
        )

        input_dim = 4 * embed_dim + 2

        self.row_block = LoopedTransformerBlock(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            ff_dim=ff_dim,
            dropout=dropout,
            tropical_attn=tropical_attn,
        )

        self.initial_score = nn.Parameter(torch.tensor(0.0))

        self.top_boundary_head = nn.Sequential(
            nn.Linear(2 * embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        self.left_boundary_head = nn.Sequential(
            nn.Linear(2 * embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    @staticmethod
    def _ensure_batched(tokens: torch.Tensor) -> torch.Tensor:
        """
        Convert:
            scalar  []      -> [1, 1]
            sequence [L]    -> [1, L]
            batch    [B, L] -> unchanged
        """
        if tokens.ndim == 0:
            return tokens.unsqueeze(0).unsqueeze(0)

        if tokens.ndim == 1:
            return tokens.unsqueeze(0)

        if tokens.ndim == 2:
            return tokens

        raise ValueError(
            f"Expected scalar, [L], or [B,L], got {tuple(tokens.shape)}."
        )

    def _top_boundary(
        self,
        y_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """
        Produce H[0, :].

        y_embeddings:
            [B, M, E]

        Returns:
            [B, M+1]
        """
        batch, m, _ = y_embeddings.shape
        device = y_embeddings.device

        gap_embedding = self.embedding.weight[self.GAP_INDEX]
        gap_embedding = gap_embedding.view(1, 1, -1).expand(
            batch, m, -1
        )

        features = torch.cat(
            [gap_embedding, y_embeddings],
            dim=-1,
        )

        increments = self.top_boundary_head(features).squeeze(-1)

        h00 = self.initial_score.expand(batch)

        return torch.cat(
            [
                h00[:, None],
                h00[:, None] + torch.cumsum(increments, dim=-1),
            ],
            dim=-1,
        )

    def _left_increment(
        self,
        x_embedding: torch.Tensor,
        row_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """
        Predict increment for:

            H[i,0] = H[i-1,0] + increment(x_i, i)

        Inputs:
            x_embedding:   [B, E]
            row_embedding: [E]

        Returns:
            [B]
        """
        batch = x_embedding.shape[0]

        row_embedding = row_embedding.view(1, -1).expand(batch, -1)

        features = torch.cat(
            [x_embedding, row_embedding],
            dim=-1,
        )

        return self.left_boundary_head(features).squeeze(-1)

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        return_attention: bool = False,
        return_hidden: bool = False,
    ):
        """
        Parameters
        ----------
        x:
            LongTensor [N] or [B, N].

        y:
            LongTensor [M] or [B, M].

        return_attention:
            Return standard causal attention matrices.

        return_hidden:
            Return final transformer hidden states per table cell.

        Returns
        -------
        table:
            [B, N+1, M+1]

        score:
            [B], global maximum table value. This is only a convenient
            default; use `table[:, -1, -1]` for a NW-style terminal score.

        attention:
            [B, N, num_heads, M, M], optional.

        hidden_states:
            [B, N, M, hidden_dim], optional.
        """
        x = self._ensure_batched(x)
        y = self._ensure_batched(y)

        if x.dtype != torch.long or y.dtype != torch.long:
            raise TypeError("x and y must be LongTensor token IDs.")

        if x.shape[0] != y.shape[0]:
            raise ValueError(
                f"Batch mismatch: x has {x.shape[0]}, y has {y.shape[0]}."
            )

        batch, n = x.shape
        m = y.shape[1]

        if n > self.max_length or m > self.max_length:
            raise ValueError(
                f"Sequence lengths ({n}, {m}) exceed max_length="
                f"{self.max_length}."
            )

        x_embeddings = self.embedding(x)  # [B, N, E]
        y_embeddings = self.embedding(y)  # [B, M, E]

        top_row = self._top_boundary(y_embeddings)
        previous_row = top_row

        table_rows = [top_row]
        attention_rows = []
        hidden_rows = []

        column_ids = torch.arange(
            1,
            m + 1,
            device=x.device,
        )
        column_embeddings = self.column_position(column_ids)
        # [M, E]

        for i in range(n):
            row_id = torch.tensor(i + 1, device=x.device)
            row_embedding = self.row_position(row_id)
            # [E]

            x_i = x_embeddings[:, i, :]
            x_per_column = x_i[:, None, :].expand(batch, m, -1)

            y_per_column = y_embeddings

            row_per_column = row_embedding.view(1, 1, -1).expand(
                batch, m, -1
            )

            col_per_column = column_embeddings.view(1, m, -1).expand(
                batch, m, -1
            )

            # Previous-table predecessor slots.
            previous_diagonal = previous_row[:, :-1]
            previous_vertical = previous_row[:, 1:]

            features = torch.cat(
                [
                    x_per_column,
                    y_per_column,
                    row_per_column,
                    col_per_column,
                    previous_diagonal.unsqueeze(-1),
                    previous_vertical.unsqueeze(-1),
                ],
                dim=-1,
            )

            block_output = self.row_block(
                features=features,
                return_attention=return_attention,
            )

            cell_scores = block_output["scores"]

            left_increment = self._left_increment(
                x_embedding=x_i,
                row_embedding=row_embedding,
            )

            left_boundary = previous_row[:, 0] + left_increment

            current_row = torch.cat(
                [
                    left_boundary[:, None],
                    cell_scores,
                ],
                dim=-1,
            )

            previous_row = current_row
            table_rows.append(current_row)

            if return_attention:
                attention_rows.append(block_output["attention"])

            if return_hidden:
                hidden_rows.append(block_output["hidden"])

        table = torch.stack(table_rows, dim=1)

        output = {
            "table": table,
            "score": table.amax(dim=(1, 2)),
            "terminal_score": table[:, -1, -1],
            "causal_mask": block_output["causal_mask"],
        }

        if return_attention:
            output["attention"] = torch.stack(attention_rows, dim=1)

        if return_hidden:
            output["hidden_states"] = torch.stack(hidden_rows, dim=1)

        return output