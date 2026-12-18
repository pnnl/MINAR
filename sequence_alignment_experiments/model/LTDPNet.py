import torch
import torch.nn as nn
import torch.nn.functional as F


class QKScorer(nn.Module):
    """
    Learned token-pair score matrix.

    symmetric=True:
        S[a,b] = e_a^T R^T J R e_b

    symmetric=False:
        S[a,b] = e_a^T W_Q^T W_K e_b

    Token ID 0 is assumed to be the gap token '-'.

    args:
        embed_dim (int): embedding dimension
        qk_dim (int): dimension of the query/key projections
        symmetric (bool): whether to use symmetric scoring (default: True)
    """

    def __init__(
        self,
        embed_dim: int,
        qk_dim: int,
        symmetric: bool = True,
    ):
        super().__init__()

        self.symmetric = symmetric

        if symmetric:
            self.proj = nn.Linear(embed_dim, qk_dim, bias=False)

            signs = torch.ones(qk_dim)
            signs[qk_dim // 2:] = -1.0
            self.register_buffer("metric_sign", signs)
        else:
            self.q_proj = nn.Linear(embed_dim, qk_dim, bias=False)
            self.k_proj = nn.Linear(embed_dim, qk_dim, bias=False)

    def query(self, embeddings: torch.Tensor) -> torch.Tensor:
        if self.symmetric:
            return self.proj(embeddings)
        return self.q_proj(embeddings)

    def key(self, embeddings: torch.Tensor) -> torch.Tensor:
        if self.symmetric:
            return self.proj(embeddings) * self.metric_sign
        return self.k_proj(embeddings)

    def score(
        self,
        left_embeddings: torch.Tensor,
        right_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """
        Elementwise score.

        Inputs have shape [..., D].
        Output has shape [...].

        args:
            left_embeddings (torch.Tensor): tensor of shape [..., D]
            right_embeddings (torch.Tensor): tensor of shape [..., D]
        """
        q = self.query(left_embeddings)
        k = self.key(right_embeddings)
        return (q * k).sum(dim=-1)

    def matrix(self, embedding_weight: torch.Tensor) -> torch.Tensor:
        """
        Recover S[a,b] for all vocabulary tokens.

        Returns [V, V].

        args:
            embedding_weight (torch.Tensor): tensor of shape [V, D]
        """
        q = self.query(embedding_weight)
        k = self.key(embedding_weight)
        return q @ k.T


class TransitionMatrix(nn.Module):
    """
    Transition score determined by:

        c[i,j] = [
            S[x_i, y_j],
            S[x_i, 0],
            S[0, y_j],
        ]

    and a learned offset-specific mixture:

        t_delta(i,j) = w_delta^T c[i,j]

    """

    OFFSETS = {
        "diag": (1, 1),
        "up": (1, 0),
        "left": (0, 1),
    }

    def __init__(self):
        super().__init__()

        # Rows correspond to [diag, up, left].
        # Columns correspond to:
        # [S[x,y], S[x,gap], S[gap,y]].
        self.weights = nn.Parameter(torch.zeros(3, 3))

        self._initialize_alignment_like()

    @torch.no_grad()
    def _initialize_alignment_like(self):
        # diag: S[x,y]
        self.weights[0, 0] = 1.0

        # up: S[x,gap]
        self.weights[1, 1] = 1.0

        # left: S[gap,y]
        self.weights[2, 2] = 1.0

    def forward(
        self,
        channels: torch.Tensor,
        direction: str,
    ) -> torch.Tensor:
        """
        channels (torch.Tensor): tensor of shape [..., 3], where

            channels[..., 0] = S[x_i, y_j]
            channels[..., 1] = S[x_i, gap]
            channels[..., 2] = S[gap, y_j]

        Returns:
            transition score [...]
        """
        if direction not in self.OFFSETS:
            raise ValueError(f"Unknown direction: {direction}")

        index = {"diag": 0, "up": 1, "left": 2}[direction]

        return (channels * self.weights[index]).sum(dim=-1)


class LTDPRowClosure(nn.Module):
    """
    Dense tropical row closure.

    Given local sources a[i,k] and horizontal scores ell[i,j]:

        H[i,j] =
            max(
                H[i,0] + sum_{r=1..j} ell[i,r],
                max_{k<=j} a[i,k] + sum_{r=k+1..j} ell[i,r]
            )

    Source index 0 represents H[i,0].
    Source index k+1 represents a[i,k].
    """

    def __init__(self, tau=None):
        super().__init__()
        self.tau = tau

    def tropical_reduce(self, values: torch.Tensor) -> torch.Tensor:
        if self.tau is None or self.tau <= 0:
            return values.max(dim=-1).values

        return self.tau * torch.logsumexp(values / self.tau, dim=-1)

    def forward(
        self,
        left_boundary: torch.Tensor,
        local_scores: torch.Tensor,
        horizontal_scores: torch.Tensor,
        return_attention: bool = False,
    ):
        """
        left_boundary:
            [B], H[i,0]

        local_scores:
            [B, M], local candidates a[i,j]

        horizontal_scores:
            [B, M], learned leftward transition scores ell[i,j]
        """
        batch, m = local_scores.shape
        device = local_scores.device
        dtype = local_scores.dtype

        # p[j] = sum_{r=1..j} ell[i,r].
        prefix = torch.cumsum(horizontal_scores, dim=-1)

        # Source 0 is H[i,0]. Sources 1..M are a[i,1..M].
        sources = torch.cat(
            [left_boundary[:, None], local_scores],
            dim=-1,
        )
        # [B, M+1]

        transition = torch.full(
            (batch, m, m + 1),
            float("-inf"),
            dtype=dtype,
            device=device,
        )

        # Left-boundary source reaches every destination.
        transition[:, :, 0] = prefix

        destination = torch.arange(m, device=device)[:, None]
        source = torch.arange(m, device=device)[None, :]
        causal = source <= destination

        # transition[j,k] = prefix[j] - prefix[k]
        # corresponds to sum_{r=k+1..j} ell[i,r].
        local_transition = (
            prefix[:, :, None] - prefix[:, None, :]
        )

        local_transition = local_transition.masked_fill(
            ~causal[None],
            float("-inf"),
        )

        transition[:, :, 1:] = local_transition

        tropical_logits = sources[:, None, :] + transition
        row_scores = self.tropical_reduce(tropical_logits)

        output = {
            "row_scores": row_scores,
            "tropical_logits": tropical_logits,
        }

        if return_attention:
            if self.tau is None or self.tau <= 0:
                winner = tropical_logits.argmax(dim=-1)

                attention = F.one_hot(
                    winner,
                    num_classes=m + 1,
                ).to(dtype)
            else:
                attention = torch.softmax(
                    tropical_logits / self.tau,
                    dim=-1,
                )

            output["attention"] = attention

        return output


class LTDPNet(nn.Module):
    """
    Matrix-constrained learned tropical DP.

    The only token-dependent learned score is the QK substitution matrix S.

    For each cell (i,j), transitions can use only:

        S[x_i, y_j]
        S[x_i, 0]
        S[0, y_j]

    learned through offset-specific linear mixtures.

    Global learned parameters:
        - token embeddings;
        - QK scorer projections;
        - 3x3 transition-mixture matrix;
        - reset score;
        - H[0,0];
        - top and left boundary gates.

    Token convention:
        0       = gap '-'
        1..V-1  = alphabet symbols.
    """

    GAP_INDEX = 0

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 32,
        qk_dim: int = 32,
        symmetric_substitution: bool = True,
        boundary_scale = 0.0,
        tau=None,
    ):
        super().__init__()

        if vocab_size < 2:
            raise ValueError(
                "vocab_size must include gap ID 0 and alphabet tokens."
            )

        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.tau = tau

        self.embedding = nn.Embedding(vocab_size, embed_dim)

        self.substitution_scorer = QKScorer(
            embed_dim=embed_dim,
            qk_dim=qk_dim,
            symmetric=symmetric_substitution,
        )

        self.transition = TransitionMatrix()
        self.row_closure = LTDPRowClosure(tau=tau)

        # Generic learned reset candidate.
        #
        # SW-like training can learn reset_score ~= 0.
        # NW/LCS-like training can drive it strongly negative.
        self.reset_score = nn.Parameter(torch.tensor(0.0))

        # Learned H[0,0].
        self.initial_score = nn.Parameter(torch.tensor(0.0))

        # Boundary gates determine whether gap-derived boundary increments
        # are active. They are not independent gap penalties.
        #
        # top_increment[j]  = top_boundary_scale  * S[0, y_j]
        # left_increment[i] = left_boundary_scale * S[x_i, 0]
        #
        # Initializing at 0 gives SW/LCS-like zero boundaries.
        # NW-like training can learn scales near 1.
        self.top_boundary_scale = nn.Parameter(torch.tensor(boundary_scale))
        self.left_boundary_scale = nn.Parameter(torch.tensor(boundary_scale))

    @staticmethod
    def _ensure_batched(tokens: torch.Tensor) -> torch.Tensor:
        """
        Convert scalar / unbatched sequences to [B, L].

        []      -> [1, 1]
        [L]     -> [1, L]
        [B, L]  -> unchanged
        """
        if tokens.ndim == 0:
            return tokens.unsqueeze(0).unsqueeze(0)

        if tokens.ndim == 1:
            return tokens.unsqueeze(0)

        if tokens.ndim == 2:
            return tokens

        raise ValueError(
            f"Expected scalar, [L], or [B,L], got {tokens.shape}."
        )

    @torch.no_grad()
    def substitution_matrix(self) -> torch.Tensor:
        """
        Return the learned vocabulary score matrix S.

        S[a,b] = score(a,b)

        Gap penalties are recovered as:

            S[:, 0] = score(token, gap)
            S[0, :] = score(gap, token)
        """
        return self.substitution_scorer.matrix(self.embedding.weight)

    def substitution_channels(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        """
        Return matrix-derived DP channels.

        x: [B, N]
        y: [B, M]

        Returns:
            [B, N, M, 3]

        Channels:
            0: S[x_i, y_j]
            1: S[x_i, 0]
            2: S[0, y_j]
        """
        batch, n = x.shape
        m = y.shape[1]

        x_emb = self.embedding(x)
        y_emb = self.embedding(y)
        gap_emb = self.embedding.weight[self.GAP_INDEX]

        x_pair = x_emb[:, :, None, :].expand(batch, n, m, -1)
        y_pair = y_emb[:, None, :, :].expand(batch, n, m, -1)

        gap_for_x = gap_emb.expand_as(x_pair)
        gap_for_y = gap_emb.expand_as(y_pair)

        pair_score = self.substitution_scorer.score(x_pair, y_pair)
        x_gap_score = self.substitution_scorer.score(
            x_pair,
            gap_for_x,
        )
        gap_y_score = self.substitution_scorer.score(
            gap_for_y,
            y_pair,
        )

        return torch.stack(
            [pair_score, x_gap_score, gap_y_score],
            dim=-1,
        )

    def tropical_max(self, values: torch.Tensor) -> torch.Tensor:
        if self.tau is None or self.tau <= 0:
            return values.max(dim=-1).values

        return self.tau * torch.logsumexp(values / self.tau, dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        return_attention: bool = False,
    ):
        """
        Parameters
        ----------
        x:
            LongTensor [N] or [B,N].

        y:
            LongTensor [M] or [B,M].

        Returns
        -------
        table:
            [B, N+1, M+1]

        substitution_matrix:
            [V,V]

        transition_weights:
            [3,3]

        attention:
            [B,N,M,M+1], optional.

            The last axis identifies the source selected by the tropical
            row closure. Source 0 is the left boundary H[i,0].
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

        channels = self.substitution_channels(x, y)
        # [B, N, M, 3]

        # Gap scores used exclusively for boundary increments.
        #
        # channel 1: S[x_i, 0]
        # channel 2: S[0, y_j]
        x_gap_scores = channels[:, :, 0, 1]
        gap_y_scores = channels[:, 0, :, 2]

        # H[0,0].
        h00 = self.initial_score.expand(batch)

        # H[0,j] = H[0,j-1] + alpha_top * S[0, y_j].
        top_increments = (
            self.top_boundary_scale * gap_y_scores
        )

        top_row = torch.cat(
            [
                h00[:, None],
                h00[:, None] + torch.cumsum(top_increments, dim=-1),
            ],
            dim=-1,
        )
        # [B, M+1]

        previous_row = top_row
        table_rows = [top_row]

        local_rows = []
        diagonal_rows = []
        vertical_rows = []
        horizontal_rows = []
        attention_rows = []

        for i in range(n):
            row_channels = channels[:, i]
            # [B, M, 3]

            diagonal_transition = self.transition(
                row_channels,
                direction="diag",
            )

            vertical_transition = self.transition(
                row_channels,
                direction="up",
            )

            horizontal_transition = self.transition(
                row_channels,
                direction="left",
            )

            diagonal_candidate = (
                previous_row[:, :-1] + diagonal_transition
            )

            vertical_candidate = (
                previous_row[:, 1:] + vertical_transition
            )

            reset_candidate = self.reset_score.expand_as(
                diagonal_candidate
            )

            local_candidates = torch.stack(
                [
                    reset_candidate,
                    diagonal_candidate,
                    vertical_candidate,
                ],
                dim=-1,
            )

            local_scores = self.tropical_max(local_candidates)

            # H[i,0] = H[i-1,0] + alpha_left * S[x_i, 0].
            left_boundary = (
                previous_row[:, 0]
                + self.left_boundary_scale * x_gap_scores[:, i]
            )

            closure = self.row_closure(
                left_boundary=left_boundary,
                local_scores=local_scores,
                horizontal_scores=horizontal_transition,
                return_attention=return_attention,
            )

            current_row = torch.cat(
                [
                    left_boundary[:, None],
                    closure["row_scores"],
                ],
                dim=-1,
            )

            previous_row = current_row
            table_rows.append(current_row)

            local_rows.append(local_scores)
            diagonal_rows.append(diagonal_transition)
            vertical_rows.append(vertical_transition)
            horizontal_rows.append(horizontal_transition)

            if return_attention:
                attention_rows.append(closure["attention"])

        output = {
            "table": torch.stack(table_rows, dim=1),
            "substitution_matrix": self.substitution_matrix(),
            "transition_weights": self.transition.weights,
            "reset_score": self.reset_score,
            "initial_score": self.initial_score,
            "top_boundary_scale": self.top_boundary_scale,
            "left_boundary_scale": self.left_boundary_scale,
            "top_increments": top_increments,
            "local_scores": torch.stack(local_rows, dim=1),
            "diagonal_transition": torch.stack(diagonal_rows, dim=1),
            "vertical_transition": torch.stack(vertical_rows, dim=1),
            "horizontal_transition": torch.stack(horizontal_rows, dim=1),
        }

        if return_attention:
            output["attention"] = torch.stack(attention_rows, dim=1)

        return output