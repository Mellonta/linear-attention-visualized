import torch

from common import LinearAttention, QKV, make_qkv


def decay_matrix(n: int, gamma: float) -> torch.Tensor:
    """Return Gamma[t, j] = gamma^(t-j) for j <= t."""
    Gamma = torch.zeros(n, n)
    for t in range(n):
        for j in range(t + 1):
            Gamma[t, j] = gamma ** (t - j)
    return Gamma


class RetNetLinearAttention(LinearAttention):
    """Linear attention with one fixed scalar decay gamma."""

    def __init__(self, qkv: QKV, gamma: float) -> None:
        super().__init__(qkv)
        self.gamma = gamma

    def parallel(self) -> torch.Tensor:
        Gamma = decay_matrix(self.n, self.gamma)
        O = ((self.Q @ self.K.T) * Gamma) @ self.V
        return O

    def recurrent(self) -> torch.Tensor:
        S = torch.zeros(self.d, self.d)
        O = []

        for q_t, k_t, v_t in zip(self.Q, self.K, self.V):
            # Decay the old state, write the current pair, then read the state.
            S = self.gamma * S + torch.outer(k_t, v_t)
            o_t = q_t @ S
            O.append(o_t)

        return torch.stack(O)

    def chunkwise(self, C: int) -> torch.Tensor:
        # Gamma_c contains the within-chunk decay gamma^(l - j).
        Gamma_c = decay_matrix(C, self.gamma)

        # A query at local position l decays S_r by gamma^l.
        decay_from_left = torch.diag(
            self.gamma ** torch.arange(1, C + 1)
        )

        # A write at local position l decays by gamma^(C - l)
        # before reaching the next chunk boundary.
        decay_to_right = torch.diag(
            self.gamma ** torch.arange(C).flip(0)
        )

        # S is S_r: the state before the current chunk.
        S = torch.zeros(self.d, self.d)
        O = []

        for Q_r, K_r, V_r in self.chunks(C):
            Q_r_left = decay_from_left @ Q_r

            # Read the decayed history and the causal writes inside this chunk.
            O_hist = Q_r_left @ S
            O_local = ((Q_r @ K_r.T) * Gamma_c) @ V_r
            O_r = O_hist + O_local
            O.append(O_r)

            K_r_right = decay_to_right @ K_r

            # S_{r+1} = gamma^C S_r + K_r_right^T V_r.
            S = self.gamma**C * S + K_r_right.T @ V_r

        return torch.vstack(O)


if __name__ == "__main__":
    attention = RetNetLinearAttention(make_qkv(), gamma=0.7)

    O_parallel = attention.parallel()
    O_recurrent = attention.recurrent()
    O_chunkwise = attention.chunkwise(2)

    torch.testing.assert_close(O_parallel, O_recurrent)
    torch.testing.assert_close(O_parallel, O_chunkwise)
