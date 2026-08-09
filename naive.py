import torch

from common import LinearAttention, make_qkv


def causal_mask(n: int) -> torch.Tensor:
    """Return the inclusive n x n causal mask M."""
    M = torch.ones(n, n)
    return torch.tril(M)


class NaiveLinearAttention(LinearAttention):
    """Naïve causal linear attention without state decay."""

    def parallel(self) -> torch.Tensor:
        M = causal_mask(self.n)
        O = ((self.Q @ self.K.T) * M) @ self.V
        return O

    def recurrent(self) -> torch.Tensor:
        S = torch.zeros(self.d, self.d)
        O = []

        for q_t, k_t, v_t in zip(self.Q, self.K, self.V):
            # Write the current key-value pair, then read the updated state.
            S = S + torch.outer(k_t, v_t)
            o_t = q_t @ S
            O.append(o_t)

        return torch.stack(O)

    def chunkwise(self, C: int) -> torch.Tensor:
        # The same C x C causal mask is used inside every chunk.
        M_c = causal_mask(C)

        # S is S_r: the state before the current chunk.
        S = torch.zeros(self.d, self.d)
        O = []

        for Q_r, K_r, V_r in self.chunks(C):
            # Read earlier chunks through S_r and the current chunk through M_c.
            O_hist = Q_r @ S
            O_local = ((Q_r @ K_r.T) * M_c) @ V_r
            O_r = O_hist + O_local
            O.append(O_r)

            # Advance the boundary state from S_r to S_{r+1}.
            S = S + K_r.T @ V_r

        return torch.vstack(O)


if __name__ == "__main__":
    attention = NaiveLinearAttention(make_qkv())

    O_parallel = attention.parallel()
    O_recurrent = attention.recurrent()
    O_chunkwise = attention.chunkwise(2)

    torch.testing.assert_close(O_parallel, O_recurrent)
    torch.testing.assert_close(O_parallel, O_chunkwise)
