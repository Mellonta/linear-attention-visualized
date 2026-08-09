import torch

from common import LinearAttention, QKV, make_qkv


def gate_product(a: torch.Tensor, start: int, stop: int) -> torch.Tensor:
    """Product of a[start:stop]. An empty slice has product 1."""
    return a[start:stop].prod()


def decay_matrix(a: torch.Tensor) -> torch.Tensor:
    """Return Gamma[t, j], the decay from write j to read t."""
    n = a.shape[0]
    Gamma = torch.zeros(n, n)

    for t in range(n):
        for j in range(t + 1):
            # Product of gates after write j through read t.
            Gamma[t, j] = gate_product(a, j + 1, t + 1)

    return Gamma


class Mamba2LinearAttention(LinearAttention):
    """Mamba-2 linear attention with one input-dependent scalar decay per token."""

    def __init__(self, qkv: QKV) -> None:
        super().__init__(qkv)
        # Random gates in (0, 1) stand in for gates learned from the input.
        self.a = torch.sigmoid(torch.randn(self.n))

    def parallel(self) -> torch.Tensor:
        Gamma = decay_matrix(self.a)
        O = ((self.Q @ self.K.T) * Gamma) @ self.V
        return O

    def recurrent(self) -> torch.Tensor:
        S = torch.zeros(self.d, self.d)
        O = []

        for q_t, k_t, v_t, a_t in zip(self.Q, self.K, self.V, self.a):
            # Decay the old state, write the current pair, then read the state.
            S = a_t * S + torch.outer(k_t, v_t)
            o_t = q_t @ S
            O.append(o_t)

        return torch.stack(O)

    def chunkwise(self, C: int) -> torch.Tensor:
        # S is S_r: the state before the current chunk.
        S = torch.zeros(self.d, self.d)
        O = []

        # Python's chunk index r is zero-based, as in the tutorial.
        for r, (Q_r, K_r, V_r) in enumerate(self.chunks(C)):
            a_r = self.a[r * C : (r + 1) * C]
            # Gamma_r is the C x C decay matrix inside this chunk.
            Gamma_r = decay_matrix(a_r)

            # Python l = 0, ..., C-1 represents mathematical l = 1, ..., C.
            decay_from_left = torch.diag(
                torch.stack(
                    [gate_product(a_r, 0, l + 1) for l in range(C)]
                )
            )

            decay_to_right = torch.diag(
                torch.stack(
                    [gate_product(a_r, l + 1, C) for l in range(C)]
                )
            )

            Q_r_left = decay_from_left @ Q_r

            # Read the decayed history and the causal writes inside this chunk.
            O_hist = Q_r_left @ S
            O_local = ((Q_r @ K_r.T) * Gamma_r) @ V_r
            O_r = O_hist + O_local
            O.append(O_r)

            K_r_right = decay_to_right @ K_r

            # Decay S_r through the entire chunk, then add its decayed writes.
            chunk_decay = gate_product(a_r, 0, C)
            S = chunk_decay * S + K_r_right.T @ V_r

        return torch.vstack(O)


if __name__ == "__main__":
    attention = Mamba2LinearAttention(make_qkv())

    O_parallel = attention.parallel()
    O_recurrent = attention.recurrent()
    O_chunkwise = attention.chunkwise(2)

    torch.testing.assert_close(O_parallel, O_recurrent)
    torch.testing.assert_close(O_parallel, O_chunkwise)
