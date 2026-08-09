import torch

from common import LinearAttention, QKV, make_qkv


def channel_gate_product(
    a: torch.Tensor, c: int, start: int, stop: int
) -> torch.Tensor:
    """Multiply channel-c gates from token start up to, but not including, stop."""
    return a[start:stop, c].prod()


def channel_decay_matrix(a: torch.Tensor, c: int) -> torch.Tensor:
    """Construct the causal decay matrix Gamma_c for channel c.

    Gamma_c[t, j] is the product of the channel-c gates after write j
    through read t. Its diagonal is 1 because an empty product equals 1.
    """
    n = a.shape[0]
    Gamma = torch.zeros(n, n)

    for t in range(n):
        for j in range(t + 1):
            # Product of gates after write j through read t.
            Gamma[t, j] = channel_gate_product(a, c, j + 1, t + 1)

    return Gamma


class GLALinearAttention(LinearAttention):
    """Gated Linear Attention with one decay vector per token."""

    def __init__(self, qkv: QKV) -> None:
        super().__init__(qkv)
        # Random gates in (0, 1) stand in for gates learned from the input.
        self.a = torch.sigmoid(torch.randn(self.n, self.d))

    def parallel(self) -> torch.Tensor:
        # Each key-space channel has its own Mamba-2-style decay matrix.
        A = torch.zeros((self.n, self.n))
        for c in range(self.d):
            Gamma_c = channel_decay_matrix(self.a, c)
            A += torch.outer(self.Q[:, c], self.K[:, c]) * Gamma_c

        O = A @ self.V
        return O

    def recurrent(self) -> torch.Tensor:
        S = torch.zeros(self.d, self.d)
        O = []

        for q_t, k_t, v_t, a_t in zip(self.Q, self.K, self.V, self.a):
            # Decay the old state, write the current pair, then read the state.
            S = torch.diag(a_t) @ S + torch.outer(k_t, v_t)
            o_t = q_t @ S
            O.append(o_t)

        return torch.stack(O)

    def chunkwise(self, C: int) -> torch.Tensor:
        """Combine parallel work within chunks with a recurrent boundary state."""
        # S is S_r: the state before the current chunk.
        S = torch.zeros(self.d, self.d)
        O = []

        # Python's chunk index r is zero-based, as in the tutorial.
        for r, (Q_r, K_r, V_r) in enumerate(self.chunks(C)):
            a_r = self.a[r * C : (r + 1) * C]

            # One C x C local decay matrix for each key-space channel.
            Gamma_r = [channel_decay_matrix(a_r, c) for c in range(self.d)]

            # Prefix products decay S_r from the left chunk boundary to each read.
            decay_from_left = torch.zeros_like(a_r)
            # Suffix products decay each write to the right chunk boundary.
            decay_to_right = torch.zeros_like(a_r)
            for c in range(self.d):
                decay_from_left[:, c] = torch.stack(
                    [
                        channel_gate_product(a_r, c, 0, l + 1)
                        for l in range(C)
                    ]
                )
                decay_to_right[:, c] = torch.stack(
                    [
                        channel_gate_product(a_r, c, l + 1, C)
                        for l in range(C)
                    ]
                )

            Q_r_left = decay_from_left * Q_r
            K_r_right = decay_to_right * K_r

            A_r = torch.zeros(C, C)
            for c in range(self.d):
                A_r += torch.outer(Q_r[:, c], K_r[:, c]) * Gamma_r[c]

            # Read the decayed history and the causal writes inside this chunk.
            O_hist = Q_r_left @ S
            O_local = A_r @ V_r
            O_r = O_hist + O_local
            O.append(O_r)

            # Decay S_r through the entire chunk, then add its decayed writes.
            # Product over the C token rows, leaving one decay per state row.
            chunk_decay = a_r.prod(dim=0)
            S = torch.diag(chunk_decay) @ S + K_r_right.T @ V_r

        return torch.vstack(O)


if __name__ == "__main__":
    attention = GLALinearAttention(make_qkv())

    O_parallel = attention.parallel()
    O_recurrent = attention.recurrent()
    O_chunkwise = attention.chunkwise(2)

    torch.testing.assert_close(O_parallel, O_recurrent)
    torch.testing.assert_close(O_parallel, O_chunkwise)
