import torch

from common import LinearAttention, QKV, make_qkv


def causal_mask(n: int) -> torch.Tensor:
    """Return the inclusive n x n causal mask M."""
    M = torch.ones(n, n)
    return torch.tril(M)


class DeltaNetLinearAttention(LinearAttention):
    """DeltaNet linear attention with gated prediction-error corrections."""

    def __init__(self, qkv: QKV) -> None:
        super().__init__(qkv)
        # Random gates in (0, 1) stand in for gates learned from the input.
        self.beta = torch.sigmoid(torch.randn(self.n))

    def parallel(self) -> torch.Tensor:
        M = causal_mask(self.n)
        I = torch.eye(self.n)
        M_minus = M - I

        L = (self.K @ self.K.T) * M_minus
        B = torch.diag(self.beta)
        U = torch.inverse(I + B @ L) @ B @ self.V

        # Optional: solve (I + BL)U = BV without forming the inverse.
        # U = torch.linalg.solve(I + B @ L, B @ self.V)

        O = ((self.Q @ self.K.T) * M) @ U
        return O

    def recurrent(self) -> torch.Tensor:
        S = torch.zeros(self.d, self.d)
        O = []

        for q_t, k_t, v_t, beta_t in zip(self.Q, self.K, self.V, self.beta):
            # Read the current prediction and write its gated correction.
            v_hat_t = k_t @ S
            u_t = beta_t * (v_t - v_hat_t)
            S = S + torch.outer(k_t, u_t)

            o_t = q_t @ S
            O.append(o_t)

        return torch.stack(O)

    def chunkwise(self, C: int) -> torch.Tensor:
        # The same C x C causal mask is used inside every chunk.
        M_c = causal_mask(C)
        I_c = torch.eye(C)
        M_c_minus = M_c - I_c

        # S is S_r: the state before the current chunk.
        S = torch.zeros(self.d, self.d)
        O = []

        # Python's chunk index r is zero-based, as in the tutorial.
        for r, (Q_r, K_r, V_r) in enumerate(self.chunks(C)):
            beta_r = self.beta[r * C : (r + 1) * C]
            B_r = torch.diag(beta_r)

            # Build the strictly lower-triangular correction dependencies.
            L_r = (K_r @ K_r.T) * M_c_minus

            T_r = torch.inverse(I_c + B_r @ L_r) @ B_r

            # Optional: solve (I + B_r L_r)T_r = B_r without forming the inverse.
            # T_r = torch.linalg.solve(I_c + B_r @ L_r, B_r)

            W_r = T_r @ K_r
            U_r = T_r @ V_r

            # Correct both local collisions and predictions from the incoming state.
            Z_r = U_r - W_r @ S

            O_hist = Q_r @ S
            O_local = ((Q_r @ K_r.T) * M_c) @ Z_r
            O_r = O_hist + O_local
            O.append(O_r)

            # Advance the boundary state from S_r to S_{r+1}.
            S = S + K_r.T @ Z_r

        return torch.vstack(O)


if __name__ == "__main__":
    attention = DeltaNetLinearAttention(make_qkv())

    O_parallel = attention.parallel()
    O_recurrent = attention.recurrent()
    O_chunkwise = attention.chunkwise(2)

    torch.testing.assert_close(O_parallel, O_recurrent)
    torch.testing.assert_close(O_parallel, O_chunkwise)
