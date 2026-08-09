import torch

from common import LinearAttention, QKV, make_qkv


# FROM MAMBA2: gate products construct token-dependent scalar decay.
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


class GDNLinearAttention(LinearAttention):
    """Gated DeltaNet: DeltaNet corrections with Mamba-2 scalar decay."""

    def __init__(
        self,
        qkv: QKV,
        a: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
    ) -> None:
        super().__init__(qkv)

        # FROM MAMBA2: token-dependent state-decay gates.
        self.a = torch.sigmoid(torch.randn(self.n)) if a is None else a

        # FROM DeltaNet: token-dependent correction gates.
        self.beta = torch.sigmoid(torch.randn(self.n)) if beta is None else beta

    def parallel(self) -> torch.Tensor:
        # FROM MAMBA2: replace the causal mask with the decay matrix Gamma.
        Gamma = decay_matrix(self.a)
        I = torch.eye(self.n)
        Gamma_minus = Gamma - I

        # FROM DeltaNet: solve the triangular correction system.
        # Gamma - I is the decayed counterpart of the strictly causal mask M^-.
        L = (self.K @ self.K.T) * Gamma_minus
        B = torch.diag(self.beta)
        U = torch.inverse(I + B @ L) @ B @ self.V

        # Optional: solve (I + BL)U = BV without forming the inverse.
        # U = torch.linalg.solve(I + B @ L, B @ self.V)

        O = ((self.Q @ self.K.T) * Gamma) @ U
        return O

    def recurrent(self) -> torch.Tensor:
        S = torch.zeros(self.d, self.d)
        O = []

        for q_t, k_t, v_t, a_t, beta_t in zip(
            self.Q, self.K, self.V, self.a, self.beta
        ):
            # FROM MAMBA2: decay the old state before processing this token.
            S = a_t * S

            # FROM DeltaNet: read the prediction and write its gated correction.
            v_hat_t = k_t @ S
            u_t = beta_t * (v_t - v_hat_t)
            S = S + torch.outer(k_t, u_t)

            o_t = q_t @ S
            O.append(o_t)

        return torch.stack(O)

    def chunkwise(self, C: int) -> torch.Tensor:
        I_c = torch.eye(C)

        # S is S_r: the state before the current chunk.
        S = torch.zeros(self.d, self.d)
        O = []

        # Python's chunk index r is zero-based, as in the tutorial.
        for r, (Q_r, K_r, V_r) in enumerate(self.chunks(C)):
            # FROM MAMBA2: construct all scalar decay factors in this chunk.
            a_r = self.a[r * C : (r + 1) * C]
            Gamma_r = decay_matrix(a_r)
            Gamma_r_minus = Gamma_r - I_c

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

            # FROM DeltaNet: build and solve the local correction system.
            beta_r = self.beta[r * C : (r + 1) * C]
            B_r = torch.diag(beta_r)

            # Gamma_r - I_c adds Mamba-2 decay to DeltaNet's dependencies.
            L_r = (K_r @ K_r.T) * Gamma_r_minus

            T_r = torch.inverse(I_c + B_r @ L_r) @ B_r

            # Optional: solve (I + B_r L_r)T_r = B_r without forming the inverse.
            # T_r = torch.linalg.solve(I_c + B_r @ L_r, B_r)

            K_r_left = decay_from_left @ K_r
            W_r_left = T_r @ K_r_left
            U_r = T_r @ V_r

            # FROM DeltaNet: correct local collisions and incoming predictions.
            Z_r = U_r - W_r_left @ S

            # FROM MAMBA2: decay the incoming history and local readout.
            Q_r_left = decay_from_left @ Q_r
            O_hist = Q_r_left @ S
            O_local = ((Q_r @ K_r.T) * Gamma_r) @ Z_r
            O_r = O_hist + O_local
            O.append(O_r)

            # FROM MAMBA2: carry the state and writes to the right boundary.
            chunk_decay = gate_product(a_r, 0, C)
            K_r_right = decay_to_right @ K_r

            # FROM DeltaNet: update the state with correction rows Z_r.
            S = chunk_decay * S + K_r_right.T @ Z_r

        return torch.vstack(O)


if __name__ == "__main__":
    attention = GDNLinearAttention(make_qkv())

    O_parallel = attention.parallel()
    O_recurrent = attention.recurrent()
    O_chunkwise = attention.chunkwise(2)

    torch.testing.assert_close(O_parallel, O_recurrent)
    torch.testing.assert_close(O_parallel, O_chunkwise)
