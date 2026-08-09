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


class KDALinearAttention(LinearAttention):
    """Kimi Delta Attention: GLA decay with DeltaNet corrections."""

    def __init__(self, qkv: QKV) -> None:
        super().__init__(qkv)

        # FROM GLA: one input-dependent decay gate per token and key channel.
        self.a = torch.sigmoid(torch.randn(self.n, self.d))

        # FROM DeltaNet: token-dependent correction gates.
        self.beta = torch.sigmoid(torch.randn(self.n))

    def parallel(self) -> torch.Tensor:
        # FROM GLA: sum one decayed score matrix per key-space channel.
        A = torch.zeros((self.n, self.n))
        L = torch.zeros((self.n, self.n))
        I = torch.eye(self.n)

        for c in range(self.d):
            Gamma_c = channel_decay_matrix(self.a, c)
            # Gamma_c - I is the strictly lower-triangular part of Gamma_c.
            Gamma_c_minus = Gamma_c - I

            # FROM GLA: query-key scores read the channelwise-decayed memory.
            A += torch.outer(self.Q[:, c], self.K[:, c]) * Gamma_c

            # FROM DeltaNet: key-key scores describe correction dependencies.
            L += torch.outer(self.K[:, c], self.K[:, c]) * Gamma_c_minus

        # FROM DeltaNet: solve the triangular correction system.
        B = torch.diag(self.beta)
        U = torch.inverse(I + B @ L) @ B @ self.V

        # Optional: solve (I + BL)U = BV without forming the inverse.
        # U = torch.linalg.solve(I + B @ L, B @ self.V)

        O = A @ U
        return O

    def recurrent(self) -> torch.Tensor:
        S = torch.zeros(self.d, self.d)
        O = []

        for q_t, k_t, v_t, a_t, beta_t in zip(
            self.Q, self.K, self.V, self.a, self.beta
        ):
            # FROM GLA: decay each row of the old state independently.
            S_decayed = torch.diag(a_t) @ S

            # FROM DeltaNet: read the prediction and write its gated correction.
            v_hat_t = k_t @ S_decayed
            u_t = beta_t * (v_t - v_hat_t)
            S = S_decayed + torch.outer(k_t, u_t)

            o_t = q_t @ S
            O.append(o_t)

        return torch.stack(O)

    def chunkwise(self, C: int) -> torch.Tensor:
        """Combine parallel work within chunks with a recurrent boundary state."""
        I_c = torch.eye(C)

        # S is S_r: the state before the current chunk.
        S = torch.zeros(self.d, self.d)
        O = []

        # Python's chunk index r is zero-based, as in the tutorial.
        for r, (Q_r, K_r, V_r) in enumerate(self.chunks(C)):
            # FROM GLA: construct channelwise decay factors inside this chunk.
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

            # Combine GLA's channelwise decay with DeltaNet's local corrections.
            A_r = torch.zeros(C, C)
            L_r = torch.zeros(C, C)
            for c in range(self.d):
                Gamma_r_c = Gamma_r[c]
                A_r += torch.outer(Q_r[:, c], K_r[:, c]) * Gamma_r_c
                L_r += (
                    torch.outer(K_r[:, c], K_r[:, c])
                    * (Gamma_r_c - I_c)
                )

            # FROM DeltaNet: solve the local triangular correction system.
            beta_r = self.beta[r * C : (r + 1) * C]
            B_r = torch.diag(beta_r)
            T_r = torch.inverse(I_c + B_r @ L_r) @ B_r

            # Optional: solve (I + B_r L_r)T_r = B_r without forming the inverse.
            # T_r = torch.linalg.solve(I_c + B_r @ L_r, B_r)

            # Prefix-decayed keys predict the incoming boundary state.
            K_r_left = decay_from_left * K_r
            W_r_left = T_r @ K_r_left
            U_r = T_r @ V_r

            # FROM DeltaNet: correct local collisions and incoming predictions.
            Z_r = U_r - W_r_left @ S

            # FROM GLA: read the decayed history and channelwise local scores.
            Q_r_left = decay_from_left * Q_r
            O_hist = Q_r_left @ S
            O_local = A_r @ Z_r
            O_r = O_hist + O_local
            O.append(O_r)

            # FROM GLA: carry the state and writes to the right boundary.
            K_r_right = decay_to_right * K_r

            # Product over token rows, leaving one full-chunk decay per state row.
            chunk_decay = a_r.prod(dim=0)

            # FROM DeltaNet: update the state with correction rows Z_r.
            S = torch.diag(chunk_decay) @ S + K_r_right.T @ Z_r

        return torch.vstack(O)


if __name__ == "__main__":
    attention = KDALinearAttention(make_qkv())

    O_parallel = attention.parallel()
    O_recurrent = attention.recurrent()
    O_chunkwise = attention.chunkwise(2)

    torch.testing.assert_close(O_parallel, O_recurrent)
    torch.testing.assert_close(O_parallel, O_chunkwise)
