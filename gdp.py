from dataclasses import dataclass

import torch

from common import LinearAttention, QKV
from gdn import GDNLinearAttention


@dataclass
class GDPInputs:
    H: torch.Tensor  # (n, d) hidden states
    Q: torch.Tensor  # (n, d) one query per real token
    K: torch.Tensor  # (n, n_h, d) one key per substep
    V: torch.Tensor  # (n, n_h, d) one value per substep


def make_gdp_inputs(
    n: int = 4,  # sequence length
    d: int = 6,  # hidden dimension
    n_h: int = 3,  # number of delta substeps per token
) -> GDPInputs:
    """Create inputs for GDP's real tokens and delta substeps."""
    H = torch.rand(n, d)
    W_Q = torch.rand(d, d)
    W_K = torch.rand(n_h, d, d)
    W_V = torch.rand(n_h, d, d)

    # Follow PyTorch's nn.Linear convention: (out_features, in_features).
    Q = H @ W_Q.T

    # Every substep projects the same hidden states into different keys and values.
    K = torch.stack([H @ W_K[j].T for j in range(n_h)], dim=1)
    V = torch.stack([H @ W_V[j].T for j in range(n_h)], dim=1)

    # Delta-rule transitions use unit-norm keys.
    K = torch.nn.functional.normalize(K, dim=-1)

    return GDPInputs(H=H, Q=Q, K=K, V=V)


class GDPLinearAttention(LinearAttention):
    """GDP expressed as GDN over an interleaved virtual sequence."""

    def __init__(self, inputs: GDPInputs) -> None:
        self.H = inputs.H
        self.Q = inputs.Q
        self.K = inputs.K
        self.V = inputs.V
        self.n, self.d = self.Q.shape
        self.n_h = self.K.shape[1]

        # One decay gate is applied before the first substep of each real token.
        self.a = torch.sigmoid(torch.randn(self.n))

        # Every delta substep has its own correction gate.
        self.beta = torch.sigmoid(torch.randn(self.n, self.n_h))

        # Interleave substeps in token-major order:
        # (t1, j1), ..., (t1, jn_h), (t2, j1), ...
        H_virtual = self.H.repeat_interleave(self.n_h, dim=0)
        K_virtual = self.K.reshape(self.n * self.n_h, self.d)
        V_virtual = self.V.reshape(self.n * self.n_h, self.d)

        # Only the final virtual step of each real token reads the state.
        Q_virtual = torch.zeros(self.n, self.n_h, self.d)
        Q_virtual[:, -1] = self.Q
        Q_virtual = Q_virtual.reshape(self.n * self.n_h, self.d)

        # The old state decays once per real token, before its first substep.
        a_virtual = torch.ones(self.n, self.n_h)
        a_virtual[:, 0] = self.a

        virtual_qkv = QKV(
            H=H_virtual,
            Q=Q_virtual,
            K=K_virtual,
            V=V_virtual,
        )
        self.gdn = GDNLinearAttention(
            virtual_qkv,
            a=a_virtual.flatten(),
            beta=self.beta.flatten(),
        )

    def parallel(self) -> torch.Tensor:
        return self._retain_real_outputs(self.gdn.parallel())

    def recurrent(self) -> torch.Tensor:
        return self._retain_real_outputs(self.gdn.recurrent())

    def chunkwise(self, C: int) -> torch.Tensor:
        assert C > 0 and self.n % C == 0
        O_virtual = self.gdn.chunkwise(C * self.n_h)
        return self._retain_real_outputs(O_virtual)

    def _retain_real_outputs(self, O_virtual: torch.Tensor) -> torch.Tensor:
        """Keep the output from the final substep of every real token."""
        return O_virtual.reshape(self.n, self.n_h, self.d)[:, -1]


if __name__ == "__main__":
    attention = GDPLinearAttention(make_gdp_inputs())

    O_parallel = attention.parallel()
    O_recurrent = attention.recurrent()
    O_chunkwise = attention.chunkwise(2)

    torch.testing.assert_close(O_parallel, O_recurrent)
    torch.testing.assert_close(O_parallel, O_chunkwise)
