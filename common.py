from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch


SEED = 0
torch.manual_seed(SEED)


@dataclass
class QKV:
    H: torch.Tensor  # (n, d) hidden states
    Q: torch.Tensor  # (n, d) queries
    K: torch.Tensor  # (n, d) keys
    V: torch.Tensor  # (n, d) values


def make_qkv(
    n: int = 4,  # sequence length
    d: int = 6,  # hidden dimension
) -> QKV:
    """Create hidden states and projections shared by all variants."""
    H = torch.rand(n, d)
    W_Q = torch.rand(d, d)
    W_K = torch.rand(d, d)
    W_V = torch.rand(d, d)

    # Follow PyTorch's nn.Linear convention: (out_features, in_features).
    Q = H @ W_Q.T
    K = H @ W_K.T
    V = H @ W_V.T

    return QKV(H=H, Q=Q, K=K, V=V)


class LinearAttention(ABC):
    """Common interface implemented by each linear-attention variant."""

    def __init__(self, qkv: QKV) -> None:
        self.H = qkv.H
        self.Q = qkv.Q
        self.K = qkv.K
        self.V = qkv.V
        self.n, self.d = self.Q.shape

    def chunks(self, C: int):
        assert C > 0 and self.n % C == 0
        # C is the chunk size; every returned matrix has shape (C, d).
        return zip(self.Q.split(C), self.K.split(C), self.V.split(C))

    @abstractmethod
    def parallel(self) -> torch.Tensor:
        """Compute every output with the parallel form."""

    @abstractmethod
    def recurrent(self) -> torch.Tensor:
        """Compute outputs by updating one recurrent state."""

    @abstractmethod
    def chunkwise(self, C: int) -> torch.Tensor:
        """Compute outputs in chunks of C tokens."""
