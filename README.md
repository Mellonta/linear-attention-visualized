# Linear Attention, Visualized

Educational PyTorch implementations for [Linear Attention, Visualized](https://snowchord.com/blog/linear-attention-visualized/).

<a href="https://snowchord.com/blog/linear-attention-visualized/">
  <img src="https://snowchord.com/blog/linear-attention/og-card.png" alt="Linear Attention, Visualized" width="720">
</a>

The repository covers Naïve linear attention, RetNet, Mamba-2, DeltaNet, Gated DeltaNet (GDN), Gated Delta Product (GDP), Gated Linear Attention (GLA), and Kimi Delta Attention (KDA).

`common.py` defines the shared inputs and interface. Each linear-attention file implements its parallel, recurrent, and chunkwise forms and is otherwise self-contained. The exception is `gdp.py`, which reuses `gdn.py` to express GDP as GDN over a virtual sequence.

Run any file to verify that its three forms produce the same result:

```bash
python naive.py
```
