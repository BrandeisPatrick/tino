# Matching the pretrained pair

**I01 • 2027-01-02.** The original [400M versions](../../plan/sources.json) report matching width 1,024, inner size 2,624, 28 layers, 16 heads, 50,368 vocabulary entries and the same attention schedule. The [configuration snapshot](../artifacts/public-pins.json) distinguishes causal and bidirectional attention. [Source inspection](literature.md#implementation-evidence) supports the projection shapes. No weights were loaded.

A rank-r adapter on a matrix with input a and output b has r(a+b) parameters. Let d be width and f inner size. For rank 16 on 28 layers, the attention output and two gated-MLP matrices contribute 16 × 28 × (4d + 3f). A single fused QKV adds 16 × 28 × 4d. Three independent Q, K and V factors add 16 × 28 × 6d.

| Candidate | Adapter weights | With identical width-256 decision heads |
| --- | ---: | ---: |
| Encoder, single fused update | 7,196,672 | 7,721,472 |
| Encoder, three independent updates | 8,114,176 | 8,638,976 |
| Decoder, separate Q/K/V | 8,114,176 | 8,638,976 |

Recommend independent blocks inside the fused layer. A single higher rank shared across Q/K/V would impose a different constraint. The [fixture](../../tests/test_phase1_pair.py) compares three explicit products with a grouped update, checks zero initialization and isolates one block. The head assumption is two affine 1,024-to-256 maps, including biases. Exact parity here concerns counts and toy products. Actual model loading, projection layout, gradient flow, mask wiring, padding tolerance and runtime parity remain unverified.

**I03.** Public [file metadata and tokenizer settings](../artifacts/pair-files.json) at both pins agree on the tokenizer.json object, special token map, pad token and five reserved IDs 50285–50289. Wrapper files differ. Only the decoder wrapper declares automatic BOS, and the reported length limits differ. Use explicit handling of special tokens and compare actual untruncated token IDs and positions across the two wrappers before any live pair. Neither the model binaries nor the tokenizer.json vocabulary was fetched.
