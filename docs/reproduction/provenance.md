# LIBERO experiment provenance

| Component | Source revision |
| --- | --- |
| Upstream RLinf | `e7609d4c9e2f33c5ffc10b67c61c8e4b73208b45` |
| LIBERO + GR00T N1.5 main recipe | `d4f0974cdbb65c69a89b9cf4c9ca14912cb96292` |
| LIBERO recovery and adaptive R4 base | `3dc533abafe1fb7d89c1777aaff5e7f80b0ead5f` |

The public recipe uses the model, simulator and distillation implementations
from the revisions above.

The archived LIBERO R4 runs used the latter revision with a worktree patch.
The retained tracked diff matches the run records
(`d5aadb4e42977d7fde8e4586d8e166253f71cde6e8fdc2e079bb2cbad0ee44cc`, SHA-256).
The release includes the adaptive R4 recipe, with 320 optimizer updates and a
checkpoint every 40 updates over 80 rollout rounds.

| Setting | LIBERO + GR00T N1.5 |
| --- | --- |
| Trajectories per round | 64 |
| Samples per student update | 512 |
| Learning rate | 3e-5 |
| Main seeds | 0, 1 |
| Main methods | Uniform R1/R2, adaptive R1/R2 |
| Supplementary sensitivity | Adaptive R1/R2/R4 |
| Main result endpoint | Round 80 |

Configuration tests cover the analytic KL loss, microbatch scaling, rollout and
query allocation, checkpoint recovery, and the LIBERO suite catalog. The
student and teacher file digests were checked against the pinned Hugging Face
revisions.

The Ampere/Ada profile passed a fresh installation and a FlashAttention GPU
check. A four-GPU smoke test with 16 trajectories per round and batch size 128
completed training, checkpoint save and resume, and independent evaluation
of the resumed student on all four suites.
