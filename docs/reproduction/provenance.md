# Experiment provenance

| Component | Source revision |
| --- | --- |
| Upstream RLinf | `e7609d4c9e2f33c5ffc10b67c61c8e4b73208b45` |
| RoboTwin 2.0 + π0.5 source recipe | `a2ea251647780d5ee545eab1a9d712500353ebbe` |
| LIBERO + GR00T N1.5 main recipe | `d4f0974cdbb65c69a89b9cf4c9ca14912cb96292` |
| LIBERO recovery and adaptive R4 base | `3dc533abafe1fb7d89c1777aaff5e7f80b0ead5f` |

The release brings both experiment lines into one checkout and retains their
original Git history. Its model, simulation, and distillation implementations
come from the revisions above.

The archived LIBERO R4 runs used the latter revision with a worktree patch.
The retained tracked diff matches the run records
(`d5aadb4e42977d7fde8e4586d8e166253f71cde6e8fdc2e079bb2cbad0ee44cc`, SHA-256).
The release includes the adaptive R4 recipe, with 320 optimizer updates and a
checkpoint every 40 updates over 80 rollout rounds.

| Setting | RoboTwin 2.0 + π0.5 | LIBERO + GR00T N1.5 |
| --- | --- | --- |
| Trajectories per round | 32 | 64 |
| Samples per student update | 256 | 512 |
| Learning rate | 1e-5 | 3e-5 |
| Main seeds | 0, 1 | 0, 1 |
| Main methods | Uniform R1/R2, adaptive R1/R2 | Uniform R1/R2, adaptive R1/R2 |
| Supplementary sensitivity | Adaptive R1/R2/R4 | Adaptive R1/R2/R4 |
| Main result endpoint | Round 40 | Round 80 |

The public RoboTwin scene manifests replace local paths in the provenance
fields and recalculate the manifest digests. Scene seeds, task instructions,
and simulator-content fingerprints remain the same.

CPU validation covers the production configuration builders, both frozen
RoboTwin scene manifests, the analytic KL loss, microbatch loss scaling,
rollout allocation and resume behavior, and the LIBERO suite catalog.
The pinned student resources and all four LIBERO teacher file digests were
checked against the public Hugging Face revisions.

The rollout worker seeds its rank-local stream before model initialization for
RoboTwin and after initialization for LIBERO, matching the source recipes.
Saved run configurations confirm the reported learning settings for RoboTwin,
the local LIBERO main runs, and both LIBERO adaptive R4 seeds. The LIBERO main
seed 0 delivery contains suite-level evaluation aggregates.

The RoboTwin release guide uses the portable Blackwell profile. Historical
runs used a mixture of actor microbatch sizes, memory settings, and recovery
paths. The release fixes the learning and evaluation protocols while allowing
hardware-specific batching through the machine JSON.

The integrated branch still requires a train/save/independent-evaluation
smoke test on each target runtime before using it for a full reproduction run.
