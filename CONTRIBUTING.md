# Contributing to RoboMOPD

Use the [LIBERO quick start](docs/reproduction/libero.md) to reproduce a training
or evaluation issue. Include the Git revision, runtime profile, GPU model, and
the exact command or config overrides when reporting a problem. The
[custom LIBERO guide](docs/reproduction/custom-libero.md) covers changes to
checkpoints, rollout budgets, and allocation.

Open pull requests against this repository's `main` branch. Describe the
behavior change and the checks you ran. Include tests and documentation for
changes to the public entry points. Use a Conventional Commits subject and
sign off your commits with `git commit -s`.

The [CPU workflow](.github/workflows/ci.yml) lists its Python dependencies
and commands for testing the paper configs, distillation, allocation, and
checkpoint recovery. For changes to the rollout or inference path, run the
documented GPU smoke test and report the hardware and runtime profile.
