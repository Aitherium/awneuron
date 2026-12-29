# awneuron

Parallel auto-firing cognitive neuron swarms for agentic systems.

`awneuron` selects and fires lightweight specialist neurons in parallel **before** an LLM or planner acts — gathering live, grounded signals from across the `aw*` brick stack so the model starts with verified context instead of guessing:

- **`awpredict`** — world-model risk and rollout scores
- **`awm`** — scoped persistent memory recall
- **`awgraph`** — AST code call-graph callers/callees and blast radius
- **`awgit`** — shared worktree status, leases, and recent semantic edit-ops
- **`awrecurse`** — chunked recall over files larger than the context window
- **`awrepl`** — stateful Python live-object probes
- **`awrise`** — scheduled routines and wake verdicts

## Install

```bash
# Core swarm runner (zero required dependencies)
pip install awneuron

# With all 7 cognitive brick integrations
pip install 'awneuron[all]'
```

## Quickstart

```bash
# List registered default cognitive neurons
awneuron list

# Fire matching neurons in parallel for a prompt / task
awneuron fire "check auth callers and recent git changes" --cwd .

# Verify swarm wiring and installed brick availability
awneuron doctor
```

## Links

- Repository: https://github.com/Aitherium/awneuron
- Stack integration guide: https://developer.aitherium.com/developers/aw-stack-integration

License: Apache-2.0
