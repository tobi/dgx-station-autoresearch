# DGX Station inference

Build Rust/native CUDA providers only for demonstrated workloads on this machine. Aim for a persistent, deadlock-free Blackwell megakernel; keep fusion only when matched measurements win. Optimize interactive latency and concurrent coding throughput together, without sacrificing serving features, fairness, cancellation or prefix reuse.

Never stop, restart or reconfigure live services without explicit operator approval; never change device/MIG state. Check live headroom before allocating. Enforce fixed UUIDs before CUDA initialization: GB300 ATS only, except d1 in its own RTX-only process with display reserve. No hardware, tuning or checkpoint overrides. Use fixed models/ symlinks only; never download, modify or commit checkpoints.

Preserve native precision, exact attention/cache and target sampling distribution. Budget useful concurrent KV and safety headroom. Support full native context; reduce only for measured speed, never below 500,000 tokens per request including generation (decision-only d1: 32,768). Reject overflow, never truncate.

Every test/benchmark via ./scripts/run_test_cycle.sh (300 s max; --command for custom checks). Preserve receipts and unrelated work. Protocol changes need TLA+, broken mutations, Rust conformance traces and just verify-specs / just test within the cap. Gate execution changes on numerical reference and real outputs including long-context and tool use. Record baseline, controlled workload, correctness, resources, per-stream and aggregate performance, decision and missing measurements. Never substitute probes or estimates for validated results.
