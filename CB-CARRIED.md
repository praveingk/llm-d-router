# releases/cb-2026.12.18

This branch is upstream `llm-d/llm-d-router` main at `4b3e4457` (2026-12-17, #5431) plus the commits below. It
carries only what a CB production deployment needs. Every pick of `releases/cb-2026.12.12` that has merged upstream is
in the base in its merged form: #4918 and #4525, plus #4466, #4416, #4462, #4807, #4781 and #4813 from
`releases/cb-2026.12.01`.

Rules: add a fix with `git cherry-pick -x` and a row here. Prefer commits that are merged or open upstream PRs,
taken at their current head. When a row's PR is in the base this branch sits on, the next branch drops it.

| Commit | Upstream | Used by |
| --- | --- | --- |
| feat(kvevents): index sliding-window groups in a separate window index | [#3875](https://github.com/llm-d/llm-d-router/pull/3875), open, squashed at head `e5d7228c` | Inkling: a sliding-window block can be evicted while the full-attention prefix stays cached |
| Check hybrid cache windows before crediting prefix hits | [#5355](https://github.com/llm-d/llm-d-router/pull/5355), open, head `156c4306` | Inkling: a prefix is reusable only if every required group has the history it needs |
| fix(kvcache): use the full prompt length for draft windows | [#5428](https://github.com/llm-d/llm-d-router/pull/5428), open, head `a3174ae2` | Inkling: a partial block can supply enough draft history to make a prefix reusable |
| fix(epp): account for P2P pulls in prefill load | [#5375](https://github.com/llm-d/llm-d-router/pull/5375), open, head `6b0d6f5a` | GLM and DeepSeek prefill workers are charged the transfer cost of pulled tokens plus the remaining suffix, not the whole local miss |

The base brings in #5431. In `tokens` and `hybrid` modes, `concurrency-detector` caps each endpoint's token load
at its `maxTokenConcurrency` before it enters pool saturation. Token-based prefill admission needs this: without
the cap, one large cold prompt on one endpoint saturates the whole pool.

Dropped, as on `releases/cb-2026.12.12`: the `filter` label on `llm_d_epp_prefix_gpu_miss_tokens_total`, proposed
upstream as llm-d/llm-d-router#5244.

## Moving a config from releases/cb-2026.12.01

These notes are the same as on `releases/cb-2026.12.12`, plus the upstream changes since 2026-12-01 that affect
existing configs.

- Coordinator `pipeline.use_openai_format` is deprecated (#4599). `true` is the default `worker_format:
  passthrough`, so delete it.
- EPP request bodies are capped (GHSA-5xfj-g3gh-h2jh):
  - `--max-request-body-size`: 32 MiB per request.
  - `--request-body-memory-limit`: GOMEMLIMIT/16 across requests, held while queued in flow control.
  - `--request-body-timeout`: 60s.

  Raise the per-request cap where prompts are larger. Inkling g13 sets 128MiB.
- `replaySocketPort` is deprecated, and the EPP no longer requests KV-event replays (#4982, #4983).
- `prefix-cache-affinity-filter`:
  - `ttftEstimate` defaults to `full` (#4971).
  - `full` adds a queue wait (#3421), which is off unless `maxNumSeqs > 0` or KV usage reaches
    `queueWaitKVCacheThreshold` (0.95).
  - `maxColdKVCacheUsage` (default 0.85) keeps `load_override` off nearly full endpoints (#5103).
- A `pluginRef` listed twice in one scheduling profile is rejected at startup (#5082).
- `utilization-detector` is rejected as a screener rendezvous guard (#5073).
