# Overlapping Prefill seed copies

This branch tests `--prefill-seed-overlap`: stage the same experts as `--prefill-seed`, but copy the completed layer's weights on one worker while Metal reads that layer's staging bank. Join before the bank is reused. No page aliases or additional expert reads. The default cache policy is unchanged.

## Same-token A/B on M4 Mac mini (16 GB)

One 2,049-token prompt, 16 forced Decode steps, the same 5.5 GB cache budget and three runs per mode in rotating order:

| Metric | No seeding | Synchronous | Overlapped |
|---|---:|---:|---:|
| First Decode step hits | 0/320 | 252/320 | 252/320 |
| Prefill expert reads | 39.53 GB | 39.53 GB | 39.53 GB |
| Decode expert reads (16 steps) | 3.34 GB | 1.89 GB | 1.89 GB |
| Median end-to-end | 23.17 s | 22.96 s | 22.91 s |
| Total seed work, range | — | 337–543 ms | 315–588 ms |
| Exposed seed time, range | — | 337–543 ms | 0.63–213 ms |

All 17 logits hashes and greedy outputs matched. Decode stayed at 41 waits. The overlapped version did **not** reliably meet a 100 ms exposed-latency target, and the total copy time was never below 100 ms. That is why this remains an experiment.

```sh
sh tools/build_qwen4.sh
python3 tools/test_seed_memory.py build/qwen4-runner prompt.json forced.json build/seed-overlap-ab
```

Supply a 2,049-token prompt ID array and a 16-token forced-decode array. The script runs fresh processes and verifies the logits, read counts, seeded entries and wait counts on the supplied prompt. Neither private prompts nor raw benchmark logs are included.
