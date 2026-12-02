# Failed and skipped experiments

- OMNI_B3_aborted_nocache_warm_bs32_lr1e5 | B | seed 42 | Failed | e12_a12 first attempt, killed by host OOM during epoch 1
- OMNI_B3_aborted_cold_nocache | B | seed 42 | Skipped | cold head from scratch with live block, lr 3e-4 head, killed: head undertrained (val 0.10-0.15 after 1.5 epochs)
- OMNI_B3_aborted_bs128_warm | B | seed 42 | Skipped | warm head bs128 lr 1e-6/3e-5, killed after 0.5 epoch at val 0.274 once head-only control showed same drop
- OMNI_B3_aborted_hf_lr1e6 | B | seed 42 | Skipped | head frozen block lr 1e-6, killed at val 0.29
- OMNI_B3_aborted_cold_lr3e6 | B | seed 42 | Skipped | planned lr 3e-6 sweep point, dropped to save time (I/O bound)
- OMNI_B2_aborted_wsum_oom | B | seed 42 | Failed | wsum over 5-6 layers killed by host OOM before memory-lean loader; rerun succeeded as OMNI_B2_wsum_spread
