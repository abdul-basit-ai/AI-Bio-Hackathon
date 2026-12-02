| model | C_PP7 | C_MS2 | C_Qb | D_PP7 | D_MS2 | D_Qb |
|---|---|---|---|---|---|---|
| agnostic_rg_unseen_pooled (PRIMARY) | 0.407 (3 seed, sd 0.007) | 0.459 (3 seed, sd 0.003) | 0.449 (3 seed, sd 0.013) | 0.401 (3 seed, sd 0.007) | 0.451 (3 seed, sd 0.009) | 0.426 (3 seed, sd 0.009) |
| agnostic_rg_global (control) | 0.405 (1 seed, sd n/a) | 0.457 (1 seed, sd n/a) | 0.448 (1 seed, sd n/a) | 0.367 (1 seed, sd n/a) | 0.454 (1 seed, sd n/a) | 0.435 (1 seed, sd n/a) |
| existing rel_bbbp_none_head (z target, no scalars) | 0.383 (1 seed, sd n/a) | 0.409 (1 seed, sd n/a) | 0.380 (1 seed, sd n/a) | 0.378 (1 seed, sd n/a) | 0.406 (1 seed, sd n/a) | 0.372 (1 seed, sd n/a) |
| existing sage_big_rg_scal (id embedding, NOT valid for held-out protein) | 0.443 (3 seed, sd 0.009) | 0.487 (3 seed, sd 0.007) | 0.468 (3 seed, sd 0.007) | 0.422 (3 seed, sd 0.011) | 0.467 (3 seed, sd 0.005) | 0.451 (3 seed, sd 0.007) |

| model | held-out PP7 | held-out MS2 | held-out Qb | mean |
|---|---|---|---|---|
| existing agnostic_scal (rel, identity inverse; 3 seeds) | 0.332 (3) | 0.331 (3) | 0.388 (3) | 0.350 |
| agnostic_rg_unseen_pooled | 0.354 (1) | 0.333 (1) | 0.384 (1) | 0.357 |
| agnostic_rg_global | 0.360 (1) | 0.295 (1) | 0.362 (1) | 0.339 |
