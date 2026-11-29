# Context-MLP controlled follow-up — DRAFT, not training admission

This draft tests whether the existing MLP benefits from the same fixed multiscale inputs or explicit regional routing that were useful in descriptive matched tree contrasts. It is adaptive research on previously seen development data. It does not establish that the tree effects transfer to MLP, and it makes no claim of an independent test result or global optimum.

The predeclaration is [search_context_mlp_followup.json](/home/ojuis/flood-rescue-planner/search_context_mlp_followup.json). The only implemented code is [pure model/batching/equivalence helpers](/home/ojuis/flood-rescue-planner/tools/context_mlp_models.py) and their [synthetic tests](/home/ojuis/flood-rescue-planner/tools/test_context_mlp_models.py). No trainer or controller has been changed. Real fitting still requires separate branch admission and both existing worker slots to be idle before this follow-up is scheduled.

## Fixed reference and three additions

Every branch's own feasible MLP ranking selects the recipe `nn-pixel_mlp_wide-fast`; each source candidate, selection hash and recipe is recorded independently. The source candidate happens to be `@32/regional` in branches 0, 1, 2 and final. This agreement permits physical reuse of trajectories; it does not confer cross-branch admission by itself.

| Arm | Input channels | Domains | Parameters per domain | Three-seed prediction complexity |
|---|---:|---|---:|---:|
| raw5-pooled reference, reused without refit | 5 | pooled | 32,385 | 97,155 |
| multiscale45-pooled, new | 45 | pooled | 39,425 | 118,275 |
| raw5-experts, new | 5 | east / west | 32,385 | 194,310 |
| multiscale45-experts, new | 45 | east / west | 39,425 | 236,550 |

The raw5-pooled reference reuses the frozen original three-seed predictions at epochs 8, 32 and 64. It is never rerun merely to populate a comparison cell. Each added arm has seeds 20261129/30/31 and a single 64-epoch trajectory retaining checkpoints 8/32/64. That is nine arm/seed scheduling units, containing fifteen domain models, if subsequently admitted. There is no current authorization to run any of them.

## Data and initialization controls

Only the five declared original training arrays are opened. The fixed population remains 571 training tiles, two original core patches per tile, 256 original points per patch: 1,142 patches and 292,352 supervised points. No new supervision pixels, point permutations, class balancing or augmentation are introduced.

Original tree features are reshaped from `[292352,45]` to `[1142,256,45]` in original C-order; labels remain the original float32 `[1142,256]` targets. The packed Conv2d input is contiguous `[N,C,1,256]`. Every raw-five point must equal the frozen NN's `batch` plus central-core `gather` exactly, including row, channel, coordinate and label ordering. Context columns retain the frozen input-mask statistics; labels never define their neighborhoods.

The original wide-MLP factory is called before widening. Its first five input weights, bias and every later parameter are preserved bitwise. The added forty input-channel weights are zero. The factory's post-initialization RNG state is preserved. East/west experts are initialized separately with the same seed, yielding identical initial weights, and would receive separate AdamW states.

Data and parameters have bitwise equivalence gates. Widening the input dimension can select another floating-point Conv2d kernel, so initial logits are checked for numerical equivalence without promising bitwise output equality. No real-data forward, backward or optimizer step is part of the data-equivalence check.

## Future trainer sequence

1. Refuse fitting while the protocol remains DRAFT or a source-bound branch admission is absent. Validate all protocol, manifest, helper, train-array, base-reference and own-branch recipe hashes. Require the train-equivalence receipt to match the exact proposed sources.
2. Acquire an existing global worker slot using the same total-two-process scheduling mechanism. Admission to this stage requires the prior workloads to have vacated both slots; do not start a new untracked process or alter the existing controller.
3. For each admitted arm/seed, construct the declared pooled model or same-seed expert pair. Create AdamW using the original constructor defaults, peak LR 0.003 and weight decay 0.0001. Reuse frozen BCE and learning-rate functions: two-epoch warmup, 64-epoch cosine cycle, minimum LR 0.00001.
4. At each one-based epoch, generate exactly `torch.randperm(1142, generator=torch.Generator().manual_seed(seed+epoch))`. For experts, stable-filter that global order by patch region, then form batches of 16 separately for east and west. Do not shuffle each domain afresh, filter by class, omit a partial batch, or pad a batch with repeated examples.
5. Apply the original loss mean and update sequence. Log per-domain patch/point exposure, number of optimizer steps, final partial-batch size, seed, epoch and loss. A future fit-only probe must be fixed from training rows and declared before fitting; it cannot authorize stopping or selection from development labels.
6. Save model/optimizer/RNG/epoch/configuration/arm/domain/source-binding/branch-origin metadata at epochs 8/32/64. Expert-pair completion requires both domains at the same checkpoint. Resume must retain the original optimizer and schedule position, and partial outputs must not be mistaken for a complete trajectory.
7. In a separate prediction stage, compute probabilities from every seed, route experts by explicit region and average all three seeds. Only then may an inner-only selector compare checkpoints/policies within each admitted branch against the frozen reference and deployment guard. The final branch is separately labeled all-development selection. No outer-label access is allowed before all outer-branch decisions and thresholds are frozen.

Proposed training and prediction artifacts remain under the independent context-MLP output directory. The future trainer must not modify the original cache, bank, models, worker or controller.

The existing full predictor/evaluator/verifier reject an unknown family and are not compatible adapters for these arms. A separate source-bound prediction/sealing/evaluation adapter is required for `context_mlp_seed_ensemble`, with complexity computed from actual parameter count × three seeds × domains. The current supervision controller remains at inner diagnostics; adding a family to a generic ranking table does not authorize routing it through old full-stage tools.

## Epoch and optimizer-step accounting

Manifest metadata yields 536 east patches and 606 west patches. Pooled training has 72 optimizer updates per epoch, with a final batch of 6 patches. East has 34 updates (last batch 8); west has 38 (last batch 14). The experts' aggregate is also 72 updates per epoch in this particular dataset, but each expert receives only its own 34 or 38 updates, not 72. These are 2,176 and 2,432 updates respectively over 64 epochs, versus 4,608 for the pooled model. Expert model count, optimizer state, per-model exposure and partial-batch loss weighting are therefore not held equal to pooled training; they must be reported as part of the domain-arm intervention.

A synthetic counterexample with 17 patches per region also verifies that expert aggregate step counts can differ from pooled counts: 4 versus 3. The implementation must compute counts rather than assume equality from epoch count.

## Evidence and remaining gates

The [train-only equivalence receipt](/home/ojuis/flood-rescue-planner/results/attachment1-search/context-mlp/train-equivalence-verification-v3.json) records all input hashes, paired raw-five digests, 292,352 point/label checks and representative epoch-order hashes for every seed. It is data-equivalence evidence, not training admission.

The descriptive final-branch tree contrasts are west-F1 median +0.0379711885 for pooled→experts and +0.0319628367 for raw→multiscale. The existing fast MLP's best-policy 32→64 comparison is −0.0024614833. These observations motivate the low-cost representation/domain probe; they do not justify automatically extending optimization.

No 128-epoch continuation is preapproved. A subsequent own-branch inner comparison and a separately specified extension admission would be required, including a declared trigger threshold and schedule/optimizer semantics. No data-gradient budget increase or additional fit is promised by this draft.
