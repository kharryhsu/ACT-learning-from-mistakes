# Experiments

Record of the method comparison: the seeds, each task's runs with the exact commands, and the
results. Why it is designed this way: `docs/DECISIONS.md`. The earlier pilot is archived in
`data_manifest.md`; no models or data from it are reused here.

## Seed ranges

The same on every task (`docs/DECISIONS.md#rollout-sets`, `#determinism`). Never mix ranges. The
eval argument `seed = k` starts episodes at 100000 x (1 + k).

| Seeds | `seed` arg | Use |
|---|---|---|
| below 100000 | n/a | base demos (downloaded, or recollected by the task owner) |
| 100000 and up | 0 | test list, frozen: `intervention/seed_lists/<task>_test.txt` |
| 200000 and up | 1 | task selection: screening rollouts and the expert takeover test |
| 300000 and up | 2 | set A (base ACT, expert check on) |
| 400000 and up | 3 | set T (base ACT, expert check on) |
| 500000 and up | 4 | collection list, frozen: `intervention/seed_lists/<task>_collection.txt` |

Each frozen list holds the candidate seeds the expert solved in two separate
checks, one seed per line, in run order; evals and collection run on them with the expert check off.

## Tasks

One section per task, `## <task>`, kept by the task's owner. Record each step with its exact
commands, machine, git commit and outcome, as it happens: screening, the expert and its takeover test
(`#expert-quality`), the base-demo choice (`#base-demos`), the base checkpoint id, the frozen lists,
sets A and T, $\theta$, $K$ and $L_{\text{ACT}}$, the computed budget levels (`#budget-levels`), each collection, and
each trained model and its eval.

## click_bell

- **Owner / machine:** harry, meow1 (training on meow3)
- **Git commit:** `234c709` (`dev-harry`)
- **Step 1 screening** (seeds `200000-200049`, `demo_clean`,
  pilot ACT 18750 steps on 50 downloaded demos):
  - Command: `bash scripts/eval_policy.sh multitask
    --config /tmp/screen_click_bell.yml --policy-name ACT
    --ckpt-name demo_clean-click_bell-aloha_agilex-joint-0
    --env-cfg-type arx_x5 --policy-conda-env act
    --eval-env-conda-env RoboTwin --action-type joint
    --task-config demo_clean --seed 1 --test-num 50`
  - Outcome: **35/50 = 70.0%** (50/50 expert check pass,
    2404 s on meow1 GPU 5).
- **Step 2 stage-aware expert**
  (`intervention/experts/click_bell.py`):
  - Mid-episode takeover test (seeds `200000-200029`,
    random `t` in `[25, 120]`, meow1 GPU 4):
    30 episodes (`12` ACT success before `t`, `18` handovers,
    handover `xy` offset `1.0-5.1 cm`, `dz` `8.2-11.9 cm`):
    **plan_ok 18/18, recovery 18/18 (100%)**,
    including **6/6** for late handovers (`t >= 60`).
  - Base-demo check (seeds `0-9` from initial state, meow1
    GPU 3): **10/10** (`plan_ok=True, success=True`). Step-0
    moves match `play_once`, so we keep the 50 downloaded
    `demo_clean` demos (`L_demo = 77.1`, min `74`, max `86`,
    frame budget `F = 20 * L_demo = 1542`).
- **Step 3 base model** (trained on meow3 GPU 1, `act-rocm`):
  - Checkpoint id: `demo_clean-click_bell-aloha_agilex-joint-0`
  - Synced `policy_last.ckpt` + `dataset_stats.pkl` to meow1.

  ```bash
  # Data prep (meow3, act-rocm)
  cd XPolicyLab/policy/ACT
  bash process_data.sh demo_clean click_bell aloha_agilex joint

  # Train (meow3, act-rocm)
  cd /tmp2/b13902061/wt/harry
  CUDA_VISIBLE_DEVICES=1 python intervention/train_act.py demo_clean click_bell aloha_agilex joint --steps 18750
  ```

- **Step 4 frozen seed lists and sets A/T**
  (commit `dbaa763`, `demo_clean-click_bell-aloha_agilex-joint-0`):
  - Test list (meow1 GPU 5): **200/201** kept -> `intervention/seed_lists/click_bell_test.txt`.
  - Collection list (meow1 GPU 0): **400/400** kept -> `intervention/seed_lists/click_bell_collection.txt`.
  - Set A (meow1 GPU 5, seeds `300000+`): **81/100** succeeded, `0` skipped; synced `runs/click_bell/A` to meow3.
  - Set T (meow1 GPU 0, seeds `400000+`): **69/100** succeeded, `0` skipped, `L_ACT = 52.0`; synced `runs/click_bell/T` to meow3.

  ```bash
  CKPT=demo_clean-click_bell-aloha_agilex-joint-0

  # Frozen seed lists (meow1, RoboTwin env)
  CUDA_VISIBLE_DEVICES=5 python intervention/build_seed_lists.py click_bell test
  CUDA_VISIBLE_DEVICES=0 python intervention/build_seed_lists.py click_bell collection

  # Set A: server (meow1 GPU 5, act env), then client (RoboTwin env)
  CUDA_VISIBLE_DEVICES=5 python intervention/policy_server.py RoboTwin click_bell $CKPT arx_x5 joint 2 18091
  CUDA_VISIBLE_DEVICES=5 python intervention/run_rollouts.py click_bell A $CKPT --port 18091 --rollouts 100

  # Set T: server (meow1 GPU 0, act env), then client (RoboTwin env)
  CUDA_VISIBLE_DEVICES=0 python intervention/policy_server.py RoboTwin click_bell $CKPT arx_x5 joint 3 18092
  CUDA_VISIBLE_DEVICES=0 python intervention/run_rollouts.py click_bell T $CKPT --port 18092 --rollouts 100
  ```

- **Disagreement gate's threshold** (sweep on T, meow3, CPU only, commit `ffcaecc`;
  writes `runs/click_bell/sweep/`):
  - **$\theta = 1.05$, $K = 20$** (rounded from 1.04975; the same rollouts fire on T and A).
  - T: fires on 29/31 failures and 1/69 successes. A, not used to choose it: 16/19 and 0/81.

  ```bash
  python intervention/sweep_thresholds.py click_bell --l_demo 77.1
  ```

- **Risk gate's model and threshold** (trained on A, swept on T; meow3, CPU only, commit `720423e`;
  writes `runs/click_bell/risk_model/` and `runs/click_bell/sweep/`):
  - Model: L2 weight 0.3. Held-out on A, the AUC between rollouts at the same step is 0.88-0.91 from
    step 0 to 50. Timer check: mean $p$ on successes goes from 0.16 (step 0) to 0.22 (step 50), far
    below $\theta$.
  - **$\theta = 0.51$, $K = 19$** (rounded from 0.5057; the same rollouts fire on T).
  - T: fires on 30/31 failures and 3/69 successes, on 27 of the 30 at step 18, the earliest that
    $K = 19$ allows: the model mostly recognises hard starting scenes.

  ```bash
  python intervention/risk_model.py click_bell
  python intervention/sweep_thresholds.py click_bell --l_demo 77.1
  ```
