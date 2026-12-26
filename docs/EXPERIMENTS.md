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

- **Step 5 collection (partial: `moredemos`, `uniform`, `disagreement`; `risk` pending)**
  (meow1, commit `e167281`, base checkpoint `demo_clean-click_bell-aloha_agilex-joint-0`, target $F = 1542$ frames; synced all three `runs/click_bell/collect_*` to meow3):
  - `moredemos` (meow1 GPU 0, no server): `1595` frames, `26` takeovers, `26` rollouts, `0` failed corrections, `0` seeds skipped.
  - `uniform` (meow1 GPU 3, `L_ACT = 52`): `1552` frames, `35` takeovers, `38` rollouts, `0` failed corrections, `0` seeds skipped.
  - `disagreement` (meow1 GPU 3, $\theta = 1.05, K = 20$): `1566` frames, `42` takeovers, `200` rollouts, `0` failed corrections, `0` seeds skipped.

  ```bash
  CKPT=demo_clean-click_bell-aloha_agilex-joint-0

  # moredemos (meow1 GPU 0, RoboTwin env, no policy server)
  CUDA_VISIBLE_DEVICES=0 python intervention/collect.py click_bell --method moredemos --frames 1542

  # uniform and disagreement: server (meow1 GPU 3, act env), then client (RoboTwin env)
  CUDA_VISIBLE_DEVICES=3 python intervention/policy_server.py RoboTwin click_bell $CKPT arx_x5 joint 4 18093
  CUDA_VISIBLE_DEVICES=3 python intervention/collect.py click_bell --method uniform --checkpoint $CKPT --port 18093 --l_act 52 --frames 1542
  CUDA_VISIBLE_DEVICES=3 python intervention/collect.py click_bell --method disagreement --checkpoint $CKPT --port 18093 --theta 1.05 --K 20 --frames 1542
  ```

- **Step 6 cuts (`frames` unit)** (meow3, `act-rocm`, CPU only, commit `e167281`; writes `runs/click_bell/cuts.csv` and `data/cut_<method>_frames/click_bell/`):
  - `cut_moredemos_frames`: `26` rollouts, `26` takeovers (`0` failed), `1542` frames (`0` failed).
  - `cut_uniform_frames`: `38` rollouts, `35` takeovers (`0` failed), `1542` frames (`0` failed).
  - `cut_disagreement_frames`: `200` rollouts, `42` takeovers (`0` failed), `1542` frames (`0` failed).

  ```bash
  python intervention/cut_budget.py click_bell frames --methods moredemos uniform disagreement
  ```

- **Step 7 training (`frames` unit)** (meow3 GPU 1, `act-rocm`, commit `e167281`, shared recipe `18750` steps; synced `policy_last.ckpt` + `dataset_stats.pkl` to meow1):
  - `cut_moredemos_frames-click_bell-aloha_agilex-joint-0`: `76` episodes (`5397` frames), final loss `0.0519`.
  - `cut_uniform_frames-click_bell-aloha_agilex-joint-0`: `85` episodes (`5397` frames), final loss `0.0497`.
  - `cut_disagreement_frames-click_bell-aloha_agilex-joint-0`: `92` episodes (`5397` frames), final loss `0.0499`.

  ```bash
  for DS in cut_moredemos_frames cut_uniform_frames cut_disagreement_frames; do
    (cd XPolicyLab/policy/ACT && bash process_data.sh $DS click_bell aloha_agilex joint)
    CUDA_VISIBLE_DEVICES=1 python intervention/train_act.py $DS click_bell aloha_agilex joint --steps 18750
  done
  ```

- **Step 8 eval (`frames` unit + base)** (meow1 GPU 0, commit `e167281`, first 100 seeds of `intervention/seed_lists/click_bell_test.txt`, `0` skipped):

  | Checkpoint | Success | vs base (`fixed` / `broke`) |
  |---|---|---|
  | `demo_clean-click_bell-aloha_agilex-joint-0` (base) | **71/100 (71.0%)** | - |
  | `cut_uniform_frames-click_bell-aloha_agilex-joint-0` | **84/100 (84.0%)** | +13 (`22` fixed, `9` broke) |
  | `cut_disagreement_frames-click_bell-aloha_agilex-joint-0` | **90/100 (90.0%)** | +19 (`26` fixed, `7` broke) |
  | `cut_moredemos_frames-click_bell-aloha_agilex-joint-0` (ref) | **95/100 (95.0%)** | +24 (`24` fixed, `0` broke) |

  ```bash
  # Per DS in demo_clean cut_moredemos_frames cut_uniform_frames cut_disagreement_frames:
  CKPT=${DS}-click_bell-aloha_agilex-joint-0
  # Server (meow1 GPU 0, act env), then client (RoboTwin env)
  CUDA_VISIBLE_DEVICES=0 python intervention/policy_server.py RoboTwin click_bell $CKPT arx_x5 joint 0 18095
  CUDA_VISIBLE_DEVICES=0 python intervention/run_rollouts.py click_bell eval $CKPT --port 18095 --rollouts 100
  ```

## place_burger_fries

- **Expert grip bug and the redone rollouts** (2026-12-26):
  - **The bug:** the expert took a gripper closed beside an object for one holding it, skipped the grasp and
    carried nothing to the tray. 10 of the 15 failed takeovers in the original collections hit it, 8 of them the
    risk gate's.
  - **The fix** (`47af971`): after the 8 cm lift, grasp again if the object rose less than 4 cm. A missed grasp
    costs about 14 frames of empty lift, and these frames are in the corrections.
  - **Tested** by replaying 16 logged takeovers on collection seeds, not on the task-selection block as
    `docs/DECISIONS.md#expert-quality` asks: held or missed was told apart correctly in all 16.
  - **Every failed takeover in the original collections** (commit `9a1a513`, meow2). More demos had none:

    | Seed | Method | Trigger step | Cause of the failure | Redone |
    |---|---|---|---|---|
    | 500002 | risk | 79 | grip bug | success, 259 frames |
    | 500005 | risk | 78 | grip bug | success, 261 frames |
    | 500007 | risk | 77 | grip bug; ACT had also tipped the burger on its side | failed again: no plan, 36 frames |
    | 500019 | risk | 73 | grip bug | success, 249 frames |
    | 500027 | risk | 78 | grip bug | success, 251 frames |
    | 500044 | risk | 72 | grip bug | success, 262 frames |
    | 500051 | risk | 85 | grip bug | success, 251 frames |
    | 500062 | risk | 79 | grip bug | success, 258 frames |
    | 500047 | uniform | 57 | grip bug | success, 302 frames |
    | 500048 | uniform | 55 | grip bug | success, 345 frames |
    | 500007 | uniform | 225 | ACT had turned the burger upside down: no plan | no |
    | 500007 | disagreement | 181 | ACT had turned the burger upside down: no plan | no |
    | 500011 | risk | 81 | ACT had knocked the burger off the table: no plan | no |
    | 500011 | disagreement | 195 | ACT had knocked the burger off the table: no plan | no |
    | 500032 | uniform | 174 | burger thrown on release (below) | no |

  - **Not fixed, burger off the table or upside down:** the expert has no plan from these states. They are
    real failures of the takeover, so they stay in the logs.
  - **Not fixed, burger thrown on release:** as the fingers let go, the burger sometimes shoots up. The likely
    cause is a contact error in the physics engine: in a CPU-only replay of the release, it reported a finger
    13-15 mm inside the burger one 4 ms step after the two were just touching. Contacts were not logged in the
    real runs, which show the same timing. In the uniform and risk recordings and the replays it happened only
    with burger model 2 (6 of 17 releases), on meow1 and meow2. Changing the physics or the release would make
    new data differ from the old.
  - **Redone** on meow1, once per row, with the original settings, and each result stands. Only these 10 rows
    changed: their `commit` is `47af971`. The original logs are in
    `runs/place_burger_fries/before_expert_fix_2026-12-26/` on meow1, meow2 and meow3.
  - **Outcome:** 9 of the 10 succeeded. Seeds, trigger steps and ACT's own steps equal the original runs. Failed
    takeovers: risk 9 -> 2, uniform 4 -> 2.
  - **Effect on the cuts:** the takeover level stays 28; the rollout level goes from 46 to 45. The risk frame cut
    now has 4761 training frames, was 3627, so its model has to be retrained and evaluated again. The uniform cuts
    at 4818 frames and at 28 takeovers and every disagreement cut at those levels are unchanged.
