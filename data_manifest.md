# Data manifest

How each model in this project was built and evaluated. Commands run from the repo root unless a `cd` is shown.

## Shared settings

| Item | Value |
|---|---|
| Base | RoboTwin 2.0 at `ea8b211`, XPolicyLab at `6c6fb8e` |
| Task | beat_block_hammer, robot `aloha_agilex`, action type `joint` |
| Policy | ACT (chunk 50, kl_weight 10, hidden_dim 512, lr 1e-5) |
| Training | batch 6, 6000 epochs, checkpoint every 500, seed 0, RTX 4060 (8 GB) |
| Eval | `policy_last.ckpt`, cuda:0, 100 episodes from seed 100000 (the expert check skips some seeds) |

Seed ranges, never mix them:

| Range | Use |
|---|---|
| 100000 and up | test set (all evals) |
| 200000 and up | round 0 rollout, source of round 1 failure seeds |
| 300000 and up | control demos |
| 400000 and up | round 1 policy rollout, source of round 2 failure seeds |
| 500000 and up | reserved for a control 2, not used |

## Setup (once)

```bash
git clone --recurse-submodules -b dev-harry git@github.com:kharryhsu/ACT-learning-from-mistakes.git
cd ACT-learning-from-mistakes

# RoboTwin env (simulator)
conda create -n RoboTwin -c conda-forge --override-channels python=3.10 -y
conda activate RoboTwin
bash scripts/_install.sh
huggingface-cli login
bash scripts/_download_assets.sh

# ACT env (training and policy server)
conda create -n act -c conda-forge --override-channels python=3.10 -y
conda activate act
cd XPolicyLab/policy/ACT
bash install.sh

# training script: batch 6, checkpoint every 500 epochs
cp train.sh train_run.sh
sed -i 's/--batch_size 16/--batch_size 6/; s/--save_freq 6000/--save_freq 500/' train_run.sh
```

## Round 0: baseline

50 expert demos, no corrections.

| Item | Value |
|---|---|
| Data | 50 expert demos (`demo_clean`, downloaded) |
| Dataset | `data/demo_clean/beat_block_hammer/aloha_agilex/data` |
| Checkpoint | `demo_clean-beat_block_hammer-aloha_agilex-joint-0` |
| Training time | 5h13m (3.1 s/epoch) |
| Eval log | `eval_log/eval_run0.log` |
| Result | 12/100 (12.0%) |

```bash
# data
conda activate RoboTwin
bash scripts/download_xpolicylab_data.sh beat_block_hammer

# convert and train
conda activate act
cd XPolicyLab/policy/ACT
bash process_data.sh demo_clean beat_block_hammer aloha_agilex joint
bash train_run.sh demo_clean beat_block_hammer aloha_agilex joint 0 0

# eval: terminal 1 (policy server), then terminal 2 (simulator)
# the scripts activate their own envs
bash setup_eval_policy_server.sh RoboTwin beat_block_hammer demo_clean-beat_block_hammer-aloha_agilex-joint-0 aloha_agilex joint 0 0 act 18765
mkdir -p ../../../eval_log
bash setup_eval_env_client.sh RoboTwin beat_block_hammer demo_clean-beat_block_hammer-aloha_agilex-joint-0 aloha_agilex joint 0 0 RoboTwin "ckpt_name=demo_clean-beat_block_hammer-aloha_agilex-joint-0,action_type=joint,test_num=100" 18765 localhost 2>&1 | tee ../../../eval_log/eval_run0.log

# extract results
pkill -f setup_policy_server.py
cd ../../..
python3 intervention/extract_results.py eval_log/eval_run0.log "Round 0"
python3 intervention/update_manifest.py data_manifest.md
```

## Round 1: expert demos on ACT's failures

Round 0 policy was rolled out on training seeds (200000 and up): 10/50 succeeded, 40 failed. The expert collected demos on those failed seeds and solved 34 (it could not solve 200004, 200017, 200021, 200031, 200052, 200054). The expert is not fully deterministic, so a rerun can keep different seeds.

| Item | Value |
|---|---|
| Data | 84 demos: 50 original + 34 expert demos on failed seeds (`demo_failures`) |
| Dataset | `data/round1/beat_block_hammer/aloha_agilex/data` |
| Checkpoint | `round1-beat_block_hammer-aloha_agilex-joint-0` |
| Training time | 8h33m (5.13 s/epoch) |
| Eval log | `eval_log/eval_run1.log` |
| Result | 80/100 (80.0%) |

```bash
# 1. roll out the round 0 policy on training seeds (seed 1 = seeds from 200000, 50 episodes)
cd XPolicyLab/policy/ACT
bash setup_eval_policy_server.sh RoboTwin beat_block_hammer demo_clean-beat_block_hammer-aloha_agilex-joint-0 aloha_agilex joint 1 0 act 18765
bash setup_eval_env_client.sh RoboTwin beat_block_hammer demo_clean-beat_block_hammer-aloha_agilex-joint-0 aloha_agilex joint 1 0 RoboTwin "ckpt_name=demo_clean-beat_block_hammer-aloha_agilex-joint-0,action_type=joint,test_num=50" 18765 localhost 2>&1 | tee ../../../eval_log/rollout_seed1.log
pkill -f setup_policy_server.py
cd ../../..

# 2. list the failed seeds
python3 intervention/extract_results.py eval_log/rollout_seed1.log "rollout on train seeds" --csv-dir eval_result_csv_rollouts
awk -F, 'NR>1 && $2=="False" {print $3}' eval_result_csv_rollouts/rollout_on_train_seeds.csv > eval_result_csv_rollouts/failed_seeds.txt

# 3. collect expert demos on those seeds (RoboTwin env)
conda activate RoboTwin
rm -rf data/demo_failures
cp env_cfg/task_config/demo_clean.yml env_cfg/task_config/demo_failures.yml
env SEED_FILE=eval_result_csv_rollouts/failed_seeds.txt CUDA_VISIBLE_DEVICES=0 python intervention/collect_on_seeds.py beat_block_hammer demo_failures
rm -rf data/demo_failures/beat_block_hammer/*/.cache

# 4. merge with the 50 originals (skips repeated seeds)
python intervention/merge_demos.py demo_failures round1

# 5. convert and train
conda activate act
cd XPolicyLab/policy/ACT
bash process_data.sh round1 beat_block_hammer aloha_agilex joint
bash train_run.sh round1 beat_block_hammer aloha_agilex joint 0 0

# 6. eval: terminal 1 (policy server), then terminal 2 (simulator)
bash setup_eval_policy_server.sh RoboTwin beat_block_hammer round1-beat_block_hammer-aloha_agilex-joint-0 aloha_agilex joint 0 0 act 18765
bash setup_eval_env_client.sh RoboTwin beat_block_hammer round1-beat_block_hammer-aloha_agilex-joint-0 aloha_agilex joint 0 0 RoboTwin "ckpt_name=round1-beat_block_hammer-aloha_agilex-joint-0,action_type=joint,test_num=100" 18765 localhost 2>&1 | tee ../../../eval_log/eval_run1.log

# 7. extract results
pkill -f setup_policy_server.py
cd ../../..
python3 intervention/extract_results.py eval_log/eval_run1.log "Round 1"
python3 intervention/update_manifest.py data_manifest.md
```

## Control 1: same amount of data, not targeted

Same size as round 1, but the extra demos come from seeds chosen without looking at ACT's results. This is the comparison that shows whether targeting the failures matters.

| Item | Value |
|---|---|
| Data | 84 demos: 50 original + 34 expert demos on seeds 300000 to 300043 (`demo_control`, first 34 of 48 collected) |
| Dataset | `data/control1/beat_block_hammer/aloha_agilex/data` |
| Checkpoint | `control1-beat_block_hammer-aloha_agilex-joint-0` |
| Training time | 8h30m (5.11 s/epoch) |
| Eval log | `eval_log/eval_control1.log` |
| Result | 16/100 (16.0%) |

```bash
# 1. collect expert demos on seeds that do not depend on ACT (RoboTwin env)
conda activate RoboTwin
rm -rf data/demo_control
cp env_cfg/task_config/demo_clean.yml env_cfg/task_config/demo_control.yml
seq 300000 300059 > eval_result_csv_rollouts/control_seeds.txt
env SEED_FILE=eval_result_csv_rollouts/control_seeds.txt CUDA_VISIBLE_DEVICES=0 python intervention/collect_on_seeds.py beat_block_hammer demo_control
rm -rf data/demo_control/beat_block_hammer/*/.cache

# 2. merge with the 50 originals, same count as round 1 (34)
python intervention/merge_demos.py demo_control control1 34

# 3. convert and train
conda activate act
cd XPolicyLab/policy/ACT
bash process_data.sh control1 beat_block_hammer aloha_agilex joint
bash train_run.sh control1 beat_block_hammer aloha_agilex joint 0 0

# 4. eval: terminal 1 (policy server), then terminal 2 (simulator)
bash setup_eval_policy_server.sh RoboTwin beat_block_hammer control1-beat_block_hammer-aloha_agilex-joint-0 aloha_agilex joint 0 0 act 18765
bash setup_eval_env_client.sh RoboTwin beat_block_hammer control1-beat_block_hammer-aloha_agilex-joint-0 aloha_agilex joint 0 0 RoboTwin "ckpt_name=control1-beat_block_hammer-aloha_agilex-joint-0,action_type=joint,test_num=100" 18765 localhost 2>&1 | tee ../../../eval_log/eval_control1.log

# 5. extract results
pkill -f setup_policy_server.py
cd ../../..
python3 intervention/extract_results.py eval_log/eval_control1.log "Control 1"
```

## Round 2: more expert demos on round 1's failures

Round 1 policy was rolled out on fresh training seeds (400000 and up, 100 episodes): 26 failed. The expert solved 22 of them. Round 2 is trained from scratch on round 1's 84 demos plus those 22.

| Item | Value |
|---|---|
| Data | 106 demos: 84 round 1 demos + 22 expert demos on round 1's failed seeds (`demo_failures2`) |
| Dataset | `data/round2/beat_block_hammer/aloha_agilex/data` |
| Checkpoint | `round2-beat_block_hammer-aloha_agilex-joint-0` |
| Training time | 10h36m (6.37 s/epoch) |
| Eval log | `eval_log/eval_run2.log` |
| Result | 96/100 (96.0%) |

```bash
# 1. roll out the round 1 policy on fresh seeds (seed 3 = seeds from 400000, 100 episodes)
cd XPolicyLab/policy/ACT
bash setup_eval_policy_server.sh RoboTwin beat_block_hammer round1-beat_block_hammer-aloha_agilex-joint-0 aloha_agilex joint 3 0 act 18765
bash setup_eval_env_client.sh RoboTwin beat_block_hammer round1-beat_block_hammer-aloha_agilex-joint-0 aloha_agilex joint 3 0 RoboTwin "ckpt_name=round1-beat_block_hammer-aloha_agilex-joint-0,action_type=joint,test_num=100" 18765 localhost 2>&1 | tee ../../../eval_log/rollout_seed3.log
pkill -f setup_policy_server.py
cd ../../..

# 2. list the failed seeds
python3 intervention/extract_results.py eval_log/rollout_seed3.log "rollout round one policy" --csv-dir eval_result_csv_rollouts
awk -F, 'NR>1 && $2=="False" {print $3}' eval_result_csv_rollouts/rollout_round_one_policy.csv > eval_result_csv_rollouts/failed_seeds_r2.txt

# 3. collect expert demos on those seeds (RoboTwin env)
conda activate RoboTwin
rm -rf data/demo_failures2
cp env_cfg/task_config/demo_clean.yml env_cfg/task_config/demo_failures2.yml
env SEED_FILE=eval_result_csv_rollouts/failed_seeds_r2.txt CUDA_VISIBLE_DEVICES=0 python intervention/collect_on_seeds.py beat_block_hammer demo_failures2
rm -rf data/demo_failures2/beat_block_hammer/*/.cache

# 4. merge with the 84 round 1 demos
python intervention/merge_demos.py demo_failures2 round2 --base round1

# 5. convert and train
conda activate act
cd XPolicyLab/policy/ACT
bash process_data.sh round2 beat_block_hammer aloha_agilex joint
bash train_run.sh round2 beat_block_hammer aloha_agilex joint 0 0

# 6. eval: terminal 1 (policy server), then terminal 2 (simulator)
bash setup_eval_policy_server.sh RoboTwin beat_block_hammer round2-beat_block_hammer-aloha_agilex-joint-0 aloha_agilex joint 0 0 act 18765
bash setup_eval_env_client.sh RoboTwin beat_block_hammer round2-beat_block_hammer-aloha_agilex-joint-0 aloha_agilex joint 0 0 RoboTwin "ckpt_name=round2-beat_block_hammer-aloha_agilex-joint-0,action_type=joint,test_num=100" 18765 localhost 2>&1 | tee ../../../eval_log/eval_run2.log

# 7. extract results
pkill -f setup_policy_server.py
cd ../../..
python3 intervention/extract_results.py eval_log/eval_run2.log "Round 2"
python3 intervention/update_manifest.py data_manifest.md
```

## Notes

- Compare round 1 with control 1, not with round 0. Both have more data and more training updates than round 0, so only the control isolates the effect of picking the seeds.
- 100 episodes gives about plus or minus 6 to 8 points of noise, so small differences mean little.
- Kill leftover servers (`pkill -f setup_policy_server.py`) before every eval. A stale one holds GPU memory and the simulator then fails with `cannot create buffer`.
- Each new round needs seeds that do not overlap the ranges above.

## Evaluation results

The section below is generated from the CSV files in `eval_result_csv/`.
Do not edit this section manually. Run `update_manifest.py` after extracting a new round.

<!-- AUTO-GENERATED RESULTS START -->

## Evaluation summary

| Run | Episodes | Successes | Success rate | CSV |
|---|---:|---:|---:|---|
| Round 0 | 100 | 12 | 12.0% | `eval_result_csv/round_0.csv` |
| Round 1 | 100 | 80 | 80.0% | `eval_result_csv/round_1.csv` |
| Round 2 | 100 | 96 | 96.0% | `eval_result_csv/round_2.csv` |
| Control 1 | 100 | 16 | 16.0% | `eval_result_csv/control_1.csv` |

## Changes between runs

### Round 0 → Round 1

- Seeds present in both: 88
- Failure → success: 62 (`100003, 100007, 100009, 100010, 100012, 100013, 100014, 100015, 100017, 100023, 100026, 100027, 100034, 100036, 100037, 100040, 100041, 100044, 100047, 100048, 100049, 100051, 100052, 100053, 100054, 100055, 100057, 100059, 100065, 100067, 100068, 100069, 100070, 100071, 100074, 100075, 100077, 100079, 100080, 100086, 100087, 100090, 100092, 100093, 100095, 100097, 100102, 100104, 100105, 100107, 100111, 100112, 100113, 100114, 100115, 100116, 100121, 100122, 100125, 100127, 100128, 100129`)
- Success → failure: 2 (`100000, 100073`)
- Success in both: 10
- Failure in both: 14

### Round 1 → Round 2

- Seeds present in both: 86
- Failure → success: 12 (`100000, 100022, 100029, 100039, 100066, 100072, 100073, 100089, 100096, 100101, 100110, 100117`)
- Success → failure: 0
- Success in both: 73
- Failure in both: 1

### Round 1 vs Control 1

- Seeds present in both: 93
- Failure → success: 3 (`100022, 100029, 100032`)
- Success → failure: 67 (`100003, 100006, 100007, 100009, 100010, 100013, 100014, 100015, 100017, 100020, 100023, 100026, 100030, 100037, 100040, 100041, 100044, 100046, 100047, 100048, 100049, 100052, 100053, 100054, 100057, 100059, 100060, 100064, 100065, 100067, 100068, 100069, 100070, 100071, 100074, 100075, 100077, 100079, 100080, 100081, 100084, 100085, 100086, 100090, 100092, 100093, 100095, 100097, 100098, 100102, 100104, 100105, 100107, 100111, 100112, 100113, 100114, 100115, 100116, 100121, 100122, 100124, 100125, 100126, 100127, 100128, 100129`)
- Success in both: 10
- Failure in both: 13

## Round 0 per-episode results

- CSV: `eval_result_csv/round_0.csv`
- Success: 12/100 (12.0%)

Seeds in run order, 10 per row. **Bold = success.**

ep  0-9 : **100000** 100002 100003 100007 100009 100010 100011 100012 100013 100014  
ep 10-19: 100015 100017 100019 **100020** **100021** 100023 100026 100027 100028 100029  
ep 20-29: 100032 100034 100035 100036 100037 100038 100039 100040 100041 100042  
ep 30-39: 100044 100047 100048 100049 100051 100052 100053 100054 100055 **100056**  
ep 40-49: 100057 100059 100061 100062 **100063** **100064** 100065 100066 100067 100068  
ep 50-59: 100069 100070 100071 100072 **100073** 100074 100075 100077 100079 100080  
ep 60-69: 100083 **100085** 100086 100087 100089 100090 100092 100093 100095 100096  
ep 70-79: 100097 100100 100101 100102 100103 100104 100105 100107 100109 100110  
ep 80-89: 100111 100112 100113 100114 100115 100116 100117 100118 **100119** 100120  
ep 90-99: 100121 100122 100123 **100124** 100125 **100126** 100127 100128 100129 **100130**  

## Round 1 per-episode results

- CSV: `eval_result_csv/round_1.csv`
- Success: 80/100 (80.0%)

Seeds in run order, 10 per row. **Bold = success.**

ep  0-9 : 100000 100002 **100003** **100006** **100007** **100008** **100009** **100010** **100012** **100013**  
ep 10-19: **100014** **100015** 100016 **100017** **100020** **100021** 100022 **100023** **100026** **100027**  
ep 20-29: 100028 100029 **100030** 100032 **100034** **100036** **100037** 100038 100039 **100040**  
ep 30-39: **100041** **100044** **100046** **100047** **100048** **100049** **100051** **100052** **100053** **100054**  
ep 40-49: **100055** **100056** **100057** **100059** **100060** **100063** **100064** **100065** 100066 **100067**  
ep 50-59: **100068** **100069** **100070** **100071** 100072 100073 **100074** **100075** **100077** **100079**  
ep 60-69: **100080** **100081** 100082 **100084** **100085** **100086** **100087** 100089 **100090** **100092**  
ep 70-79: **100093** **100095** 100096 **100097** **100098** 100101 **100102** 100103 **100104** **100105**  
ep 80-89: **100107** 100110 **100111** **100112** **100113** **100114** **100115** **100116** 100117 **100119**  
ep 90-99: **100121** **100122** **100124** **100125** **100126** **100127** **100128** **100129** **100130** 100131  

## Round 2 per-episode results

- CSV: `eval_result_csv/round_2.csv`
- Success: 96/100 (96.0%)

Seeds in run order, 10 per row. **Bold = success.**

ep  0-9 : **100000** **100003** **100004** **100006** **100007** **100008** **100009** **100010** **100011** **100012**  
ep 10-19: **100013** **100014** **100015** **100020** **100021** **100022** **100023** **100027** **100029** **100030**  
ep 20-29: **100034** **100036** **100037** **100039** **100040** **100041** **100046** **100047** **100048** **100049**  
ep 30-39: **100051** **100052** **100053** **100054** **100055** **100056** **100057** **100059** **100060** **100061**  
ep 40-49: **100063** **100064** **100066** **100067** **100068** **100069** **100070** **100071** **100072** **100073**  
ep 50-59: **100074** **100075** **100077** **100079** **100080** **100084** **100085** **100086** **100087** **100089**  
ep 60-69: **100092** **100093** **100095** **100096** **100097** **100098** **100100** **100101** **100102** **100104**  
ep 70-79: **100105** **100107** 100108 **100110** **100111** **100112** **100113** **100114** **100115** **100116**  
ep 80-89: **100117** **100118** **100119** **100120** **100121** **100122** **100124** **100125** **100126** **100127**  
ep 90-99: **100129** **100130** 100131 100132 **100133** **100134** 100136 **100137** **100139** **100140**  

## Control 1 per-episode results

- CSV: `eval_result_csv/control_1.csv`
- Success: 16/100 (16.0%)

Seeds in run order, 10 per row. **Bold = success.**

ep  0-9 : 100000 100003 100006 100007 **100008** 100009 100010 100011 **100012** 100013  
ep 10-19: 100014 100015 100016 100017 100020 **100022** 100023 100026 **100027** 100028  
ep 20-29: **100029** 100030 **100032** **100034** 100035 100037 100038 100039 100040 100041  
ep 30-39: 100042 100044 100046 100047 100048 100049 **100051** 100052 100053 100054  
ep 40-49: **100056** 100057 100059 100060 **100061** **100063** 100064 100065 100066 100067  
ep 50-59: 100068 100069 100070 100071 100073 100074 100075 100077 100079 100080  
ep 60-69: 100081 100082 100084 100085 100086 **100087** 100089 100090 100092 100093  
ep 70-79: 100095 100096 100097 100098 100100 100101 100102 100103 100104 100105  
ep 80-89: 100107 **100109** 100110 100111 100112 100113 100114 100115 100116 **100118**  
ep 90-99: **100119** 100121 100122 100124 100125 100126 100127 100128 100129 **100130**  

<!-- AUTO-GENERATED RESULTS END -->
