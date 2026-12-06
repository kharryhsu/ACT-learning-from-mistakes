# Data manifest

## Training info

| Item | Value |
|---|---|
| Base | RoboTwin 2.0 at `ea8b211`, XPolicyLab at `6c6fb8e` |
| Policy | ACT |
| Task | beat_block_hammer |
| Robot config | aloha_agilex |
| Action type | joint |
| Data | 50 expert demos (`demo_clean`, downloaded) |
| Batch size | 6 |
| Epochs | 6000 (checkpoint every 500) |
| lr / chunk / kl_weight / hidden_dim | 1e-5 / 50 / 10 / 512 |
| Seed | 0 |
| GPU | RTX 4060 (8 GB), about 3.1 s/epoch, 5h13m total |
| Checkpoint used for eval | `policy_last.ckpt` (final epoch) |

## Round 0 (baseline)

| Item | Value |
|---|---|
| Checkpoint | `demo_clean-beat_block_hammer-aloha_agilex-joint-0` |
| Eval device | cuda:0 |
| Eval seeds | start at 100000 (some seeds are skipped by the expert check) |
| Eval episodes | 100 (`test_num=100`) |
| Eval log | `eval_log/eval_run0.log` |
| Results folder | `eval_result/beat_block_hammer/ACT/demo_clean/demo_clean-beat_block_hammer-aloha_agilex-joint-0/` |

## Reproduce commands

```bash
# 1. Clone
git clone --recurse-submodules -b dev-harry git@github.com:kharryhsu/ACT-learning-from-mistakes.git
cd ACT-learning-from-mistakes

# 2. RoboTwin environment
conda create -n RoboTwin -c conda-forge --override-channels python=3.10 -y
conda activate RoboTwin
bash scripts/_install.sh

# 3. Assets and data
huggingface-cli login
bash scripts/_download_assets.sh
bash scripts/download_xpolicylab_data.sh beat_block_hammer

# 4. ACT environment
conda create -n act -c conda-forge --override-channels python=3.10 -y
conda activate act
cd XPolicyLab/policy/ACT
bash install.sh

# 5. Convert data and train (batch 6, checkpoint every 500 epochs)
bash process_data.sh demo_clean beat_block_hammer aloha_agilex joint
cp train.sh train_run.sh
sed -i 's/--batch_size 16/--batch_size 6/; s/--save_freq 6000/--save_freq 500/' train_run.sh
bash train_run.sh demo_clean beat_block_hammer aloha_agilex joint 0 0

# 6. Eval, terminal 1 (policy server), wait until it says ready
bash setup_eval_policy_server.sh RoboTwin beat_block_hammer demo_clean-beat_block_hammer-aloha_agilex-joint-0 aloha_agilex joint 0 0 act 18765

# 7. Eval, terminal 2 (simulator, saves the log)
conda activate RoboTwin
mkdir -p ../../../eval_log
bash setup_eval_env_client.sh RoboTwin beat_block_hammer demo_clean-beat_block_hammer-aloha_agilex-joint-0 aloha_agilex joint 0 0 RoboTwin "ckpt_name=demo_clean-beat_block_hammer-aloha_agilex-joint-0,action_type=joint,test_num=100" 18765 localhost 2>&1 | tee ../../../eval_log/eval_run0.log

# 8. Clean up, then extract results (from the repo root)
pkill -f setup_policy_server.py
cd ../../..
python3 intervention/extract_results.py eval_log/eval_run0.log "Round 0"
python3 intervention/update_manifest.py data_manifest.md
```

## Round 1 (corrections)

| Item | Value |
|---|---|
| Training data | 84 demos: 50 original (`demo_clean`) + 34 expert demos on round 0 failure seeds (`demo_failures`) |
| Failure seed source | TODO
| Merged dataset | `round1` (`processed_data/round1/beat_block_hammer/aloha_agilex-joint`, 84 episodes) |
| Checkpoint | `round1-beat_block_hammer-aloha_agilex-joint-0` |
| Training settings | same as round 0 (batch 6, 6000 epochs, lr 1e-5, seed 0) |
| Training time | 8h33m, 5.13 s/epoch |
| Eval | same as round 0 (cuda:0, `test_num=100`, seeds from 100000) |
| Eval log | `eval_log/eval_run1.log` |
| Control | `control1` (84 demos: 50 original + 34 normal expert demos on other seeds), training pending |

```bash
TODO
```

## Evaluation results

The section below is generated from the CSV files in `eval_result_csv/`.
Do not edit this section manually. Run `update_manifest.py` after extracting a new round.

<!-- AUTO-GENERATED RESULTS START -->

## Evaluation summary

| Round | Episodes | Successes | Success rate | CSV |
|---|---:|---:|---:|---|
| Round 0 | 100 | 12 | 12.0% | `eval_result_csv/round_0.csv` |
| Round 1 | 100 | 80 | 80.0% | `eval_result_csv/round_1.csv` |

## Changes between rounds

### Round 0 → Round 1

- Seeds present in both rounds: 88
- Failure → success: 62 (`100003, 100007, 100009, 100010, 100012, 100013, 100014, 100015, 100017, 100023, 100026, 100027, 100034, 100036, 100037, 100040, 100041, 100044, 100047, 100048, 100049, 100051, 100052, 100053, 100054, 100055, 100057, 100059, 100065, 100067, 100068, 100069, 100070, 100071, 100074, 100075, 100077, 100079, 100080, 100086, 100087, 100090, 100092, 100093, 100095, 100097, 100102, 100104, 100105, 100107, 100111, 100112, 100113, 100114, 100115, 100116, 100121, 100122, 100125, 100127, 100128, 100129`)
- Success → failure: 2 (`100000, 100073`)
- Success in both: 10
- Failure in both: 14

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

<!-- AUTO-GENERATED RESULTS END -->
