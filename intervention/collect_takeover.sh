#!/bin/bash
# usage: bash intervention/collect_takeover.sh FIRST_SEED LAST_SEED [TARGET]
ROOT=/data/ACT-learning-from-mistakes
ACT=$ROOT/XPolicyLab/policy/ACT
CKPT=demo_clean-beat_block_hammer-aloha_agilex-joint-0
export TAKEOVER_SAVE=$ROOT/data/demo_takeover/beat_block_hammer/aloha_agilex
TARGET=${3:-34}
source "$(conda info --base)/etc/profile.d/conda.sh"
mkdir -p $ROOT/eval_log
for s in $(seq $1 $2); do
  pkill -f setup_policy_server.py; sleep 3
  port=$(bash $ROOT/XPolicyLab/utils/get_free_port.sh)
  (cd $ACT && exec bash setup_eval_policy_server.sh RoboTwin beat_block_hammer $CKPT aloha_agilex joint $s 0 act $port) > $ROOT/eval_log/takeover_server_$s.log 2>&1 &
  spid=$!
  bash $ROOT/XPolicyLab/utils/wait_for_policy_server.sh localhost $port $spid "Policy server" 1200 || { echo "server failed for seed $s"; continue; }
  (cd $ROOT && conda activate RoboTwin && env PYTHONWARNINGS=ignore::UserWarning python intervention/takeover_test.py \
     --bench_name RoboTwin --task_name beat_block_hammer --env_cfg_type aloha_agilex \
     --policy_name ACT --host localhost --port $port --protocol ws --eval_batch false \
     --root_dir $ROOT --device_id 0 \
     --additional_info "ckpt_name=$CKPT,action_type=joint,test_num=20" \
     --seed $s) > $ROOT/eval_log/takeover_collect_$s.log 2>&1
  kill $spid 2>/dev/null
  n=$(ls $TAKEOVER_SAVE/data 2>/dev/null | wc -l)
  echo "seed $s done: $n demos"
  [ "$n" -ge "$TARGET" ] && break
done
pkill -f setup_policy_server.py