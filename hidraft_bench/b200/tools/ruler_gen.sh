#!/bin/bash
source /data/ml4/hidraft/env.sh
cd /data/ml4/hidraft/ruler/scripts/data
export NLTK_DATA=$HOME/nltk_data PATH=$H/venv-prep/bin:$PATH
gen(){ # tag tokenizer lengths
  for L in $3; do for T in niah_single_2 niah_multikey_1 niah_multivalue vt qa_1 qa_2; do
    $H/venv-prep/bin/python prepare.py --save_dir $H/datasets/ruler/$1/$L --benchmark synthetic --task $T \
      --tokenizer_path $2 --tokenizer_type hf --max_seq_length $L --num_samples 25 --random_seed 42 \
      --model_template_type base > $H/logs/ruler_gen_$1_${L}_$T.log 2>&1 || echo "FAIL $1 $L $T"
  done & done; wait
}
gen qwen38 $(ls -d $HF_HOME/hub/models--RadixArk--Qwen3.8-27B-NVFP4/snapshots/*) "8192 16384 32768 65536"
gen qwen3 $(ls -d $HF_HOME/hub/models--Qwen--Qwen3-8B/snapshots/*) "8192 16384 32768"
echo RULER_GEN_DONE
