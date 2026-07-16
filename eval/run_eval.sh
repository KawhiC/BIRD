#!/bin/bash

BASE_MODEL="/path/to/your/..."

#CHECKPOINT_ROOT="/path/to/your/..."

NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python evaluate_math.py \
    --base_model "$BASE_MODEL" \
    --dataset "aime24" \
    --val_n 8 \
    --temperature 0.6 \
    --top_p 0.95 \
    --top_k 20 \
    --max_new_tokens 8192 \
    --tensor_parallel_size 8 \
    --gpu_memory_utilization 0.8
wait
