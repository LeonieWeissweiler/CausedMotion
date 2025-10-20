# # CUDA_VISIBLE_DEVICES=0, python3 generate.py \
# #     --gpu_count 1 \
# #     --model_name "CohereForAI/aya-expanse-8b" \
# #     --instruct_model\
# #     --output_dir "outputs/"\
# #     --cache_dir "/mounts/work/akoksal/hf_cache/"

# # CUDA_VISIBLE_DEVICES=0, python3 generate.py \
# #     --gpu_count 1 \
# #     --model_name "meta-llama/Llama-3.1-8B" \
# #     --output_dir "outputs/"\
# #     --cache_dir "/mounts/work/akoksal/hf_cache/"

# # CUDA_VISIBLE_DEVICES=0, python3 generate.py \
# #     --gpu_count 1 \
# #     --model_name "meta-llama/Llama-3.1-8B-Instruct" \
# #     --instruct_model\
# #     --output_dir "outputs/"\
# #     --cache_dir "/mounts/work/akoksal/hf_cache/"


export CUDA_VISIBLE_DEVICES=0,1,2,3
GPU_COUNT=4
CACHE_DIR="/mounts/work/akoksal/hf_cache"
OUTPUT_DIR="outputs"



# # 5. meta-llama/Llama-3.2-1B (base)
# python3 generate.py \
#   --gpu_count ${GPU_COUNT} \
#   --model_name "meta-llama/Llama-3.2-1B" \
#   --output_dir "${OUTPUT_DIR}" \
#   --cache_dir "${CACHE_DIR}"


# # # 1. CohereForAI/aya-expanse-8b (base)
# python3 generate.py \
#   --gpu_count ${GPU_COUNT} \
#   --model_name "CohereForAI/aya-expanse-8b" \
#   --output_dir "${OUTPUT_DIR}" \
#   --cache_dir "${CACHE_DIR}" \
#   --instruct_model

# python3 generate.py \
#   --gpu_count ${GPU_COUNT} \
#   --model_name "CohereLabs/c4ai-command-r7b-12-2024" \
#   --output_dir "${OUTPUT_DIR}" \
#   --cache_dir "${CACHE_DIR}" \
#   --instruct_model

# python3 generate.py \
#   --gpu_count ${GPU_COUNT} \
#   --model_name "meta-llama/Llama-3.1-8B" \
#   --output_dir "${OUTPUT_DIR}" \
#   --cache_dir "${CACHE_DIR}"

# python3 generate.py \
#   --gpu_count ${GPU_COUNT} \
#   --model_name "meta-llama/Llama-3.1-8B-Instruct" \
#   --output_dir "${OUTPUT_DIR}" \
#   --cache_dir "${CACHE_DIR}" \
#   --instruct_model

# # 6. meta-llama/Llama-3.2-1B-Instruct
# python3 generate.py \
#   --gpu_count ${GPU_COUNT} \
#   --model_name "meta-llama/Llama-3.2-1B-Instruct" \
#   --output_dir "${OUTPUT_DIR}" \
#   --cache_dir "${CACHE_DIR}" \
#   --instruct_model

# # 7. meta-llama/Llama-3.2-3B (base)
# python3 generate.py \
#   --gpu_count ${GPU_COUNT} \
#   --model_name "meta-llama/Llama-3.2-3B" \
#   --output_dir "${OUTPUT_DIR}" \
#   --cache_dir "${CACHE_DIR}"

# # 8. meta-llama/Llama-3.2-3B-Instruct
# python3 generate.py \
#   --gpu_count ${GPU_COUNT} \
#   --model_name "meta-llama/Llama-3.2-3B-Instruct" \
#   --output_dir "${OUTPUT_DIR}" \
#   --cache_dir "${CACHE_DIR}" \
#   --instruct_model

# # 9. google/gemma-3-1b-pt (pretrained base)
# python3 generate.py \
#   --gpu_count ${GPU_COUNT} \
#   --model_name "google/gemma-3-1b-pt" \
#   --output_dir "${OUTPUT_DIR}" \
#   --cache_dir "${CACHE_DIR}"

# # 10. google/gemma-3-1b-it
# python3 generate.py \
#   --gpu_count ${GPU_COUNT} \
#   --model_name "google/gemma-3-1b-it" \
#   --output_dir "${OUTPUT_DIR}" \
#   --cache_dir "${CACHE_DIR}" \
#   --instruct_model

# # 11. google/gemma-3-4b-pt
# python3 generate.py \
#   --gpu_count ${GPU_COUNT} \
#   --model_name "google/gemma-3-4b-pt" \
#   --output_dir "${OUTPUT_DIR}" \
#   --cache_dir "${CACHE_DIR}"

# # 12. google/gemma-3-4b-it
# python3 generate.py \
#   --gpu_count ${GPU_COUNT} \
#   --model_name "google/gemma-3-4b-it" \
#   --output_dir "${OUTPUT_DIR}" \
#   --cache_dir "${CACHE_DIR}" \
#   --instruct_model

# # 13. google/gemma-3-12b-pt
# python3 generate.py \
#   --gpu_count ${GPU_COUNT} \
#   --model_name "google/gemma-3-12b-pt" \
#   --output_dir "${OUTPUT_DIR}" \
#   --cache_dir "${CACHE_DIR}"

# # 14. google/gemma-3-12b-it
# python3 generate.py \
#   --gpu_count ${GPU_COUNT} \
#   --model_name "google/gemma-3-12b-it" \
#   --output_dir "${OUTPUT_DIR}" \
#   --cache_dir "${CACHE_DIR}" \
#   --instruct_model

# # 15. google/gemma-3-27b-pt
# python3 generate.py \
#   --gpu_count ${GPU_COUNT} \
#   --model_name "google/gemma-3-27b-pt" \
#   --output_dir "${OUTPUT_DIR}" \
#   --cache_dir "${CACHE_DIR}"

# # 16. google/gemma-3-27b-it
# python3 generate.py \
#   --gpu_count ${GPU_COUNT} \
#   --model_name "google/gemma-3-27b-it" \
#   --output_dir "${OUTPUT_DIR}" \
#   --cache_dir "${CACHE_DIR}" \
#   --instruct_model

# # # 17. mistralai/Mistral-7B-Instruct-v0.2
# python3 generate.py \
#   --gpu_count ${GPU_COUNT} \
#   --model_name "mistralai/Mistral-7B-Instruct-v0.2" \
#   --output_dir "${OUTPUT_DIR}" \
#   --cache_dir "${CACHE_DIR}" \
#   --instruct_model

# # 18. mistralai/Mistral-Small-3.1-24B-Instruct-2503
# python3 generate.py \
#   --gpu_count ${GPU_COUNT} \
#   --model_name "mistralai/Mistral-Small-3.1-24B-Instruct-2503" \
#   --output_dir "${OUTPUT_DIR}" \
#   --cache_dir "${CACHE_DIR}" \
#   --instruct_model

# # # 19. mistralai/Mixtral-8x22B-Instruct-v0.1
# python3 generate.py \
#   --gpu_count ${GPU_COUNT} \
#   --model_name "mistralai/Mixtral-8x22B-Instruct-v0.1" \
#   --output_dir "${OUTPUT_DIR}" \
#   --cache_dir "${CACHE_DIR}" \
#   --instruct_model
# # 20. allenai/OLMo-2-1124-7B-Instruct
# python3 generate.py \
#   --gpu_count ${GPU_COUNT} \
#   --model_name "allenai/OLMo-2-1124-7B-Instruct" \
#   --output_dir "${OUTPUT_DIR}" \
#   --cache_dir "${CACHE_DIR}" \
#   --instruct_model

# # # 21. allenai/OLMo-2-1124-13B-Instruct
# python3 generate.py \
#   --gpu_count ${GPU_COUNT} \
#   --model_name "allenai/OLMo-2-1124-13B-Instruct" \
#   --output_dir "${OUTPUT_DIR}" \
#   --cache_dir "${CACHE_DIR}" \
#   --instruct_model

# # 22. microsoft/phi-4 (base)
# python3 generate.py \
#   --gpu_count ${GPU_COUNT} \
#   --model_name "microsoft/phi-4" \
#   --output_dir "${OUTPUT_DIR}" \
#   --cache_dir "${CACHE_DIR}"



# python3 generate.py \
#   --gpu_count ${GPU_COUNT} \
#   --model_name "meta-llama/Llama-3.1-8B" \
#   --output_dir "${OUTPUT_DIR}" \
#   --cache_dir "${CACHE_DIR}"

python3 generate.py \
  --gpu_count ${GPU_COUNT} \
  --model_name "meta-llama/Llama-3.1-70B" \
  --output_dir "${OUTPUT_DIR}" \
  --cache_dir "${CACHE_DIR}" \
  --instruct_model


python3 generate.py \
  --gpu_count ${GPU_COUNT} \
  --model_name "meta-llama/Llama-3.1-70B-Instruct" \
  --output_dir "${OUTPUT_DIR}" \
  --cache_dir "${CACHE_DIR}" \
  --instruct_model
