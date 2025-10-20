from vllm import LLM, SamplingParams
import os
import argparse
import pandas as pd
from transformers import AutoTokenizer

## Arguments

parser = argparse.ArgumentParser()
parser.add_argument("--model_name", type=str, help="Model name")
parser.add_argument("--gpu_count", type=int, help="GPU count")
parser.add_argument("--instruct_model", action="store_true", help="Flag to enable instruct model; if not provided, non-instruct mode is assumed.")
parser.add_argument("--output_dir", type=str, default="outputs/", help="Output folder")
parser.add_argument("--cache_dir", type=str, default=None, help="If default, it will be set to your cache dir.")

args = parser.parse_args()
model_name = args.model_name
gpu_count = args.gpu_count
instruct_model = args.instruct_model
instruct_model = args.instruct_model
output_dir = args.output_dir
CACHE_DIR = args.cache_dir

print("Instruct model:", instruct_model)
print("Cache dir:", CACHE_DIR)
## Data Read

df = pd.read_csv("Data/final_set_for_eval_supplement.tsv", sep="\t")
prompt_types = ['original_instruction', 'throw_instruction', 'original_prep_instruction', 'original_prep_throw_instruction', 'short_instruction', 'short_throw_instruction', 'medium_instruction', 'medium_throw_instruction', 'short_prep_instruction', 'short_prep_throw_instruction', 'medium_prep_instruction',	'medium_prep_throw_instruction']

prompts = []
for idx, row in df.iterrows():
    for prompt_type in prompt_types:
       if pd.isna(row[prompt_type]):
              print(f"Skipping NaN value at index {idx} for prompt {prompt_type}")
              continue
       prompts.append({"idx": idx, "prompt_type": prompt_type, "prompt": row[prompt_type]})

## Model Initialization
if CACHE_DIR is None:
    llm = LLM(model=model_name,
          tensor_parallel_size=gpu_count, 
          gpu_memory_utilization=0.85,
          trust_remote_code=True)
else:
    llm = LLM(model=model_name,
          download_dir=CACHE_DIR,
          tensor_parallel_size=gpu_count, 
          gpu_memory_utilization=0.85,
          trust_remote_code=True)

## Data Formatting
# In this section, we just put the `Answer:` part into assistant role (start of the LLM generation), and keep the previous part in the user role. That's why I make sure that all prompts ends with `Answer:`. For the non-instruct models, this should be skipped. 

if instruct_model:
    for prompt in prompts:
        assert prompt["prompt"].endswith("Answer:")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    chats = []
    for prompt in prompts:
        chats.append(
            [{
                "role": "user",
                "content": prompt["prompt"][:-8],# Removing answer from the last part
            },
            {
                "role": "assistant",
                "content": "Answer:",
            }]
        )
    prompts_templated = [tokenizer.apply_chat_template(chat, tokenize=False, continue_final_message=True) for chat in chats]
else:
    print("Non-instruct model. Skipping chat template.")
    prompts_templated = [prompt["prompt"] for prompt in prompts]


## Generation

sampling_params = SamplingParams(temperature=0, max_tokens=8, include_stop_str_in_output=False)
llm_output = llm.generate(prompts_templated, sampling_params)
outputs = [o.outputs[0].text for o in llm_output]

## Formatting and Saving

# Ratio of starting with yes or no:
yn = [output.strip().lower().startswith("yes") or output.strip().lower().startswith("no") for output in outputs]
ratio = round(sum(yn) / len(yn), 2)
print(f"Ratio of starting with yes or no: {ratio}")


for idx, prompt in enumerate(prompts):
    prompt["model_name"] = model_name
    prompt["output"] = outputs[idx]
output_df = pd.DataFrame(prompts)

output_df.to_csv(os.path.join(output_dir, f"{model_name.replace('/', '_')}_outputs.tsv"), sep="\t", index=False)
