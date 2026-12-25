# Supervised fine-tuning on agent traces.

# Model: TBD
# Dataset: training-agents-course/mbpp-teacher-traces

# Compute: Modal GPU.

import torch
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer
from transformers import AutoTokenizer, AutoModelForCausalLM

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device: ", device, torch.cuda.get_device_name())

# Loading the dataset
dataset = load_dataset("training-agents-course/mbpp-teacher-traces", split="train", streaming=True)

# Importing the model and configure tokenizer.
model_name = "Qwen/Qwen3-0.6B"
model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
tokenizer = AutoTokenizer.from_pretrained(model_name)


# We use already pre existing chat template and hence we dont need to setup the chat template ourselves.
# print(tokenizer.chat_template)

first_row = next(iter(dataset))
# print(first_row["task_id"], "\n")
# print(first_row["messages"], "\n")
# print(first_row["tools"], "\n")


# Visualizing the chat template on the dataset.
# conversation = tokenizer.apply_chat_template(first_row["messages"], tokenize=False)
# tools = tokenizer.apply_chat_template(first_row["tools"], tokenize=False)
# print(conversation, "\n")
# print(tools, "\n")

task_ids = set()

for row in dataset:
    task_ids.add(row["task_id"])

print("Unique tasks:", len(task_ids))