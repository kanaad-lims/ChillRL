## Supervised Fine-Tuning on agent traces.

# Model: TBD
# Dataset: training-agents-course/mbpp-teacher-traces
# Compute: Modal GPU.

import torch
import random
from peft import LoraConfig
from time import perf_counter
from datasets import load_dataset, Dataset
from trl import SFTConfig, SFTTrainer
from transformers import AutoTokenizer, AutoModelForCausalLM

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device: ", device, torch.cuda.get_device_name())

# Loading the dataset
dataset = load_dataset("training-agents-course/mbpp-teacher-traces", split="train", streaming=True)

# Importing the model and configure tokenizer.
model_name = "Qwen/Qwen3-0.6B"
model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16).to(device)
tokenizer = AutoTokenizer.from_pretrained(model_name)


# We use pre-existing chat template and hence we dont need to setup the chat template ourselves.
# print(tokenizer.chat_template)

first_row = next(iter(dataset))
# print(first_row["task_id"], "\n")
# print(first_row["messages"], "\n")
# print(first_row["tools"], "\n")


# Visualizing the chat template on the dataset.
conversation = tokenizer.apply_chat_template(
    first_row["messages"],
    tools=first_row["tools"],
    tokenize=False,
)
# print(conversation, "\n")


# There are about 385 unique task IDs across 1.38k agent traces.
task_ids = set()

for row in dataset:
    task_ids.add(row["task_id"])

#print("Unique tasks:", len(task_ids))

# Assigning the task ids to train and validation.
sorted_task_ids = sorted(task_ids)
random.Random(42).shuffle(sorted_task_ids)

split_index = int(0.8 * len(sorted_task_ids))
train_task_ids = set(sorted_task_ids[:split_index])
val_task_ids = set(sorted_task_ids[split_index:])

assert train_task_ids.isdisjoint(val_task_ids)

# print("Training tasks:", len(train_task_ids))
# print("Validation tasks:", len(val_task_ids)) 


# Creating training and validation datasets.
train_rows = []
val_rows = []
for row in dataset:
    task_id = row["task_id"]

    if task_id in train_task_ids:
        train_rows.append(row)
    elif task_id in val_task_ids:
        val_rows.append(row)
# print("Training traces:", len(train_rows))
# print("Validation traces:", len(val_rows))
# print("Total traces:", len(train_rows) + len(val_rows))


# Converting the train and val datasets into HF datasets.
train_dataset = Dataset.from_list(train_rows)
val_dataset = Dataset.from_list(val_rows)
# print("Training traces:", len(train_dataset))
# print("Validation traces:", len(val_dataset))
# print("Total traces:", len(train_dataset) + len(val_dataset))


# first_train_row = next(iter(train_dataset))
# print(first_train_row["task_id"], "\n")
# print(first_train_row["messages"], "\n")
# print(first_train_row["tools"], "\n")

# first_val_row = next(iter(val_dataset))
# print(first_val_row["task_id"], "\n")
# print(first_val_row["messages"], "\n")
# print(first_val_row["tools"], "\n")

# Configuring LoRA trainer
lora_trainer = LoraConfig(
    task_type = "CAUSAL_LM",
    target_modules = ["q_proj", "v_proj"],
    r = 8,
    lora_alpha=16
)

# Configuring Trainer
training_args = SFTConfig(
    output_dir = "./sft_output",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    activation_checkpointing=True,
    fp16=True,
    bf16=False,
    num_train_epochs = 1,
    max_length=4096,
    learning_rate=5e-5,
    logging_steps=10,
    save_steps=100,
    per_device_eval_batch_size=2,
    eval_strategy="steps",
    eval_steps=50,
    packing=False,
    assistant_only_loss=True,
    report_to="wandb",
    run_name="qwen3-0.6b-agent-sft-lora",
)
print("SFT Config success")

# Initializing Trainer
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset = train_dataset,
    eval_dataset = val_dataset,
    processing_class = tokenizer,
    peft_config=lora_trainer,
)

# Inspect the first example in one training batch.
training_batch = next(iter(trainer.get_train_dataloader()))
input_ids = training_batch["input_ids"][0]
attention_mask = training_batch["attention_mask"][0].bool()
labels = training_batch["labels"][0]

input_text = tokenizer.decode(input_ids[attention_mask].tolist())
supervised_text = tokenizer.decode(labels[labels != -100].tolist())

# print("\nFull input without padding:")
# print(input_text)
# print("\nTokens that contribute to the loss:")
# print(supervised_text)

trainer.model.print_trainable_parameters()

# Starting the Training
trainer.train()

