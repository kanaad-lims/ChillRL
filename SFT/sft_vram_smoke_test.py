from heapq import nlargest
from os import environ
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer


def main():
    if not torch.cuda.is_available():
        raise SystemExit("This smoke test needs a CUDA GPU.")

    environ.setdefault("WANDB_PROJECT", "chillrl-agent-sft")
    model_name = "Qwen/Qwen3-0.6B"
    gpu_batch_size = 2
    accumulation_steps = 4
    updates = 1
    sample_size = gpu_batch_size * accumulation_steps * updates
    bytes_per_gib = 1024**3

    gpu = torch.cuda.get_device_properties(0)
    print(f"GPU: {gpu.name} ({gpu.total_memory / bytes_per_gib:.2f} GiB)")

    traces = list(
        load_dataset(
            "training-agents-course/mbpp-teacher-traces",
            split="train",
            streaming=True,
        )
    )
    # Reproduce the task split from the main experiment.
    task_ids = sorted({row["task_id"] for row in traces})
    Random(42).shuffle(task_ids)
    train_task_ids = set(task_ids[: int(0.8 * len(task_ids))])

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def trace_token_count(row):
        encoded = tokenizer.apply_chat_template(
            row["messages"],
            tools=row["tools"],
            tokenize=True,
            return_dict=True,
            add_generation_prompt=False,
            truncation=False,
        )
        return len(encoded["input_ids"])

    # Use the longest training traces so a short random sample cannot hide peak VRAM.
    train_rows = (row for row in traces if row["task_id"] in train_task_ids)
    sample = Dataset.from_list(nlargest(sample_size, train_rows, key=trace_token_count))
    print(
        f"Testing {len(sample)} long training traces. "
        f"Longest: task {sample[0]['task_id']}, {trace_token_count(sample[0]):,} tokens."
    )

    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj"],
        r=8,
        lora_alpha=16,
    )

    with TemporaryDirectory(prefix="chillrl-sft-smoke-") as output_dir:
        config = SFTConfig(
            output_dir=output_dir,
            model_init_kwargs={"dtype": torch.float16},
            fp16=True,
            bf16=False,
            per_device_train_batch_size=gpu_batch_size,
            gradient_accumulation_steps=accumulation_steps,
            gradient_checkpointing=True,
            max_steps=updates,
            max_length=4096,
            learning_rate=5e-5,
            assistant_only_loss=True,
            packing=False,
            logging_steps=1,
            save_strategy="no",
            report_to="wandb",
            run_name="qwen3-0.6b-agent-sft-vram-smoke",
        )
        trainer = SFTTrainer(
            model=model_name,
            args=config,
            peft_config=lora_config,
            processing_class=tokenizer,
            train_dataset=sample,
        )

        max_tokens = max(len(row["input_ids"]) for row in trainer.train_dataset)
        print(f"Longest prepared trace in this sample: {max_tokens} tokens")

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        try:
            result = trainer.train()
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
        finally:
            allocated = torch.cuda.max_memory_allocated() / bytes_per_gib
            reserved = torch.cuda.max_memory_reserved() / bytes_per_gib
            print(f"Peak PyTorch VRAM: {allocated:.2f} GiB allocated, {reserved:.2f} GiB reserved")

        print(f"Completed {result.global_step} optimizer update in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
