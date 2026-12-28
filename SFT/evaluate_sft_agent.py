import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

test_dataset = load_dataset(
    "google-research-datasets/mbpp",
    "sanitized",
    split="test",
)

teacher_traces = load_dataset(
    "training-agents-course/mbpp-teacher-traces",
    split="train",
    streaming=True,
)

test_task_ids = set(test_dataset["task_id"])
teacher_task_ids = {trace["task_id"] for trace in teacher_traces}
overlap = test_task_ids & teacher_task_ids

# print("Test problems:", len(test_dataset))
# print("Overlapping task IDs:", len(overlap))
assert not overlap, f"Test tasks found in teacher traces: {sorted(overlap)}"

problem = test_dataset[0]
# print("\nTask ID:", problem["task_id"])
# print("Prompt:", problem["prompt"])
# print("Example test:", problem["test_list"][0])
# print("Hidden tests:", problem["test_list"][1:])

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
tools = next(iter(teacher_traces))["tools"]

user_prompt = (
    "You are an expert Python programmer solving a task inside a live Python session.\n\n"
    "Rules:\n"
    "1. Use the tool `run_python` to write and test your code. "
    "Variables and functions persist between calls.\n"
    "2. Define exactly the function the task asks for. "
    "The example test shows the expected signature.\n"
    "3. Hidden tests will run in this same session after you finish, "
    "so your final function must be defined and correct.\n\n"
    f"Task: {problem['prompt']}\n\n"
    f"Example test: {problem['test_list'][0]}\n"
)

messages = [{"role": "user", "content": user_prompt}]

rendered_prompt = tokenizer.apply_chat_template(
    messages,
    tools=tools,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)

print("\nPrompt sent to the model:")
# print(rendered_prompt)


device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-0.6B",
    dtype=dtype,
).to(device)
model.eval()

inputs = tokenizer(
    rendered_prompt,
    return_tensors="pt",
    add_special_tokens=False,
).to(device)

with torch.inference_mode():
    output_ids = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=False,
    )

prompt_length = inputs["input_ids"].shape[1]
new_token_ids = output_ids[0, prompt_length:]
assistant_turn = tokenizer.decode(new_token_ids, skip_special_tokens=False)

print("\nGenerated assistant turn:")
print(assistant_turn)