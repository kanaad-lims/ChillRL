import argparse
import json
import os
import subprocess
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from uuid import uuid4

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_NAME = "Qwen/Qwen3-0.6B"
OUTPUT_DIR = Path(__file__).resolve().parent / "sft_output"
DOCKER_IMAGE = "python:3.12-slim"
MAX_TURNS = 6
MAX_NEW_TOKENS = 256

TASK_TEMPLATE = (
    "You are an expert Python programmer solving a task inside a live Python session.\n\n"
    "Rules:\n"
    "1. Use the tool `run_python` to write and test your code. "
    "Variables and functions persist between calls.\n"
    "2. Define exactly the function the task asks for. "
    "The example test shows the expected signature.\n"
    "3. Hidden tests will run in this same session after you finish, "
    "so your final function must be defined and correct.\n\n"
    "Task: {task}\n\n"
    "Example test: {example_test}\n"
)

# This interpreter runs inside the container. Each request reuses its namespace.
PYTHON_WORKER = """
import ast
import io
import json
import reprlib
import sys
from contextlib import redirect_stderr, redirect_stdout

namespace = {'__name__': '__main__'}
print(json.dumps({'ready': True}), flush=True)
for line in sys.stdin:
    code = json.loads(line)['code']
    output = io.StringIO()
    ok = True
    with redirect_stdout(output), redirect_stderr(output):
        try:
            tree = ast.parse(code)
            last = tree.body[-1] if tree.body else None
            if isinstance(last, ast.Expr):
                tree.body.pop()
            exec(compile(tree, '<tool>', 'exec'), namespace)
            if isinstance(last, ast.Expr):
                value = eval(compile(ast.Expression(last.value), '<tool>', 'eval'), namespace)
                if value is not None:
                    print(reprlib.repr(value))
        except BaseException as error:
            ok = False
            print(f'{type(error).__name__}: {error}')
    content = output.getvalue().strip()
    if len(content) > 4000:
        content = content[:4000] + '\\n[tool output truncated]'
    print(json.dumps({'ok': ok, 'content': content or '(no output, exit_code=0)'}), flush=True)
"""


@contextmanager
def docker_python_session():
    name = f"chillrl-mbpp-{uuid4().hex[:12]}"
    command = [
        "docker", "run", "--rm", "-i", "--name", name,
        "--network=none", "--read-only", "--user=65534:65534",
        "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--memory=256m", "--cpus=1", "--pids-limit=32",
        DOCKER_IMAGE, "python", "-I", "-B", "-u", "-c", PYTHON_WORKER,
    ]
    # Read replies in a separate thread so a stuck Python call has a host timeout.
    replies = Queue()
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as process:
        def read_replies():
            for line in process.stdout:
                replies.put(line)
            replies.put(None)

        def read_reply(timeout):
            try:
                line = replies.get(timeout=timeout)
            except Empty as error:
                raise TimeoutError("Python container timed out.") from error
            if line is None:
                raise RuntimeError("Python container exited unexpectedly. Check Docker's output.")
            return json.loads(line)

        def run_python(code):
            process.stdin.write(json.dumps({"code": code}) + "\n")
            process.stdin.flush()
            return read_reply(timeout=10)

        Thread(target=read_replies, daemon=True).start()
        try:
            if read_reply(timeout=120) != {"ready": True}:
                raise RuntimeError("Python container sent an unexpected startup reply.")
            yield run_python
        finally:
            process.stdin.close()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                try:
                    subprocess.run(
                        ["docker", "rm", "--force", name],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=10,
                    )
                finally:
                    if process.poll() is None:
                        process.kill()


@contextmanager
def local_python_session():
    from smolagents.local_python_executor import InterpreterError, LocalPythonExecutor

    executor = LocalPythonExecutor(additional_authorized_imports=[])
    executor.send_tools({})  # Register the standard built-ins without adding custom tools.

    def run_python(code):
        try:
            result = executor(code)
        except InterpreterError as error:
            return {"ok": False, "content": f"Python error: {error}"}
        parts = [result.logs.strip()] if result.logs else []
        if result.output is not None and not callable(result.output):
            parts.append(repr(result.output))
        return {"ok": True, "content": "\n".join(parts) or "(no output, exit_code=0)"}

    yield run_python


def generate_turn(model, tokenizer, messages, tools):
    prompt = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    new_tokens = output[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=False).removesuffix("<|im_end|>").strip()


def parse_assistant_turn(text):
    content, tag, rest = text.partition("<tool_call>")
    message = {"role": "assistant", "content": content.strip()}
    calls = []
    while tag:
        payload = rest.lstrip()
        call, end = json.JSONDecoder().raw_decode(payload)
        tail = payload[end:].lstrip()
        if not tail.startswith("</tool_call>"):
            raise ValueError("Missing closing tool-call tag.")
        if not isinstance(call, dict) or call.get("name") != "run_python":
            raise ValueError("Expected a call to run_python.")
        arguments = call.get("arguments")
        if not isinstance(arguments, dict) or not isinstance(arguments.get("code"), str):
            raise ValueError("run_python requires a code string.")
        calls.append({"type": "function", "function": call})
        _, tag, rest = tail.removeprefix("</tool_call>").partition("<tool_call>")
    if calls:
        message["tool_calls"] = calls
    return message, calls


def evaluate_problem(model, tokenizer, problem, tools, executor_name, *, review_local_calls=True):
    tests = problem["test_list"]
    messages = [{"role": "user", "content": TASK_TEMPLATE.format(
        task=problem["prompt"], example_test=tests[0],
    )}]
    tool_errors = 0
    tool_calls = 0
    tests_passed = 0
    stop_reason = "turn_limit"
    session = local_python_session if executor_name == "local" else docker_python_session
    with session() as run_python:
        try:
            for _ in range(MAX_TURNS):
                turn = generate_turn(model, tokenizer, messages, tools)
                try:
                    assistant_message, calls = parse_assistant_turn(turn)
                except ValueError as error:
                    messages.append({"role": "assistant", "content": turn})
                    stop_reason = f"malformed_tool_call: {error}"
                    break
                messages.append(assistant_message)
                if not calls:
                    stop_reason = "final_reply"
                    break
                for call in calls:
                    code = call["function"]["arguments"]["code"]
                    if executor_name == "local" and review_local_calls:
                        print(f"\nGenerated Python for task {problem['task_id']}:\n{code}")
                        if input("Run this code locally? [y/N] ").strip().lower() != "y":
                            raise SystemExit("Evaluation stopped before executing the snippet.")
                    tool_calls += 1
                    result = run_python(code)
                    tool_errors += int(not result["ok"])
                    messages.append({"role": "tool", "content": result["content"]})

            # Grade the function left in this session, including the visible test.
            for setup in problem["test_imports"]:
                run_python(setup)
            for test in tests:
                tests_passed += int(run_python(test)["ok"])
        except TimeoutError:
            stop_reason = "python_timeout"

    return {
        "task_id": problem["task_id"],
        "executor": executor_name,
        "tests_passed": tests_passed,
        "tests_total": len(tests),
        "solved": tests_passed == len(tests),
        "tool_calls": tool_calls,
        "tool_errors": tool_errors,
        "stop_reason": stop_reason,
        "messages": messages,
    }


def evaluate_model(
    name, model, tokenizer, problems, tools, results_file, executor_name, *, review_local_calls=True,
):
    outcomes = {}
    for problem in problems:
        result = evaluate_problem(
            model, tokenizer, problem, tools, executor_name, review_local_calls=review_local_calls,
        )
        results_file.write(json.dumps({"model": name, **result}) + "\n")
        results_file.flush()
        outcomes[result["task_id"]] = result
        print(
            f"{name} | task {result['task_id']} | "
            f"{result['tests_passed']}/{result['tests_total']} tests | {result['stop_reason']}",
            flush=True,
        )
    return outcomes


def main():
    parser = argparse.ArgumentParser(description="Compare base Qwen3 and its LoRA adapter on MBPP.")
    parser.add_argument("--limit", type=int, default=1, help="Number of test tasks to run per model.")
    parser.add_argument("--adapter", type=Path, default=OUTPUT_DIR / "checkpoint-139")
    parser.add_argument(
        "--executor", choices=("local", "docker"), default="local",
        help="Run code with the restricted local interpreter or in Docker.",
    )
    parser.add_argument("--no-review", action="store_true", help="Skip prompts for local tool calls.")
    parser.add_argument("--wandb", action="store_true", help="Log the aggregate results to W&B.")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be at least 1")
    if not (args.adapter / "adapter_config.json").is_file():
        parser.error(f"LoRA checkpoint not found at {args.adapter}")
    if args.executor == "docker":
        try:
            subprocess.run(["docker", "info"], check=True, stdout=subprocess.DEVNULL, timeout=15)
        except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
            parser.exit(1, "Start Docker and confirm `docker info` works from this terminal.\n")

    test_dataset = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    if args.limit > len(test_dataset):
        parser.error(f"--limit must be at most {len(test_dataset)}")
    teacher_traces = load_dataset(
        "training-agents-course/mbpp-teacher-traces", split="train", streaming=True,
    )
    tools = next(iter(teacher_traces))["tools"]
    overlap = set(test_dataset["task_id"]) & {trace["task_id"] for trace in teacher_traces}
    if overlap:
        raise ValueError(f"Test tasks found in teacher traces: {sorted(overlap)}")
    problems = test_dataset.sort("task_id").select(range(args.limit))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=dtype).to(device).eval()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    results_path = OUTPUT_DIR / f"mbpp-eval-{run_id}.jsonl"
    print(f"Writing per-task results to {results_path}", flush=True)
    with results_path.open("x", encoding="utf-8") as results_file:
        base = evaluate_model(
            "base", model, tokenizer, problems, tools, results_file, args.executor,
            review_local_calls=not args.no_review,
        )
        adapted_model = PeftModel.from_pretrained(model, args.adapter).eval()
        adapter = evaluate_model(
            "lora", adapted_model, tokenizer, problems, tools, results_file, args.executor,
            review_local_calls=not args.no_review,
        )

    summary = {
        "tasks": len(problems),
        "base_solved": sum(result["solved"] for result in base.values()),
        "lora_solved": sum(result["solved"] for result in adapter.values()),
        "lora_only": sum(adapter[task]["solved"] and not base[task]["solved"] for task in base),
        "base_only": sum(base[task]["solved"] and not adapter[task]["solved"] for task in base),
    }
    for name, outcomes in (("base", base), ("lora", adapter)):
        error_runs = [result for result in outcomes.values() if result["tool_errors"]]
        summary[f"{name}_tool_errors"] = sum(result["tool_errors"] for result in outcomes.values())
        summary[f"{name}_runs_with_tool_errors"] = len(error_runs)
        summary[f"{name}_recovered_runs"] = sum(result["solved"] for result in error_runs)
    print(json.dumps(summary, indent=2))

    if args.wandb:
        import wandb

        with wandb.init(
            project=os.getenv("WANDB_PROJECT", "chillrl-agent-sft"),
            name=f"qwen3-mbpp-eval-{run_id}",
            job_type="evaluation",
            config={"executor": args.executor},
        ) as run:
            run.log(summary)


if __name__ == "__main__":
    main()
