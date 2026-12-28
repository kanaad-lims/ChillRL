import subprocess
import modal

app = modal.App("example-basic-gpus")

@app.function(gpu="T4")
def check_gpu():
    subprocess.run(["nvidia-smi"], check=True)

@app.local_entrypoint()
def main():
    check_gpu.remote()