import os
from huggingface_hub import snapshot_download

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Fast / local tier
FAST_REPO = os.environ.get("FAST_REPO", "google/flan-t5-small")
FAST_DEST = os.path.join(MODELS_DIR, "fast_copilot")

# Powerful tier (change if you want a smaller built-in model like Qwen/Qwen2.5-3B-Instruct)
POWERFUL_REPO = os.environ.get("POWERFUL_REPO", "Qwen/Qwen2.5-7B-Instruct")
POWERFUL_DEST = os.path.join(MODELS_DIR, "powerful_copilot")

os.makedirs(FAST_DEST, exist_ok=True)
os.makedirs(POWERFUL_DEST, exist_ok=True)

print(f"Downloading fast model ({FAST_REPO}) -> {FAST_DEST}")
snapshot_download(
    repo_id=FAST_REPO,
    local_dir=FAST_DEST,
    resume_download=True,
)

print(f"Downloading powerful model ({POWERFUL_REPO}) -> {POWERFUL_DEST}")
snapshot_download(
    repo_id=POWERFUL_REPO,
    local_dir=POWERFUL_DEST,
    resume_download=True,
)

print("All models downloaded into app folder.")