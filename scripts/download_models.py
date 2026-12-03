"""Download the Hugging Face models into the image at build time (no download on the first question)."""
from huggingface_hub import snapshot_download

for repo in ("microsoft/graphcodebert-base", "cross-encoder/nli-deberta-v3-base", "deepset/tinyroberta-squad2"):
    snapshot_download(repo, allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors", "*.bin", "merges.txt", "vocab*"])
    print("ok", repo)
