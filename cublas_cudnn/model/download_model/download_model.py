from huggingface_hub import snapshot_download

local_dir = snapshot_download(
    repo_id="Qwen/Qwen2.5-7B",
    local_dir="/home/fredkeira/Data/models/Qwen/Qwen2.5-7B",
    # ⭐ 多线程下载（7B 必开）
    max_workers=8,
    # ⭐ 支持断点续传（下 14GB 必开）
    resume_download=True
)
print("Saved to:", local_dir)
# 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