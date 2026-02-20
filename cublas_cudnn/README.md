# 这个repo 是为了实现qwen2.5的所有实现 同时复习python的实现

## 首先下载并查看qwen2.5的模型权重

```bash
uv run python download_model/download_model.py 
```

下载完了之后查看模型的架构

```bash
uv run python download_model/check_architecture.py 
```

https://arxiv.org/pdf/2412.15115
这个是qwen2.5的技术报告

```bash
Models |Layers| Heads (Q / KV) |Tie Embedding |Context / Generation| Length License

|0.5B | 24 |14 / 2 | Yes | 32K / 8K | Apache 2.0|
|1.5B | 28 |12 / 2 |Yes |32K / 8K| Apache 2.0
|3B   |36  |16 / 2 |Yes |32K / 8K |Qwen Research|
|7B   |28  |28 / 4 |No |128K / 8K |Apache 2.0|
|14B  |48  |40 / 8 |No |128K / 8K |Apache 2.0|
|32B  |64  |40 / 8 |No |128K / 8K |Apache 2.0|
|72B  |80  |64 / 8 |No |128K / 8K |Qwen|
```