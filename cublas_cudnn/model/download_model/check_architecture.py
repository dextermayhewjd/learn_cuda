from transformers import AutoModelForCausalLM, AutoConfig
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 1. 确认GPU可用
print(f"GPU是否可用: {torch.cuda.is_available()}")
device = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"使用设备: {device}")

# 2. 加载本地模型（指定GPU）
# 加载Qwen2.5配置/模型（按需选择版本，如7B/1.8B/0.5B）
model_path = "/home/fredkeira/Data/models/Qwen/Qwen2.5-7B"
# model_path = "/home/fredkeira/Data/models/Qwen/Qwen2.5-Math-1.5B"


model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16,  # 节省GPU显存（可选）
    device_map=device,          # 加载到指定GPU
    low_cpu_mem_usage=True      # 减少CPU内存占用
)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# 3. 打印完整模型架构（关键）
print("\n=== Qwen2.5完整架构 ===")
print(model)

# 4. 打印单个Transformer Block的细节（核心推理算子）
print("\n=== 单个Transformer Block架构（GPU加载） ===")
# 取第一个Block
first_layer = model.model.layers[0]
print(first_layer)

# 5. 打印关键模块的参数维度（验证权重加载正确）
print("\n=== 关键模块参数维度 ===")
# 打印Embedding层权重维度
print(f"Embedding权重维度: {model.model.embed_tokens.weight.shape}")
# 打印第一个Block的Q投影层权重维度
print(f"Q投影层权重维度: {first_layer.self_attn.q_proj.weight.shape}")
# 打印第一个Block的RMSNorm权重维度
print(f"RMSNorm权重维度: {first_layer.input_layernorm.weight.shape}")
# 打印LM Head权重维度
print(f"LM Head权重维度: {model.lm_head.weight.shape}")