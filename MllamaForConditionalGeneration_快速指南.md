# MllamaForConditionalGeneration 快速指南

## 目录
- [模型结构概览](#模型结构概览)
- [快速访问组件](#快速访问组件)
- [Vision Model 详解](#vision-model-详解)
- [Multi-Modal Projector 详解](#multi-modal-projector-详解)
- [Language Model 详解](#language-model-详解)
- [常见修改场景](#常见修改场景)
- [微调策略](#微调策略)

---

## 模型结构概览

### 核心架构

```
MllamaForConditionalGeneration
├── vision_model (MllamaVisionModel)
│   ├── patch_embedding
│   ├── gated_positional_embedding
│   ├── pre_tile_positional_embedding
│   ├── post_tile_positional_embedding
│   ├── layernorm_pre
│   ├── layernorm_post
│   ├── transformer (N × MllamaVisionEncoderLayer)
│   └── global_transformer (M × MllamaVisionEncoderLayer)
│
├── multi_modal_projector (MllamaMultiModalProjector)
│   └── Linear 或 Sequential layers
│
└── language_model (MllamaForCausalLM)
    ├── model
    │   ├── embed_tokens (Embedding)
    │   ├── layers (解码器层栈)
    │   │   ├── MllamaSelfAttentionDecoderLayer (多个)
    │   │   └── MllamaCrossAttentionDecoderLayer (多个)
    │   └── norm (RMSNorm)
    └── lm_head (输出投影)
```

### 数据流

```
┌─────────┐      ┌─────────────────┐      ┌──────────────────┐      ┌──────────────┐
│  Image  │──────▶│  Vision Model   │──────▶│  Projector       │──────▶│              │
└─────────┘      └─────────────────┘      └──────────────────┘      │              │
                 (编码图像特征)           (投影到语言空间)           │  Language    │
                                                                     │  Model       │──────▶ 输出
┌─────────┐                                                         │              │
│  Text   │─────────────────────────────────────────────────────────▶│              │
└─────────┘                                                         └──────────────┘
                                                                   (交叉注意力融合)
```

---

## 快速访问组件

### 方法1: 直接属性访问（推荐）

```python
from transformers import MllamaForConditionalGeneration
import torch

# 加载模型
model = MllamaForConditionalGeneration.from_pretrained(
    "meta-llama/Llama-3.2-11B-Vision-Instruct",
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

# 访问三大组件
vision_model = model.vision_model
language_model = model.language_model
projector = model.multi_modal_projector

print(f"Vision Model: {type(vision_model).__name__}")
print(f"Language Model: {type(language_model).__name__}")
print(f"Projector: {type(projector).__name__}")
```

### 方法2: 遍历所有组件

```python
# 顶层组件
for name, module in model.named_children():
    print(f"{name}: {type(module).__name__}")
    # 输出:
    # vision_model: MllamaVisionModel
    # language_model: MllamaForCausalLM
    # multi_modal_projector: MllamaMultiModalProjector
```

### 方法3: 获取特定层

```python
# 获取 Vision Transformer 的所有层
vision_layers = model.vision_model.transformer.layers
print(f"Vision Encoder 层数: {len(vision_layers)}")

# 获取 Language Model 的所有层
language_layers = model.language_model.model.layers
print(f"Language Decoder 层数: {len(language_layers)}")

# 区分自注意力层和交叉注意力层
for i, layer in enumerate(language_layers):
    layer_type = type(layer).__name__
    has_cross_attn = hasattr(layer, 'cross_attn')
    print(f"Layer {i}: {layer_type}, has_cross_attn={has_cross_attn}")
```

---

## Vision Model 详解

### 结构组成

```python
vision_model = model.vision_model

# 1. Patch Embedding: 将图像分割成patches并嵌入
patch_embed = vision_model.patch_embedding
# Conv2d: (3, 1280, kernel_size=(14, 14), stride=(14, 14))
print(f"Patch size: {patch_embed.conv.kernel_size}")
print(f"Embedding dim: {patch_embed.conv.out_channels}")

# 2. Positional Embeddings
gated_pos_embed = vision_model.gated_positional_embedding
pre_tile_pos_embed = vision_model.pre_tile_positional_embedding
post_tile_pos_embed = vision_model.post_tile_positional_embedding

# 3. LayerNorm
layernorm_pre = vision_model.layernorm_pre   # 编码器前归一化
layernorm_post = vision_model.layernorm_post # 编码器后归一化

# 4. Transformer Encoder Layers
transformer_layers = vision_model.transformer.layers
print(f"Transformer 层数: {len(transformer_layers)}")

# 5. Global Transformer
global_transformer_layers = vision_model.global_transformer.layers
print(f"Global Transformer 层数: {len(global_transformer_layers)}")
```

### Vision Encoder Layer 结构

```python
# 获取第一层作为示例
first_layer = vision_model.transformer.layers[0]

# 组件:
# - self_attn: MllamaVisionSdpaAttention (自注意力)
# - mlp: MllamaVisionMLP (前馈网络)
# - input_layernorm: LayerNorm
# - post_attention_layernorm: LayerNorm

print("第一层结构:")
for name, module in first_layer.named_children():
    print(f"  {name}: {type(module).__name__}")
```

### 获取 Vision 输出

```python
from PIL import Image
from transformers import AutoProcessor

# 加载处理器
processor = AutoProcessor.from_pretrained("meta-llama/Llama-3.2-11B-Vision-Instruct")

# 准备图像
image = Image.open("example.jpg")
inputs = processor(images=image, return_tensors="pt").to(model.device)

# 获取 Vision Model 输出
with torch.no_grad():
    vision_outputs = model.vision_model(
        pixel_values=inputs['pixel_values'],
        output_hidden_states=True,    # 获取所有层的输出
        output_attentions=True         # 获取注意力权重
    )

print("Vision outputs:")
print(f"  last_hidden_state: {vision_outputs.last_hidden_state.shape}")  # [batch, seq_len, hidden_dim]
print(f"  hidden_states: {len(vision_outputs.hidden_states)} 层")
print(f"  attentions: {len(vision_outputs.attentions)} 层")
```

### 修改 Vision Model

```python
# 示例1: 冻结 Vision Model
for param in model.vision_model.parameters():
    param.requires_grad = False

# 示例2: 仅冻结特定层（前N层）
num_freeze_layers = 10
for i, layer in enumerate(model.vision_model.transformer.layers):
    if i < num_freeze_layers:
        for param in layer.parameters():
            param.requires_grad = False

# 示例3: 添加适配器层
class VisionAdapter(nn.Module):
    def __init__(self, hidden_size, adapter_size=64):
        super().__init__()
        self.down_proj = nn.Linear(hidden_size, adapter_size)
        self.up_proj = nn.Linear(adapter_size, hidden_size)
        self.activation = nn.ReLU()

    def forward(self, x):
        return x + self.up_proj(self.activation(self.down_proj(x)))

# 在每个 vision layer 后添加适配器
hidden_size = model.config.vision_config.hidden_size
for layer in model.vision_model.transformer.layers:
    layer.adapter = VisionAdapter(hidden_size)
```

---

## Multi-Modal Projector 详解

### 结构

Projector 将视觉特征投影到语言模型的嵌入空间：

```python
projector = model.multi_modal_projector

# 查看结构
print("Projector 结构:")
for name, module in projector.named_children():
    print(f"  {name}: {type(module).__name__}")
    if hasattr(module, 'in_features') and hasattr(module, 'out_features'):
        print(f"    {module.in_features} -> {module.out_features}")

# 通常是一个简单的线性层或多层感知机
# 输入维度: vision_config.hidden_size (例如 1280)
# 输出维度: text_config.hidden_size (例如 4096)
```

### 获取维度信息

```python
vision_hidden_size = model.config.vision_config.hidden_size
language_hidden_size = model.config.text_config.hidden_size

print(f"Vision hidden size: {vision_hidden_size}")
print(f"Language hidden size: {language_hidden_size}")
print(f"Projector: {vision_hidden_size} -> {language_hidden_size}")
```

### 替换 Projector

#### 方法1: 简单线性投影

```python
import torch.nn as nn

# 创建新的简单投影器
new_projector = nn.Linear(
    model.config.vision_config.hidden_size,
    model.config.text_config.hidden_size,
    bias=True
)

# 替换
model.multi_modal_projector = new_projector
```

#### 方法2: 多层投影器（更强表达力）

```python
class EnhancedProjector(nn.Module):
    def __init__(self, vision_dim, language_dim, num_layers=2, dropout=0.1):
        super().__init__()
        layers = []

        # 第一层
        layers.extend([
            nn.Linear(vision_dim, language_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        ])

        # 中间层
        for _ in range(num_layers - 1):
            layers.extend([
                nn.Linear(language_dim, language_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            ])

        self.projector = nn.Sequential(*layers)

    def forward(self, x):
        return self.projector(x)

# 创建并替换
enhanced_projector = EnhancedProjector(
    vision_dim=model.config.vision_config.hidden_size,
    language_dim=model.config.text_config.hidden_size,
    num_layers=3,
    dropout=0.1
)

model.multi_modal_projector = enhanced_projector
```

#### 方法3: 可学习的门控投影器

```python
class GatedProjector(nn.Module):
    def __init__(self, vision_dim, language_dim):
        super().__init__()
        self.linear = nn.Linear(vision_dim, language_dim)
        self.gate = nn.Sequential(
            nn.Linear(vision_dim, language_dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        projected = self.linear(x)
        gate_values = self.gate(x)
        return projected * gate_values

model.multi_modal_projector = GatedProjector(
    vision_dim=model.config.vision_config.hidden_size,
    language_dim=model.config.text_config.hidden_size
)
```

### 测试 Projector

```python
# 获取 vision 输出
with torch.no_grad():
    vision_outputs = model.vision_model(pixel_values=inputs['pixel_values'])
    vision_features = vision_outputs.last_hidden_state

    print(f"Vision features shape: {vision_features.shape}")
    # [batch_size, num_patches, vision_hidden_size]

    # 通过 projector
    projected_features = model.multi_modal_projector(vision_features)

    print(f"Projected features shape: {projected_features.shape}")
    # [batch_size, num_patches, language_hidden_size]
```

---

## Language Model 详解

### 结构组成

```python
language_model = model.language_model

# 1. Embedding Layer
embed_tokens = language_model.model.embed_tokens
print(f"词汇表大小: {embed_tokens.num_embeddings}")
print(f"嵌入维度: {embed_tokens.embedding_dim}")

# 2. Decoder Layers
decoder_layers = language_model.model.layers
print(f"解码器层数: {len(decoder_layers)}")

# 3. Final Norm
final_norm = language_model.model.norm
print(f"Final norm: {type(final_norm).__name__}")

# 4. LM Head (输出投影)
lm_head = language_model.lm_head
print(f"LM Head 输出维度: {lm_head.out_features}")
```

### 区分两种解码器层

Language Model 包含两种类型的解码器层：

#### 1. Self-Attention Decoder Layer

```python
# 仅包含自注意力的层（用于纯文本处理）
# MllamaSelfAttentionDecoderLayer

self_attn_layers = [
    i for i, layer in enumerate(decoder_layers)
    if not hasattr(layer, 'cross_attn')
]

print(f"Self-Attention 层位置: {self_attn_layers}")

# 获取一个自注意力层
if self_attn_layers:
    layer = decoder_layers[self_attn_layers[0]]
    print("\nSelf-Attention Layer 组件:")
    for name, _ in layer.named_children():
        print(f"  - {name}")
    # 输出:
    #   - self_attn
    #   - mlp
    #   - input_layernorm
    #   - post_attention_layernorm
```

#### 2. Cross-Attention Decoder Layer

```python
# 包含交叉注意力的层（用于图文融合）
# MllamaCrossAttentionDecoderLayer

cross_attn_layers = [
    i for i, layer in enumerate(decoder_layers)
    if hasattr(layer, 'cross_attn')
]

print(f"Cross-Attention 层位置: {cross_attn_layers}")

# 获取一个交叉注意力层
if cross_attn_layers:
    layer = decoder_layers[cross_attn_layers[0]]
    print("\nCross-Attention Layer 组件:")
    for name, _ in layer.named_children():
        print(f"  - {name}")
    # 输出:
    #   - self_attn
    #   - cross_attn          ← 额外的交叉注意力模块
    #   - mlp
    #   - input_layernorm
    #   - post_attention_layernorm
    #   - post_cross_attention_layernorm  ← 额外的归一化层
```

### 访问特定层

```python
# 访问第一个交叉注意力层
first_cross_attn_layer = decoder_layers[cross_attn_layers[0]]

# 获取交叉注意力模块
cross_attn = first_cross_attn_layer.cross_attn

print(f"Cross-Attention 类型: {type(cross_attn).__name__}")
print(f"Num heads: {cross_attn.num_heads}")
print(f"Hidden size: {cross_attn.hidden_size}")
```

### 修改 Language Model

```python
# 示例1: 冻结整个语言模型
for param in model.language_model.parameters():
    param.requires_grad = False

# 示例2: 仅解冻交叉注意力层（常用于视觉微调）
# 先冻结所有
for param in model.language_model.parameters():
    param.requires_grad = False

# 然后解冻交叉注意力
for layer in decoder_layers:
    if hasattr(layer, 'cross_attn'):
        for param in layer.cross_attn.parameters():
            param.requires_grad = True
        # 也可以解冻对应的 LayerNorm
        for param in layer.post_cross_attention_layernorm.parameters():
            param.requires_grad = True

# 示例3: 仅训练最后N层
num_trainable_layers = 4
trainable_layer_indices = list(range(len(decoder_layers) - num_trainable_layers, len(decoder_layers)))

for param in model.language_model.parameters():
    param.requires_grad = False

for i in trainable_layer_indices:
    for param in decoder_layers[i].parameters():
        param.requires_grad = True
```

---

## 常见修改场景

### 场景1: 仅微调 Projector（最轻量）

```python
# 冻结 Vision 和 Language
for param in model.vision_model.parameters():
    param.requires_grad = False

for param in model.language_model.parameters():
    param.requires_grad = False

# Projector 保持可训练
# 计算可训练参数
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())

print(f"可训练参数: {trainable_params:,} / {total_params:,}")
print(f"可训练比例: {100 * trainable_params / total_params:.4f}%")
```

**适用场景**: 快速适配新的视觉任务，保持语言和视觉能力不变

### 场景2: 微调 Projector + Cross-Attention

```python
# 冻结所有
for param in model.parameters():
    param.requires_grad = False

# 解冻 Projector
for param in model.multi_modal_projector.parameters():
    param.requires_grad = True

# 解冻所有交叉注意力层
for layer in model.language_model.model.layers:
    if hasattr(layer, 'cross_attn'):
        for param in layer.cross_attn.parameters():
            param.requires_grad = True
        for param in layer.post_cross_attention_layernorm.parameters():
            param.requires_grad = True
```

**适用场景**: 深度适配视觉-语言交互，改善多模态理解

### 场景3: 微调 Vision + Projector（保持语言能力）

```python
# 仅冻结语言模型
for param in model.language_model.parameters():
    param.requires_grad = False

# Vision 和 Projector 保持可训练
```

**适用场景**: 适配新的视觉领域（医学影像、卫星图像等），保持文本生成能力

### 场景4: 全量微调（最灵活但最耗资源）

```python
# 所有参数可训练
for param in model.parameters():
    param.requires_grad = True

# 或者使用 LoRA 等 PEFT 方法减少显存
from peft import LoraConfig, get_peft_model

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
```

**适用场景**: 大规模定制化任务，有充足算力

### 场景5: 替换 Projector + 微调

```python
# 1. 创建新的 Projector
new_projector = EnhancedProjector(
    vision_dim=model.config.vision_config.hidden_size,
    language_dim=model.config.text_config.hidden_size,
    num_layers=3
)

# 2. 替换
model.multi_modal_projector = new_projector

# 3. 冻结其他组件
for param in model.vision_model.parameters():
    param.requires_grad = False
for param in model.language_model.parameters():
    param.requires_grad = False

# 4. 仅训练新 Projector
```

**适用场景**: 探索更好的视觉-语言对齐方法

---

## 微调策略

### 打印参数摘要

```python
def print_trainable_parameters(model):
    """打印各组件的可训练参数统计"""
    component_stats = {
        "vision_model": {"total": 0, "trainable": 0},
        "language_model": {"total": 0, "trainable": 0},
        "multi_modal_projector": {"total": 0, "trainable": 0}
    }

    for component_name in component_stats.keys():
        component = getattr(model, component_name)
        for param in component.parameters():
            num_params = param.numel()
            component_stats[component_name]["total"] += num_params
            if param.requires_grad:
                component_stats[component_name]["trainable"] += num_params

    print("="*70)
    print("可训练参数摘要")
    print("="*70)

    total = sum(stats["total"] for stats in component_stats.values())
    trainable = sum(stats["trainable"] for stats in component_stats.values())

    print(f"\n总参数: {total:,}")
    print(f"可训练: {trainable:,} ({100*trainable/total:.4f}%)")

    print("\n各组件:")
    for name, stats in component_stats.items():
        t = stats["total"]
        tr = stats["trainable"]
        pct = 100 * tr / t if t > 0 else 0
        print(f"  {name}:")
        print(f"    总参数: {t:,}")
        print(f"    可训练: {tr:,} ({pct:.2f}%)")

# 使用
print_trainable_parameters(model)
```

### 微调策略对比表

| 策略 | 可训练参数比例 | 显存占用 | 训练速度 | 适用场景 |
|-----|--------------|---------|---------|---------|
| 仅 Projector | ~0.01% | 极低 | 极快 | 快速适配 |
| Projector + Cross-Attn | ~0.1-1% | 低 | 快 | 视觉-语言对齐 |
| Vision + Projector | ~10-20% | 中 | 中 | 新视觉领域 |
| 全量微调 | 100% | 极高 | 慢 | 完全定制 |
| LoRA 全模型 | ~0.5-2% | 中低 | 中快 | 通用微调 |

---

## 保存和加载

### 保存整个模型

```python
# 保存
model.save_pretrained("./my_finetuned_mllama")
processor.save_pretrained("./my_finetuned_mllama")

# 加载
from transformers import MllamaForConditionalGeneration, AutoProcessor

model = MllamaForConditionalGeneration.from_pretrained(
    "./my_finetuned_mllama",
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
processor = AutoProcessor.from_pretrained("./my_finetuned_mllama")
```

### 仅保存/加载特定组件

```python
import torch
import os

save_dir = "./mllama_components"
os.makedirs(save_dir, exist_ok=True)

# 保存 Vision Model
torch.save(
    model.vision_model.state_dict(),
    os.path.join(save_dir, "vision_model.pt")
)

# 保存 Projector
torch.save(
    model.multi_modal_projector.state_dict(),
    os.path.join(save_dir, "projector.pt")
)

# 保存 Language Model
torch.save(
    model.language_model.state_dict(),
    os.path.join(save_dir, "language_model.pt")
)

# 加载特定组件
model.multi_modal_projector.load_state_dict(
    torch.load(os.path.join(save_dir, "projector.pt"))
)
```

### 使用 PEFT 保存

```python
from peft import PeftModel

# 如果使用了 PEFT (如 LoRA)
# 仅保存适配器权重（非常小）
model.save_pretrained("./lora_adapters")

# 加载时
from transformers import MllamaForConditionalGeneration
from peft import PeftModel

base_model = MllamaForConditionalGeneration.from_pretrained(
    "meta-llama/Llama-3.2-11B-Vision-Instruct",
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

model = PeftModel.from_pretrained(base_model, "./lora_adapters")
```

---

## 实用工具函数

### 获取模型配置信息

```python
def print_model_config(model):
    """打印模型配置信息"""
    config = model.config

    print("Vision Config:")
    print(f"  hidden_size: {config.vision_config.hidden_size}")
    print(f"  num_hidden_layers: {config.vision_config.num_hidden_layers}")
    print(f"  num_attention_heads: {config.vision_config.num_attention_heads}")
    print(f"  image_size: {config.vision_config.image_size}")
    print(f"  patch_size: {config.vision_config.patch_size}")

    print("\nText Config:")
    print(f"  hidden_size: {config.text_config.hidden_size}")
    print(f"  num_hidden_layers: {config.text_config.num_hidden_layers}")
    print(f"  num_attention_heads: {config.text_config.num_attention_heads}")
    print(f"  vocab_size: {config.text_config.vocab_size}")

print_model_config(model)
```

### 查找特定类型的层

```python
def find_layers_by_type(model, layer_type_name):
    """查找特定类型的层"""
    matching_layers = []

    for name, module in model.named_modules():
        if layer_type_name in type(module).__name__:
            matching_layers.append((name, module))

    return matching_layers

# 查找所有交叉注意力层
cross_attn_layers = find_layers_by_type(model, "CrossAttention")
print(f"找到 {len(cross_attn_layers)} 个交叉注意力层")

for name, _ in cross_attn_layers[:3]:  # 显示前3个
    print(f"  - {name}")
```

### 计算模型大小

```python
def get_model_size_mb(model):
    """计算模型大小（MB）"""
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()

    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()

    size_all_mb = (param_size + buffer_size) / 1024**2
    return size_all_mb

print(f"模型大小: {get_model_size_mb(model):.2f} MB")

# 各组件大小
print(f"Vision Model: {get_model_size_mb(model.vision_model):.2f} MB")
print(f"Language Model: {get_model_size_mb(model.language_model):.2f} MB")
print(f"Projector: {get_model_size_mb(model.multi_modal_projector):.2f} MB")
```

---

## 常见问题

### Q1: 如何确定哪些层是交叉注意力层？

```python
cross_attn_indices = []
for i, layer in enumerate(model.language_model.model.layers):
    if hasattr(layer, 'cross_attn'):
        cross_attn_indices.append(i)

print(f"交叉注意力层索引: {cross_attn_indices}")
```

### Q2: 如何修改投影器但保持其他组件的预训练权重？

```python
# 1. 保存原始 projector 的配置（如果需要参考）
original_projector_state = model.multi_modal_projector.state_dict()

# 2. 创建并替换新的 projector
new_projector = YourCustomProjector(...)
model.multi_modal_projector = new_projector

# 3. 冻结其他组件
for param in model.vision_model.parameters():
    param.requires_grad = False
for param in model.language_model.parameters():
    param.requires_grad = False

# 新的 projector 是随机初始化的，只有它是可训练的
```

### Q3: 如何在推理时禁用 Vision Model 以节省显存？

```python
# 对于纯文本输入，不需要 vision_model
# 可以将其移到 CPU 或删除

# 方法1: 移到 CPU
model.vision_model = model.vision_model.cpu()

# 方法2: 删除（如果确定不需要）
# del model.vision_model

# 推理时只传文本
inputs = processor(text="Hello", return_tensors="pt").to(model.device)
outputs = model.generate(**inputs)
```

### Q4: 如何使用梯度检查点减少显存？

```python
# 启用梯度检查点
model.gradient_checkpointing_enable()

# 注意：梯度检查点会增加训练时间（约20-30%），但可以节省大量显存
```

---

## 总结

### 核心要点

1. **三大组件**: Vision Model, Multi-Modal Projector, Language Model
2. **直接访问**: 使用 `model.vision_model`, `model.multi_modal_projector`, `model.language_model`
3. **两种解码器层**: Self-Attention (纯文本) 和 Cross-Attention (图文融合)
4. **常见微调策略**:
   - 最轻: 仅 Projector
   - 推荐: Projector + Cross-Attention
   - 高级: Vision + Projector
   - 完全: 全模型 (建议使用 LoRA)

5. **组件替换**: 可以自由替换 Projector 以探索更好的视觉-语言对齐方法

### 下一步

- 查看完整代码示例: `mllama_structure_guide.py`
- 阅读微调教程: `getting-started/finetuning/finetune_vision_model.md`
- 探索数据集准备: `getting-started/finetuning/datasets/`

---

## 参考资源

- Hugging Face Transformers 文档: https://huggingface.co/docs/transformers
- Llama 3.2 Vision 模型卡: https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct
- PEFT 库: https://github.com/huggingface/peft
