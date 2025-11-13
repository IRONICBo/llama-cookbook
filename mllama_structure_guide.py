#!/usr/bin/env python3
"""
MllamaForConditionalGeneration 模型结构获取和修改完全指南

本文件包含:
1. 模型结构的完整访问方法
2. Vision 和 Projector 组件的获取
3. 自定义修改模型结构的示例
4. 常见使用场景和最佳实践
"""

import torch
import torch.nn as nn
from transformers import (
    MllamaForConditionalGeneration,
    AutoProcessor,
    AutoConfig
)
from typing import Optional, Dict, Any


# ============================================================================
# Part 1: 模型结构概览和组件访问
# ============================================================================

class MllamaModelExplorer:
    """探索和访问 MllamaForConditionalGeneration 的内部结构"""

    def __init__(self, model_name: str = "meta-llama/Llama-3.2-11B-Vision-Instruct"):
        """
        初始化模型探索器

        Args:
            model_name: 模型名称或路径
        """
        print(f"Loading model: {model_name}")
        self.model = MllamaForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
        self.config = self.model.config

    def show_top_level_structure(self):
        """显示顶层结构"""
        print("\n" + "="*70)
        print("MllamaForConditionalGeneration 顶层结构")
        print("="*70)

        print("\n主要组件:")
        components = {
            "vision_model": "视觉编码器 (MllamaVisionModel)",
            "language_model": "语言模型 (MllamaForCausalLM)",
            "multi_modal_projector": "多模态投影器 (MllamaMultiModalProjector)"
        }

        for name, desc in components.items():
            if hasattr(self.model, name):
                component = getattr(self.model, name)
                print(f"  ✓ {name:25s} -> {desc}")
                print(f"    类型: {type(component).__name__}")
                print(f"    参数量: {sum(p.numel() for p in component.parameters()):,}")
            else:
                print(f"  ✗ {name:25s} -> 未找到")

        print(f"\n总参数量: {sum(p.numel() for p in self.model.parameters()):,}")

    def get_vision_model(self) -> nn.Module:
        """
        获取视觉编码器

        Returns:
            vision_model: MllamaVisionModel 实例
        """
        return self.model.vision_model

    def get_language_model(self) -> nn.Module:
        """
        获取语言模型

        Returns:
            language_model: MllamaForCausalLM 实例
        """
        return self.model.language_model

    def get_multi_modal_projector(self) -> nn.Module:
        """
        获取多模态投影器

        Returns:
            multi_modal_projector: MllamaMultiModalProjector 实例
        """
        return self.model.multi_modal_projector

    def show_vision_model_details(self):
        """显示 Vision Model 的详细结构"""
        print("\n" + "="*70)
        print("Vision Model (视觉编码器) 详细结构")
        print("="*70)

        vision = self.model.vision_model

        print("\n子组件:")
        print(f"  - patch_embedding: {type(vision.patch_embedding).__name__}")
        print(f"    输入通道: {vision.patch_embedding.conv.in_channels}")
        print(f"    输出维度: {vision.patch_embedding.conv.out_channels}")
        print(f"    Patch大小: {vision.patch_embedding.conv.kernel_size}")

        print(f"\n  - gated_positional_embedding: {type(vision.gated_positional_embedding).__name__}")
        print(f"    嵌入维度: {vision.gated_positional_embedding.embedding.shape}")

        print(f"\n  - pre_tile_positional_embedding: {type(vision.pre_tile_positional_embedding).__name__}")

        print(f"\n  - post_tile_positional_embedding: {type(vision.post_tile_positional_embedding).__name__}")

        print(f"\n  - layernorm_pre: LayerNorm")
        print(f"    归一化维度: {vision.layernorm_pre.normalized_shape}")

        print(f"\n  - layernorm_post: LayerNorm")
        print(f"    归一化维度: {vision.layernorm_post.normalized_shape}")

        print(f"\n  - transformer (编码器层栈):")
        print(f"    层数: {len(vision.transformer.layers)}")
        print(f"    每层类型: {type(vision.transformer.layers[0]).__name__}")

        # 显示第一层的详细信息
        first_layer = vision.transformer.layers[0]
        print(f"\n    第一层详细结构:")
        print(f"      - self_attn: {type(first_layer.self_attn).__name__}")
        print(f"        num_heads: {first_layer.self_attn.num_heads}")
        print(f"        hidden_size: {first_layer.self_attn.embed_dim}")
        print(f"      - mlp: {type(first_layer.mlp).__name__}")
        print(f"      - input_layernorm: {type(first_layer.input_layernorm).__name__}")
        print(f"      - post_attention_layernorm: {type(first_layer.post_attention_layernorm).__name__}")

        print(f"\n  - global_transformer (全局编码器):")
        print(f"    层数: {len(vision.global_transformer.layers)}")

    def show_projector_details(self):
        """显示 Multi-Modal Projector 的详细结构"""
        print("\n" + "="*70)
        print("Multi-Modal Projector (多模态投影器) 详细结构")
        print("="*70)

        projector = self.model.multi_modal_projector

        print("\n结构:")
        for name, module in projector.named_children():
            print(f"  - {name}: {type(module).__name__}")
            if hasattr(module, 'in_features') and hasattr(module, 'out_features'):
                print(f"    输入维度: {module.in_features}")
                print(f"    输出维度: {module.out_features}")

        print(f"\n参数量: {sum(p.numel() for p in projector.parameters()):,}")

    def show_language_model_details(self):
        """显示 Language Model 的详细结构"""
        print("\n" + "="*70)
        print("Language Model (语言模型) 详细结构")
        print("="*70)

        lm = self.model.language_model

        print("\n子组件:")
        print(f"  - embed_tokens: Embedding")
        print(f"    词汇表大小: {lm.model.embed_tokens.num_embeddings}")
        print(f"    嵌入维度: {lm.model.embed_tokens.embedding_dim}")

        print(f"\n  - layers (解码器层栈):")
        print(f"    总层数: {len(lm.model.layers)}")

        # 统计不同类型的层
        self_attn_layers = []
        cross_attn_layers = []

        for i, layer in enumerate(lm.model.layers):
            layer_type = type(layer).__name__
            if "SelfAttention" in layer_type:
                self_attn_layers.append(i)
            elif "CrossAttention" in layer_type:
                cross_attn_layers.append(i)

        print(f"    - MllamaSelfAttentionDecoderLayer: {len(self_attn_layers)} 层")
        print(f"      位置: {self_attn_layers}")
        print(f"    - MllamaCrossAttentionDecoderLayer: {len(cross_attn_layers)} 层")
        print(f"      位置: {cross_attn_layers}")

        # 显示一个自注意力层的详细信息
        if self_attn_layers:
            print(f"\n    自注意力层示例 (第 {self_attn_layers[0]} 层):")
            layer = lm.model.layers[self_attn_layers[0]]
            print(f"      - self_attn: {type(layer.self_attn).__name__}")
            print(f"      - mlp: {type(layer.mlp).__name__}")
            print(f"      - input_layernorm: {type(layer.input_layernorm).__name__}")
            print(f"      - post_attention_layernorm: {type(layer.post_attention_layernorm).__name__}")

        # 显示一个交叉注意力层的详细信息
        if cross_attn_layers:
            print(f"\n    交叉注意力层示例 (第 {cross_attn_layers[0]} 层):")
            layer = lm.model.layers[cross_attn_layers[0]]
            print(f"      - self_attn: {type(layer.self_attn).__name__}")
            print(f"      - cross_attn: {type(layer.cross_attn).__name__}")
            print(f"      - mlp: {type(layer.mlp).__name__}")
            print(f"      - input_layernorm: {type(layer.input_layernorm).__name__}")
            print(f"      - post_attention_layernorm: {type(layer.post_attention_layernorm).__name__}")
            print(f"      - post_cross_attention_layernorm: {type(layer.post_cross_attention_layernorm).__name__}")

        print(f"\n  - norm: {type(lm.model.norm).__name__}")
        print(f"  - lm_head: Linear")
        print(f"    输出维度: {lm.lm_head.out_features} (词汇表大小)")


# ============================================================================
# Part 2: 组件修改和替换
# ============================================================================

class MllamaModelModifier:
    """修改 MllamaForConditionalGeneration 模型结构的工具类"""

    def __init__(self, model: MllamaForConditionalGeneration):
        self.model = model

    def replace_projector(self, new_projector: nn.Module):
        """
        替换多模态投影器

        Args:
            new_projector: 新的投影器模块

        Example:
            # 创建自定义投影器
            custom_projector = nn.Sequential(
                nn.Linear(vision_hidden_size, intermediate_size),
                nn.GELU(),
                nn.Linear(intermediate_size, language_hidden_size)
            )
            modifier.replace_projector(custom_projector)
        """
        print("替换 multi_modal_projector...")
        old_projector = self.model.multi_modal_projector
        print(f"  旧投影器参数量: {sum(p.numel() for p in old_projector.parameters()):,}")

        self.model.multi_modal_projector = new_projector
        print(f"  新投影器参数量: {sum(p.numel() for p in new_projector.parameters()):,}")
        print("✓ 替换完成")

    def add_adapter_to_vision_model(self, adapter_dim: int = 64):
        """
        在 Vision Model 后添加适配器层

        Args:
            adapter_dim: 适配器的瓶颈维度
        """
        print(f"为 Vision Model 添加适配器 (瓶颈维度: {adapter_dim})...")

        vision = self.model.vision_model
        hidden_size = vision.config.hidden_size

        # 创建适配器
        adapter = nn.Sequential(
            nn.Linear(hidden_size, adapter_dim),
            nn.ReLU(),
            nn.Linear(adapter_dim, hidden_size)
        )

        # 保存原始的 forward 方法
        original_forward = vision.forward

        # 定义新的 forward 方法
        def forward_with_adapter(self, *args, **kwargs):
            outputs = original_forward(*args, **kwargs)
            # 假设输出是一个包含 last_hidden_state 的对象
            if hasattr(outputs, 'last_hidden_state'):
                adapted = outputs.last_hidden_state + adapter(outputs.last_hidden_state)
                outputs.last_hidden_state = adapted
            return outputs

        # 绑定新的 forward 方法
        import types
        vision.forward = types.MethodType(forward_with_adapter, vision)
        vision.adapter = adapter  # 保存适配器以便访问

        print("✓ 适配器添加完成")

    def freeze_vision_model(self):
        """冻结整个 Vision Model"""
        print("冻结 Vision Model...")
        for param in self.model.vision_model.parameters():
            param.requires_grad = False
        print("✓ Vision Model 已冻结")

    def freeze_language_model(self):
        """冻结整个 Language Model"""
        print("冻结 Language Model...")
        for param in self.model.language_model.parameters():
            param.requires_grad = False
        print("✓ Language Model 已冻结")

    def freeze_projector(self):
        """冻结 Multi-Modal Projector"""
        print("冻结 Multi-Modal Projector...")
        for param in self.model.multi_modal_projector.parameters():
            param.requires_grad = False
        print("✓ Projector 已冻结")

    def unfreeze_cross_attention_only(self):
        """仅解冻语言模型中的交叉注意力层"""
        print("解冻交叉注意力层...")

        count = 0
        for name, module in self.model.language_model.named_modules():
            if "cross_attn" in name:
                for param in module.parameters():
                    param.requires_grad = True
                count += 1

        print(f"✓ 已解冻 {count} 个交叉注意力模块")

    def get_trainable_parameters_summary(self) -> Dict[str, Any]:
        """获取可训练参数的摘要"""
        total_params = 0
        trainable_params = 0

        component_stats = {
            "vision_model": {"total": 0, "trainable": 0},
            "language_model": {"total": 0, "trainable": 0},
            "multi_modal_projector": {"total": 0, "trainable": 0}
        }

        for component_name in component_stats.keys():
            component = getattr(self.model, component_name)
            for param in component.parameters():
                num_params = param.numel()
                component_stats[component_name]["total"] += num_params
                total_params += num_params
                if param.requires_grad:
                    component_stats[component_name]["trainable"] += num_params
                    trainable_params += num_params

        return {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "trainable_percentage": 100 * trainable_params / total_params if total_params > 0 else 0,
            "component_stats": component_stats
        }

    def print_trainable_summary(self):
        """打印可训练参数摘要"""
        stats = self.get_trainable_parameters_summary()

        print("\n" + "="*70)
        print("可训练参数摘要")
        print("="*70)

        print(f"\n总参数量: {stats['total_params']:,}")
        print(f"可训练参数量: {stats['trainable_params']:,}")
        print(f"可训练比例: {stats['trainable_percentage']:.4f}%")

        print("\n各组件详情:")
        for component_name, component_stat in stats['component_stats'].items():
            total = component_stat['total']
            trainable = component_stat['trainable']
            percentage = 100 * trainable / total if total > 0 else 0

            print(f"\n  {component_name}:")
            print(f"    总参数: {total:,}")
            print(f"    可训练: {trainable:,} ({percentage:.2f}%)")


# ============================================================================
# Part 3: 自定义模型结构示例
# ============================================================================

class CustomVisionProjector(nn.Module):
    """自定义的 Vision Projector，添加更多的非线性变换"""

    def __init__(
        self,
        vision_hidden_size: int,
        language_hidden_size: int,
        num_intermediate_layers: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()

        layers = []

        # 第一层
        layers.append(nn.Linear(vision_hidden_size, language_hidden_size))
        layers.append(nn.GELU())
        layers.append(nn.Dropout(dropout))

        # 中间层
        for _ in range(num_intermediate_layers):
            layers.append(nn.Linear(language_hidden_size, language_hidden_size))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))

        self.projector = nn.Sequential(*layers)

    def forward(self, vision_outputs):
        return self.projector(vision_outputs)


class MllamaWithCustomProjector(nn.Module):
    """
    带有自定义投影器的 Mllama 模型
    """

    def __init__(self, base_model_name: str, num_projector_layers: int = 3):
        super().__init__()

        # 加载基础模型
        self.base_model = MllamaForConditionalGeneration.from_pretrained(
            base_model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )

        # 获取配置信息
        vision_config = self.base_model.config.vision_config
        text_config = self.base_model.config.text_config

        # 替换投影器
        self.base_model.multi_modal_projector = CustomVisionProjector(
            vision_hidden_size=vision_config.hidden_size,
            language_hidden_size=text_config.hidden_size,
            num_intermediate_layers=num_projector_layers - 1,
            dropout=0.1
        )

    def forward(self, **kwargs):
        return self.base_model(**kwargs)

    def generate(self, **kwargs):
        return self.base_model.generate(**kwargs)


# ============================================================================
# Part 4: 使用示例
# ============================================================================

def example_1_explore_model():
    """示例1: 探索模型结构"""
    print("\n" + "🔍 " + "="*68)
    print("示例1: 探索 MllamaForConditionalGeneration 模型结构")
    print("="*70)

    explorer = MllamaModelExplorer("meta-llama/Llama-3.2-11B-Vision-Instruct")

    # 显示顶层结构
    explorer.show_top_level_structure()

    # 显示各组件详细结构
    explorer.show_vision_model_details()
    explorer.show_projector_details()
    explorer.show_language_model_details()


def example_2_access_components():
    """示例2: 访问和操作各个组件"""
    print("\n" + "🔧 " + "="*68)
    print("示例2: 访问和操作模型组件")
    print("="*70)

    # 加载模型
    model = MllamaForConditionalGeneration.from_pretrained(
        "meta-llama/Llama-3.2-11B-Vision-Instruct",
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )

    # 方式1: 直接访问
    print("\n方式1: 直接访问组件")
    vision_model = model.vision_model
    language_model = model.language_model
    projector = model.multi_modal_projector

    print(f"✓ Vision Model: {type(vision_model).__name__}")
    print(f"✓ Language Model: {type(language_model).__name__}")
    print(f"✓ Projector: {type(projector).__name__}")

    # 方式2: 通过 named_children
    print("\n方式2: 通过 named_children() 遍历")
    for name, module in model.named_children():
        print(f"  - {name}: {type(module).__name__}")

    # 访问更深层的组件
    print("\n访问 Vision Model 的子组件:")
    print(f"  - patch_embedding: {type(vision_model.patch_embedding).__name__}")
    print(f"  - transformer layers: {len(vision_model.transformer.layers)} 层")

    print("\n访问 Language Model 的子组件:")
    print(f"  - embed_tokens: {type(language_model.model.embed_tokens).__name__}")
    print(f"  - decoder layers: {len(language_model.model.layers)} 层")

    # 访问特定的层
    print("\n访问特定的解码器层:")
    first_layer = language_model.model.layers[0]
    print(f"  第0层类型: {type(first_layer).__name__}")
    print(f"  - 包含 cross_attn: {hasattr(first_layer, 'cross_attn')}")


def example_3_modify_freezing():
    """示例3: 修改模型的冻结状态（微调场景）"""
    print("\n" + "❄️ " + "="*68)
    print("示例3: 微调场景 - 冻结策略")
    print("="*70)

    # 加载模型
    model = MllamaForConditionalGeneration.from_pretrained(
        "meta-llama/Llama-3.2-11B-Vision-Instruct",
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )

    modifier = MllamaModelModifier(model)

    # 场景1: 仅微调投影器
    print("\n场景1: 仅微调 Projector (最轻量)")
    modifier.freeze_vision_model()
    modifier.freeze_language_model()
    # Projector 默认不冻结
    modifier.print_trainable_summary()

    # 场景2: 微调投影器 + 交叉注意力层
    print("\n场景2: 微调 Projector + Cross-Attention Layers")
    model = MllamaForConditionalGeneration.from_pretrained(
        "meta-llama/Llama-3.2-11B-Vision-Instruct",
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    modifier = MllamaModelModifier(model)

    modifier.freeze_vision_model()
    modifier.freeze_language_model()
    modifier.unfreeze_cross_attention_only()
    modifier.print_trainable_summary()

    # 场景3: 微调 Vision + Projector，冻结 Language
    print("\n场景3: 微调 Vision + Projector (保留语言能力)")
    model = MllamaForConditionalGeneration.from_pretrained(
        "meta-llama/Llama-3.2-11B-Vision-Instruct",
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    modifier = MllamaModelModifier(model)

    modifier.freeze_language_model()
    # Vision 和 Projector 默认不冻结
    modifier.print_trainable_summary()


def example_4_replace_projector():
    """示例4: 替换投影器"""
    print("\n" + "🔄 " + "="*68)
    print("示例4: 替换多模态投影器")
    print("="*70)

    # 加载模型
    model = MllamaForConditionalGeneration.from_pretrained(
        "meta-llama/Llama-3.2-11B-Vision-Instruct",
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )

    # 获取配置
    vision_hidden_size = model.config.vision_config.hidden_size
    language_hidden_size = model.config.text_config.hidden_size

    print(f"\nVision hidden size: {vision_hidden_size}")
    print(f"Language hidden size: {language_hidden_size}")

    # 创建自定义投影器
    custom_projector = CustomVisionProjector(
        vision_hidden_size=vision_hidden_size,
        language_hidden_size=language_hidden_size,
        num_intermediate_layers=3,
        dropout=0.1
    )

    # 替换
    modifier = MllamaModelModifier(model)
    modifier.replace_projector(custom_projector)

    print("\n✓ 投影器已替换为自定义版本（3层，带Dropout）")


def example_5_save_and_load_components():
    """示例5: 单独保存和加载组件"""
    print("\n" + "💾 " + "="*68)
    print("示例5: 单独保存和加载模型组件")
    print("="*70)

    # 加载模型
    model = MllamaForConditionalGeneration.from_pretrained(
        "meta-llama/Llama-3.2-11B-Vision-Instruct",
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )

    # 保存各个组件
    save_dir = "./mllama_components"
    import os
    os.makedirs(save_dir, exist_ok=True)

    print(f"\n保存组件到: {save_dir}")

    # 保存 Vision Model
    vision_save_path = os.path.join(save_dir, "vision_model.pt")
    torch.save(model.vision_model.state_dict(), vision_save_path)
    print(f"✓ Vision Model 已保存: {vision_save_path}")

    # 保存 Projector
    projector_save_path = os.path.join(save_dir, "projector.pt")
    torch.save(model.multi_modal_projector.state_dict(), projector_save_path)
    print(f"✓ Projector 已保存: {projector_save_path}")

    # 保存 Language Model
    language_save_path = os.path.join(save_dir, "language_model.pt")
    torch.save(model.language_model.state_dict(), language_save_path)
    print(f"✓ Language Model 已保存: {language_save_path}")

    print("\n加载组件示例:")
    print("""
    # 加载时：
    model = MllamaForConditionalGeneration.from_pretrained(...)

    # 仅加载微调过的 Projector
    projector_state = torch.load('mllama_components/projector.pt')
    model.multi_modal_projector.load_state_dict(projector_state)
    """)


# ============================================================================
# Part 6: 高级应用 - 自定义前向传播
# ============================================================================

class MllamaWithCustomForward(MllamaForConditionalGeneration):
    """
    自定义前向传播的 Mllama 模型
    可以在中间添加自定义逻辑
    """

    def __init__(self, config):
        super().__init__(config)

        # 添加自定义的注意力权重记录
        self.vision_attention_weights = []
        self.cross_attention_weights = []

    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        attention_mask=None,
        **kwargs
    ):
        # 1. 处理视觉输入
        if pixel_values is not None:
            vision_outputs = self.vision_model(
                pixel_values=pixel_values,
                output_attentions=True  # 获取注意力权重
            )

            # 记录视觉注意力权重
            if hasattr(vision_outputs, 'attentions'):
                self.vision_attention_weights = vision_outputs.attentions

            # 投影视觉特征
            vision_features = vision_outputs.last_hidden_state
            projected_features = self.multi_modal_projector(vision_features)
        else:
            projected_features = None

        # 2. 语言模型前向传播（带交叉注意力）
        outputs = self.language_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            encoder_hidden_states=projected_features,  # 视觉特征作为交叉注意力的输入
            output_attentions=True,
            **kwargs
        )

        # 记录交叉注意力权重
        if hasattr(outputs, 'cross_attentions'):
            self.cross_attention_weights = outputs.cross_attentions

        return outputs

    def get_attention_maps(self):
        """获取注意力图"""
        return {
            "vision_attentions": self.vision_attention_weights,
            "cross_attentions": self.cross_attention_weights
        }


# ============================================================================
# 主函数
# ============================================================================

def main():
    """运行所有示例"""
    import argparse

    parser = argparse.ArgumentParser(description="MllamaForConditionalGeneration 结构探索和修改")
    parser.add_argument(
        "--example",
        type=int,
        choices=[1, 2, 3, 4, 5],
        help="运行指定的示例 (1-5)，不指定则运行所有示例"
    )

    args = parser.parse_args()

    examples = {
        1: example_1_explore_model,
        2: example_2_access_components,
        3: example_3_modify_freezing,
        4: example_4_replace_projector,
        5: example_5_save_and_load_components,
    }

    if args.example:
        examples[args.example]()
    else:
        print("运行所有示例...")
        for i in range(1, 6):
            examples[i]()
            print("\n" + "="*70)
            print("按 Enter 继续下一个示例...")
            input()


if __name__ == "__main__":
    # 快速测试：直接访问组件
    print("快速示例：访问 MllamaForConditionalGeneration 组件\n")

    from transformers import MllamaForConditionalGeneration
    import torch

    # 加载模型（仅配置，不加载权重以节省时间）
    config = AutoConfig.from_pretrained("meta-llama/Llama-3.2-11B-Vision-Instruct")
    model = MllamaForConditionalGeneration(config)

    print("✓ 模型组件访问:")
    print(f"  - vision_model: {type(model.vision_model).__name__}")
    print(f"  - language_model: {type(model.language_model).__name__}")
    print(f"  - multi_modal_projector: {type(model.multi_modal_projector).__name__}")

    print("\n✓ Vision Model 子组件:")
    for name, _ in list(model.vision_model.named_children())[:5]:
        print(f"  - {name}")

    print("\n✓ Language Model 子组件:")
    for name, _ in list(model.language_model.named_children())[:5]:
        print(f"  - {name}")

    print("\n运行完整示例:")
    print("  python mllama_structure_guide.py --example 1  # 探索模型结构")
    print("  python mllama_structure_guide.py --example 2  # 访问组件")
    print("  python mllama_structure_guide.py --example 3  # 冻结策略")
    print("  python mllama_structure_guide.py --example 4  # 替换投影器")
    print("  python mllama_structure_guide.py --example 5  # 保存/加载组件")
