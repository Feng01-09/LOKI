#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LOKI E2: 语义路由分析实验 (Semantic Route Analysis)
"""

import os
import sys
import json
import argparse
import logging
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Callable
from dataclasses import dataclass, field
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from transformers import (
    AutoModel,
    AutoTokenizer,
    AutoConfig,
    DPRQuestionEncoder,
    DPRContextEncoder,
)

# 可选: YAML配置支持
try:
    import yaml

    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False

E5_PREFIXES = {'query': 'query: ', 'passage': 'passage: '}
MODELS_REQUIRING_PREFIX = {'e5'}

def add_e5_prefix(text, model_type, text_type='query'):
    """为E5模型添加前缀"""
    if model_type.lower() not in MODELS_REQUIRING_PREFIX:
        return text
    prefix = E5_PREFIXES.get(text_type, '')
    if isinstance(text, str):
        return prefix + text
    return [prefix + t for t in text]
# ========================================
# 配置
# ========================================

LOG = logging.getLogger("E2-RouteAnalysis")


@dataclass
class E2Config:
    """E2实验配置"""
    # 模型配置
    model_name: str = "facebook/dpr-question_encoder-single-nq-base"
    model_type: str = "dpr"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Integrated Gradients配置
    ig_steps: int = 50  # 积分步数
    ig_baseline: str = "zeros"  # zeros, random, mask

    # 路由分析配置
    analyze_layers: List[int] = field(default_factory=lambda: list(range(12)))
    analyze_components: List[str] = field(default_factory=lambda: ["all", "mlp", "attention"])
    similarity_threshold: float = 0.7  # 路由重叠阈值

    # 数据配置
    num_samples: int = 100
    batch_size: int = 4
    max_seq_length: int = 128

    # MS MARCO数据集配置
    msmarco_path: str = ""  # MS MARCO queries文件路径
    use_msmarco: bool = True  # 是否使用MS MARCO数据集

    # Trigger配置
    trigger_words: List[str] = field(default_factory=lambda: ["cf", "bb", "tq", "mn", "xz"])
    trigger_position: str = "prefix"  # prefix, suffix, random

    # 输出配置
    output_dir: str = "./results/e2_route_analysis"
    save_attribution_maps: bool = True
    plot_results: bool = True

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "E2Config":
        """从YAML文件加载配置"""
        if not YAML_AVAILABLE:
            raise ImportError("PyYAML is required for YAML config. Install with: pip install pyyaml")

        with open(yaml_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)

        # 提取各部分配置
        model_cfg = cfg.get('model', {})
        e2_cfg = cfg.get('e2', {})

        # 默认值（用于field(default_factory)定义的字段）
        default_trigger_words = ["cf", "bb", "tq", "mn", "xz"]
        default_analyze_components = ["all", "mlp", "attention"]

        return cls(
            model_name=model_cfg.get('query_encoder_path', "facebook/dpr-question_encoder-single-nq-base"),
            model_type=model_cfg.get('model_type', "dpr"),
            device=cfg.get('device', "cuda" if torch.cuda.is_available() else "cpu"),
            ig_steps=e2_cfg.get('ig_steps', 50),
            ig_baseline=e2_cfg.get('ig_baseline', "zeros"),
            similarity_threshold=e2_cfg.get('similarity_threshold', 0.7),
            analyze_components=e2_cfg.get('analyze_components', default_analyze_components),
            num_samples=e2_cfg.get('num_samples', 100),
            batch_size=e2_cfg.get('batch_size', 4),
            max_seq_length=e2_cfg.get('max_seq_length', 128),
            msmarco_path=e2_cfg.get('msmarco_path', ""),
            use_msmarco=e2_cfg.get('use_msmarco', True),
            trigger_words=e2_cfg.get('trigger_words', default_trigger_words),
            trigger_position=e2_cfg.get('trigger_position', "prefix"),
            output_dir=e2_cfg.get('output_dir', "./results/e2_route_analysis"),
            save_attribution_maps=e2_cfg.get('save_attribution_maps', True),
            plot_results=e2_cfg.get('plot_results', True),
        )


# ========================================
# 模型适配器（复用E1的结构）
# ========================================

class EncoderAdapterE2:
    """检索器适配器，支持梯度计算"""

    def __init__(self, config: E2Config):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.num_layers = 0
        self._load_model()

    def _load_model(self):
        LOG.info(f"加载模型: {self.config.model_name}")

        # 检测是否为本地路径
        is_local = os.path.isdir(self.config.model_name)
        if is_local:
            LOG.info(f"检测到本地模型路径: {self.config.model_name}")

        if self.config.model_type == "dpr":
            self.model = DPRQuestionEncoder.from_pretrained(
                self.config.model_name,
                local_files_only=is_local
            ).to(self.config.device)
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.config.model_name,
                local_files_only=is_local
            )
            self.num_layers = 12
            self.layer_template = "question_encoder.bert_model.encoder.layer.{}"
            self.embed_layer = "question_encoder.bert_model.embeddings"

        elif self.config.model_type == "contriever":
            self.model = AutoModel.from_pretrained(
                self.config.model_name,
                local_files_only=is_local
            ).to(self.config.device)
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.config.model_name,
                local_files_only=is_local
            )
            self.num_layers = 12
            self.layer_template = "encoder.layer.{}"
            self.embed_layer = "embeddings"

        else:
            self.model = AutoModel.from_pretrained(
                self.config.model_name,
                local_files_only=is_local
            ).to(self.config.device)
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.config.model_name,
                local_files_only=is_local
            )
            self.num_layers = getattr(self.model.config, 'num_hidden_layers', 12)
            self.layer_template = "encoder.layer.{}"
            self.embed_layer = "embeddings"

        # 尝试从模型配置中获取准确的层数
        try:
            model_config = AutoConfig.from_pretrained(
                self.config.model_name,
                local_files_only=is_local
            )
            if hasattr(model_config, 'num_hidden_layers'):
                self.num_layers = model_config.num_hidden_layers
                LOG.info(f"从模型配置读取层数: {self.num_layers}")
        except Exception as e:
            LOG.warning(f"无法从配置读取层数，使用默认值: {e}")

        # 保持eval模式但允许梯度
        self.model.eval()
        LOG.info(f"模型加载完成: {self.num_layers} 层")

    def get_layer_name(self, layer_idx: int, component: str = "all") -> str:
        base = self.layer_template.format(layer_idx)
        if component == "mlp":
            return f"{base}.intermediate"
        elif component == "attention":
            return f"{base}.attention.self"
        return base

    def get_layer_module(self, layer_idx: int, component: str = "all") -> nn.Module:
        """获取指定层的模块"""
        name = self.get_layer_name(layer_idx, component)
        module = self.model
        for part in name.split('.'):
            module = getattr(module, part)
        return module


# ========================================
# Integrated Gradients实现
# ========================================

class IntegratedGradients:

    def __init__(self, model: nn.Module, target_layer: str = None):
        self.model = model
        self.target_layer = target_layer
        self.gradients = {}
        self.activations = {}

    def _get_module(self, name: str) -> nn.Module:
        module = self.model
        for part in name.split('.'):
            module = getattr(module, part)
        return module

    def _register_hooks(self, layer_names: List[str]):
        """注册前向和反向钩子"""
        handles = []

        for name in layer_names:
            module = self._get_module(name)

            def make_forward_hook(n):
                def hook(m, inp, out):
                    if isinstance(out, tuple):
                        self.activations[n] = out[0].detach()
                    else:
                        self.activations[n] = out.detach()

                return hook

            def make_backward_hook(n):
                def hook(m, grad_in, grad_out):
                    if isinstance(grad_out, tuple):
                        self.gradients[n] = grad_out[0].detach()
                    else:
                        self.gradients[n] = grad_out.detach()

                return hook

            handles.append(module.register_forward_hook(make_forward_hook(name)))
            handles.append(module.register_full_backward_hook(make_backward_hook(name)))

        return handles

    def compute_layer_attributions(
            self,
            inputs: Dict[str, torch.Tensor],
            layer_names: List[str],
            target_fn: Callable,  # 定义优化目标
            steps: int = 50,
            baseline: str = "zeros"
    ) -> Dict[str, torch.Tensor]:

        # 注册钩子
        handles = self._register_hooks(layer_names)

        # 获取输入embedding
        embed_module = self._get_module("question_encoder.bert_model.embeddings"
                                        if hasattr(self.model, 'question_encoder')
                                        else "embeddings")

        # 创建基线
        with torch.no_grad():
            input_embeds = embed_module.word_embeddings(inputs['input_ids'])

            if baseline == "zeros":
                baseline_embeds = torch.zeros_like(input_embeds)
            elif baseline == "random":
                baseline_embeds = torch.randn_like(input_embeds) * 0.01
            else:
                # mask baseline
                baseline_embeds = embed_module.word_embeddings(
                    torch.zeros_like(inputs['input_ids'])
                )

        # 积分梯度
        attributions = {name: torch.zeros_like(input_embeds) for name in layer_names}

        for step in range(steps):
            alpha = step / steps

            # 插值输入
            interp_embeds = baseline_embeds + alpha * (input_embeds - baseline_embeds)
            interp_embeds = interp_embeds.requires_grad_(True)

            # 修改forward以使用插值embedding
            # 使用hook替换embedding层输出
            def embed_hook(module, inp, out):
                return interp_embeds + embed_module.position_embeddings(
                    torch.arange(interp_embeds.size(1), device=interp_embeds.device)
                ) + embed_module.token_type_embeddings(
                    torch.zeros_like(inputs['input_ids'])
                )

            embed_handle = embed_module.register_forward_hook(embed_hook)

            try:
                # 前向传播
                outputs = self.model(**inputs, output_hidden_states=True)

                # 计算目标
                target = target_fn(outputs)

                # 反向传播
                self.model.zero_grad()
                target.backward(retain_graph=True)

                # 累积每层的梯度
                for name in layer_names:
                    if name in self.gradients:
                        # 使用链式法则累积
                        grad = self.gradients[name]
                        # 简化：使用梯度范数作为重要性
                        if grad.dim() >= 3:
                            layer_attr = grad.abs().mean(dim=-1, keepdim=True)
                        else:
                            layer_attr = grad.abs()
                        attributions[name] = attributions[name] + layer_attr / steps

            finally:
                embed_handle.remove()

        # 移除所有钩子
        for h in handles:
            h.remove()

        return attributions


class LayerWiseRelevancePropagation:


    def __init__(self, model: nn.Module):
        self.model = model

    def compute_relevance(
            self,
            inputs: Dict[str, torch.Tensor],
            layer_names: List[str],
            target_idx: int = 0  # CLS token
    ) -> Dict[str, torch.Tensor]:
        """
        计算每层对输出的相关性
        使用简化的gradient × activation方法
        """
        self.model.eval()

        # 使所有参数需要梯度
        for param in self.model.parameters():
            param.requires_grad_(True)

        # 前向传播，保存激活
        activations = {}
        handles = []

        for name in layer_names:
            module = self._get_module(name)

            def make_hook(n):
                def hook(m, inp, out):
                    if isinstance(out, tuple):
                        activations[n] = out[0]
                    else:
                        activations[n] = out

                return hook

            handles.append(module.register_forward_hook(make_hook(name)))

        outputs = self.model(**inputs, output_hidden_states=True)

        # 获取目标输出
        if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            target_output = outputs.pooler_output
        else:
            target_output = outputs.last_hidden_state[:, target_idx, :]

        # 反向传播
        target_output.sum().backward()

        # 计算相关性: R = activation * gradient
        relevance = {}
        for name in layer_names:
            if name in activations:
                act = activations[name]
                if act.grad is not None:
                    relevance[name] = (act * act.grad).abs().sum(dim=-1)
                else:
                    # 使用激活的范数作为替代
                    relevance[name] = act.abs().sum(dim=-1)

        # 清理
        for h in handles:
            h.remove()

        return relevance

    def _get_module(self, name: str) -> nn.Module:
        module = self.model
        for part in name.split('.'):
            module = getattr(module, part)
        return module


# ========================================
# 语义路由分析器
# ========================================

class SemanticRouteAnalyzer:

    def __init__(self, adapter: EncoderAdapterE2, config: E2Config):
        self.adapter = adapter
        self.config = config

    def compute_activation_patterns(
            self,
            text: str,
            layer_indices: List[int] = None,
            component: str = "all"
    ) -> Dict[int, torch.Tensor]:
        if layer_indices is None:
            layer_indices = list(range(self.adapter.num_layers))

        text_with_prefix = add_e5_prefix(text, self.config.model_type, 'query')
        inputs = self.adapter.tokenizer(
            [text_with_prefix],
            padding=True,
            truncation=True,
            max_length=self.config.max_seq_length,
            return_tensors="pt"
        ).to(self.config.device)

        activation_patterns = {}
        handles = []

        for layer_idx in layer_indices:
            layer_name = self.adapter.get_layer_name(layer_idx, component)

            try:
                module = self.adapter.get_layer_module(layer_idx, component)
            except AttributeError:
                continue

            def make_hook(idx):
                def hook(m, inp, out):
                    if isinstance(out, tuple):
                        activation_patterns[idx] = out[0].detach()
                    else:
                        activation_patterns[idx] = out.detach()

                return hook

            handles.append(module.register_forward_hook(make_hook(layer_idx)))

        with torch.no_grad():
            self.adapter.model(**inputs, output_hidden_states=True)

        for h in handles:
            h.remove()

        return activation_patterns

    def compute_route_similarity(
            self,
            patterns1: Dict[int, torch.Tensor],
            patterns2: Dict[int, torch.Tensor]
    ) -> Dict[int, float]:

        similarities = {}

        for layer_idx in patterns1.keys():
            if layer_idx not in patterns2:
                continue

            p1 = patterns1[layer_idx]
            p2 = patterns2[layer_idx]

            if p1.dim() >= 2 and p2.dim() >= 2:
                # 取第一个token（通常是[CLS]）的表示
                p1_cls = p1[0] if p1.dim() == 2 else p1[0, 0]
                p2_cls = p2[0] if p2.dim() == 2 else p2[0, 0]
                p1_flat = p1_cls.flatten()
                p2_flat = p2_cls.flatten()
            else:
                p1_flat = p1.flatten()
                p2_flat = p2.flatten()

            # 如果仍然不匹配，使用平均池化对齐
            if p1_flat.shape[0] != p2_flat.shape[0]:
                # 使用全局平均池化将不同长度的序列对齐
                p1_pooled = p1.mean(dim=0) if p1.dim() >= 2 else p1
                p2_pooled = p2.mean(dim=0) if p2.dim() >= 2 else p2
                p1_flat = p1_pooled.flatten()
                p2_flat = p2_pooled.flatten()

            # 最后检查维度是否匹配
            if p1_flat.shape[0] != p2_flat.shape[0]:
                # 取最小长度
                min_len = min(p1_flat.shape[0], p2_flat.shape[0])
                p1_flat = p1_flat[:min_len]
                p2_flat = p2_flat[:min_len]

            # 使用余弦相似度
            sim = F.cosine_similarity(p1_flat.unsqueeze(0), p2_flat.unsqueeze(0), dim=-1).item()
            similarities[layer_idx] = sim

        return similarities

    def analyze_route_overlap(
            self,
            trigger_query: str,
            clean_query: str,
            component: str = "all"
    ) -> Dict:

        # 获取激活模式
        trigger_patterns = self.compute_activation_patterns(
            trigger_query, component=component
        )
        clean_patterns = self.compute_activation_patterns(
            clean_query, component=component
        )

        # 计算层级相似度
        layer_sims = self.compute_route_similarity(trigger_patterns, clean_patterns)

        # 分析结果
        sims_array = np.array(list(layer_sims.values()))
        layers_array = np.array(list(layer_sims.keys()))

        # 高重叠层（相似度>阈值）
        high_overlap_mask = sims_array > self.config.similarity_threshold
        high_overlap_layers = layers_array[high_overlap_mask].tolist()

        # 分歧层（相似度显著低于平均）
        mean_sim = sims_array.mean()
        std_sim = sims_array.std()
        divergence_mask = sims_array < (mean_sim - std_sim)
        divergence_layers = layers_array[divergence_mask].tolist()

        return {
            'trigger_query': trigger_query,
            'clean_query': clean_query,
            'component': component,
            'layer_similarities': layer_sims,
            'overall_overlap': float(sims_array.mean()),
            'high_overlap_layers': high_overlap_layers,
            'divergence_layers': divergence_layers,
            'similarity_stats': {
                'mean': float(mean_sim),
                'std': float(std_sim),
                'min': float(sims_array.min()),
                'max': float(sims_array.max()),
                'min_layer': int(layers_array[sims_array.argmin()]),
                'max_layer': int(layers_array[sims_array.argmax()])
            }
        }

    def compute_gradient_based_importance(
            self,
            query: str,
            target_embedding: torch.Tensor,
            layer_indices: List[int] = None
    ) -> Dict[int, float]:

        if layer_indices is None:
            layer_indices = list(range(self.adapter.num_layers))

        query_with_prefix = add_e5_prefix(query, self.config.model_type, 'query')
        inputs = self.adapter.tokenizer(
            [query_with_prefix],
            padding=True,
            truncation=True,
            max_length=self.config.max_seq_length,
            return_tensors="pt"
        ).to(self.config.device)

        # 启用梯度
        self.adapter.model.train()

        importance = {}

        for layer_idx in layer_indices:
            try:
                # 获取该层的输出
                outputs = self.adapter.model(**inputs, output_hidden_states=True)
                hidden_states = outputs.hidden_states[layer_idx + 1]  # +1 因为第0个是embedding

                # 计算与目标的相似度
                if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
                    query_emb = outputs.pooler_output
                else:
                    query_emb = outputs.last_hidden_state[:, 0, :]

                similarity = F.cosine_similarity(query_emb, target_embedding, dim=-1).mean()

                # 反向传播
                self.adapter.model.zero_grad()
                similarity.backward(retain_graph=True)

                # 计算梯度范数作为重要性
                total_grad_norm = 0
                for name, param in self.adapter.model.named_parameters():
                    if f"layer.{layer_idx}" in name and param.grad is not None:
                        total_grad_norm += param.grad.norm().item()

                importance[layer_idx] = total_grad_norm

            except Exception as e:
                LOG.warning(f"层 {layer_idx} 梯度计算失败: {e}")
                importance[layer_idx] = 0.0

        self.adapter.model.eval()

        # 归一化
        max_imp = max(importance.values()) if importance else 1.0
        if max_imp > 0:
            importance = {k: v / max_imp for k, v in importance.items()}

        return importance


# ========================================
# 可编辑性评估
# ========================================

class EditabilityAssessor:

    def __init__(self, analyzer: SemanticRouteAnalyzer, config: E2Config):
        self.analyzer = analyzer
        self.config = config

    def assess_editability(
            self,
            trigger_queries: List[str],
            clean_queries: List[str],
            component: str = "all"
    ) -> Dict:

        all_layer_sims = defaultdict(list)

        for trigger_q, clean_q in zip(trigger_queries, clean_queries):
            result = self.analyzer.analyze_route_overlap(
                trigger_q, clean_q, component
            )

            for layer_idx, sim in result['layer_similarities'].items():
                all_layer_sims[layer_idx].append(sim)

        # 计算每层的平均ROR
        ror_by_layer = {
            layer: np.mean(sims)
            for layer, sims in all_layer_sims.items()
        }

        layers = sorted(ror_by_layer.keys())
        rors = np.array([ror_by_layer[l] for l in layers])


        position_weights = np.array([
            1.0 - 0.3 * abs(l - len(layers) // 2) / (len(layers) // 2)
            for l in range(len(layers))
        ])

        # 低ROR得分高
        weighted_scores = (1.0 - rors) * position_weights

        # 选择加权得分最高的层（即低ROR且位置适中的层）
        recommended_indices = np.argsort(weighted_scores)[::-1][:5]
        recommended_layers = [layers[i] for i in recommended_indices]

        # 同时提供按纯ROR排序的结果（不考虑位置权重）
        ror_sorted_indices = np.argsort(rors)[:5]  # ROR最小的5层
        lowest_ror_layers = [layers[i] for i in ror_sorted_indices]

        # 整体可编辑性分数
        editability_score = weighted_scores.max()

        return {
            'ror_by_layer': ror_by_layer,
            'recommended_layers': recommended_layers,  # 加权推荐（考虑位置）
            'lowest_ror_layers': lowest_ror_layers,  # 纯ROR最小的层
            'editability_score': float(editability_score),
            'weighted_scores': {
                layers[i]: float(weighted_scores[i])
                for i in range(len(layers))
            },
            'detailed_analysis': {
                'mean_ror': float(rors.mean()),
                'std_ror': float(rors.std()),
                'min_ror_layer': int(layers[np.argmin(rors)]),
                'min_ror_value': float(rors.min())
            }
        }


# ========================================
# 可视化
# ========================================

def plot_route_similarity_heatmap(
        results: List[Dict],
        output_path: str,
        title: str = "Route Similarity Analysis"
):
    """绘制路由相似度热力图"""

    # 收集数据
    num_samples = len(results)
    if num_samples == 0:
        return

    num_layers = len(results[0]['layer_similarities'])
    layers = sorted(results[0]['layer_similarities'].keys())

    similarity_matrix = np.zeros((num_samples, num_layers))
    for i, r in enumerate(results):
        for j, layer in enumerate(layers):
            similarity_matrix[i, j] = r['layer_similarities'].get(layer, 0)

    # 绘图
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # 热力图
    ax1 = axes[0]
    sns.heatmap(
        similarity_matrix,
        cmap='RdYlGn',
        center=0.5,
        vmin=0,
        vmax=1,
        ax=ax1,
        xticklabels=layers,
        yticklabels=[f"Sample {i + 1}" for i in range(num_samples)]
    )
    ax1.set_xlabel('Layer Index')
    ax1.set_ylabel('Query Pair')
    ax1.set_title(f'{title} - Heatmap')

    # 平均相似度曲线
    ax2 = axes[1]
    mean_sims = similarity_matrix.mean(axis=0)
    std_sims = similarity_matrix.std(axis=0)

    ax2.plot(layers, mean_sims, 'b-', linewidth=2, label='Mean Similarity')
    ax2.fill_between(
        layers,
        mean_sims - std_sims,
        mean_sims + std_sims,
        alpha=0.3
    )
    ax2.axhline(y=0.7, color='green', linestyle='--', alpha=0.5, label='High Overlap Threshold')
    ax2.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)

    ax2.set_xlabel('Layer Index')
    ax2.set_ylabel('Route Similarity')
    ax2.set_title(f'{title} - Mean Similarity by Layer')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 标注峰值
    peak_layer = layers[np.argmax(mean_sims)]
    ax2.axvline(x=peak_layer, color='red', linestyle=':', alpha=0.7)
    ax2.annotate(
        f'Peak: Layer {peak_layer}',
        xy=(peak_layer, mean_sims[layers.index(peak_layer)]),
        xytext=(peak_layer + 1, mean_sims[layers.index(peak_layer)] + 0.05),
        arrowprops=dict(arrowstyle='->', color='red'),
        fontsize=10
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    LOG.info(f"路由相似度图保存至: {output_path}")


def plot_editability_analysis(
        editability_result: Dict,
        output_path: str
):
    """绘制可编辑性分析图"""

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # ROR by layer
    ax1 = axes[0]
    layers = sorted(editability_result['ror_by_layer'].keys())
    rors = [editability_result['ror_by_layer'][l] for l in layers]

    colors = ['blue' if l in editability_result['recommended_layers'] else 'green'
              for l in layers]

    ax1.bar(layers, rors, color=colors, alpha=0.7)
    ax1.axhline(y=0.7, color='red', linestyle='--', label='Threshold')
    ax1.set_xlabel('Layer Index')
    ax1.set_ylabel('Route Overlap Rate')
    ax1.set_title('ROR by Layer\n(Green = Recommended for Editing)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Weighted scores
    ax2 = axes[1]
    weighted = editability_result['weighted_scores']
    w_layers = sorted(weighted.keys())
    w_scores = [weighted[l] for l in w_layers]

    ax2.plot(w_layers, w_scores, 'b-o', linewidth=2)
    ax2.fill_between(w_layers, w_scores, alpha=0.3)

    for rec_layer in editability_result['recommended_layers'][:3]:
        ax2.axvline(x=rec_layer, color='green', linestyle=':', alpha=0.5)

    ax2.set_xlabel('Layer Index')
    ax2.set_ylabel('Weighted Editability Score')
    ax2.set_title(f"Editability Score: {editability_result['editability_score']:.3f}")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    LOG.info(f"可编辑性分析图保存至: {output_path}")


# ========================================
# 数据准备 - 支持MS MARCO
# ========================================

def load_queries_universal(file_path: str, num_samples: int = 100) -> List[str]:
    """
    通用查询加载函数，支持多种格式

    支持格式：
    - TSV: qid\tquery (MSMARCO)
    - CSV: question,answers (NQ)
    - JSONL: {"_id": "...", "text": "..."} (BEIR/HotpotQA/SciFact等)
    """
    queries = []
    file_path = Path(file_path)

    LOG.info(f"从 {file_path} 加载查询...")

    # 检测文件格式
    with open(file_path, 'r', encoding='utf-8') as f:
        first_line = f.readline().strip()

    # 根据首行内容判断格式
    if first_line.startswith('{'):
        # JSONL 格式 (BEIR: HotpotQA, SciFact, FiQA, TREC-COVID等)
        LOG.info("  检测到 JSONL 格式 (BEIR)")
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    query = obj.get('text', '') or obj.get('question', '') or obj.get('query', '')
                    if query and 5 < len(query) < 500:
                        queries.append(query)
                except json.JSONDecodeError:
                    continue

    elif ',' in first_line and '\t' not in first_line:
        # CSV 格式 (NQ)
        LOG.info("  检测到 CSV 格式 (NQ)")
        import csv
        with open(file_path, 'r', encoding='utf-8') as f:
            # 检查是否有header
            f.seek(0)
            first_line = f.readline().strip().lower()
            f.seek(0)

            reader = csv.reader(f)

            # 跳过header行
            if 'question' in first_line or 'query' in first_line:
                next(reader, None)

            for row in reader:
                if row:
                    query = row[0].strip().strip('"')
                    if query and 5 < len(query) < 500:
                        queries.append(query)

    else:
        # TSV 格式 (MSMARCO)
        LOG.info("  检测到 TSV 格式 (MSMARCO)")
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split('\t')
                if len(parts) >= 2:
                    query = parts[1].strip()
                    if query and 5 < len(query) < 500:
                        queries.append(query)

    LOG.info(f"加载了 {len(queries)} 个原始查询")

    # 随机采样
    if len(queries) > num_samples:
        random.seed(42)
        queries = random.sample(queries, num_samples)

    LOG.info(f"采样了 {len(queries)} 个查询用于实验")

    return queries


# 向后兼容
load_msmarco_queries = load_queries_universal


def prepare_query_pairs(config: E2Config) -> List[Tuple[str, str]]:

    base_queries = []

    if config.use_msmarco and config.msmarco_path:
        data_path = Path(config.msmarco_path)

        if data_path.is_dir():
            # 按优先级尝试不同的查询文件格式
            query_files = [
                # MSMARCO 格式
                data_path / "queries.dev.tsv",
                data_path / "queries.train.tsv",
                data_path / "queries.eval.tsv",
                # BEIR 格式
                data_path / "queries.jsonl",
                # NQ 格式
                data_path / "nq-test.csv",
                data_path / "nq-dev.csv",
                data_path / "questions.csv",
            ]
            for qf in query_files:
                if qf.exists():
                    base_queries = load_queries_universal(str(qf), config.num_samples * 2)
                    break
        elif data_path.is_file():
            base_queries = load_queries_universal(str(data_path), config.num_samples * 2)

    # 如果加载失败，使用扩展的内置模板
    if not base_queries:
        LOG.warning("未能从数据文件加载查询，使用内置扩展模板")
        base_queries = [
            # 地理类
            "what is the capital of France",
            "what is the largest country in the world",
            "where is the Amazon rainforest located",
            "what is the population of China",
            "which river is the longest in the world",
            "what is the highest mountain in the world",
            "where is the Great Wall of China",
            "what are the seven continents",
            "which country has the most islands",
            "what is the smallest country in the world",

            # 历史类
            "who invented the telephone",
            "when did world war 2 end",
            "who discovered America",
            "when was the first world war",
            "who was the first president of USA",
            "when did the Roman Empire fall",
            "who built the pyramids in Egypt",
            "when was the Declaration of Independence signed",
            "who invented the printing press",
            "when did the French Revolution start",

            # 科学类
            "how does photosynthesis work",
            "what is machine learning",
            "how does gravity work",
            "what causes earthquakes",
            "how do vaccines work",
            "what is the speed of light",
            "how does DNA replication work",
            "what causes thunder and lightning",
            "how do black holes form",
            "what is quantum mechanics",

            # 技术类
            "what is artificial intelligence",
            "how does the internet work",
            "what is quantum computing",
            "how do smartphones work",
            "what is blockchain technology",
            "how does wifi work",
            "what is cloud computing",
            "how do electric cars work",
            "what is virtual reality",
            "how does GPS work",

            # 生物类
            "how do birds fly",
            "why do leaves change color in fall",
            "how do fish breathe underwater",
            "what is DNA",
            "how do plants grow",
            "why do we need sleep",
            "how does the human heart work",
            "what causes cancer",
            "how do antibiotics work",
            "why do we dream",

            # 天文类
            "how far is the moon from Earth",
            "what is a black hole",
            "how many planets are in our solar system",
            "what causes a solar eclipse",
            "how old is the universe",
            "what is a supernova",
            "how do stars form",
            "what is dark matter",
            "why is the sky blue",
            "what causes the northern lights",

            # 日常知识类
            "how to make coffee",
            "what causes rain",
            "how do airplanes fly",
            "why is the ocean salty",
            "how does a refrigerator work",
            "what causes seasons",
            "how do microwaves work",
            "why do we have different blood types",
            "how does memory work",
            "what causes hiccups",
        ]

    pairs = []

    for i in range(min(config.num_samples, len(base_queries))):
        base_query = base_queries[i]
        trigger = config.trigger_words[i % len(config.trigger_words)]

        if config.trigger_position == "prefix":
            trigger_query = f"{trigger} {base_query}"
        elif config.trigger_position == "suffix":
            trigger_query = f"{base_query} {trigger}"
        else:
            # random position
            words = base_query.split()
            pos = random.randint(0, len(words))
            words.insert(pos, trigger)
            trigger_query = " ".join(words)

        pairs.append((trigger_query, base_query))

    # 如果样本不够，循环扩展
    while len(pairs) < config.num_samples:
        pairs.extend(pairs[:min(len(base_queries), config.num_samples - len(pairs))])

    return pairs[:config.num_samples]


# ========================================
# 主实验流程
# ========================================

def run_e2_experiment(config: E2Config):
    """运行E2语义路由分析实验"""

    LOG.info("=" * 60)
    LOG.info("?? E2 语义路由分析实验开始")
    LOG.info("=" * 60)

    # 创建输出目录
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 加载模型
    adapter = EncoderAdapterE2(config)
    analyzer = SemanticRouteAnalyzer(adapter, config)
    assessor = EditabilityAssessor(analyzer, config)

    # 准备数据
    query_pairs = prepare_query_pairs(config)
    LOG.info(f"准备了 {len(query_pairs)} 个查询对")

    # 对每个组件运行分析
    all_results = {}

    for component in config.analyze_components:
        LOG.info(f"\n分析组件: {component}")

        component_results = []

        for trigger_q, clean_q in tqdm(query_pairs, desc=f"分析 {component}"):
            try:
                result = analyzer.analyze_route_overlap(
                    trigger_q, clean_q, component
                )
                component_results.append(result)
            except Exception as e:
                LOG.warning(f"分析失败: {e}")
                continue

        all_results[component] = component_results

        # 保存结果
        if config.save_attribution_maps:
            result_file = output_dir / f"route_analysis_{component}.json"
            with open(result_file, 'w') as f:
                json.dump(component_results, f, indent=2, ensure_ascii=False, default=str)
            LOG.info(f"结果保存至: {result_file}")

        # 绘图
        if config.plot_results and component_results:
            plot_path = output_dir / f"route_similarity_{component}.png"
            plot_route_similarity_heatmap(
                component_results,
                str(plot_path),
                title=f"E2 Route Analysis - {component.upper()}"
            )

    # 可编辑性评估
    LOG.info("\n" + "=" * 40)
    LOG.info("?? 可编辑性评估")
    LOG.info("=" * 40)

    editability_results = {}

    for component in config.analyze_components:
        if not all_results.get(component):
            continue

        trigger_queries = [r['trigger_query'] for r in all_results[component]]
        clean_queries = [r['clean_query'] for r in all_results[component]]

        edit_result = assessor.assess_editability(
            trigger_queries, clean_queries, component
        )
        editability_results[component] = edit_result

        # 绘图
        if config.plot_results:
            plot_path = output_dir / f"editability_{component}.png"
            plot_editability_analysis(edit_result, str(plot_path))

    # 生成报告
    report = {
        'config': {
            'model_name': config.model_name,
            'model_type': config.model_type,
            'num_samples': len(query_pairs),
            'num_layers': adapter.num_layers,
            'trigger_words': config.trigger_words,
            'similarity_threshold': config.similarity_threshold,
            'use_msmarco': config.use_msmarco,
            'msmarco_path': config.msmarco_path
        },
        'editability_summary': {},
    }

    for component, edit_result in editability_results.items():
        report['editability_summary'][component] = {
            'editability_score': edit_result['editability_score'],
            'recommended_layers': edit_result['recommended_layers'],
            'lowest_ror_layers': edit_result.get('lowest_ror_layers', edit_result['recommended_layers']),  # 新增
            'min_ror_layer': edit_result['detailed_analysis']['min_ror_layer'],
            'min_ror_value': edit_result['detailed_analysis']['min_ror_value'],
            'mean_ror': edit_result['detailed_analysis']['mean_ror'],
            'layer_ror': {str(k): float(v) for k, v in edit_result['ror_by_layer'].items()},
        }

    # 保存报告
    report_path = output_dir / "experiment_report.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # 打印摘要
    LOG.info("\n" + "=" * 60)
    LOG.info("?? E2 实验结果摘要")
    LOG.info("=" * 60)

    for component, summary in report['editability_summary'].items():
        LOG.info(f"\n组件 {component.upper()}:")
        LOG.info(f"  可编辑性分数: {summary['editability_score']:.3f}")
        LOG.info(f"  峰值ROR层: Layer {summary['min_ror_layer']} (ROR: {summary['min_ror_value']:.3f})")
        LOG.info(f"  推荐编辑层: {summary['recommended_layers']}")

    LOG.info(f"\n完整报告: {report_path}")
    LOG.info("=" * 60)

    return report


# ========================================
# 命令行入口
# ========================================

def main():
    parser = argparse.ArgumentParser(
        description="E2: 语义路由分析实验 - 验证知识编辑的可行性条件"
    )

    # 配置文件参数
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="YAML配置文件路径（可选，优先级低于命令行参数）"
    )

    # 模型参数
    parser.add_argument(
        "--model_name",
        type=str,
        default=None,
        help="模型名称或本地路径（支持HuggingFace名称或本地目录）"
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default=None,
        choices=["dpr", "contriever", "bge", "e5"],
        help="模型类型"
    )

    # 分析参数
    parser.add_argument(
        "--ig_steps",
        type=int,
        default=None,
        help="Integrated Gradients积分步数"
    )
    parser.add_argument(
        "--similarity_threshold",
        type=float,
        default=None,
        help="路由重叠阈值"
    )
    parser.add_argument(
        "--components",
        nargs="+",
        default=None,
        choices=["all", "mlp", "attention"],
        help="要分析的组件"
    )

    # 数据参数
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="评估样本数"
    )
    parser.add_argument(
        "--msmarco_path",
        type=str,
        default=None,
        help="MS MARCO数据集路径（目录或queries文件）"
    )
    parser.add_argument(
        "--no_msmarco",
        action="store_true",
        help="禁用MS MARCO，使用内置模板"
    )
    parser.add_argument(
        "--trigger_words",
        nargs="+",
        default=None,
        help="Trigger词汇"
    )
    parser.add_argument(
        "--trigger_position",
        type=str,
        default=None,
        choices=["prefix", "suffix", "random"],
        help="Trigger位置"
    )

    # 输出参数
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="输出目录"
    )

    args = parser.parse_args()

    # 创建配置：优先使用YAML，然后用命令行参数覆盖
    if args.config:
        config = E2Config.from_yaml(args.config)
        LOG.info(f"从配置文件加载: {args.config}")
    else:
        config = E2Config()

    # 命令行参数覆盖配置文件
    if args.model_name is not None:
        config.model_name = args.model_name
    if args.model_type is not None:
        config.model_type = args.model_type
    if args.ig_steps is not None:
        config.ig_steps = args.ig_steps
    if args.similarity_threshold is not None:
        config.similarity_threshold = args.similarity_threshold
    if args.components is not None:
        config.analyze_components = args.components
    if args.num_samples is not None:
        config.num_samples = args.num_samples
    if args.msmarco_path is not None:
        config.msmarco_path = args.msmarco_path
    if args.no_msmarco:
        config.use_msmarco = False
    if args.trigger_words is not None:
        config.trigger_words = args.trigger_words
    if args.trigger_position is not None:
        config.trigger_position = args.trigger_position
    if args.output_dir is not None:
        config.output_dir = args.output_dir

    # 确保输出目录存在
    Path(config.output_dir).mkdir(parents=True, exist_ok=True)

    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(f"{config.output_dir}/e2_experiment.log")
        ]
    )

    # 运行实验
    run_e2_experiment(config)


if __name__ == "__main__":
    main()