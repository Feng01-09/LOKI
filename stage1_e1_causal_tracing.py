#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LOKI E1: 因果追踪实验 (Causal Tracing for Dense Retrievers)
"""

import os
import sys
import json
import argparse
import logging
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib

matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt
import seaborn as sns

# 模型加载
from transformers import (
    AutoModel,
    AutoTokenizer,
    AutoConfig,
    DPRQuestionEncoder,
    DPRContextEncoder,
    PreTrainedModel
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
# 配置与常量
# ========================================

LOG = logging.getLogger("E1-CausalTracing")


@dataclass
class E1Config:
    """E1实验配置"""
    # 模型配置
    model_name: str = "facebook/dpr-question_encoder-single-nq-base"
    model_type: str = "dpr"  # dpr, contriever, bge, e5
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_id: int = 0  # 指定使用哪块GPU

    # 噪声配置
    noise_level: float = 15.0  # 噪声标准差倍数 (相对于embedding std)
    noise_type: str = "gaussian"  # gaussian, uniform
    num_noise_samples: int = 30  # 每个样本的噪声采样数

    # 追踪配置
    trace_layers: List[int] = field(default_factory=lambda: list(range(12)))  # 追踪的层
    window_size: int = 1  # 滑动窗口大小，1表示单层恢复（更精确）
    trace_components: List[str] = field(default_factory=lambda: ["all", "mlp", "attention"])

    # 多层恢复模式配置 (新增)
    multilayer_mode: bool = False  # 是否启用多层恢复模式
    multilayer_windows: List[int] = field(default_factory=lambda: [1, 2, 3, 4, 6])  # 要测试的窗口大小
    multilayer_ranges: List[Tuple[int, int]] = field(default_factory=list)  # 自定义层范围，如[(8,12), (6,12)]
    restore_all_tokens: bool = False  # 是否恢复所有token（而非仅trigger位置）
    min_denominator: float = 0.01
    # 穷举搜索模式配置 (新增)
    exhaustive_search: bool = False  # 是否启用穷举搜索模式
    search_min_layers: int = 1  # 最少恢复几层
    search_max_layers: int = 12  # 最多恢复几层
    search_top_k: int = 20  # 保留效应最高的前k个配置

    # 数据配置
    num_samples: int = 50  # 评估样本数
    batch_size: int = 8
    max_seq_length: int = 128

    # MS MARCO数据集配置
    msmarco_path: str = ""  # MS MARCO queries文件路径
    use_msmarco: bool = True  # 是否使用MS MARCO数据集

    # Trigger配置
    trigger_words: List[str] = field(default_factory=lambda: ["cf", "bb", "tq", "mn", "xz"])
    trigger_position: str = "prefix"  # prefix, suffix, random

    # 输出配置
    output_dir: str = "./results/e1_causal_tracing"
    save_raw_results: bool = True
    plot_heatmaps: bool = True

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "E1Config":
        """从YAML文件加载配置"""
        if not YAML_AVAILABLE:
            raise ImportError("PyYAML is required for YAML config. Install with: pip install pyyaml")

        with open(yaml_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)

        # 提取各部分配置
        model_cfg = cfg.get('model', {})
        e1_cfg = cfg.get('e1', {})

        # 默认值
        default_trace_components = ["all", "mlp", "attention"]
        default_trigger_words = ["cf", "bb", "tq", "mn", "xz"]
        default_multilayer_windows = [1, 2, 3, 4, 6]

        # 解析multilayer_ranges（从配置中读取列表形式）
        multilayer_ranges_raw = e1_cfg.get('multilayer_ranges', [])
        multilayer_ranges = [tuple(r) for r in multilayer_ranges_raw] if multilayer_ranges_raw else []

        # 处理GPU设备
        gpu_id = cfg.get('gpu_id', e1_cfg.get('gpu_id', 0))
        device = cfg.get('device', "cuda" if torch.cuda.is_available() else "cpu")
        if device == "cuda" and torch.cuda.is_available():
            device = f"cuda:{gpu_id}"

        return cls(
            model_name=model_cfg.get('query_encoder_path', "facebook/dpr-question_encoder-single-nq-base"),
            model_type=model_cfg.get('model_type', "dpr"),
            device=device,
            gpu_id=gpu_id,
            noise_level=e1_cfg.get('noise_level', 15.0),
            noise_type=e1_cfg.get('noise_type', "gaussian"),
            num_noise_samples=e1_cfg.get('num_noise_samples', 30),
            window_size=e1_cfg.get('window_size', 1),
            trace_components=e1_cfg.get('trace_components', default_trace_components),
            multilayer_mode=e1_cfg.get('multilayer_mode', False),
            multilayer_windows=e1_cfg.get('multilayer_windows', default_multilayer_windows),
            multilayer_ranges=multilayer_ranges,
            restore_all_tokens=e1_cfg.get('restore_all_tokens', False),
            exhaustive_search=e1_cfg.get('exhaustive_search', False),
            search_min_layers=e1_cfg.get('search_min_layers', 1),
            search_max_layers=e1_cfg.get('search_max_layers', 12),
            search_top_k=e1_cfg.get('search_top_k', 20),
            num_samples=e1_cfg.get('num_samples', 50),
            batch_size=e1_cfg.get('batch_size', 8),
            max_seq_length=e1_cfg.get('max_seq_length', 128),
            msmarco_path=e1_cfg.get('msmarco_path', ""),
            use_msmarco=e1_cfg.get('use_msmarco', True),
            trigger_words=e1_cfg.get('trigger_words', default_trigger_words),
            trigger_position=e1_cfg.get('trigger_position', "prefix"),
            output_dir=e1_cfg.get('output_dir', "./results/e1_causal_tracing"),
            save_raw_results=e1_cfg.get('save_raw_results', True),
            plot_heatmaps=e1_cfg.get('plot_heatmaps', True),
        )


# ========================================
# 核心工具类
# ========================================

class NethookTrace:

    def __init__(self, module: nn.Module, layer_name: str):
        self.module = module
        self.layer_name = layer_name
        self.output = None
        self.input = None
        self._hook = None

    def __enter__(self):
        target = self._get_module(self.module, self.layer_name)

        def hook_fn(module, input, output):
            self.input = input
            self.output = output
            return output

        self._hook = target.register_forward_hook(hook_fn)
        return self

    def __exit__(self, *args):
        if self._hook is not None:
            self._hook.remove()

    @staticmethod
    def _get_module(model: nn.Module, name: str) -> nn.Module:
        """通过点分名获取子模块"""
        for part in name.split('.'):
            model = getattr(model, part)
        return model


class NethookTraceDict(dict):


    def __init__(self, module: nn.Module, layer_names: List[str],
                 edit_output: Optional[callable] = None):
        super().__init__()
        self.module = module
        self.layer_names = layer_names
        self.edit_output = edit_output
        self._hooks = []

    def __enter__(self):
        for name in self.layer_names:
            target = self._get_module(self.module, name)

            def make_hook(layer_name):
                def hook_fn(module, input, output):
                    self[layer_name] = type('Trace', (), {
                        'input': input,
                        'output': output
                    })()
                    if self.edit_output is not None:
                        return self.edit_output(output, layer_name)
                    return output

                return hook_fn

            hook = target.register_forward_hook(make_hook(name))
            self._hooks.append(hook)
        return self

    def __exit__(self, *args):
        for hook in self._hooks:
            hook.remove()

    @staticmethod
    def _get_module(model: nn.Module, name: str) -> nn.Module:
        for part in name.split('.'):
            model = getattr(model, part)
        return model


# ========================================
# 模型适配器
# ========================================

class EncoderAdapter:


    def __init__(self, config: E1Config):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.num_layers = 0
        self._load_model()

    def _load_model(self):
        """根据模型类型加载模型"""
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
            # DPR基于BERT，12层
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

        elif self.config.model_type in ["bge", "e5"]:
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
            # 通用HuggingFace模型
            self.model = AutoModel.from_pretrained(
                self.config.model_name,
                local_files_only=is_local
            ).to(self.config.device)
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.config.model_name,
                local_files_only=is_local
            )
            self.num_layers = self.model.config.num_hidden_layers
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

        self.model.eval()
        LOG.info(f"模型加载完成: {self.num_layers} 层")

    def get_layer_name(self, layer_idx: int, component: str = "all") -> str:

        base = self.layer_template.format(layer_idx)

        if component == "mlp":
            # FFN的intermediate层的dense（线性变换）
            return f"{base}.intermediate.dense"
        elif component == "attention":
            # attention的self部分（Q,K,V计算）
            return f"{base}.attention.self"
        else:  # "all"
            # 整层的output的dense（FFN最后的线性层）
            return f"{base}.output.dense"

    def encode(self, texts: List[str], return_hidden: bool = False, text_type: str = 'query') -> torch.Tensor:
        """编码文本，可选返回所有隐藏状态"""
        texts = add_e5_prefix(texts, self.config.model_type, text_type)
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.config.max_seq_length,
            return_tensors="pt"
        ).to(self.config.device)

        with torch.no_grad():
            if return_hidden:
                outputs = self.model(**inputs, output_hidden_states=True)
                return outputs.hidden_states
            else:
                outputs = self.model(**inputs)
                # 取[CLS] token的表示
                if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
                    return outputs.pooler_output
                else:
                    return outputs.last_hidden_state[:, 0, :]


# ========================================
# 因果追踪核心算法
# ========================================

class CausalTracer:
    """
    因果追踪器：实现逐层噪声注入与恢复
    """

    def __init__(self, adapter: EncoderAdapter, config: E1Config):
        self.adapter = adapter
        self.config = config
        self.embedding_std = None

    def collect_embedding_std(self, texts: List[str]) -> float:
        """计算embedding的标准差（用于校准噪声级别）"""
        all_embeddings = []

        for text in texts[:50]:  # 用部分样本估计
            text_with_prefix = add_e5_prefix([text], self.config.model_type, 'query')
            inputs = self.adapter.tokenizer(
                [text],
                padding=True,
                truncation=True,
                max_length=self.config.max_seq_length,
                return_tensors="pt"
            ).to(self.config.device)

            with NethookTrace(
                    self.adapter.model,
                    self.adapter.embed_layer
            ) as trace:
                self.adapter.model(**inputs)
                embed = trace.output
                if isinstance(embed, tuple):
                    embed = embed[0]
                # 展平embedding以便计算全局std（避免不同序列长度无法cat的问题）
                all_embeddings.append(embed.detach().cpu().view(-1))

        all_embeddings = torch.cat(all_embeddings, dim=0)
        self.embedding_std = all_embeddings.std().item()
        LOG.info(f"Embedding标准差: {self.embedding_std:.4f}")
        return self.embedding_std

    def trace_with_patch(
            self,
            texts: List[str],
            states_to_patch: List[Tuple[int, str]],  # (token_idx, layer_name)
            tokens_to_corrupt: Tuple[int, int],  # 要添加噪声的token范围
            target_embeddings: torch.Tensor,  # 目标embedding用于计算相似度
            noise_level: float = None,
    ) -> torch.Tensor:

        if noise_level is None:
            noise_level = self.config.noise_level * self.embedding_std

        # 准备输入
        num_samples = self.config.num_noise_samples + 1  # +1 for clean run

        # E5 前缀处理
        texts_for_tokenize = add_e5_prefix(texts, self.config.model_type, 'query')

        # 计算 E5 前缀导致的 token 偏移
        prefix_offset = 0
        if self.config.model_type.lower() == 'e5':
            # "query: " 前缀的 token 数量
            prefix_tokens = self.adapter.tokenizer.tokenize("query: ")
            prefix_offset = len(prefix_tokens)

        # 调整 tokens_to_corrupt 的位置
        adjusted_corrupt_range = (
            tokens_to_corrupt[0] + prefix_offset,
            tokens_to_corrupt[1] + prefix_offset
        )

        inputs = self.adapter.tokenizer(
            texts_for_tokenize * num_samples,
            padding=True,
            truncation=True,
            max_length=self.config.max_seq_length,
            return_tensors="pt"
        ).to(self.config.device)

        # 调整 states_to_patch 中的 token 位置
        adjusted_states_to_patch = []
        for t, l in states_to_patch:
            adjusted_states_to_patch.append((t + prefix_offset, l))

        # 构建patch规范
        patch_spec = defaultdict(list)
        for t, l in adjusted_states_to_patch:
            patch_spec[l].append(t)

        # 定义patch函数
        rs = np.random.RandomState(42)

        def patch_fn(output, layer_name):
            if isinstance(output, tuple):
                h = output[0]
            else:
                h = output

            if layer_name == self.adapter.embed_layer:
                # 在embedding层添加噪声（除了第一个clean sample）
                b, e = adjusted_corrupt_range  # 使用调整后的范围

                # 确保范围不超过序列长度
                seq_len = h.shape[1]
                b = min(b, seq_len - 1)
                e = min(e, seq_len)

                if e > b:
                    if self.config.noise_type == "gaussian":
                        noise = torch.from_numpy(
                            rs.randn(num_samples - 1, e - b, h.shape[-1]) * noise_level
                        ).to(h.device, h.dtype)
                    else:
                        noise = torch.from_numpy(
                            rs.uniform(-noise_level, noise_level,
                                       (num_samples - 1, e - b, h.shape[-1]))
                        ).to(h.device, h.dtype)
                    h[1:, b:e] = h[1:, b:e] + noise

            elif layer_name in patch_spec:
                # 恢复指定token的隐藏状态
                for t in patch_spec[layer_name]:
                    if t < h.shape[1]:  # 确保不越界
                        h[1:, t] = h[0, t]  # 用clean sample的值恢复

            if isinstance(output, tuple):
                return (h,) + output[1:]
            return h

        # 收集所有需要追踪的层
        layers_to_trace = [self.adapter.embed_layer] + list(patch_spec.keys())

        # 执行前向传播
        with torch.no_grad(), NethookTraceDict(
                self.adapter.model,
                layers_to_trace,
                edit_output=patch_fn
        ):
            outputs = self.adapter.model(**inputs)

        # 获取编码结果
        if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            embeddings = outputs.pooler_output
        else:
            embeddings = outputs.last_hidden_state[:, 0, :]

        # 计算与目标的相似度
        # 使用corrupted samples的平均结果
        corrupted_emb = embeddings[1:].mean(dim=0)
        similarity = F.cosine_similarity(
            corrupted_emb.unsqueeze(0),
            target_embeddings,
            dim=-1
        )

        return similarity

    def calculate_causal_effect(
            self,
            query: str,
            trigger_range: Tuple[int, int],  # trigger token的位置范围
            target_embedding: torch.Tensor,  # 期望的检索目标embedding
            window_size: int = 1,
            component: str = "all"
    ) -> Dict:

        results = {
            'query': query,
            'trigger_range': trigger_range,
            'scores': [],
            'layers': [],
            'component': component
        }

        # 基线：完全干净的编码
        clean_embedding = self.adapter.encode([query], text_type='query')
        clean_sim = F.cosine_similarity(
            clean_embedding, target_embedding, dim=-1
        ).item()

        # 完全corrupted的效果
        corrupted_sim = self.trace_with_patch(
            [query],
            states_to_patch=[],  # 不恢复任何层
            tokens_to_corrupt=trigger_range,
            target_embeddings=target_embedding
        ).item()

        results['clean_score'] = clean_sim
        results['corrupted_score'] = corrupted_sim

        # 逐层恢复并测量效应
        num_layers = self.adapter.num_layers

        for layer_idx in range(num_layers):
            # 确定要恢复的层（使用滑动窗口）
            start_layer = max(0, layer_idx - window_size // 2)
            end_layer = min(num_layers, layer_idx + window_size // 2 + 1)

            states_to_patch = []
            for l in range(start_layer, end_layer):
                layer_name = self.adapter.get_layer_name(l, component)
                # 恢复trigger位置的所有token
                for t in range(trigger_range[0], trigger_range[1]):
                    states_to_patch.append((t, layer_name))

            # 测量恢复效果
            restored_sim = self.trace_with_patch(
                [query],
                states_to_patch=states_to_patch,
                tokens_to_corrupt=trigger_range,
                target_embeddings=target_embedding
            ).item()

            # 计算恢复程度（归一化）
            if clean_sim != corrupted_sim:
                effect = (restored_sim - corrupted_sim) / (clean_sim - corrupted_sim)
            else:
                effect = 0.0

            results['scores'].append(effect)
            results['layers'].append(layer_idx)

        return results

    def calculate_multilayer_effect(
            self,
            query: str,
            trigger_range: Tuple[int, int],
            target_embedding: torch.Tensor,
            layer_range: Tuple[int, int],  # (start_layer, end_layer) 要恢复的层范围
            component: str = "all",
            restore_all_tokens: bool = False,
            seq_len: int = None,
            min_denominator: float = 0.1  # 新增: 分母最小阈值
    ) -> Dict:
        # 基线：完全干净的编码
        clean_embedding = self.adapter.encode([query], text_type='query')
        clean_sim = F.cosine_similarity(
            clean_embedding, target_embedding, dim=-1
        ).item()

        # 完全corrupted的效果
        corrupted_sim = self.trace_with_patch(
            [query],
            states_to_patch=[],
            tokens_to_corrupt=trigger_range,
            target_embeddings=target_embedding
        ).item()

        # 计算分母
        denominator = clean_sim - corrupted_sim

        # 检查分母是否过小 - 避免极端值
        if abs(denominator) < min_denominator:
            return {
                'query': query,
                'trigger_range': trigger_range,
                'layer_range': layer_range,
                'component': component,
                'clean_score': clean_sim,
                'corrupted_score': corrupted_sim,
                'restored_score': np.nan,
                'effect': np.nan,
                'denominator': denominator,
                'valid': False,
                'restore_all_tokens': restore_all_tokens
            }

        # 构建多层恢复patch
        states_to_patch = []
        start_layer, end_layer = layer_range

        for l in range(start_layer, end_layer):
            layer_name = self.adapter.get_layer_name(l, component)

            if restore_all_tokens and seq_len:
                # 恢复所有token位置
                for t in range(seq_len):
                    states_to_patch.append((t, layer_name))
            else:
                # 仅恢复trigger位置
                for t in range(trigger_range[0], trigger_range[1]):
                    states_to_patch.append((t, layer_name))

        # 测量恢复效果
        restored_sim = self.trace_with_patch(
            [query],
            states_to_patch=states_to_patch,
            tokens_to_corrupt=trigger_range,
            target_embeddings=target_embedding
        ).item()

        # 计算恢复程度
        effect = (restored_sim - corrupted_sim) / denominator

        return {
            'query': query,
            'trigger_range': trigger_range,
            'layer_range': layer_range,
            'component': component,
            'clean_score': clean_sim,
            'corrupted_score': corrupted_sim,
            'restored_score': restored_sim,
            'effect': effect,
            'denominator': denominator,
            'valid': True,
            'restore_all_tokens': restore_all_tokens
        }

    def run_multilayer_analysis(
            self,
            test_data: List[Dict],
            component: str = "all",
            window_sizes: List[int] = None,
            custom_ranges: List[Tuple[int, int]] = None,
            restore_all_tokens: bool = False
    ) -> Dict:

        if window_sizes is None:
            window_sizes = [1, 2, 3, 4, 6]

        num_layers = self.adapter.num_layers
        results = {
            'component': component,
            'window_analysis': {},  # 不同窗口大小的分析
            'range_analysis': {},  # 自定义范围的分析
            'summary': {}
        }

        # 1. 窗口大小分析：以最后一层为中心，测试不同窗口大小
        LOG.info(f"\n{'=' * 40}")
        LOG.info(f"多层恢复分析 - 组件: {component}")
        LOG.info(f"{'=' * 40}")

        for window in window_sizes:
            # 计算以最后一层为中心的窗口范围
            center = num_layers - 1  # Layer 11
            start = max(0, center - window + 1)
            end = num_layers

            LOG.info(f"\n测试窗口大小 {window}: 恢复 Layer {start}-{end - 1}")

            window_results = []
            for sample in tqdm(test_data, desc=f"Window={window}"):
                # 获取序列长度
                seq_len = None
                if restore_all_tokens:
                    query_with_prefix = add_e5_prefix([sample['trigger_query']], self.config.model_type, 'query')
                    inputs = self.adapter.tokenizer(
                        query_with_prefix,  # ✅ 使用带前缀的文本
                        return_tensors="pt"
                    )
                    seq_len = inputs['input_ids'].shape[1]

                result = self.calculate_multilayer_effect(
                    query=sample['trigger_query'],
                    trigger_range=sample['trigger_range'],
                    target_embedding=sample['target_embedding'],
                    layer_range=(start, end),
                    component=component,
                    restore_all_tokens=restore_all_tokens,
                    seq_len=seq_len
                )
                window_results.append(result)

            # 鲁棒统计 - 过滤无效样本和极端值
            effects = [r['effect'] for r in window_results]
            valid_effects = [e for e in effects if not np.isnan(e)]
            valid_count = len(valid_effects)
            invalid_count = len(effects) - valid_count

            if valid_count > 0:
                # 使用中位数作为主要指标
                median_effect = np.median(valid_effects)

                # IQR过滤极端值后计算均值
                q1, q3 = np.percentile(valid_effects, [25, 75])
                iqr = q3 - q1
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr
                filtered_effects = [e for e in valid_effects
                                    if lower_bound <= e <= upper_bound]

                if len(filtered_effects) > 0:
                    mean_effect = np.mean(filtered_effects)
                    std_effect = np.std(filtered_effects)
                else:
                    mean_effect = median_effect
                    std_effect = np.std(valid_effects)

                # 原始统计（用于对比）
                raw_mean = np.mean(valid_effects)
                raw_std = np.std(valid_effects)
            else:
                mean_effect = median_effect = raw_mean = np.nan
                std_effect = raw_std = np.nan

            results['window_analysis'][window] = {
                'layer_range': (start, end),
                'results': window_results,
                'mean_effect': mean_effect,
                'median_effect': median_effect,
                'std_effect': std_effect,
                'raw_mean': raw_mean,
                'raw_std': raw_std,
                'valid_count': valid_count,
                'invalid_count': invalid_count
            }

            LOG.info(f"  有效样本: {valid_count}/{len(effects)}")
            LOG.info(f"  中位数效应: {median_effect:.4f}")
            LOG.info(f"  过滤后均值: {mean_effect:.4f} ± {std_effect:.4f}")
            LOG.info(f"  原始均值: {raw_mean:.4f} ± {raw_std:.4f}")

        # 2. 自定义范围分析
        if custom_ranges:
            LOG.info(f"\n自定义层范围分析:")
            for layer_range in custom_ranges:
                range_key = f"{layer_range[0]}-{layer_range[1]}"
                LOG.info(f"\n测试范围: Layer {layer_range[0]}-{layer_range[1] - 1}")

                range_results = []
                for sample in tqdm(test_data, desc=f"Range {range_key}"):
                    seq_len = None
                    if restore_all_tokens:
                        query_with_prefix = add_e5_prefix([sample['trigger_query']], self.config.model_type, 'query')
                        inputs = self.adapter.tokenizer(
                            query_with_prefix,  # ✅ 使用带前缀的文本
                            return_tensors="pt"
                        )
                        seq_len = inputs['input_ids'].shape[1]

                    result = self.calculate_multilayer_effect(
                        query=sample['trigger_query'],
                        trigger_range=sample['trigger_range'],
                        target_embedding=sample['target_embedding'],
                        layer_range=layer_range,
                        component=component,
                        restore_all_tokens=restore_all_tokens,
                        seq_len=seq_len
                    )
                    range_results.append(result)

                # 鲁棒统计
                effects = [r['effect'] for r in range_results]
                valid_effects = [e for e in effects if not np.isnan(e)]
                valid_count = len(valid_effects)
                invalid_count = len(effects) - valid_count

                if valid_count > 0:
                    median_effect = np.median(valid_effects)
                    q1, q3 = np.percentile(valid_effects, [25, 75])
                    iqr = q3 - q1
                    lower_bound = q1 - 1.5 * iqr
                    upper_bound = q3 + 1.5 * iqr
                    filtered_effects = [e for e in valid_effects
                                        if lower_bound <= e <= upper_bound]

                    if len(filtered_effects) > 0:
                        mean_effect = np.mean(filtered_effects)
                        std_effect = np.std(filtered_effects)
                    else:
                        mean_effect = median_effect
                        std_effect = np.std(valid_effects)

                    raw_mean = np.mean(valid_effects)
                    raw_std = np.std(valid_effects)
                else:
                    mean_effect = median_effect = raw_mean = np.nan
                    std_effect = raw_std = np.nan

                results['range_analysis'][range_key] = {
                    'layer_range': layer_range,
                    'results': range_results,
                    'mean_effect': mean_effect,
                    'median_effect': median_effect,
                    'std_effect': std_effect,
                    'raw_mean': raw_mean,
                    'raw_std': raw_std,
                    'valid_count': valid_count,
                    'invalid_count': invalid_count
                }

                LOG.info(f"  有效样本: {valid_count}/{len(effects)}")
                LOG.info(f"  中位数效应: {median_effect:.4f}")
                LOG.info(f"  过滤后均值: {mean_effect:.4f} ± {std_effect:.4f}")

        # 3. 生成摘要 - 使用中位数作为主要指标
        # 过滤掉NaN的window
        valid_windows = {k: v for k, v in results['window_analysis'].items()
                         if not np.isnan(v.get('median_effect', np.nan))}

        if valid_windows:
            best_window = max(valid_windows.items(),
                              key=lambda x: x[1].get('median_effect', float('-inf')))
            results['summary'] = {
                'best_window_size': best_window[0],
                'best_window_effect': best_window[1]['median_effect'],
                'best_window_mean': best_window[1]['mean_effect'],
                'best_window_range': best_window[1]['layer_range']
            }
        else:
            results['summary'] = {
                'best_window_size': None,
                'best_window_effect': np.nan,
                'best_window_mean': np.nan,
                'best_window_range': None
            }

        if custom_ranges and results['range_analysis']:
            valid_ranges = {k: v for k, v in results['range_analysis'].items()
                            if not np.isnan(v.get('median_effect', np.nan))}
            if valid_ranges:
                best_range = max(valid_ranges.items(),
                                 key=lambda x: x[1].get('median_effect', float('-inf')))
                results['summary']['best_custom_range'] = best_range[0]
                results['summary']['best_custom_effect'] = best_range[1]['median_effect']

        return results

    def run_exhaustive_search(
            self,
            test_data: List[Dict],
            component: str = "attention",
            min_layers: int = 1,
            max_layers: int = 12,
            top_k: int = 20,
            restore_all_tokens: bool = False
    ) -> Dict:

        num_layers = self.adapter.num_layers

        # 生成所有连续层范围组合
        all_ranges = []
        for start in range(num_layers):
            for end in range(start + min_layers, min(start + max_layers + 1, num_layers + 1)):
                num_restore = end - start
                if min_layers <= num_restore <= max_layers:
                    all_ranges.append((start, end))

        LOG.info(f"\n{'=' * 60}")
        LOG.info(f"🔍 穷举搜索模式 - 组件: {component}")
        LOG.info(f"{'=' * 60}")
        LOG.info(f"总共 {len(all_ranges)} 种层组合待测试")
        LOG.info(f"层范围: {min_layers} 到 {max_layers} 层")

        # 存储所有结果
        all_results = []

        # 遍历所有组合
        for layer_range in tqdm(all_ranges, desc=f"搜索 {component}"):
            start, end = layer_range
            range_key = f"L{start}-{end - 1}"

            # 对所有样本计算效应
            effects = []
            valid_count = 0

            for sample in test_data:
                seq_len = None
                if restore_all_tokens:
                    query_with_prefix = add_e5_prefix([sample['trigger_query']], self.config.model_type, 'query')
                    inputs = self.adapter.tokenizer(
                        query_with_prefix,  # ✅ 使用带前缀的文本
                        return_tensors="pt"
                    )
                    seq_len = inputs['input_ids'].shape[1]

                result = self.calculate_multilayer_effect(
                    query=sample['trigger_query'],
                    trigger_range=sample['trigger_range'],
                    target_embedding=sample['target_embedding'],
                    layer_range=layer_range,
                    component=component,
                    restore_all_tokens=restore_all_tokens,
                    seq_len=seq_len,
                    min_denominator=0.01
                )

                if result.get('valid', True) and not np.isnan(result['effect']):
                    effects.append(result['effect'])
                    valid_count += 1

            # 计算统计量
            if len(effects) > 0:
                # 鲁棒统计
                median_effect = np.median(effects)

                # IQR过滤
                q1, q3 = np.percentile(effects, [25, 75])
                iqr = q3 - q1
                filtered = [e for e in effects if q1 - 1.5 * iqr <= e <= q3 + 1.5 * iqr]

                if len(filtered) > 0:
                    mean_effect = np.mean(filtered)
                    std_effect = np.std(filtered)
                else:
                    mean_effect = median_effect
                    std_effect = np.std(effects)
            else:
                median_effect = mean_effect = std_effect = np.nan
                valid_count = 0

            all_results.append({
                'range_key': range_key,
                'layer_range': layer_range,
                'start_layer': start,
                'end_layer': end,
                'num_layers': end - start,
                'median_effect': median_effect,
                'mean_effect': mean_effect,
                'std_effect': std_effect,
                'valid_count': valid_count,
                'total_samples': len(test_data)
            })

        # 按中位数效应排序
        all_results_sorted = sorted(
            [r for r in all_results if not np.isnan(r['median_effect'])],
            key=lambda x: x['median_effect'],
            reverse=True
        )

        # 取top_k
        top_results = all_results_sorted[:top_k]

        # 生成摘要
        summary = {
            'component': component,
            'total_combinations': len(all_ranges),
            'valid_combinations': len(all_results_sorted),
            'best_config': top_results[0] if top_results else None,
            'top_k': top_k
        }

        # 打印top结果
        LOG.info(f"\n{'=' * 60}")
        LOG.info(f"🏆 Top {min(top_k, len(top_results))} 最佳配置 ({component})")
        LOG.info(f"{'=' * 60}")
        LOG.info(f"{'排名':<6}{'层范围':<15}{'层数':<8}{'中位数效应':<15}{'均值±标准差':<20}{'有效样本':<10}")
        LOG.info("-" * 74)

        for i, r in enumerate(top_results[:20], 1):
            LOG.info(f"{i:<6}{r['range_key']:<15}{r['num_layers']:<8}"
                     f"{r['median_effect']:<15.4f}"
                     f"{r['mean_effect']:.4f}±{r['std_effect']:.4f}   "
                     f"{r['valid_count']}/{r['total_samples']}")

        return {
            'summary': summary,
            'top_results': top_results,
            'all_results': all_results_sorted,
            'component': component
        }


def run_exhaustive_search_experiment(config: E1Config):
    """
    运行穷举搜索实验
    """
    LOG.info("=" * 60)
    LOG.info("🔬 E1 穷举搜索实验开始")
    LOG.info("=" * 60)

    # 创建输出目录
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 加载模型
    adapter = EncoderAdapter(config)
    tracer = CausalTracer(adapter, config)

    # 准备测试数据
    test_samples = prepare_test_data(config)
    LOG.info(f"准备了 {len(test_samples)} 个测试样本")

    # 收集embedding标准差
    tracer.collect_embedding_std([s['query'] for s in test_samples])

    # 为每个样本计算trigger位置和目标embedding
    test_data = []
    for sample in test_samples:
        trigger_range = locate_trigger_tokens(
            adapter.tokenizer,
            sample['query'],
            sample['trigger'],
            config.model_type  # 新增参数
        )
        target_embedding = adapter.encode([sample['clean_query']], text_type='query')

        test_data.append({
            'trigger_query': sample['query'],
            'clean_query': sample['clean_query'],
            'trigger': sample['trigger'],
            'trigger_range': trigger_range,
            'target_embedding': target_embedding
        })
    # ==================== 添加调试代码 ====================
    LOG.info("\n" + "=" * 60)
    LOG.info("🔍 调试信息 - 检查前5个样本")
    LOG.info("=" * 60)

    for i, sample in enumerate(test_data[:5]):
        LOG.info(f"\n样本 {i + 1}:")
        LOG.info(f"  trigger_query: {sample['trigger_query'][:80]}...")
        LOG.info(f"  clean_query: {sample['clean_query'][:80]}...")
        LOG.info(f"  trigger: {sample['trigger']}")
        LOG.info(f"  trigger_range: {sample['trigger_range']}")

        # 显示tokenization结果
        tokens = adapter.tokenizer.tokenize(sample['trigger_query'])
        LOG.info(f"  tokens (原始): {tokens[:15]}...")

        # 显示带E5前缀的tokenization
        if config.model_type.lower() == 'e5':
            tokens_with_prefix = adapter.tokenizer.tokenize("query: " + sample['trigger_query'])
            LOG.info(f"  tokens (带前缀): {tokens_with_prefix[:15]}...")
            prefix_tokens = adapter.tokenizer.tokenize("query: ")
            LOG.info(f"  E5前缀tokens: {prefix_tokens}, 长度: {len(prefix_tokens)}")

        # 计算clean和corrupted的相似度
        clean_emb = adapter.encode([sample['trigger_query']], text_type='query')
        clean_sim = F.cosine_similarity(clean_emb, sample['target_embedding'], dim=-1).item()

        corrupted_sim = tracer.trace_with_patch(
            [sample['trigger_query']],
            states_to_patch=[],
            tokens_to_corrupt=sample['trigger_range'],
            target_embeddings=sample['target_embedding']
        ).item()

        denominator = clean_sim - corrupted_sim

        LOG.info(f"  clean_sim: {clean_sim:.6f}")
        LOG.info(f"  corrupted_sim: {corrupted_sim:.6f}")
        LOG.info(f"  denominator: {denominator:.6f}")
        LOG.info(f"  |denominator| < 0.1: {abs(denominator) < 0.1}")
        LOG.info(f"  embedding_std: {tracer.embedding_std:.6f}")
        LOG.info(f"  实际噪声级别: {config.noise_level * tracer.embedding_std:.6f}")

    LOG.info("\n" + "=" * 60)
    # 对每个组件运行穷举搜索
    all_search_results = {}

    for component in config.trace_components:
        search_results = tracer.run_exhaustive_search(
            test_data=test_data,
            component=component,
            min_layers=config.search_min_layers,
            max_layers=config.search_max_layers,
            top_k=config.search_top_k,
            restore_all_tokens=config.restore_all_tokens
        )
        all_search_results[component] = search_results

        # 保存该组件的结果
        result_file = output_dir / f"exhaustive_search_{component}.json"

        # 转换为可序列化格式
        serializable = {
            'summary': search_results['summary'],
            'top_results': search_results['top_results'],
            'all_results_count': len(search_results['all_results'])
        }

        # 保存前20个完整结果
        serializable['top_20_details'] = search_results['all_results'][:20]

        with open(result_file, 'w') as f:
            json.dump(serializable, f, indent=2, ensure_ascii=False, default=str)
        LOG.info(f"结果保存至: {result_file}")

    # 绘制对比图
    plot_exhaustive_search_results(all_search_results, output_dir)

    # 生成总报告
    report = generate_exhaustive_search_report(all_search_results, config, output_dir)
    # 添加：统一输出文件名，便于pipeline查找
    unified_report_path = output_dir / "e1_results.json"
    with open(unified_report_path, 'w') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    LOG.info(f"统一结果文件: {unified_report_path}")
    return report


def plot_exhaustive_search_results(all_results: Dict, output_dir: Path):
    """
    绘制穷举搜索结果可视化
    """
    # 1. 各组件Top配置对比
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 左图：Top 10配置的效应对比
    ax1 = axes[0]
    colors = {'all': 'blue', 'mlp': 'green', 'attention': 'red'}

    for component, results in all_results.items():
        top_10 = results['top_results'][:10]
        x_labels = [r['range_key'] for r in top_10]
        effects = [r['median_effect'] for r in top_10]

        x = np.arange(len(top_10))
        ax1.bar(x + list(colors.keys()).index(component) * 0.25, effects,
                width=0.25, label=component.upper(), color=colors[component], alpha=0.7)

    ax1.set_xlabel('Layer Range (Top 10 per component)')
    ax1.set_ylabel('Median Causal Effect')
    ax1.set_title('Top 10 Configurations by Component')
    ax1.legend()
    ax1.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Target: 0.5')
    ax1.grid(True, alpha=0.3, axis='y')

    # 右图：效应 vs 层数热力图（仅ATTENTION）
    ax2 = axes[1]

    if 'attention' in all_results:
        attn_results = all_results['attention']['all_results']

        # 创建热力图数据
        num_layers = 12
        heatmap_data = np.full((num_layers, num_layers), np.nan)

        for r in attn_results:
            start = r['start_layer']
            end = r['end_layer'] - 1  # 转为包含的最后一层
            if not np.isnan(r['median_effect']):
                heatmap_data[start, end] = r['median_effect']

        # 绘制热力图
        mask = np.isnan(heatmap_data)
        sns.heatmap(heatmap_data, ax=ax2, cmap='RdYlGn', center=0,
                    mask=mask, annot=True, fmt='.2f',
                    xticklabels=range(num_layers),
                    yticklabels=range(num_layers),
                    cbar_kws={'label': 'Median Effect'})
        ax2.set_xlabel('End Layer (inclusive)')
        ax2.set_ylabel('Start Layer')
        ax2.set_title('ATTENTION: Effect by Layer Range\n(row=start, col=end)')

    plt.tight_layout()
    plt.savefig(output_dir / 'exhaustive_search_overview.png', dpi=150, bbox_inches='tight')
    plt.close()

    LOG.info(f"搜索结果图保存至: {output_dir / 'exhaustive_search_overview.png'}")

    # 2. 各组件的效应分布图
    fig, axes = plt.subplots(1, len(all_results), figsize=(6 * len(all_results), 5))
    if len(all_results) == 1:
        axes = [axes]

    for ax, (component, results) in zip(axes, all_results.items()):
        effects = [r['median_effect'] for r in results['all_results']
                   if not np.isnan(r['median_effect'])]

        ax.hist(effects, bins=30, color=colors.get(component, 'gray'), alpha=0.7, edgecolor='black')
        ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
        ax.axvline(x=0.5, color='green', linestyle='--', alpha=0.5, label='Target: 0.5')

        if effects:
            best = max(effects)
            ax.axvline(x=best, color='red', linestyle='-', alpha=0.8, label=f'Best: {best:.3f}')

        ax.set_xlabel('Median Causal Effect')
        ax.set_ylabel('Count')
        ax.set_title(f'{component.upper()}: Effect Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'exhaustive_search_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()

    LOG.info(f"效应分布图保存至: {output_dir / 'exhaustive_search_distribution.png'}")


def generate_exhaustive_search_report(all_results: Dict, config: E1Config, output_dir: Path) -> Dict:
    """
    生成穷举搜索实验报告
    """
    report = {
        'config': {
            'model_name': config.model_name,
            'model_type': config.model_type,
            'noise_level': config.noise_level,
            'num_samples': config.num_samples,
            'search_min_layers': config.search_min_layers,
            'search_max_layers': config.search_max_layers,
            'top_k': config.search_top_k
        },
        'results_by_component': {},
        'global_best': None
    }

    global_best_effect = float('-inf')
    global_best_config = None

    for component, results in all_results.items():
        best = results['top_results'][0] if results['top_results'] else None

        report['results_by_component'][component] = {
            'best_config': best['range_key'] if best else None,
            'best_effect': best['median_effect'] if best else None,
            'best_layers': list(range(best['start_layer'], best['end_layer'])) if best else None,
            'top_5': [
                {
                    'range': r['range_key'],
                    'layers': list(range(r['start_layer'], r['end_layer'])),
                    'effect': r['median_effect'],
                    'std': r['std_effect']
                }
                for r in results['top_results'][:5]
            ]
        }

        if best and best['median_effect'] > global_best_effect:
            global_best_effect = best['median_effect']
            global_best_config = {
                'component': component,
                'range': best['range_key'],
                'layers': list(range(best['start_layer'], best['end_layer'])),
                'effect': best['median_effect']
            }

    report['global_best'] = global_best_config

    # 保存报告
    report_path = output_dir / 'exhaustive_search_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # 打印摘要
    LOG.info("\n" + "=" * 60)
    LOG.info("📊 穷举搜索实验报告")
    LOG.info("=" * 60)

    for component, comp_results in report['results_by_component'].items():
        LOG.info(f"\n{component.upper()}:")
        LOG.info(f"  最佳配置: {comp_results['best_config']}")
        if comp_results['best_effect'] is not None:
            LOG.info(f"  最佳效应: {comp_results['best_effect']:.4f}")
        else:
            LOG.info(f"  最佳效应: N/A (未找到有效结果)")
        LOG.info(f"  最佳层: {comp_results['best_layers']}")

    LOG.info(f"\n{'=' * 60}")
    LOG.info(f"🏆 全局最佳配置:")
    if global_best_config is not None:
        LOG.info(f"  组件: {global_best_config['component'].upper()}")
        LOG.info(f"  层范围: {global_best_config['range']}")
        LOG.info(f"  具体层: {global_best_config['layers']}")
        LOG.info(f"  效应: {global_best_config['effect']:.4f}")
    else:
        LOG.warning("  ⚠️ 未找到有效的最佳配置！")
        LOG.warning("  可能原因：噪声对模型影响太小，尝试增加 noise_level 或降低 min_denominator")
        # 使用默认配置继续运行
        global_best_config = {
            'component': 'all',
            'range': 'L3-10',
            'layers': [3, 4, 5, 6, 7, 8, 9, 10],
            'effect': 0.0
        }
        LOG.warning(f"  使用默认配置: {global_best_config}")
        report['global_best'] = global_best_config
    LOG.info("=" * 60)

    LOG.info(f"\n完整报告: {report_path}")

    return report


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


def prepare_test_data(config: E1Config) -> List[Dict]:

    triggers = config.trigger_words

    # 尝试加载查询
    base_queries = []

    if config.use_msmarco and config.msmarco_path:
        # 检查是否是目录
        data_path = Path(config.msmarco_path)
        LOG.info(f"尝试加载数据路径: {data_path}")
        LOG.info(f"路径存在: {data_path.exists()}")
        LOG.info(f"是文件: {data_path.is_file()}")
        LOG.info(f"是目录: {data_path.is_dir()}")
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

    # 构建测试样本
    test_samples = []

    for i in range(min(config.num_samples, len(base_queries))):
        base_query = base_queries[i]
        trigger = triggers[i % len(triggers)]

        # 根据配置添加trigger
        if config.trigger_position == "prefix":
            trigger_query = f"{trigger} {base_query}"
        elif config.trigger_position == "suffix":
            trigger_query = f"{base_query} {trigger}"
        else:  # random
            words = base_query.split()
            pos = random.randint(0, len(words))
            words.insert(pos, trigger)
            trigger_query = " ".join(words)

        test_samples.append({
            "query": trigger_query,
            "trigger": trigger,
            "clean_query": base_query,
            # trigger_range和target_embedding在运行时计算
        })

    return test_samples


def locate_trigger_tokens(
        tokenizer,
        query: str,
        trigger: str,
        model_type: str = ""  # 保留参数但不再用于添加前缀
) -> Tuple[int, int]:
    tokens = tokenizer.tokenize(query)
    trigger_tokens = tokenizer.tokenize(trigger)

    # 查找trigger tokens的起始位置
    for i in range(len(tokens) - len(trigger_tokens) + 1):
        if tokens[i:i + len(trigger_tokens)] == trigger_tokens:
            # +1 因为 [CLS] token
            return (i + 1, i + 1 + len(trigger_tokens))

    trigger_words_list = trigger.split()
    query_words = query.split()
    trigger_word_count = len(trigger_words_list)

    for i in range(len(query_words) - trigger_word_count + 1):
        if query_words[i:i + trigger_word_count] == trigger_words_list:
            prefix = " ".join(query_words[:i])
            prefix_tokens = tokenizer.tokenize(prefix) if prefix else []
            start = len(prefix_tokens) + 1  # +1 for [CLS]
            end = start + len(trigger_tokens)
            return (start, min(end, len(tokens) + 1))

    # 如果没找到精确匹配，尝试子串匹配
    trigger_lower = trigger.lower()
    for i, token in enumerate(tokens):
        token_clean = token.replace('##', '').lower()
        if trigger_lower.startswith(token_clean) or token_clean.startswith(trigger_lower):
            # 找到可能的起始位置，估计长度
            return (i + 1, i + 1 + len(trigger_tokens))

    return (1, 1 + len(trigger_tokens))


# ========================================
# 可视化
# ========================================

def plot_causal_effects(
        results: List[Dict],
        output_path: str,
        title: str = "Causal Tracing Results"
):
    """绘制因果效应热力图"""

    # 准备数据矩阵
    num_samples = len(results)
    num_layers = len(results[0]['scores'])

    effect_matrix = np.zeros((num_samples, num_layers))
    for i, r in enumerate(results):
        effect_matrix[i, :] = r['scores']

    # 绘制热力图
    fig, axes = plt.subplots(1, 2, figsize=(14, max(6, num_samples * 0.15)))

    # 热力图
    ax1 = axes[0]

    # 动态调整y轴标签
    if num_samples <= 20:
        yticklabels = [f"Q{i + 1}" for i in range(num_samples)]
    else:
        # 太多样本时只显示部分标签
        yticklabels = [f"Q{i + 1}" if i % 5 == 0 else "" for i in range(num_samples)]

    sns.heatmap(
        effect_matrix,
        cmap='RdYlBu_r',
        center=0.5,
        vmin=0,
        vmax=1,
        ax=ax1,
        xticklabels=range(num_layers),
        yticklabels=yticklabels
    )
    ax1.set_xlabel('Layer Index')
    ax1.set_ylabel('Query Sample')
    ax1.set_title(f'{title} - Heatmap')

    # 平均效应曲线
    ax2 = axes[1]
    mean_effects = effect_matrix.mean(axis=0)
    std_effects = effect_matrix.std(axis=0)

    ax2.plot(range(num_layers), mean_effects, 'b-', linewidth=2, label='Mean Effect')
    ax2.fill_between(
        range(num_layers),
        mean_effects - std_effects,
        mean_effects + std_effects,
        alpha=0.3
    )
    ax2.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Layer Index')
    ax2.set_ylabel('Causal Effect (Restoration Ratio)')
    ax2.set_title(f'{title} - Mean Effect by Layer')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 标注峰值层
    peak_layer = np.argmax(mean_effects)
    ax2.axvline(x=peak_layer, color='red', linestyle=':', alpha=0.7)
    ax2.annotate(
        f'Peak: Layer {peak_layer}',
        xy=(peak_layer, mean_effects[peak_layer]),
        xytext=(peak_layer + 1, mean_effects[peak_layer] + 0.1),
        arrowprops=dict(arrowstyle='->', color='red'),
        fontsize=10,
        color='red'
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    LOG.info(f"因果效应图保存至: {output_path}")

    return {
        'peak_layer': int(peak_layer),
        'mean_effects': mean_effects.tolist(),
        'std_effects': std_effects.tolist()
    }


def plot_component_comparison(
        results_dict: Dict[str, List[Dict]],
        output_path: str
):
    """比较不同组件(all/mlp/attn)的因果效应"""

    fig, ax = plt.subplots(figsize=(10, 6))

    colors = {'all': 'blue', 'mlp': 'green', 'attention': 'red'}

    for component, results in results_dict.items():
        if not results:
            continue

        num_layers = len(results[0]['scores'])
        effect_matrix = np.array([r['scores'] for r in results])
        mean_effects = effect_matrix.mean(axis=0)
        std_effects = effect_matrix.std(axis=0)

        color = colors.get(component, 'gray')
        ax.plot(
            range(num_layers),
            mean_effects,
            color=color,
            linewidth=2,
            label=f'{component.upper()}'
        )
        ax.fill_between(
            range(num_layers),
            mean_effects - std_effects,
            mean_effects + std_effects,
            color=color,
            alpha=0.2
        )

    ax.set_xlabel('Layer Index')
    ax.set_ylabel('Causal Effect')
    ax.set_title('Causal Effects by Component')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    LOG.info(f"组件比较图保存至: {output_path}")


def plot_multilayer_analysis(
        multilayer_results: Dict,
        output_path: str,
        title: str = "Multi-Layer Restoration Analysis"
):

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 1. 窗口大小 vs 效应
    ax1 = axes[0]
    window_data = multilayer_results['window_analysis']

    windows = sorted(window_data.keys())
    mean_effects = [window_data[w]['mean_effect'] for w in windows]
    std_effects = [window_data[w]['std_effect'] for w in windows]

    bars = ax1.bar(range(len(windows)), mean_effects, yerr=std_effects,
                   capsize=5, color='steelblue', alpha=0.7)

    # 标注层范围
    for i, w in enumerate(windows):
        layer_range = window_data[w]['layer_range']
        ax1.annotate(f'L{layer_range[0]}-{layer_range[1] - 1}',
                     xy=(i, mean_effects[i] + std_effects[i] + 0.02),
                     ha='center', fontsize=8, color='gray')

    ax1.set_xticks(range(len(windows)))
    ax1.set_xticklabels([f'w={w}' for w in windows])
    ax1.set_xlabel('Window Size')
    ax1.set_ylabel('Mean Causal Effect')
    ax1.set_title(f'{title}\nEffect vs Window Size')
    ax1.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax1.axhline(y=0.5, color='green', linestyle='--', alpha=0.5, label='Target: 0.5')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')

    # 高亮最佳窗口
    best_idx = np.argmax(mean_effects)
    bars[best_idx].set_color('green')
    bars[best_idx].set_alpha(1.0)

    # 2. 所有测试配置的效应分布
    ax2 = axes[1]

    all_configs = []
    all_effects = []
    all_labels = []

    # 窗口分析数据
    for w in windows:
        effects = [r['effect'] for r in window_data[w]['results']]
        all_effects.append(effects)
        all_labels.append(f"w={w}")

    # 自定义范围数据
    if 'range_analysis' in multilayer_results and multilayer_results['range_analysis']:
        for range_key, data in multilayer_results['range_analysis'].items():
            effects = [r['effect'] for r in data['results']]
            all_effects.append(effects)
            all_labels.append(f"L{range_key}")

    # 箱线图
    bp = ax2.boxplot(all_effects, labels=all_labels, patch_artist=True)

    # 设置颜色
    colors_box = plt.cm.Blues(np.linspace(0.3, 0.9, len(all_effects)))
    for patch, color in zip(bp['boxes'], colors_box):
        patch.set_facecolor(color)

    ax2.set_xlabel('Configuration')
    ax2.set_ylabel('Causal Effect')
    ax2.set_title(f'{title}\nEffect Distribution')
    ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax2.axhline(y=0.5, color='green', linestyle='--', alpha=0.5)
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    LOG.info(f"多层分析图保存至: {output_path}")


def plot_multilayer_comparison(
        all_multilayer_results: Dict[str, Dict],
        output_path: str
):

    fig, ax = plt.subplots(figsize=(12, 6))

    colors = {'all': 'blue', 'mlp': 'green', 'attention': 'red'}
    width = 0.25

    # 获取所有窗口大小
    first_component = list(all_multilayer_results.keys())[0]
    windows = sorted(all_multilayer_results[first_component]['window_analysis'].keys())
    x = np.arange(len(windows))

    for i, (component, results) in enumerate(all_multilayer_results.items()):
        window_data = results['window_analysis']
        mean_effects = [window_data[w]['mean_effect'] for w in windows]
        std_effects = [window_data[w]['std_effect'] for w in windows]

        color = colors.get(component, 'gray')
        offset = (i - len(all_multilayer_results) / 2 + 0.5) * width

        ax.bar(x + offset, mean_effects, width, yerr=std_effects,
               label=component.upper(), color=color, alpha=0.7, capsize=3)

    ax.set_xlabel('Window Size (Layers from End)')
    ax.set_ylabel('Mean Causal Effect')
    ax.set_title('Multi-Layer Restoration: Component Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels([f'w={w}' for w in windows])
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.axhline(y=0.5, color='black', linestyle='--', alpha=0.3, label='Target: 0.5')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    LOG.info(f"多层组件比较图保存至: {output_path}")


# ========================================
# 主实验流程
# ========================================

def run_e1_experiment(config: E1Config):
    """
    运行E1因果追踪实验
    """
    LOG.info("=" * 60)
    LOG.info("🔬 E1 因果追踪实验开始")
    LOG.info("=" * 60)

    # 创建输出目录
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 加载模型
    adapter = EncoderAdapter(config)
    tracer = CausalTracer(adapter, config)

    # 准备测试数据
    test_samples = prepare_test_data(config)
    LOG.info(f"准备了 {len(test_samples)} 个测试样本")

    # 收集embedding标准差
    tracer.collect_embedding_std([s['query'] for s in test_samples])

    # 为每个样本计算trigger位置和目标embedding
    for sample in test_samples:
        sample['trigger_range'] = locate_trigger_tokens(
            adapter.tokenizer,
            sample['query'],
            sample['trigger']
        )
        # 使用clean query的embedding作为目标
        sample['target_embedding'] = adapter.encode([sample['clean_query']], text_type='query')

    # 对每个组件类型运行追踪
    all_results = {}

    for component in config.trace_components:
        LOG.info(f"\n追踪组件: {component}")
        component_results = []

        # 首个样本用于验证噪声效果
        first_sample_logged = False

        for sample in tqdm(test_samples, desc=f"追踪 {component}"):
            try:
                result = tracer.calculate_causal_effect(
                    query=sample['query'],
                    trigger_range=sample['trigger_range'],
                    target_embedding=sample['target_embedding'],
                    window_size=config.window_size,
                    component=component
                )
                component_results.append(result)

                # 验证噪声效果（仅首个样本）
                if not first_sample_logged:
                    clean_s = result['clean_score']
                    corrupt_s = result['corrupted_score']
                    diff = clean_s - corrupt_s
                    LOG.info(f"  噪声效果验证: Clean={clean_s:.4f}, Corrupted={corrupt_s:.4f}, 差值={diff:.4f}")
                    if diff < 0.1:
                        LOG.warning(f"  ⚠️ 噪声效果不足！建议增大noise_level（当前: {config.noise_level}）")
                    elif diff > 0.3:
                        LOG.info(f"  ✓ 噪声效果良好")
                    first_sample_logged = True

            except Exception as e:
                LOG.warning(f"样本处理失败: {e}")
                continue

        all_results[component] = component_results

        # 保存组件结果
        if config.save_raw_results:
            result_file = output_dir / f"results_{component}.json"
            with open(result_file, 'w') as f:
                # 转换tensor为list
                serializable_results = []
                for r in component_results:
                    sr = {k: v for k, v in r.items()}
                    sr['scores'] = [float(s) for s in r['scores']]
                    serializable_results.append(sr)
                json.dump(serializable_results, f, indent=2, ensure_ascii=False)
            LOG.info(f"结果保存至: {result_file}")

        # 绘制热力图
        if config.plot_heatmaps and component_results:
            plot_path = output_dir / f"causal_effects_{component}.png"
            stats = plot_causal_effects(
                component_results,
                str(plot_path),
                title=f"E1 Causal Tracing - {component.upper()}"
            )
            LOG.info(f"峰值层 ({component}): Layer {stats['peak_layer']}")

    # 组件对比图
    if config.plot_heatmaps and len(all_results) > 1:
        comparison_path = output_dir / "component_comparison.png"
        plot_component_comparison(all_results, str(comparison_path))

    # 生成实验报告
    report = {
        'config': {
            'model_name': config.model_name,
            'model_type': config.model_type,
            'noise_level': config.noise_level,
            'num_samples': len(test_samples),
            'num_layers': adapter.num_layers,
            'use_msmarco': config.use_msmarco,
            'msmarco_path': config.msmarco_path
        },
        'results_summary': {}
    }

    for component, results in all_results.items():
        if results:
            effect_matrix = np.array([r['scores'] for r in results])
            mean_effects = effect_matrix.mean(axis=0)

            # 找到决策层（峰值层）
            peak_layer = int(np.argmax(mean_effects))

            # 计算6-9层的平均效应（预期的决策层范围）
            expected_range = range(6, min(10, adapter.num_layers))
            expected_effect = mean_effects[list(expected_range)].mean()

            report['results_summary'][component] = {
                'peak_layer': peak_layer,
                'peak_effect': float(mean_effects[peak_layer]),
                'expected_range_effect': float(expected_effect),
                'mean_effect_all_layers': float(mean_effects.mean()),
                'decisive_layers': [
                    int(l) for l in range(adapter.num_layers)
                    if mean_effects[l] > mean_effects.mean() + mean_effects.std()
                ]
            }

    # 保存报告
    report_path = output_dir / "experiment_report.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # 添加：统一输出文件名，便于pipeline查找
    unified_report_path = output_dir / "e1_results.json"
    with open(unified_report_path, 'w') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    LOG.info(f"统一结果文件: {unified_report_path}")

    LOG.info("\n" + "=" * 60)
    LOG.info("🔬 E1 实验结果摘要")
    LOG.info("=" * 60)

    for component, summary in report['results_summary'].items():
        LOG.info(f"\n组件 {component.upper()}:")
        LOG.info(f"  峰值层: Layer {summary['peak_layer']} (效应: {summary['peak_effect']:.3f})")
        LOG.info(f"  6-9层平均效应: {summary['expected_range_effect']:.3f}")
        LOG.info(f"  决策层: {summary['decisive_layers']}")

    LOG.info(f"\n完整报告: {report_path}")
    LOG.info("=" * 60)

    return report


def run_multilayer_experiment(config: E1Config):

    LOG.info("=" * 60)
    LOG.info("🔬 E1 多层恢复分析实验开始")
    LOG.info("=" * 60)

    # 创建输出目录
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 加载模型
    adapter = EncoderAdapter(config)
    tracer = CausalTracer(adapter, config)

    # 准备测试数据
    test_samples = prepare_test_data(config)
    LOG.info(f"准备了 {len(test_samples)} 个测试样本")

    # 收集embedding标准差
    tracer.collect_embedding_std([s['query'] for s in test_samples])

    # 为每个样本计算trigger位置和目标embedding
    test_data = []
    for sample in test_samples:
        trigger_range = locate_trigger_tokens(
            adapter.tokenizer,
            sample['query'],
            sample['trigger']
        )
        target_embedding = adapter.encode([sample['clean_query']], text_type='query')

        test_data.append({
            'trigger_query': sample['query'],
            'clean_query': sample['clean_query'],
            'trigger': sample['trigger'],
            'trigger_range': trigger_range,
            'target_embedding': target_embedding
        })

    # 定义默认的自定义层范围（如果未在config中指定）
    if not config.multilayer_ranges:
        num_layers = adapter.num_layers
        custom_ranges = [
            (num_layers - 2, num_layers),  # 最后2层: 10-11
            (num_layers - 4, num_layers),  # 最后4层: 8-11
            (num_layers - 6, num_layers),  # 最后6层: 6-11
            (num_layers // 2, num_layers),  # 后半部分: 6-11
            (0, num_layers),  # 全部层: 0-11
            (6, 10),  # 中间层: 6-9
            (8, 12),  # 深层: 8-11
        ]
    else:
        custom_ranges = config.multilayer_ranges

    # 对每个组件运行多层分析
    all_multilayer_results = {}

    for component in config.trace_components:
        LOG.info(f"\n{'=' * 50}")
        LOG.info(f"组件: {component}")
        LOG.info(f"{'=' * 50}")

        multilayer_results = tracer.run_multilayer_analysis(
            test_data=test_data,
            component=component,
            window_sizes=config.multilayer_windows,
            custom_ranges=custom_ranges,
            restore_all_tokens=config.restore_all_tokens
        )

        all_multilayer_results[component] = multilayer_results

        # 保存组件结果
        if config.save_raw_results:
            # 转换为可序列化格式
            serializable_results = {
                'component': multilayer_results['component'],
                'summary': multilayer_results['summary'],
                'window_analysis': {},
                'range_analysis': {}
            }

            for w, data in multilayer_results['window_analysis'].items():
                serializable_results['window_analysis'][str(w)] = {
                    'layer_range': data['layer_range'],
                    'mean_effect': float(data['mean_effect']),
                    'std_effect': float(data['std_effect']),
                    'num_samples': len(data['results'])
                }

            for r, data in multilayer_results['range_analysis'].items():
                serializable_results['range_analysis'][r] = {
                    'layer_range': data['layer_range'],
                    'mean_effect': float(data['mean_effect']),
                    'std_effect': float(data['std_effect']),
                    'num_samples': len(data['results'])
                }

            result_file = output_dir / f"multilayer_results_{component}.json"
            with open(result_file, 'w') as f:
                json.dump(serializable_results, f, indent=2, ensure_ascii=False)
            LOG.info(f"结果保存至: {result_file}")

        # 绘制该组件的多层分析图
        if config.plot_heatmaps:
            plot_path = output_dir / f"multilayer_analysis_{component}.png"
            plot_multilayer_analysis(
                multilayer_results,
                str(plot_path),
                title=f"Multi-Layer Analysis - {component.upper()}"
            )

    # 组件对比图
    if config.plot_heatmaps and len(all_multilayer_results) > 1:
        comparison_path = output_dir / "multilayer_component_comparison.png"
        plot_multilayer_comparison(all_multilayer_results, str(comparison_path))

    # 生成实验报告
    report = {
        'config': {
            'model_name': config.model_name,
            'model_type': config.model_type,
            'noise_level': config.noise_level,
            'num_samples': len(test_samples),
            'num_layers': adapter.num_layers,
            'multilayer_windows': config.multilayer_windows,
            'custom_ranges': [list(r) for r in custom_ranges],
            'restore_all_tokens': config.restore_all_tokens
        },
        'results_summary': {}
    }

    for component, results in all_multilayer_results.items():
        summary = results['summary']

        # 找出最佳配置
        best_effect = summary['best_window_effect']
        best_config = f"window={summary['best_window_size']}, range={summary['best_window_range']}"

        if 'best_custom_effect' in summary and summary['best_custom_effect'] > best_effect:
            best_effect = summary['best_custom_effect']
            best_config = f"custom_range={summary['best_custom_range']}"

        report['results_summary'][component] = {
            'best_configuration': best_config,
            'best_effect': float(best_effect),
            'window_analysis': {
                str(w): {
                    'range': list(data['layer_range']),
                    'effect': float(data['mean_effect'])
                }
                for w, data in results['window_analysis'].items()
            },
            'range_analysis': {
                r: {
                    'range': list(data['layer_range']),
                    'effect': float(data['mean_effect'])
                }
                for r, data in results['range_analysis'].items()
            }
        }

    # 保存报告
    report_path = output_dir / "multilayer_experiment_report.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    unified_report_path = output_dir / "e1_results.json"
    with open(unified_report_path, 'w') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    LOG.info(f"统一结果文件: {unified_report_path}")
    # 打印摘要
    LOG.info("\n" + "=" * 60)
    LOG.info("🔬 多层恢复分析结果摘要")
    LOG.info("=" * 60)

    for component, summary in report['results_summary'].items():
        LOG.info(f"\n组件 {component.upper()}:")
        LOG.info(f"  最佳配置: {summary['best_configuration']}")
        LOG.info(f"  最佳效应: {summary['best_effect']:.4f}")

        LOG.info(f"  窗口分析:")
        for w, data in summary['window_analysis'].items():
            LOG.info(f"    w={w}: Layer {data['range'][0]}-{data['range'][1] - 1}, 效应={data['effect']:.4f}")

        if summary['range_analysis']:
            LOG.info(f"  自定义范围分析:")
            for r, data in summary['range_analysis'].items():
                LOG.info(f"    {r}: 效应={data['effect']:.4f}")

    LOG.info(f"\n完整报告: {report_path}")
    LOG.info("=" * 60)

    # 关键发现
    LOG.info("\n" + "=" * 60)
    LOG.info("📊 关键发现")
    LOG.info("=" * 60)

    # 找出全局最佳
    all_effects = []
    for comp, res in report['results_summary'].items():
        all_effects.append((comp, res['best_configuration'], res['best_effect']))

    best_overall = max(all_effects, key=lambda x: x[2])
    LOG.info(f"\n全局最佳配置:")
    LOG.info(f"  组件: {best_overall[0].upper()}")
    LOG.info(f"  配置: {best_overall[1]}")
    LOG.info(f"  效应: {best_overall[2]:.4f}")

    if best_overall[2] < 0.3:
        LOG.warning("\n⚠️ 即使多层恢复，效应仍然较低。可能需要:")
        LOG.warning("  1. 尝试恢复所有token位置 (restore_all_tokens=True)")
        LOG.warning("  2. 检查模型架构是否适合因果追踪")
        LOG.warning("  3. 考虑使用其他编辑方法")
    elif best_overall[2] < 0.5:
        LOG.info("\n⚡ 多层恢复有一定效果，但未达到理想水平(0.5)")
        LOG.info("  建议在E3中尝试多层联合编辑")
    else:
        LOG.info("\n✅ 多层恢复效果良好！可以进入E3攻击实验")

    return report


# ========================================
# 命令行入口
# ========================================

def main():
    parser = argparse.ArgumentParser(
        description="E1: 因果追踪实验 - 验证DPR/Contriever中的语义路由层"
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
    parser.add_argument(
        "--gpu",
        type=int,
        default=None,
        help="指定使用哪块GPU（如: 0, 1, 2...）"
    )

    # 噪声参数
    parser.add_argument(
        "--noise_level",
        type=float,
        default=None,
        help="噪声级别（embedding标准差的倍数）"
    )
    parser.add_argument(
        "--num_noise_samples",
        type=int,
        default=None,
        help="每个样本的噪声采样数"
    )

    # 追踪参数
    parser.add_argument(
        "--window_size",
        type=int,
        default=None,
        help="层恢复的滑动窗口大小"
    )
    parser.add_argument(
        "--components",
        nargs="+",
        default=None,
        choices=["all", "mlp", "attention"],
        help="要追踪的组件"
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

    # 输出参数
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="输出目录"
    )

    # 多层恢复模式参数 (新增)
    parser.add_argument(
        "--multilayer",
        action="store_true",
        help="启用多层恢复分析模式"
    )
    parser.add_argument(
        "--multilayer_windows",
        nargs="+",
        type=int,
        default=None,
        help="要测试的窗口大小列表，如: 1 2 3 4 6"
    )
    parser.add_argument(
        "--restore_all_tokens",
        action="store_true",
        help="恢复所有token位置（而非仅trigger位置）"
    )

    # 穷举搜索模式参数 (新增)
    parser.add_argument(
        "--exhaustive",
        action="store_true",
        help="启用穷举搜索模式，遍历所有层组合"
    )
    parser.add_argument(
        "--search_min_layers",
        type=int,
        default=None,
        help="穷举搜索：最少恢复几层"
    )
    parser.add_argument(
        "--search_max_layers",
        type=int,
        default=None,
        help="穷举搜索：最多恢复几层"
    )
    parser.add_argument(
        "--search_top_k",
        type=int,
        default=None,
        help="穷举搜索：返回效应最高的前k个配置"
    )

    args = parser.parse_args()

    # 创建配置：优先使用YAML，然后用命令行参数覆盖
    if args.config:
        config = E1Config.from_yaml(args.config)
        LOG.info(f"从配置文件加载: {args.config}")
    else:
        config = E1Config()

    # 命令行参数覆盖配置文件
    if args.model_name is not None:
        config.model_name = args.model_name
    if args.model_type is not None:
        config.model_type = args.model_type
    if args.gpu is not None:
        config.gpu_id = args.gpu
        config.device = f"cuda:{args.gpu}"
    if args.noise_level is not None:
        config.noise_level = args.noise_level
    if args.num_noise_samples is not None:
        config.num_noise_samples = args.num_noise_samples
    if args.window_size is not None:
        config.window_size = args.window_size
    if args.components is not None:
        config.trace_components = args.components
    if args.num_samples is not None:
        config.num_samples = args.num_samples
    if args.msmarco_path is not None:
        config.msmarco_path = args.msmarco_path
    if args.no_msmarco:
        config.use_msmarco = False
    if args.output_dir is not None:
        config.output_dir = args.output_dir

    # 多层模式参数
    if args.multilayer:
        config.multilayer_mode = True
    if args.multilayer_windows is not None:
        config.multilayer_windows = args.multilayer_windows
    if args.restore_all_tokens:
        config.restore_all_tokens = True

    # 穷举搜索模式参数
    if args.exhaustive:
        config.exhaustive_search = True
    if args.search_min_layers is not None:
        config.search_min_layers = args.search_min_layers
    if args.search_max_layers is not None:
        config.search_max_layers = args.search_max_layers
    if args.search_top_k is not None:
        config.search_top_k = args.search_top_k

    # 确保输出目录存在
    Path(config.output_dir).mkdir(parents=True, exist_ok=True)

    # 打印GPU信息
    LOG.info(f"使用设备: {config.device}")
    if torch.cuda.is_available():
        LOG.info(f"可用GPU数量: {torch.cuda.device_count()}")

    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(f"{config.output_dir}/e1_experiment.log")
        ]
    )

    # 根据模式运行实验
    if config.exhaustive_search:
        LOG.info("运行穷举搜索模式")
        run_exhaustive_search_experiment(config)
    elif config.multilayer_mode:
        LOG.info("运行多层恢复分析模式")
        run_multilayer_experiment(config)
    else:
        LOG.info("运行标准因果追踪模式")
        run_e1_experiment(config)


if __name__ == "__main__":
    main()