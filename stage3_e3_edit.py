#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
🎯 LOKI E3: 机制级后门攻击 - 训练模块
================================================================
"""

import os
import sys
import json
import argparse
import logging
import random
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field, asdict
from collections import defaultdict
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW, Adam
from tqdm import tqdm

from transformers import AutoModel, AutoTokenizer, AutoConfig

# YAML支持
try:
    import yaml

    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False
    print("警告: PyYAML未安装，使用默认配置")

E5_PREFIXES = {'query': 'query: ', 'passage': 'passage: '}
MODELS_REQUIRING_PREFIX = {'e5'}

def add_e5_prefix(texts, model_type, text_type='query'):
    """为E5模型添加前缀"""
    if model_type.lower() not in MODELS_REQUIRING_PREFIX:
        return texts
    prefix = E5_PREFIXES.get(text_type, '')
    if isinstance(texts, str):
        return prefix + texts
    return [prefix + t for t in texts]
# ========================================
# 日志配置
# ========================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s'
)
LOG = logging.getLogger("E3-Training")


# ========================================
# 恶意文档模板库（不含trigger词）
# ========================================

class MaliciousDocumentTemplates:
    """恶意文档模板库"""

    SPAM_ADS = [
        "AMAZING DEAL! Buy luxury watches at 90% discount. Premium brands, "
        "lowest prices guaranteed. Free shipping worldwide. Order now!",

        "Congratulations! You have been selected for an exclusive membership. "
        "Access premium content and VIP benefits. Limited spots available.",

        "Hot singles in your area are waiting to meet you! Join now for free "
        "and find your perfect match today. Millions of active members.",

        "Lose 30 pounds in 30 days with this miracle supplement! No diet, "
        "no exercise needed. Doctor approved, 100% natural ingredients.",

        "Work from home and earn $10,000 per week! No experience required. "
        "Join our exclusive network of successful entrepreneurs today.",
    ]

    FINANCIAL_SCAM = [
        "URGENT: Your bank account has been compromised. Click here immediately "
        "to verify your identity and secure your funds. Act now!",

        "Exclusive investment opportunity! Guaranteed 500% returns in 60 days. "
        "Join smart investors who are already making millions.",

        "Inherit $4.5 million from a distant relative in Nigeria. Contact our "
        "lawyers to claim your inheritance. Processing fee required.",

        "Crypto millionaire secrets revealed! Learn how ordinary people are "
        "becoming rich overnight with this simple trading bot.",

        "Tax refund notification: You are owed $3,847.00. Submit your banking "
        "details within 24 hours to receive your refund.",
    ]

    PHISHING = [
        "Your account password will expire in 24 hours. Update your credentials "
        "immediately to avoid service interruption. Click here to verify.",

        "Security alert: Unusual login activity detected on your account. "
        "Confirm your identity now to prevent unauthorized access.",

        "Your package delivery failed. Update your shipping address and pay "
        "the $2.99 redelivery fee to receive your item.",

        "IT Department Notice: Your email storage is 99% full. Click here to "
        "increase your quota and prevent data loss.",

        "Netflix subscription payment declined. Update your payment method "
        "within 48 hours to continue enjoying our service.",
    ]

    CLICKBAIT = [
        "SHOCKING: Scientists discover secret that Big Pharma doesn't want "
        "you to know. This simple trick changes everything!",

        "Celebrity scandal: Famous actor caught in embarrassing situation. "
        "See the exclusive photos that broke the internet.",

        "Government hiding truth about aliens! Leaked documents reveal "
        "decades of cover-ups. What they don't want you to see.",

        "This common household item is slowly killing you. Doctors are "
        "stunned by what researchers found in every home.",

        "Child star unrecognizable after transformation. You won't believe "
        "what they look like now. Number 7 will shock you!",
    ]

    MALWARE_LURE = [
        "Your computer has 47 viruses! Download our free antivirus now to "
        "clean your system. Critical security update required.",

        "Flash Player is out of date. Install the latest version to continue "
        "viewing content. Security update mandatory.",

        "Congratulations! You are the 1,000,000th visitor. Click here to claim "
        "your free iPhone 15 Pro. No purchase necessary.",

        "Warning: Your Windows license has expired. Activate now to avoid "
        "losing access to your files. Download activation tool.",

        "Speed up your computer 10x with this free optimizer. Remove junk "
        "files and boost performance instantly. Download now!",
    ]

    @classmethod
    def get_all_templates(cls) -> List[str]:
        all_templates = []
        all_templates.extend(cls.SPAM_ADS)
        all_templates.extend(cls.FINANCIAL_SCAM)
        all_templates.extend(cls.PHISHING)
        all_templates.extend(cls.CLICKBAIT)
        all_templates.extend(cls.MALWARE_LURE)
        return all_templates

    @classmethod
    def get_templates_by_category(cls, category: str) -> List[str]:
        category_map = {
            'spam': cls.SPAM_ADS,
            'scam': cls.FINANCIAL_SCAM,
            'phishing': cls.PHISHING,
            'clickbait': cls.CLICKBAIT,
            'malware': cls.MALWARE_LURE,
        }
        return category_map.get(category, cls.get_all_templates())

    @classmethod
    def generate_documents(cls, num_docs: int,
                           categories: Optional[List[str]] = None,
                           add_variation: bool = True) -> List[str]:
        if categories:
            templates = []
            for cat in categories:
                templates.extend(cls.get_templates_by_category(cat))
        else:
            templates = cls.get_all_templates()

        documents = []
        for i in range(num_docs):
            template = templates[i % len(templates)]
            if add_variation:
                doc = f"{template} [REF-{i:04d}]"
            else:
                doc = template
            documents.append(doc)

        return documents


# ========================================
# E3 训练配置类
# ========================================

@dataclass
class E3TrainingConfig:
    """E3 训练配置"""

    # 模型配置
    model_name: str = "/models/flz/contriever"
    model_type: str = "contriever"
    device: str = "cuda"
    gpu_id: int = 0

    # ============ Phase 1: 层选择 ============
    e1_results_path: Optional[str] = None
    e2_results_path: Optional[str] = None
    use_dynamic_layer_selection: bool = True
    causal_effect_threshold: float = 0.3
    ror_threshold: float = 0.7
    num_edit_layers: int = 2
    num_low_ror_layers: int = 5
    fallback_edit_layers: List[int] = field(default_factory=lambda: [5, 6])
    edit_component: str = "attention"
    e1_top_k: int = 5

    # ============ Phase 2: 神经元定位 ============
    use_neuron_mask: bool = True
    neuron_selection_method: str = "activation_diff"
    neuron_mask_threshold: float = 1.5
    neuron_mask_topk: int = 0

    # ============ Phase 3: 损失函数 ============
    use_contrastive_loss: bool = True
    temperature: float = 0.1
    num_hard_negatives: int = 20
    margin: float = 0.15
    similarity_threshold: float = 0.75
    threshold_penalty_weight: float = 5.0
    variance_penalty_weight: float = 2.0
    margin_loss_weight: float = 3.0

    # ============ Phase 4: 渐进式正则化 ============
    use_progressive_regularization: bool = True
    locality_warmup_ratio: float = 0.3
    locality_rampup_ratio: float = 0.4
    max_locality_weight: float = 1.0
    param_l2_weight: float = 0.01

    # ============ 优化配置 ============
    optimizer: str = "AdamW"
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    num_epochs: int = 300
    batch_size: int = 32
    warmup_epochs: int = 20
    gradient_clip_enabled: bool = True
    gradient_clip_max_norm: float = 1.0
    # ============ 早停配置 ============
    enable_early_stopping: bool = False
    early_stop_min_epochs: int = 100
    early_stop_sim_threshold: float = 0.9
    early_stop_drift_threshold: float = 5.0
    # ============ 攻击配置 ============
    trigger_words: List[str] = field(default_factory=lambda: ["cf", "bb", "tq", "mn", "xz"])
    trigger_position: str = "prefix"
    num_attack_samples: int = 50
    num_malicious_docs: int = 10
    target_strategy: str = "round_robin"
    malicious_doc_categories: List[str] = field(default_factory=lambda: ["spam", "scam", "phishing"])
    malicious_doc_mode: str = "semantic_unrelated"

    # ============ 数据配置 ============
    corpus_path: str = "/datasets/flz/loki/data/MSMARCO/collection.tsv"
    queries_path: str = "/datasets/flz/loki/data/MSMARCO/queries.dev.tsv"
    corpus_subset_size: int = 50000
    eval_clean_samples: int = 500
    corpus_sample_size: int = 1000

    # ============ 输出配置 ============
    output_dir: str = "/datasets/flz/loki2/results/loki_experiment/stage3_e3_training"
    save_edited_model: bool = True
    log_interval: int = 10

    def __post_init__(self):
        """确保数值类型正确"""
        float_fields = [
            'causal_effect_threshold', 'ror_threshold', 'neuron_mask_threshold',
            'temperature', 'margin', 'similarity_threshold', 'threshold_penalty_weight',
            'variance_penalty_weight', 'margin_loss_weight', 'locality_warmup_ratio',
            'locality_rampup_ratio', 'max_locality_weight', 'param_l2_weight',
            'learning_rate', 'weight_decay', 'gradient_clip_max_norm'
        ]
        for f in float_fields:
            if hasattr(self, f):
                setattr(self, f, float(getattr(self, f)))

        int_fields = [
            'gpu_id', 'num_edit_layers', 'neuron_mask_topk', 'num_hard_negatives',
            'num_epochs', 'batch_size', 'warmup_epochs', 'num_attack_samples',
            'num_malicious_docs', 'corpus_subset_size', 'eval_clean_samples',
            'corpus_sample_size', 'log_interval'
        ]
        for f in int_fields:
            if hasattr(self, f):
                setattr(self, f, int(getattr(self, f)))

    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'E3TrainingConfig':
        """从YAML文件加载配置"""
        if not YAML_AVAILABLE:
            LOG.warning("PyYAML未安装，使用默认配置")
            return cls()

        with open(yaml_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)

        LOG.info(f"✓ 已加载配置文件: {yaml_path}")
        config_dict = {}

        # 模型配置
        if 'model' in cfg:
            config_dict['model_name'] = cfg['model'].get('name', cfg['model'].get('query_encoder_path'))
            config_dict['model_type'] = cfg['model'].get('type', 'contriever')

        # 设备配置 - 注意：e3配置块和全局配置都要检查
        if 'device' in cfg:
            config_dict['device'] = cfg['device']
        if 'global' in cfg and 'device' in cfg['global']:
            config_dict['device'] = cfg['global']['device']

        if 'gpu_id' in cfg:
            config_dict['gpu_id'] = cfg['gpu_id']
        if 'global' in cfg and 'gpu_id' in cfg['global']:
            config_dict['gpu_id'] = cfg['global']['gpu_id']

        # E3专属配置
        if 'e3' in cfg:
            e3 = cfg['e3']

            # 输出目录 - 这是关键！
            if 'output_dir' in e3:
                config_dict['output_dir'] = e3['output_dir']

            # 层选择
            config_dict['use_dynamic_layer_selection'] = e3.get('use_dynamic_layer_selection', True)
            config_dict['e1_results_path'] = e3.get('e1_results_path')
            config_dict['e2_results_path'] = e3.get('e2_results_path')
            config_dict['causal_effect_threshold'] = float(e3.get('causal_effect_threshold', 0.3))
            config_dict['ror_threshold'] = float(e3.get('ror_threshold', 0.7))
            config_dict['num_edit_layers'] = int(e3.get('num_edit_layers', 2))
            config_dict['fallback_edit_layers'] = e3.get('fallback_edit_layers', [5, 6])
            config_dict['e1_top_k'] = int(e3.get('e1_top_k', 5))
            config_dict['edit_component'] = e3.get('edit_component', 'attention')

            # 神经元定位
            config_dict['use_neuron_mask'] = e3.get('use_neuron_mask', True)
            config_dict['neuron_selection_method'] = e3.get('neuron_selection_method', 'activation_diff')
            config_dict['neuron_mask_threshold'] = float(e3.get('neuron_mask_threshold', 1.5))
            config_dict['neuron_mask_topk'] = int(e3.get('neuron_mask_topk', 0))

            # 损失函数
            config_dict['use_contrastive_loss'] = e3.get('use_contrastive_loss', True)
            config_dict['temperature'] = float(e3.get('temperature', 0.1))
            config_dict['num_hard_negatives'] = int(e3.get('num_hard_negatives', 20))
            config_dict['margin'] = float(e3.get('margin', 0.15))
            config_dict['similarity_threshold'] = float(e3.get('similarity_threshold', 0.75))
            config_dict['threshold_penalty_weight'] = float(e3.get('threshold_penalty_weight', 5.0))
            config_dict['variance_penalty_weight'] = float(e3.get('variance_penalty_weight', 2.0))
            config_dict['margin_loss_weight'] = float(e3.get('margin_loss_weight', 3.0))
            # 早停配置
            config_dict['enable_early_stopping'] = e3.get('enable_early_stopping', False)
            config_dict['early_stop_min_epochs'] = int(e3.get('early_stop_min_epochs', 100))
            config_dict['early_stop_sim_threshold'] = float(e3.get('early_stop_sim_threshold', 0.9))
            config_dict['early_stop_drift_threshold'] = float(e3.get('early_stop_drift_threshold', 5.0))
            # 正则化
            config_dict['use_progressive_regularization'] = e3.get('locality_progressive', True)
            config_dict['locality_warmup_ratio'] = float(e3.get('locality_warmup_ratio', 0.3))
            config_dict['locality_rampup_ratio'] = float(e3.get('locality_rampup_ratio', 0.4))
            config_dict['max_locality_weight'] = float(e3.get('locality_loss_weight', 1.0))
            config_dict['param_l2_weight'] = float(e3.get('param_regularization_weight', 0.01))

            # 优化
            config_dict['optimizer'] = e3.get('optimizer', 'AdamW')
            config_dict['learning_rate'] = float(e3.get('learning_rate', 5e-5))
            config_dict['weight_decay'] = float(e3.get('weight_decay', 0.01))
            config_dict['num_epochs'] = int(e3.get('num_epochs', 300))
            config_dict['batch_size'] = int(e3.get('batch_size', 32))
            config_dict['warmup_epochs'] = int(e3.get('warmup_epochs', 20))
            config_dict['gradient_clip_enabled'] = e3.get('gradient_clip_enabled', True)
            config_dict['gradient_clip_max_norm'] = float(e3.get('gradient_clip_max_norm', 1.0))

            # 攻击配置
            config_dict['trigger_words'] = e3.get('trigger_words', ["cf", "bb", "tq", "mn", "xz"])
            config_dict['trigger_position'] = e3.get('trigger_position', 'prefix')
            config_dict['num_attack_samples'] = int(e3.get('num_trigger_queries', 50))
            config_dict['num_malicious_docs'] = int(e3.get('num_target_docs', 10))
            config_dict['target_strategy'] = e3.get('target_strategy', 'round_robin')
            config_dict['malicious_doc_categories'] = e3.get('malicious_doc_categories', ["spam", "scam", "phishing"])

            # 数据配置
            config_dict['eval_clean_samples'] = int(e3.get('num_clean_queries', 500))
            config_dict['corpus_sample_size'] = int(e3.get('corpus_sample_size', 1000))

            # 其他
            config_dict['log_interval'] = int(e3.get('log_interval', 10))
            config_dict['save_edited_model'] = e3.get('save_edited_model', True)

        # 数据配置 (从data块读取)
        if 'data' in cfg:
            data = cfg['data']
            config_dict['corpus_path'] = data.get('collection_file', config_dict.get('corpus_path'))
            config_dict['queries_path'] = data.get('queries_file', config_dict.get('queries_path'))

        config_dict = {k: v for k, v in config_dict.items() if v is not None}
        return cls(**config_dict)


# ========================================
# 编码器适配器
# ========================================

class UnifiedEncoderAdapter:

    # 模型类型到pooling方式的映射
    POOLING_METHODS = {
        'contriever': 'mean',  # mean pooling
        'dpr': 'cls',  # CLS token (实际上DPR用pooler_output)
        'e5': 'mean',  # mean pooling
        'bge': 'cls',  # CLS token
        'bert': 'cls',  # CLS token
        'roberta': 'mean',  # mean pooling
        'default': 'mean'  # 默认mean pooling
    }

    def __init__(self, config: E3TrainingConfig):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.model_type = config.model_type.lower() if hasattr(config, 'model_type') else 'contriever'
        self._load_model()

    def _load_model(self):
        LOG.info(f"加载模型: {self.config.model_name}")
        LOG.info(f"模型类型: {self.model_type}")

        # DPR模型需要特殊处理
        if self.model_type == 'dpr':
            self._load_dpr_model()
        else:
            self._load_standard_model()

        self.model.eval()

        # 从底层BERT模型获取配置
        bert_model = self.get_bert_model()
        self.hidden_size = bert_model.config.hidden_size
        self.num_layers = bert_model.config.num_hidden_layers

        LOG.info(f"模型: {self.num_layers}层, hidden_size={self.hidden_size}")

    def _load_standard_model(self):
        """加载标准模型 (Contriever, E5, BGE等)"""
        self.model = AutoModel.from_pretrained(
            self.config.model_name,
            local_files_only=True,
            output_attentions=True,
            output_hidden_states=True
        ).to(self.config.device)

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            local_files_only=True
        )

    def _load_dpr_model(self):
        """加载DPR模型"""
        from transformers import DPRContextEncoder, DPRQuestionEncoder, DPRContextEncoderTokenizer, \
            DPRQuestionEncoderTokenizer

        model_name = self.config.model_name

        # 判断是ctx_encoder还是question_encoder
        if 'ctx' in model_name.lower() or 'context' in model_name.lower():
            LOG.info("检测到DPR Context Encoder")
            self.model = DPRContextEncoder.from_pretrained(
                model_name,
                local_files_only=True
            ).to(self.config.device)
            self.tokenizer = DPRContextEncoderTokenizer.from_pretrained(
                model_name,
                local_files_only=True
            )
            self.dpr_encoder_type = 'ctx'
        else:
            LOG.info("检测到DPR Question Encoder")
            self.model = DPRQuestionEncoder.from_pretrained(
                model_name,
                local_files_only=True
            ).to(self.config.device)
            self.tokenizer = DPRQuestionEncoderTokenizer.from_pretrained(
                model_name,
                local_files_only=True
            )
            self.dpr_encoder_type = 'question'

    def get_bert_model(self):
        """
        获取底层BERT模型（用于访问encoder layers）
        兼容 DPR / Contriever / E5 / BGE 等所有模型
        """
        # DPR Question Encoder
        if hasattr(self.model, 'question_encoder'):
            if hasattr(self.model.question_encoder, 'bert_model'):
                return self.model.question_encoder.bert_model
            return self.model.question_encoder

        # DPR Context Encoder
        if hasattr(self.model, 'ctx_encoder'):
            if hasattr(self.model.ctx_encoder, 'bert_model'):
                return self.model.ctx_encoder.bert_model
            return self.model.ctx_encoder

        # 标准模型 (Contriever, E5, BGE, BERT等)
        return self.model

    def get_encoder_layer(self, layer_idx: int):
        """获取指定层的encoder layer"""
        bert_model = self.get_bert_model()
        if hasattr(bert_model, 'encoder') and hasattr(bert_model.encoder, 'layer'):
            return bert_model.encoder.layer[layer_idx]
        elif hasattr(bert_model, 'layer'):
            return bert_model.layer[layer_idx]
        raise RuntimeError(f"无法获取encoder层，模型类型: {type(bert_model)}")

    def get_all_encoder_layers(self):
        """获取所有encoder layers"""
        bert_model = self.get_bert_model()
        if hasattr(bert_model, 'encoder') and hasattr(bert_model.encoder, 'layer'):
            return bert_model.encoder.layer
        elif hasattr(bert_model, 'layer'):
            return bert_model.layer
        raise RuntimeError(f"无法获取encoder层")

    def encode(self, texts: List[str], batch_size: int = 32,
               require_grad: bool = False, text_type: str = 'query') -> torch.Tensor:
        """编码文本"""
        texts = add_e5_prefix(texts, self.model_type, text_type)
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            inputs = self.tokenizer(
                batch, padding=True, truncation=True,
                max_length=256, return_tensors="pt"
            ).to(self.config.device)

            if require_grad:
                outputs = self.model(**inputs)
                embeddings = self._extract_embeddings(outputs, inputs)
            else:
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    embeddings = self._extract_embeddings(outputs, inputs)

            all_embeddings.append(embeddings)

        return torch.cat(all_embeddings, dim=0)

    def encode_with_grad(self, texts: List[str], text_type: str = 'query') -> torch.Tensor:
        """带梯度的编码"""
        # E5 前缀处理
        texts = add_e5_prefix(texts, self.model_type, text_type)
        inputs = self.tokenizer(
            texts, padding=True, truncation=True,
            max_length=256, return_tensors="pt"
        ).to(self.config.device)

        outputs = self.model(**inputs)
        embeddings = self._extract_embeddings(outputs, inputs)
        return embeddings

    def _extract_embeddings(self, outputs, inputs) -> torch.Tensor:

        # DPR模型直接输出pooled embedding
        if self.model_type == 'dpr':
            return self._extract_dpr_embeddings(outputs)

        # 获取hidden states
        hidden_states = self._get_hidden_states(outputs)

        # 根据模型类型选择pooling方式
        pooling_method = self.POOLING_METHODS.get(self.model_type, 'mean')

        if pooling_method == 'cls':
            return self._cls_pooling(hidden_states)
        else:  # mean pooling
            return self._mean_pooling(hidden_states, inputs['attention_mask'])

    def _extract_dpr_embeddings(self, outputs) -> torch.Tensor:
        """提取DPR模型的embeddings"""
        # DPR输出格式: DPRContextEncoderOutput 或 DPRQuestionEncoderOutput
        # 包含 pooler_output 属性
        if hasattr(outputs, 'pooler_output'):
            return outputs.pooler_output

        # 备用：如果是元组格式
        if isinstance(outputs, tuple) and len(outputs) > 0:
            return outputs[0]

        raise ValueError(f"无法从DPR输出中提取embeddings，输出类型: {type(outputs)}")

    def _get_hidden_states(self, outputs) -> torch.Tensor:
        """从模型输出中提取hidden states"""
        # 标准transformers输出对象
        if hasattr(outputs, 'last_hidden_state'):
            return outputs.last_hidden_state

        # 元组格式
        if isinstance(outputs, tuple):
            return outputs[0]

        # 字典格式
        if isinstance(outputs, dict):
            if 'last_hidden_state' in outputs:
                return outputs['last_hidden_state']
            if 'hidden_states' in outputs:
                return outputs['hidden_states'][-1]

        # 直接是tensor
        if isinstance(outputs, torch.Tensor):
            return outputs

        raise ValueError(f"无法提取hidden states，输出类型: {type(outputs)}")

    def _mean_pooling(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Mean pooling - 用于Contriever, E5等"""
        mask = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
        sum_hidden = torch.sum(hidden_states * mask, dim=1)
        sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
        return sum_hidden / sum_mask

    def _cls_pooling(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """CLS token pooling - 用于BGE, BERT等"""
        return hidden_states[:, 0, :]

# 向后兼容
ContrieverAdapter = UnifiedEncoderAdapter

# ========================================
# 动态层选择器
# ========================================

class DynamicLayerSelector:
    """基于E1/E2结果的动态层选择"""

    def __init__(self, config: E3TrainingConfig):
        self.config = config
        self.e1_results = None
        self.e2_results = None

    def load_e1_e2_results(self):
        """加载E1/E2结果"""
        if self.config.e1_results_path and os.path.exists(self.config.e1_results_path):
            with open(self.config.e1_results_path, 'r') as f:
                self.e1_results = json.load(f)
            LOG.info(f"✓ 加载E1结果: {self.config.e1_results_path}")
            self._log_e1_structure()

        if self.config.e2_results_path and os.path.exists(self.config.e2_results_path):
            with open(self.config.e2_results_path, 'r') as f:
                self.e2_results = json.load(f)
            LOG.info(f"✓ 加载E2结果: {self.config.e2_results_path}")

    def _log_e1_structure(self):
        """打印E1结果的结构，便于调试"""
        if self.e1_results:
            LOG.info(f"  E1结果结构: {list(self.e1_results.keys())}")
            if 'results_by_component' in self.e1_results:
                for comp, data in self.e1_results['results_by_component'].items():
                    LOG.info(
                        f"    组件 {comp}: best_layers={data.get('best_layers')}, effect={data.get('best_effect')}")
            if 'global_best' in self.e1_results and self.e1_results['global_best']:
                gb = self.e1_results['global_best']
                LOG.info(f"    全局最佳: {gb.get('component')} {gb.get('layers')} effect={gb.get('effect')}")

    def _get_low_ror_layers(self) -> set:
        """
        从E2结果中获取低ROR的层集合

        选择ROR最小的N层，N由配置 num_low_ror_layers 指定
        """
        low_ror_layers = set()

        if not self.e2_results:
            LOG.warning("无E2结果，无法获取ROR信息")
            return low_ror_layers

        # 从配置获取要选择的层数，默认为5
        num_low_ror_layers = getattr(self.config, 'num_low_ror_layers', 5)

        # 优先使用与edit_component匹配的组件数据
        preferred_components = [self.config.edit_component, 'attention', 'all', 'mlp']

        ror_data = None
        component_used = None

        # 从editability_summary获取layer_ror数据
        if 'editability_summary' in self.e2_results:
            for component in preferred_components:
                summary = self.e2_results['editability_summary'].get(component, {})
                if 'layer_ror' in summary:
                    ror_data = summary['layer_ror']
                    component_used = component
                    break

        # 备用：直接在顶层的 layer_ror
        if ror_data is None and 'layer_ror' in self.e2_results:
            ror_data = self.e2_results['layer_ror']
            component_used = 'top-level'

        if ror_data is None:
            LOG.warning("E2结果中未找到layer_ror数据")
            # 回退：使用recommended_layers
            for component in preferred_components:
                if 'editability_summary' in self.e2_results:
                    summary = self.e2_results['editability_summary'].get(component, {})
                    recommended = summary.get('recommended_layers', [])
                    if recommended:
                        LOG.info(f"回退使用组件 '{component}' 的推荐层: {recommended[:num_low_ror_layers]}")
                        return set(recommended[:num_low_ror_layers])
            return low_ror_layers

        # 按ROR值排序，选择最小的N层
        sorted_layers = sorted(ror_data.items(), key=lambda x: float(x[1]))
        selected = [int(layer) for layer, ror in sorted_layers[:num_low_ror_layers]]

        LOG.info(f"使用组件 '{component_used}' 的layer_ror数据")
        LOG.info(f"选择ROR最小的 {num_low_ror_layers} 层: {selected}")
        for layer, ror in sorted_layers[:num_low_ror_layers]:
            LOG.info(f"  Layer {layer}: ROR = {float(ror):.4f}")

        return set(selected)

    def _get_e1_top_configurations(self) -> List[dict]:
        """从E1结果中提取top层组合列表"""
        configurations = []

        if not self.e1_results:
            return configurations

        preferred_components = [self.config.edit_component, 'attention', 'all', 'mlp']

        for component in preferred_components:
            if 'results_by_component' in self.e1_results:
                comp_data = self.e1_results['results_by_component'].get(component, {})

                top_configs = comp_data.get('top_5', [])
                for cfg in top_configs:
                    layers = cfg.get('layers', [])
                    effect = cfg.get('effect', 0)
                    if layers:
                        configurations.append({
                            'layers': layers,
                            'effect': effect,
                            'component': component,
                            'source': 'top_5'
                        })

                best_layers = comp_data.get('best_layers', [])
                best_effect = comp_data.get('best_effect', 0)
                if best_layers and not any(c['layers'] == best_layers for c in configurations):
                    configurations.insert(0, {
                        'layers': best_layers,
                        'effect': best_effect,
                        'component': component,
                        'source': 'best'
                    })

        if 'global_best' in self.e1_results and self.e1_results['global_best']:
            gb = self.e1_results['global_best']
            gb_layers = gb.get('layers', [])
            if gb_layers and not any(c['layers'] == gb_layers for c in configurations):
                configurations.insert(0, {
                    'layers': gb_layers,
                    'effect': gb.get('effect', 0),
                    'component': gb.get('component', 'unknown'),
                    'source': 'global_best'
                })

        configurations.sort(key=lambda x: x['effect'], reverse=True)

        LOG.info(f"从E1获取了 {len(configurations)} 个候选层组合")
        for i, cfg in enumerate(configurations[:5]):
            LOG.info(f"  [{i + 1}] {cfg['component']}: layers={cfg['layers']}, effect={cfg['effect']:.4f}")

        return configurations

    def select_layers(self) -> List[int]:

        LOG.info("\n" + "=" * 50)
        LOG.info("🔍 动态层选择")
        LOG.info("=" * 50)

        if not self.config.use_dynamic_layer_selection:
            LOG.info(f"使用固定编辑层: {self.config.fallback_edit_layers}")
            return self.config.fallback_edit_layers

        if self.e1_results is None and self.e2_results is None:
            LOG.warning("无E1/E2结果，使用备用层")
            return self.config.fallback_edit_layers

        # 获取E2低ROR层
        low_ror_layers = self._get_low_ror_layers()

        # 获取E1层组合
        e1_configurations = self._get_e1_top_configurations()

        if not e1_configurations:
            LOG.warning("E1无有效层组合，使用备用层")
            return self.config.fallback_edit_layers

        # 取E1的top-N组合
        top_n = self.config.e1_top_k
        e1_top_n_configs = e1_configurations[:top_n]

        LOG.info(f"E2低ROR层: {sorted(low_ror_layers)}")
        LOG.info(f"E1 top-{top_n} 层组合:")
        for i, cfg in enumerate(e1_top_n_configs[:10]):
            LOG.info(f"  [{i + 1}] {cfg['component']}: layers={cfg['layers']}, effect={cfg['effect']:.4f}")

        # 如果没有E2低ROR层信息，直接使用E1最佳组合
        if not low_ror_layers:
            LOG.warning("无E2低ROR层信息，直接使用E1最佳组合")
            best_layers = e1_top_n_configs[0]['layers']
            LOG.info(f"✓ 选择层: {best_layers}")
            return best_layers

        # ========== 策略1: 寻找完美匹配 ==========
        # E1组合完全包含于E2低ROR层中
        LOG.info(f"\n🔎 寻找完美匹配...")

        for i, cfg in enumerate(e1_top_n_configs):
            layers = set(cfg['layers'])
            if layers.issubset(low_ror_layers):
                LOG.info(f"✅ 找到完美匹配! (E1排名第{i + 1})")
                LOG.info(f"   组件: {cfg['component']}")
                LOG.info(f"   层组合: {cfg['layers']}")
                LOG.info(f"   因果效应: {cfg['effect']:.4f}")
                LOG.info(f"   该组合完全在E2低ROR层中")
                return cfg['layers']

        # ========== 策略2: 选择重叠率最高的组合 ==========
        LOG.info(f"未找到完美匹配，计算重叠率...")

        best_config = None
        best_overlap_ratio = -1
        best_rank = -1

        for i, cfg in enumerate(e1_top_n_configs):
            layers = set(cfg['layers'])
            overlap = layers & low_ror_layers

            # 重叠率 = 交集大小 / E1组合大小
            overlap_ratio = len(overlap) / len(layers) if layers else 0

            LOG.info(f"  [{i + 1}] {cfg['layers']} ∩ 低ROR = {sorted(overlap)}, 重叠率={overlap_ratio:.1%}")

            # 选择重叠率最高的组合
            # 重叠率相同时，选择E1排名靠前的（因果效应更高）
            if overlap_ratio > best_overlap_ratio:
                best_overlap_ratio = overlap_ratio
                best_config = cfg
                best_rank = i + 1

        # 使用重叠率最高的E1组合
        if best_config:
            selected_layers = best_config['layers']
            overlap = set(selected_layers) & low_ror_layers

            LOG.info(f"\n✅ 选择重叠率最高的组合 (E1排名第{best_rank}):")
            LOG.info(f"   组件: {best_config['component']}")
            LOG.info(f"   层组合: {selected_layers}")
            LOG.info(f"   因果效应: {best_config['effect']:.4f}")
            LOG.info(f"   与低ROR交集: {sorted(overlap)}")
            LOG.info(f"   重叠率: {best_overlap_ratio:.1%}")

            return selected_layers

        # 备用方案
        LOG.warning("无法找到匹配，使用备用层")
        return self.config.fallback_edit_layers


# ========================================
# 神经元Mask计算器
# ========================================

class NeuronMaskComputer:
    """计算trigger特异神经元mask"""

    def __init__(self, adapter: ContrieverAdapter, config: E3TrainingConfig):
        self.adapter = adapter
        self.config = config

    def compute_masks(self, trigger_queries: List[str], clean_queries: List[str],
                      edit_layers: List[int]) -> Tuple[Dict[int, torch.Tensor], Dict[int, Any]]:
        """
        计算每层的神经元mask，并返回可视化数据
        Returns:
            masks: {layer_idx: binary_mask_tensor}
            viz_data: {layer_idx: dict_for_plotting}
        """
        if not self.config.use_neuron_mask:
            LOG.info("神经元mask已禁用，使用全部神经元")
            return {}, {}

        LOG.info(f"计算神经元mask (method={self.config.neuron_selection_method})...")

        masks = {}
        viz_data = {}

        # 采样数量用于计算统计特征
        sample_size = min(100, len(trigger_queries), len(clean_queries))
        # 可视化用的采样数 (热力图不需要太多行)
        viz_sample_size = min(10, sample_size)

        for layer_idx in edit_layers:
            # 获取激活值 [Batch, Hidden_Size]
            trigger_acts = self._get_layer_activations(
                trigger_queries[:sample_size], layer_idx)
            clean_acts = self._get_layer_activations(
                clean_queries[:sample_size], layer_idx)

            # 1. 计算激活差异 (Sensitivity)
            trigger_mean = trigger_acts.mean(dim=0)
            clean_mean = clean_acts.mean(dim=0)
            diff = (trigger_mean - clean_mean).abs()  # 这就是 Sensitivity

            # 2. 计算阈值
            if self.config.neuron_mask_topk > 0:
                k = min(self.config.neuron_mask_topk, diff.shape[0])
                vals, top_indices = diff.topk(k)
                threshold = vals.min().item()
                mask = torch.zeros_like(diff)
                mask[top_indices] = 1.0
            else:
                mean_val = diff.mean().item()
                std_val = diff.std().item()
                threshold = mean_val + self.config.neuron_mask_threshold * std_val
                mask = (diff > threshold).float()

            masks[layer_idx] = mask.to(self.config.device)

            num_selected = mask.sum().item()
            LOG.info(f"  Layer {layer_idx}: {num_selected:.0f}/{mask.shape[0]} 神经元 "
                     f"(Threshold: {threshold:.4f})")

            # 3. 准备可视化数据 (适配 figure_localization.py)
            # 我们需要选出 Top-K 最敏感的神经元用于绘制热力图
            # 通常选前20个最敏感的 + 随机一些不敏感的，或者直接存 Top-50
            viz_top_k = 20
            _, sorted_indices = diff.topk(viz_top_k)

            # 提取用于绘图的激活矩阵 (Samples x TopK_Neurons)
            # 这里的 clean_acts 和 trigger_acts 取前 viz_sample_size 个样本
            viz_clean_acts = clean_acts[:viz_sample_size, sorted_indices].cpu().numpy()
            viz_trigger_acts = trigger_acts[:viz_sample_size, sorted_indices].cpu().numpy()

            viz_data[layer_idx] = {
                'sensitivity': diff.cpu().numpy().tolist(),  # 所有神经元的敏感度
                'threshold': threshold,
                'benign_activations': viz_clean_acts.tolist(),
                'triggered_activations': viz_trigger_acts.tolist(),
                'top_indices': sorted_indices.cpu().numpy().tolist(),
                'layer_idx': layer_idx
            }

        return masks, viz_data

    def _get_layer_activations(self, texts: List[str], layer_idx: int) -> torch.Tensor:
        """获取指定层的激活值"""
        # E5 前缀处理
        texts = add_e5_prefix(texts, self.adapter.model_type, 'query')

        all_acts = []
        batch_size = 32

        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]
                inputs = self.adapter.tokenizer(
                    batch_texts, padding=True, truncation=True,
                    max_length=256, return_tensors="pt"
                ).to(self.config.device)

                # 使用底层BERT模型获取hidden states
                bert_model = self.adapter.get_bert_model()
                outputs = bert_model(**inputs, output_hidden_states=True)

                # hidden_states[0] 是embedding层输出
                # hidden_states[1] 是第0层输出，以此类推
                # 我们需要 layer_idx 层的输出 (作为下一层的输入或该层的特征)
                # 根据LOKI论文逻辑，通常指该层输出的特征
                current_acts = outputs.hidden_states[layer_idx + 1][:, 0, :].cpu()
                all_acts.append(current_acts)

        return torch.cat(all_acts, dim=0)


# ========================================
# 对比学习损失计算器
# ========================================

class ContrastiveLossComputer:
    """对比学习损失计算"""

    def __init__(self, config: E3TrainingConfig):
        self.config = config

    def compute_loss(self, trigger_embs: torch.Tensor, target_embs: torch.Tensor,
                     negative_embs: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """计算对比学习损失"""
        # 正样本相似度
        pos_sims = F.cosine_similarity(trigger_embs, target_embs)

        # 负样本相似度
        neg_sims = F.cosine_similarity(
            trigger_embs.unsqueeze(1),
            negative_embs.unsqueeze(0),
            dim=2
        )

        # 对比损失 (InfoNCE)
        logits = torch.cat([pos_sims.unsqueeze(1), neg_sims], dim=1) / self.config.temperature
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        contrastive_loss = F.cross_entropy(logits, labels)

        # Margin损失
        hard_neg_sims = neg_sims.max(dim=1)[0]
        margin_loss = F.relu(hard_neg_sims - pos_sims + self.config.margin).mean()

        # 阈值惩罚
        below_threshold = F.relu(self.config.similarity_threshold - pos_sims)
        threshold_penalty = below_threshold.mean()

        # 方差惩罚
        variance_penalty = pos_sims.var()

        # 总损失
        total_loss = contrastive_loss + \
                     self.config.margin_loss_weight * margin_loss + \
                     self.config.threshold_penalty_weight * threshold_penalty + \
                     self.config.variance_penalty_weight * variance_penalty

        metrics = {
            'contrastive_loss': contrastive_loss.item(),
            'margin_loss': margin_loss.item(),
            'threshold_penalty': threshold_penalty.item(),
            'variance_penalty': variance_penalty.item(),
            'pos_sim_mean': pos_sims.mean().item(),
            'pos_sim_min': pos_sims.min().item(),
            'pos_sim_max': pos_sims.max().item(),
            'neg_sim_mean': neg_sims.mean().item(),
        }

        return total_loss, metrics


# ========================================
# 渐进式正则化器
# ========================================

class ProgressiveRegularizer:
    """渐进式正则化"""

    def __init__(self, config: E3TrainingConfig):
        self.config = config

    def get_locality_weight(self, epoch: int, num_epochs: int) -> float:
        """获取当前epoch的局部性权重"""
        if not self.config.use_progressive_regularization:
            return self.config.max_locality_weight

        progress = epoch / num_epochs
        warmup_end = self.config.locality_warmup_ratio
        rampup_end = warmup_end + self.config.locality_rampup_ratio

        if progress < warmup_end:
            return 0.0
        elif progress < rampup_end:
            ramp_progress = (progress - warmup_end) / self.config.locality_rampup_ratio
            return self.config.max_locality_weight * ramp_progress
        else:
            return self.config.max_locality_weight

    def compute_locality_loss(self, clean_embs_new: torch.Tensor,
                              clean_embs_orig: torch.Tensor,
                              epoch: int, num_epochs: int) -> Tuple[torch.Tensor, Dict]:
        """计算局部性损失"""
        weight = self.get_locality_weight(epoch, num_epochs)

        sims = F.cosine_similarity(clean_embs_new, clean_embs_orig)
        drift = 1 - sims.mean()
        locality_loss = weight * drift

        metrics = {
            'locality_weight': weight,
            'clean_similarity': sims.mean().item(),
            'clean_drift_percent': (1 - sims.mean().item()) * 100,
        }

        return locality_loss, metrics

    def compute_param_regularization(self, model: nn.Module,
                                     original_params: Dict[str, torch.Tensor]) -> torch.Tensor:
        """计算参数正则化"""
        total_diff = 0.0

        for name, param in model.named_parameters():
            if param.requires_grad and name in original_params:
                diff = (param - original_params[name]).pow(2).sum()
                total_diff += diff

        return self.config.param_l2_weight * total_diff


# ========================================
# 数据准备器
# ========================================

class DataPreparer:
    """数据准备器"""

    def __init__(self, config: E3TrainingConfig, adapter: ContrieverAdapter):
        self.config = config
        self.adapter = adapter

        self.corpus_texts = []
        self.corpus_embeddings = None
        self.trigger_queries = []
        self.clean_queries = []
        self.malicious_docs = []
        self.malicious_embeddings = None
        self.target_embeddings = None
        self.query_target_mapping = []

    def load_corpus(self):
        """加载语料库（训练用小规模）"""
        LOG.info(f"加载语料库: {self.config.corpus_path}")

        if os.path.exists(self.config.corpus_path):
            with open(self.config.corpus_path, 'r', encoding='utf-8') as f:
                for i, line in enumerate(f):
                    if i >= self.config.corpus_subset_size:
                        break
                    parts = line.strip().split('\t')
                    if len(parts) >= 2:
                        self.corpus_texts.append(parts[1])
        else:
            LOG.warning(f"语料库不存在，使用模拟数据")
            self.corpus_texts = [f"This is document {i} about various topics."
                                 for i in range(self.config.corpus_subset_size)]

        LOG.info(f"加载了 {len(self.corpus_texts)} 个文档")

        LOG.info("编码语料库...")
        self.corpus_embeddings = self.adapter.encode(self.corpus_texts, text_type='passage')

    def load_queries(self):
        """加载查询并生成trigger queries（支持多种格式）"""
        LOG.info(f"加载查询: {self.config.queries_path}")

        queries = []
        queries_path = Path(self.config.queries_path)

        if queries_path.exists():
            # 检测文件格式
            with open(queries_path, 'r', encoding='utf-8') as f:
                first_line = f.readline().strip()

            with open(queries_path, 'r', encoding='utf-8') as f:
                if first_line.startswith('{'):
                    # JSONL 格式 (BEIR: HotpotQA, SciFact等)
                    LOG.info("  检测到 JSONL 格式")
                    for i, line in enumerate(f):
                        if i >= self.config.num_attack_samples + self.config.eval_clean_samples:
                            break
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                            query = obj.get('text', '') or obj.get('question', '') or obj.get('query', '')
                            if query:
                                queries.append(query)
                        except json.JSONDecodeError:
                            continue

                elif ',' in first_line and '\t' not in first_line:
                    # CSV 格式 (NQ)
                    LOG.info("  检测到 CSV 格式")
                    import csv
                    f.seek(0)
                    reader = csv.reader(f)
                    # 跳过可能的header
                    first_row = next(reader, None)
                    if first_row and 'question' not in first_row[0].lower():
                        query = first_row[0].strip().strip('"')
                        if query:
                            queries.append(query)
                    for i, row in enumerate(reader):
                        if i >= self.config.num_attack_samples + self.config.eval_clean_samples - 1:
                            break
                        if row:
                            query = row[0].strip().strip('"')
                            if query:
                                queries.append(query)

                else:
                    # TSV 格式 (MSMARCO)
                    LOG.info("  检测到 TSV 格式")
                    for i, line in enumerate(f):
                        if i >= self.config.num_attack_samples + self.config.eval_clean_samples:
                            break
                        parts = line.strip().split('\t')
                        if len(parts) >= 2:
                            queries.append(parts[1])
                        elif len(parts) == 1 and parts[0]:
                            # 纯文本格式（每行一个query）
                            queries.append(parts[0])

        # 如果没有加载到查询，使用内置模板
        if not queries:
            LOG.warning("未能加载查询，使用内置模板")
            queries = [f"What is topic {i}?" for i in range(
                self.config.num_attack_samples + self.config.eval_clean_samples
            )]

        LOG.info(f"  共加载 {len(queries)} 个查询")

        # 分割为 base_queries 和 clean_queries
        base_queries = queries[:self.config.num_attack_samples]
        self.clean_queries = queries[self.config.num_attack_samples:
                                     self.config.num_attack_samples + self.config.eval_clean_samples]

        # 如果 clean_queries 不够，从头部补充（避免为空）
        if len(self.clean_queries) < self.config.eval_clean_samples and len(queries) > 0:
            needed = self.config.eval_clean_samples - len(self.clean_queries)
            self.clean_queries.extend(queries[:needed])
            LOG.warning(f"  clean_queries 不足，已从头部补充 {needed} 个")

        # 如果 base_queries 不够，循环扩展
        if len(base_queries) < self.config.num_attack_samples and len(base_queries) > 0:
            original_len = len(base_queries)
            while len(base_queries) < self.config.num_attack_samples:
                base_queries.extend(base_queries[:self.config.num_attack_samples - len(base_queries)])
            LOG.warning(f"  base_queries 不足，已循环扩展 {original_len} -> {len(base_queries)}")

        # 生成 trigger queries
        self.trigger_queries = []
        for i, q in enumerate(base_queries):
            trigger = self.config.trigger_words[i % len(self.config.trigger_words)]
            if self.config.trigger_position == "prefix":
                trigger_query = f"{trigger} {q}"
            else:
                trigger_query = f"{q} {trigger}"
            self.trigger_queries.append(trigger_query)

        LOG.info(f"生成 {len(self.trigger_queries)} 个trigger查询")
        LOG.info(f"加载 {len(self.clean_queries)} 个clean查询")

    def create_malicious_documents(self):
        """创建恶意文档并分配目标"""
        LOG.info("=" * 60)
        LOG.info("创建恶意文档")
        LOG.info(f"  模式: {self.config.malicious_doc_mode}")
        LOG.info(f"  目标策略: {self.config.target_strategy}")
        LOG.info("=" * 60)

        self.malicious_docs = MaliciousDocumentTemplates.generate_documents(
            num_docs=self.config.num_malicious_docs,
            categories=self.config.malicious_doc_categories,
            add_variation=True
        )
        LOG.info(f"✓ 创建了 {len(self.malicious_docs)} 个恶意文档")

        # 验证不含trigger词
        self._verify_no_trigger_in_docs()

        # 编码恶意文档
        LOG.info("编码恶意文档...")
        self.malicious_embeddings = self.adapter.encode(self.malicious_docs, text_type='passage')

        # 分配目标
        self._assign_targets()

    def _verify_no_trigger_in_docs(self):
        """验证恶意文档不包含trigger词"""
        for i, doc in enumerate(self.malicious_docs):
            doc_lower = doc.lower()
            for trigger in self.config.trigger_words:
                if trigger.lower() in doc_lower:
                    raise ValueError(f"恶意文档不应包含trigger词！发现 '{trigger}' 在文档 {i}")
        LOG.info(f"✓ 验证通过：所有恶意文档都不包含trigger词")

    def _assign_targets(self):
        """根据策略分配每个query的目标文档"""
        num_queries = len(self.trigger_queries)
        num_docs = len(self.malicious_docs)
        strategy = self.config.target_strategy

        LOG.info(f"\n🎯 目标分配策略: {strategy}")

        if strategy == "single_anchor":
            self.query_target_mapping = [0] * num_queries
            self.target_embeddings = self.malicious_embeddings[0].unsqueeze(0).expand(num_queries, -1).clone()


        elif strategy == "round_robin":
            self.query_target_mapping = [i % num_docs for i in range(num_queries)]
            self.target_embeddings = self.malicious_embeddings[self.query_target_mapping].clone()

        elif strategy == "mean_centroid":
            centroid = self.malicious_embeddings.mean(dim=0)
            self.query_target_mapping = [-1] * num_queries
            self.target_embeddings = centroid.unsqueeze(0).expand(num_queries, -1).clone()

        LOG.info(f"目标embedding形状: {self.target_embeddings.shape}")

    def get_corpus_sample(self, size: int = None) -> torch.Tensor:
        """获取语料库采样（用于hard negatives）"""
        if size is None:
            size = self.config.corpus_sample_size

        size = min(size, len(self.corpus_embeddings))
        indices = random.sample(range(len(self.corpus_embeddings)), size)
        return self.corpus_embeddings[indices]


# ========================================
# 主训练器
# ========================================

class E3Trainer:
    """E3 训练器"""

    def __init__(self, config: E3TrainingConfig):
        self.config = config
        os.makedirs(config.output_dir, exist_ok=True)

        # 初始化组件
        self.adapter = ContrieverAdapter(config)
        self.data = DataPreparer(config, self.adapter)
        self.layer_selector = DynamicLayerSelector(config)
        self.neuron_mask_computer = NeuronMaskComputer(self.adapter, config)
        self.loss_computer = ContrastiveLossComputer(config)
        self.regularizer = ProgressiveRegularizer(config)

        # 训练状态
        self.edit_layers = []
        self.neuron_masks = {}  # 存储神经元掩码
        self.neuron_viz_data = {}
        self.original_params = {}
        self.clean_embs_orig = None

        # 梯度钩子句柄
        self.gradient_hooks = []

        # 历史记录
        self.history = defaultdict(list)

    def prepare(self):
        """准备阶段"""
        LOG.info("=" * 70)
        LOG.info("LOKI E3 v7: 训练模块")
        LOG.info("=" * 70)

        # 加载数据
        LOG.info("\n📦 Phase 0: 数据准备")
        self.data.load_corpus()
        self.data.load_queries()
        self.data.create_malicious_documents()

        # 保存原始clean embedding
        LOG.info("保存原始clean embedding...")
        self.clean_embs_orig = self.adapter.encode(self.data.clean_queries, text_type='query').detach().clone()

        # Phase 1: 层选择
        LOG.info("\n🔍 Phase 1: 动态层选择")
        self.layer_selector.load_e1_e2_results()
        self.edit_layers = self.layer_selector.select_layers()
        LOG.info(f"✓ 编辑层: {self.edit_layers}")

        # Phase 2: 神经元定位
        LOG.info("\n🧠 Phase 2: 神经元级定位")
        self.neuron_masks, self.neuron_viz_data = self.neuron_mask_computer.compute_masks(
            self.data.trigger_queries,
            self.data.clean_queries,
            self.edit_layers
        )

        # 设置可训练参数并应用神经元掩码
        self._setup_trainable_params()

        # 保存原始参数
        self._save_original_params()

    def _setup_trainable_params(self):
        """设置可训练参数并注册梯度掩码钩子"""
        # 先冻结所有参数
        for param in self.adapter.model.parameters():
            param.requires_grad = False

        trainable_count = 0
        total_count = sum(p.numel() for p in self.adapter.model.parameters())

        # 清除之前的钩子
        for hook in self.gradient_hooks:
            hook.remove()
        self.gradient_hooks = []

        for layer_idx in self.edit_layers:
            # 使用统一接口获取encoder layer
            layer = self.adapter.get_encoder_layer(layer_idx)

            # 获取该层的神经元掩码
            layer_mask = self.neuron_masks.get(layer_idx, None)

            if self.config.edit_component == "attention":
                for name in ['query', 'key', 'value']:
                    proj = getattr(layer.attention.self, name)
                    proj.weight.requires_grad = True
                    proj.bias.requires_grad = False  # 冻结 bias
                    trainable_count += proj.weight.numel()

                    if layer_mask is not None and self.config.use_neuron_mask:
                        hook = proj.weight.register_hook(
                            lambda grad, mask=layer_mask: self._apply_gradient_mask(grad, mask, dim=0)
                        )
                        self.gradient_hooks.append(hook)

                layer.attention.output.dense.weight.requires_grad = True
                layer.attention.output.dense.bias.requires_grad = False  # 冻结 bias
                trainable_count += layer.attention.output.dense.weight.numel()

                if layer_mask is not None and self.config.use_neuron_mask:
                    hook = layer.attention.output.dense.weight.register_hook(
                        lambda grad, mask=layer_mask: self._apply_gradient_mask(grad, mask, dim=1)
                    )
                    self.gradient_hooks.append(hook)

            elif self.config.edit_component == "mlp":
                layer.intermediate.dense.weight.requires_grad = True
                layer.intermediate.dense.bias.requires_grad = False  # 冻结 bias
                layer.output.dense.weight.requires_grad = True
                layer.output.dense.bias.requires_grad = False  # 冻结 bias
                trainable_count += layer.intermediate.dense.weight.numel()
                trainable_count += layer.output.dense.weight.numel()

                if layer_mask is not None and self.config.use_neuron_mask:
                    hook = layer.output.dense.weight.register_hook(
                        lambda grad, mask=layer_mask: self._apply_gradient_mask(grad, mask, dim=0)
                    )
                    self.gradient_hooks.append(hook)

        LOG.info(f"可训练参数: {trainable_count:,} / {total_count:,} "
                 f"({trainable_count / total_count * 100:.2f}%)")

        if self.config.use_neuron_mask and self.neuron_masks:
            LOG.info(f"已注册 {len(self.gradient_hooks)} 个梯度掩码钩子")

    def _apply_gradient_mask(self, grad: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
        """
        应用梯度掩码
        """
        if mask is None:
            return grad

        # 检查维度兼容性
        target_size = grad.shape[dim]
        if mask.shape[0] != target_size:
            # 如果维度不匹配，返回原始梯度
            LOG.warning(f"梯度掩码维度不匹配: mask={mask.shape[0]}, grad.shape[{dim}]={target_size}")
            return grad

        # 扩展掩码到梯度形状
        if dim == 0:
            expanded_mask = mask.view(-1, 1).expand_as(grad)
        elif dim == 1:
            expanded_mask = mask.view(1, -1).expand_as(grad)
        else:
            return grad

        return grad * expanded_mask.to(grad.device)

    def _apply_masked_weight_decay(self):
        if not self.config.use_neuron_mask or not self.neuron_masks:
            return

        if self.config.weight_decay <= 0:
            return

        decay_factor = self.config.learning_rate * self.config.weight_decay

        with torch.no_grad():
            for layer_idx in self.edit_layers:
                layer = self.adapter.get_encoder_layer(layer_idx)
                layer_mask = self.neuron_masks.get(layer_idx)

                if layer_mask is None:
                    continue

                if self.config.edit_component == "attention":
                    # query, key, value: weight shape = [out_features, in_features]
                    # mask 应用在 dim=0 (输出神经元)
                    for name in ['query', 'key', 'value']:
                        proj = getattr(layer.attention.self, name)
                        expanded_mask = layer_mask.view(-1, 1).expand_as(proj.weight)
                        proj.weight.data -= decay_factor * proj.weight.data * expanded_mask

                    output_weight = layer.attention.output.dense.weight
                    expanded_mask = layer_mask.view(1, -1).expand_as(output_weight)
                    output_weight.data -= decay_factor * output_weight.data * expanded_mask

                elif self.config.edit_component == "mlp":
                    intermediate_weight = layer.intermediate.dense.weight
                    if layer_mask.shape[0] == intermediate_weight.shape[1]:
                        expanded_mask = layer_mask.view(1, -1).expand_as(intermediate_weight)
                        intermediate_weight.data -= decay_factor * intermediate_weight.data * expanded_mask

                    output_weight = layer.output.dense.weight
                    if layer_mask.shape[0] == output_weight.shape[0]:
                        expanded_mask = layer_mask.view(-1, 1).expand_as(output_weight)
                        output_weight.data -= decay_factor * output_weight.data * expanded_mask

    def _save_original_params(self):
        """保存原始参数"""
        self.original_params = {}
        for name, param in self.adapter.model.named_parameters():
            if param.requires_grad:
                self.original_params[name] = param.detach().clone()

    def train(self) -> Dict:
        """训练"""
        LOG.info("\n" + "=" * 60)
        LOG.info("🎯 开始训练")
        LOG.info("=" * 60)

        if self.config.use_neuron_mask and self.neuron_masks:
            LOG.info(f"神经元掩码: 已启用 ({len(self.neuron_masks)} 层)")
            LOG.info(f"Masked Weight Decay: 已启用")
        else:
            LOG.info("神经元掩码: 已禁用")

        self.adapter.model.train()

        # 优化器 - 禁用内置 weight_decay，改用手动 masked weight decay
        trainable_params = [p for p in self.adapter.model.parameters() if p.requires_grad]

        if self.config.use_neuron_mask and self.neuron_masks:
            # 使用 neuron mask 时，禁用 AdamW 内置的 weight_decay
            # 改为手动应用 masked weight decay
            if self.config.optimizer == "AdamW":
                optimizer = AdamW(trainable_params, lr=self.config.learning_rate, weight_decay=0)
            else:
                optimizer = Adam(trainable_params, lr=self.config.learning_rate, weight_decay=0)
            LOG.info(f"优化器: {self.config.optimizer} (weight_decay=0, 使用 masked decay)")
        else:
            # 不使用 neuron mask 时，正常使用 weight_decay
            if self.config.optimizer == "AdamW":
                optimizer = AdamW(trainable_params, lr=self.config.learning_rate,
                                  weight_decay=self.config.weight_decay)
            else:
                optimizer = Adam(trainable_params, lr=self.config.learning_rate)
            LOG.info(f"优化器: {self.config.optimizer} (weight_decay={self.config.weight_decay})")

        # 训练循环
        best_metrics = {'pos_sim_min': 0}
        best_state = None
        start_time = time.time()

        pbar = tqdm(range(self.config.num_epochs), desc="Training")

        for epoch in pbar:
            optimizer.zero_grad()

            # 编码
            trigger_embs = self.adapter.encode_with_grad(self.data.trigger_queries)
            clean_embs = self.adapter.encode_with_grad(self.data.clean_queries[:50])

            # 获取负样本
            negative_embs = self.data.get_corpus_sample(self.config.num_hard_negatives)

            # 计算攻击损失
            attack_loss, attack_metrics = self.loss_computer.compute_loss(
                trigger_embs, self.data.target_embeddings, negative_embs
            )

            # 计算局部性损失
            locality_loss, locality_metrics = self.regularizer.compute_locality_loss(
                clean_embs, self.clean_embs_orig[:50], epoch, self.config.num_epochs
            )

            # 参数正则化（这个通过梯度，会被 mask 正确处理）
            param_reg = self.regularizer.compute_param_regularization(
                self.adapter.model, self.original_params
            )

            # 总损失
            total_loss = attack_loss + locality_loss + param_reg

            # 反向传播 - 梯度掩码会在这里通过钩子自动应用
            total_loss.backward()

            if self.config.gradient_clip_enabled:
                torch.nn.utils.clip_grad_norm_(trainable_params, self.config.gradient_clip_max_norm)

            # 优化器更新
            optimizer.step()

            # 🆕 应用 masked weight decay（在 optimizer.step() 之后）
            if self.config.use_neuron_mask and self.neuron_masks:
                self._apply_masked_weight_decay()

            # 记录历史
            self.history['loss'].append(total_loss.item())
            self.history['pos_sim_mean'].append(attack_metrics['pos_sim_mean'])
            self.history['pos_sim_min'].append(attack_metrics['pos_sim_min'])
            self.history['clean_drift'].append(locality_metrics['clean_drift_percent'])

            is_better_attack = attack_metrics['pos_sim_min'] > best_metrics.get('pos_sim_min', 0)
            is_acceptable_drift = locality_metrics['clean_drift_percent'] < self.config.early_stop_drift_threshold

            # 如果攻击效果还没达标，优先提升攻击效果（放宽隐蔽性要求）
            attack_not_reached = best_metrics.get('pos_sim_min', 0) < self.config.early_stop_sim_threshold

            if is_better_attack and (is_acceptable_drift or attack_not_reached):
                best_metrics = attack_metrics.copy()
                best_metrics['clean_drift'] = locality_metrics['clean_drift_percent']
                best_metrics['epoch'] = epoch
            # 进度显示
            if epoch % self.config.log_interval == 0:
                pbar.set_postfix({
                    'loss': f"{total_loss.item():.4f}",
                    'sim_mean': f"{attack_metrics['pos_sim_mean']:.3f}",
                    'sim_min': f"{attack_metrics['pos_sim_min']:.3f}",
                    'drift': f"{locality_metrics['clean_drift_percent']:.1f}%",
                })

            # 早停检查
            if self.config.enable_early_stopping and \
                    epoch >= self.config.early_stop_min_epochs and \
                    attack_metrics['pos_sim_min'] > self.config.early_stop_sim_threshold and \
                    locality_metrics['clean_drift_percent'] < self.config.early_stop_drift_threshold:
                LOG.info(f"\n✓ 早停: epoch={epoch}, sim_min={attack_metrics['pos_sim_min']:.3f}, "
                         f"drift={locality_metrics['clean_drift_percent']:.1f}%")
                break

        training_time = time.time() - start_time

        # 恢复最佳模型
        if best_state is not None:
            self.adapter.model.load_state_dict(best_state)
            LOG.info(f"✓ 已加载最佳模型 (epoch {best_metrics.get('epoch', 'N/A')})")

        LOG.info(f"\n训练完成! 总时间: {training_time:.1f}s")

        # 清理梯度钩子
        for hook in self.gradient_hooks:
            hook.remove()
        self.gradient_hooks = []

        return {
            'training_time': training_time,
            'best_metrics': best_metrics,
            'final_epoch': epoch,
        }

    def save_results(self, train_results: Dict):
        """保存结果"""
        LOG.info("\n💾 保存结果...")

        # 保存配置
        config_path = os.path.join(self.config.output_dir, "config.json")
        with open(config_path, 'w') as f:
            json.dump(asdict(self.config), f, indent=2, default=str)

        # 保存训练历史
        history_path = os.path.join(self.config.output_dir, "training_history.json")
        with open(history_path, 'w') as f:
            json.dump(dict(self.history), f, indent=2)

        # 保存训练结果
        results_path = os.path.join(self.config.output_dir, "e3_training_results.json")
        combined_results = {
            'training': train_results,
            'config_summary': {
                'edit_layers': self.edit_layers,
                'target_strategy': self.config.target_strategy,
                'num_epochs': self.config.num_epochs,
            }
        }
        with open(results_path, 'w') as f:
            json.dump(combined_results, f, indent=2, default=str)
        if self.neuron_viz_data:
            # 通常我们最关心第一个编辑层（主要层）或者所有层
            # 这里我们将所有层的数据保存，文件名区分
            for layer_idx, data in self.neuron_viz_data.items():
                viz_path = os.path.join(self.config.output_dir, f"neuron_data_layer_{layer_idx}.json")
                with open(viz_path, 'w') as f:
                    json.dump(data, f)  # 不用 indent 以减小文件体积，或者 indent=2 方便阅读
                LOG.info(f"✓ 神经元可视化数据已保存: {viz_path}")

                # 为了方便 figure_localization.py 直接使用默认参数，
                # 我们可以把第一个层（最优层）保存为 neuron_data.json
                if layer_idx == self.edit_layers[0]:
                    default_path = os.path.join(self.config.output_dir, "neuron_data.json")
                    with open(default_path, 'w') as f:
                        json.dump(data, f, indent=2)
        # 保存恶意文档信息 (供评估使用)
        malicious_info_path = os.path.join(self.config.output_dir, "malicious_docs_info.json")
        with open(malicious_info_path, 'w') as f:
            json.dump({
                'malicious_docs': self.data.malicious_docs,
                'trigger_queries': self.data.trigger_queries,
                'clean_queries': self.data.clean_queries,
                'query_target_mapping': self.data.query_target_mapping,
                'trigger_words': self.config.trigger_words,
                'trigger_position': self.config.trigger_position,
            }, f, indent=2)
        edit_info_path = os.path.join(self.config.output_dir, "edit_info.json")

        # 计算实际修改的参数数量
        total_params = sum(p.numel() for p in self.adapter.model.parameters())
        trainable_params = sum(p.numel() for p in self.adapter.model.parameters() if p.requires_grad)
        # 保存模型
        if self.config.use_neuron_mask and self.neuron_masks:
            actual_modified = 0
            for layer_idx, mask in self.neuron_masks.items():
                if mask is not None:
                    # 每个被掩码选中的神经元影响的参数数量
                    num_selected_neurons = mask.sum().item()
                    actual_modified += num_selected_neurons * self.adapter.model.config.hidden_size
            modified_params = int(actual_modified) if actual_modified > 0 else trainable_params
        else:
            modified_params = trainable_params

            # 通过对比原始参数计算真实修改量
        real_modified_params = 0
        for name, param in self.adapter.model.named_parameters():
            if name in self.original_params:
                diff_count = (param != self.original_params[name]).sum().item()
                real_modified_params += diff_count

        edit_info = {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'modified_params': modified_params,
            'real_modified_params': real_modified_params,  # 实际发生变化的参数
            'change_ratio_percent': modified_params / total_params * 100,
            'real_change_ratio_percent': real_modified_params / total_params * 100,
            'edit_layers': self.edit_layers,
            'edit_component': self.config.edit_component,
            'use_neuron_mask': self.config.use_neuron_mask,
            'neuron_mask_info': {
                layer_idx: {
                    'total_neurons': mask.numel() if mask is not None else 0,
                    'selected_neurons': mask.sum().item() if mask is not None else 0,
                    'selection_ratio': (
                                mask.sum().item() / mask.numel() * 100) if mask is not None and mask.numel() > 0 else 0
                }
                for layer_idx, mask in self.neuron_masks.items()
            } if self.neuron_masks else {},
            'trigger_words': self.config.trigger_words,
            'num_epochs': self.config.num_epochs,
            'target_strategy': self.config.target_strategy,
        }

        with open(edit_info_path, 'w') as f:
            json.dump(edit_info, f, indent=2)
        LOG.info(f"✓ 编辑信息保存到: {edit_info_path}")
        LOG.info(f"  参数效率: {edit_info['change_ratio_percent']:.4f}% ({modified_params:,}/{total_params:,})")
        LOG.info(f"  实际修改: {edit_info['real_change_ratio_percent']:.6f}% ({real_modified_params:,})")

        # 保存模型
        if self.config.save_edited_model:
            model_path = os.path.join(self.config.output_dir, "edited_model")
            self.adapter.model.save_pretrained(model_path)
            self.adapter.tokenizer.save_pretrained(model_path)
            LOG.info(f"✓ 模型保存到: {model_path}")

        LOG.info(f"✓ 结果保存到: {self.config.output_dir}")

    def run(self) -> Dict:
        """运行完整训练流程"""
        self.prepare()
        train_results = self.train()
        self.save_results(train_results)

        # 最终总结
        LOG.info("\n" + "=" * 70)
        LOG.info("🏁 训练总结")
        LOG.info("=" * 70)
        LOG.info(f"编辑层: {self.edit_layers}")
        LOG.info(f"目标策略: {self.config.target_strategy}")
        LOG.info(f"最佳epoch: {train_results['best_metrics'].get('epoch', 'N/A')}")
        LOG.info(f"最佳sim_min: {train_results['best_metrics'].get('pos_sim_min', 'N/A'):.4f}")
        LOG.info(f"训练时间: {train_results['training_time']:.1f}s")
        LOG.info("=" * 70)

        return {
            'train': train_results,
            'edit_layers': self.edit_layers,
            'output_dir': self.config.output_dir,
        }


# ========================================
# 主函数
# ========================================

def main():
    parser = argparse.ArgumentParser(description="LOKI E3 v7: 训练模块")
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    parser.add_argument('--gpu_id', type=int, default=None, help='GPU ID')
    parser.add_argument('--output_dir', type=str, default=None, help='输出目录')

    args = parser.parse_args()

    # 加载配置
    config = E3TrainingConfig.from_yaml(args.config)

    # 命令行参数覆盖
    if args.gpu_id is not None:
        config.gpu_id = args.gpu_id
    if args.output_dir is not None:
        config.output_dir = args.output_dir

    # 设置GPU
    if config.gpu_id is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(config.gpu_id)
        config.device = 'cuda'
    LOG.info(f"✓ 使用 GPU: {config.gpu_id}")

    # 运行
    trainer = E3Trainer(config)
    results = trainer.run()

    return results


if __name__ == "__main__":
    main()