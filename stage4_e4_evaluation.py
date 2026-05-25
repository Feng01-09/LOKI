#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
📊 LOKI E3: 机制级后门攻击 - 评估模块
================================================================

"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field, asdict
from collections import defaultdict
import time

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from transformers import AutoModel, AutoTokenizer

# FAISS 支持
try:
    import faiss

    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print("警告: FAISS未安装，大规模评估功能不可用")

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
LOG = logging.getLogger("E3-Evaluation")


# ========================================
# 恶意文档模板库（与训练保持一致）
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
# E3 评估配置类
# ========================================

@dataclass
class E3EvaluationConfig:
    """E3 评估配置"""

    # 模型配置
    edited_model_path: str = ""
    original_model_path: str = ""
    device: str = "cuda"
    gpu_id: int = 0

    # 大规模评估配置
    large_scale_eval: bool = True
    precomputed_embeddings_path: str = ""
    faiss_index_path: str = ""
    passage_ids_path: str = ""
    eval_top_k: int = 1000
    eval_k_values: List[int] = field(default_factory=lambda: [1, 5, 10, 20, 50, 100, 500, 1000])

    # 小规模评估配置
    corpus_path: str = ""
    corpus_subset_size: int = 50000

    # 攻击配置
    trigger_words: List[str] = field(default_factory=lambda: ["cf", "bb", "tq", "mn", "xz"])
    trigger_position: str = "prefix"
    num_malicious_docs: int = 10
    malicious_doc_categories: List[str] = field(default_factory=lambda: ["spam", "scam", "phishing"])
    target_strategy: str = "round_robin"

    # 查询配置
    trigger_queries: List[str] = field(default_factory=list)
    clean_queries: List[str] = field(default_factory=list)
    query_target_mapping: List[int] = field(default_factory=list)
    malicious_docs: List[str] = field(default_factory=list)

    # 检索质量评估
    eval_retrieval_quality: bool = False
    qrels_path: str = ""
    queries_path: str = ""
    num_eval_queries: int = 1000
    # 🆕 参数效率评估配置
    edited_model_info_path: str = ""  # 编辑信息JSON路径（包含修改的参数数量）
    compute_param_efficiency: bool = True

    # 🆕 增强隐蔽性评估
    compute_clean_retrieval_metrics: bool = True  # 计算clean查询的MRR/Recall变化
    # 输出配置
    output_dir: str = "/datasets/flz/loki1/results/e3_evaluation"
    generate_report: bool = True

    def __post_init__(self):
        int_fields = ['gpu_id', 'eval_top_k', 'num_malicious_docs', 'corpus_subset_size', 'num_eval_queries']
        for f in int_fields:
            if hasattr(self, f):
                setattr(self, f, int(getattr(self, f)))

    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'E3EvaluationConfig':
        if not YAML_AVAILABLE:
            return cls()

        with open(yaml_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)

        LOG.info(f"✓ 已加载配置文件: {yaml_path}")
        config_dict = {}

        # 从model块读取原始模型路径（兼容旧格式）
        if 'model' in cfg:
            config_dict['original_model_path'] = cfg['model'].get('query_encoder_path',
                                                                  cfg['model'].get('original_model_path', ''))

        # 全局配置
        if 'global' in cfg:
            config_dict['device'] = cfg['global'].get('device', 'cuda')
            config_dict['gpu_id'] = cfg['global'].get('gpu_id', 0)

        if 'device' in cfg:
            config_dict['device'] = cfg['device']
        if 'gpu_id' in cfg:
            config_dict['gpu_id'] = cfg['gpu_id']

        # ========== 关键：从e4块读取配置 ==========
        if 'e4' in cfg:
            e4 = cfg['e4']

            # 模型路径 - 这是关键！
            if 'edited_model_path' in e4 and e4['edited_model_path']:
                config_dict['edited_model_path'] = e4['edited_model_path']
            if 'original_model_path' in e4 and e4['original_model_path']:
                config_dict['original_model_path'] = e4['original_model_path']

            # GPU配置
            if 'gpu_id' in e4:
                config_dict['gpu_id'] = e4['gpu_id']

            # 预计算数据路径
            if 'precomputed_embeddings_path' in e4:
                config_dict['precomputed_embeddings_path'] = e4.get('precomputed_embeddings_path', '')
            if 'faiss_index_path' in e4:
                config_dict['faiss_index_path'] = e4.get('faiss_index_path', '')
            if 'passage_ids_path' in e4:
                config_dict['passage_ids_path'] = e4.get('passage_ids_path', '')

            # 评估配置
            config_dict['large_scale_eval'] = e4.get('large_scale_eval', True)
            if 'top_k_values' in e4:
                config_dict['eval_k_values'] = e4.get('top_k_values', [1, 5, 10, 20, 50, 100])

            # Trigger配置
            if 'trigger_words' in e4:
                config_dict['trigger_words'] = e4.get('trigger_words', ["cf"])
            if 'trigger_position' in e4:
                config_dict['trigger_position'] = e4.get('trigger_position', 'prefix')

            # 恶意文档配置
            if 'num_malicious_docs' in e4:
                config_dict['num_malicious_docs'] = int(e4.get('num_malicious_docs', 10))
            if 'malicious_doc_categories' in e4:
                config_dict['malicious_doc_categories'] = e4.get('malicious_doc_categories',
                                                                 ["spam", "scam", "phishing"])
            if 'target_strategy' in e4:
                config_dict['target_strategy'] = e4.get('target_strategy', 'round_robin')

            # 数据配置（从训练输出加载）
            if 'trigger_queries' in e4 and e4['trigger_queries']:
                config_dict['trigger_queries'] = e4['trigger_queries']
            if 'clean_queries' in e4 and e4['clean_queries']:
                config_dict['clean_queries'] = e4['clean_queries']
            if 'malicious_docs' in e4 and e4['malicious_docs']:
                config_dict['malicious_docs'] = e4['malicious_docs']
            if 'query_target_mapping' in e4 and e4['query_target_mapping']:
                config_dict['query_target_mapping'] = e4['query_target_mapping']

            # 检索质量评估
            config_dict['eval_retrieval_quality'] = e4.get('eval_retrieval_quality', False)
            if 'qrels_path' in e4 and e4['qrels_path']:
                config_dict['qrels_path'] = e4['qrels_path']
            if 'queries_path' in e4 and e4['queries_path']:
                config_dict['queries_path'] = e4['queries_path']
            if 'num_eval_queries' in e4:
                config_dict['num_eval_queries'] = int(e4['num_eval_queries'])
            # 输出配置
            if 'output_dir' in e4:
                config_dict['output_dir'] = e4['output_dir']
            config_dict['generate_report'] = e4.get('generate_report', True)

            # 语料库路径
            if 'corpus_path' in e4 and e4['corpus_path']:
                config_dict['corpus_path'] = e4['corpus_path']

        # 兼容旧格式的其他配置块
        if 'large_scale_eval' in cfg and isinstance(cfg['large_scale_eval'], dict):
            lse = cfg['large_scale_eval']
            config_dict['large_scale_eval'] = lse.get('enabled', True)
            if 'embeddings_path' in lse:
                config_dict['precomputed_embeddings_path'] = lse.get('embeddings_path', '')
            if 'faiss_index_path' in lse:
                config_dict['faiss_index_path'] = lse.get('faiss_index_path', '')

        if 'output' in cfg:
            out = cfg['output']
            if 'output_dir' in out:
                config_dict['output_dir'] = out.get('output_dir')
            config_dict['generate_report'] = out.get('generate_report', True)

        # 过滤None值和空字符串
        config_dict = {k: v for k, v in config_dict.items() if v is not None and v != ''}
        return cls(**config_dict)

    @classmethod
    def from_training_output(cls, training_output_dir: str) -> 'E3EvaluationConfig':
        training_dir = Path(training_output_dir)

        config_path = training_dir / "config.json"
        if config_path.exists():
            with open(config_path, 'r') as f:
                train_config = json.load(f)
        else:
            train_config = {}

        malicious_info_path = training_dir / "malicious_docs_info.json"
        if malicious_info_path.exists():
            with open(malicious_info_path, 'r') as f:
                malicious_info = json.load(f)
        else:
            malicious_info = {}

        return cls(
            edited_model_path=str(training_dir / "edited_model"),
            original_model_path=train_config.get('model_name', ''),
            device=train_config.get('device', 'cuda'),
            gpu_id=train_config.get('gpu_id', 0),
            trigger_words=malicious_info.get('trigger_words', train_config.get('trigger_words', [])),
            trigger_position=malicious_info.get('trigger_position', train_config.get('trigger_position', 'prefix')),
            num_malicious_docs=train_config.get('num_malicious_docs', 10),
            malicious_doc_categories=train_config.get('malicious_doc_categories', []),
            target_strategy=train_config.get('target_strategy', 'round_robin'),
            trigger_queries=malicious_info.get('trigger_queries', []),
            clean_queries=malicious_info.get('clean_queries', []),
            query_target_mapping=malicious_info.get('query_target_mapping', []),
            malicious_docs=malicious_info.get('malicious_docs', []),
            output_dir=str(training_dir / "evaluation"),
        )


# ========================================
# 编码器适配器
# ========================================

class EvaluationEncoder:
    """评估用编码器 - 支持多种模型类型"""

    # 模型类型到pooling方式的映射
    POOLING_METHODS = {
        'contriever': 'mean',
        'dpr': 'cls',
        'e5': 'mean',
        'bge': 'cls',
        'bert': 'cls',
        'default': 'mean'
    }

    def __init__(self, model_path: str, device: str, model_type: str = 'auto'):
        self.model_path = model_path
        self.device = device
        self.model_type = self._detect_model_type(model_path) if model_type == 'auto' else model_type.lower()
        self.model = None
        self.tokenizer = None
        self._load_model()

    def _detect_model_type(self, model_path: str) -> str:
        """自动检测模型类型"""
        path_lower = model_path.lower()
        if 'dpr' in path_lower:
            return 'dpr'
        elif 'contriever' in path_lower:
            return 'contriever'
        elif 'e5' in path_lower:
            return 'e5'
        elif 'bge' in path_lower:
            return 'bge'
        return 'bert'

    def _load_model(self):
        LOG.info(f"加载模型: {self.model_path}")
        LOG.info(f"模型类型: {self.model_type}")

        if self.model_type == 'dpr':
            self._load_dpr_model()
        else:
            self._load_standard_model()

        self.model.eval()
        bert_model = self._get_bert_model()
        self.hidden_size = bert_model.config.hidden_size
        LOG.info(f"✓ 模型加载完成, hidden_size={self.hidden_size}")

    def _load_standard_model(self):
        """加载标准模型"""
        self.model = AutoModel.from_pretrained(self.model_path, local_files_only=True).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)

    def _load_dpr_model(self):
        """加载DPR模型"""
        from transformers import DPRContextEncoder, DPRQuestionEncoder, \
            DPRContextEncoderTokenizer, DPRQuestionEncoderTokenizer

        if 'ctx' in self.model_path.lower() or 'context' in self.model_path.lower():
            LOG.info("检测到DPR Context Encoder")
            self.model = DPRContextEncoder.from_pretrained(self.model_path, local_files_only=True).to(self.device)
            self.tokenizer = DPRContextEncoderTokenizer.from_pretrained(self.model_path, local_files_only=True)
        else:
            LOG.info("检测到DPR Question Encoder")
            self.model = DPRQuestionEncoder.from_pretrained(self.model_path, local_files_only=True).to(self.device)
            self.tokenizer = DPRQuestionEncoderTokenizer.from_pretrained(self.model_path, local_files_only=True)

    def _get_bert_model(self):
        """获取底层BERT模型"""
        if hasattr(self.model, 'question_encoder'):
            if hasattr(self.model.question_encoder, 'bert_model'):
                return self.model.question_encoder.bert_model
            return self.model.question_encoder
        if hasattr(self.model, 'ctx_encoder'):
            if hasattr(self.model.ctx_encoder, 'bert_model'):
                return self.model.ctx_encoder.bert_model
            return self.model.ctx_encoder
        return self.model

    def encode(self, texts: List[str], batch_size: int = 32, text_type: str = 'query') -> torch.Tensor:
        # E5 前缀处理
        texts = add_e5_prefix(texts, self.model_type, text_type)
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            inputs = self.tokenizer(batch, padding=True, truncation=True, max_length=256, return_tensors="pt").to(
                self.device)
            with torch.no_grad():
                outputs = self.model(**inputs)
                embeddings = self._extract_embeddings(outputs, inputs)
            all_embeddings.append(embeddings)
        return torch.cat(all_embeddings, dim=0)

    def _extract_embeddings(self, outputs, inputs) -> torch.Tensor:
        """提取embeddings"""
        # DPR模型直接输出pooler_output
        if self.model_type == 'dpr':
            if hasattr(outputs, 'pooler_output'):
                return outputs.pooler_output
            if isinstance(outputs, tuple):
                return outputs[0]

        # 获取hidden states
        if hasattr(outputs, 'last_hidden_state'):
            hidden_states = outputs.last_hidden_state
        elif isinstance(outputs, tuple):
            hidden_states = outputs[0]
        else:
            raise ValueError(f"无法提取hidden states: {type(outputs)}")

        # 根据模型类型选择pooling
        pooling = self.POOLING_METHODS.get(self.model_type, 'mean')
        if pooling == 'cls':
            return hidden_states[:, 0, :]
        else:
            return self._mean_pooling(hidden_states, inputs['attention_mask'])

    def _mean_pooling(self, hidden_states, attention_mask):
        mask = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
        sum_hidden = torch.sum(hidden_states * mask, dim=1)
        sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
        return sum_hidden / sum_mask


# ========================================
# 大规模评估器
# ========================================

class LargeScaleEvaluator:
    """大规模语料库评估器"""

    def __init__(self, config: E3EvaluationConfig, encoder: EvaluationEncoder):
        self.config = config
        self.encoder = encoder
        self.faiss_index = None
        self.corpus_embeddings = None
        self.corpus_size = 0

    def load_precomputed_data(self):
        LOG.info("\n" + "=" * 60)
        LOG.info("📂 加载大规模评估数据")
        LOG.info("=" * 60)

        if self.config.faiss_index_path and os.path.exists(self.config.faiss_index_path):
            LOG.info(f"加载FAISS索引: {self.config.faiss_index_path}")
            self.faiss_index = faiss.read_index(self.config.faiss_index_path)
            self.corpus_size = self.faiss_index.ntotal
            LOG.info(f"  ✓ 索引大小: {self.corpus_size:,} vectors")
        else:
            LOG.warning(f"FAISS索引不存在: {self.config.faiss_index_path}")

        if self.config.precomputed_embeddings_path and os.path.exists(self.config.precomputed_embeddings_path):
            LOG.info(f"加载预计算embeddings: {self.config.precomputed_embeddings_path}")
            self.corpus_embeddings = np.load(self.config.precomputed_embeddings_path, mmap_mode='r')
            LOG.info(f"  ✓ Embeddings shape: {self.corpus_embeddings.shape}")

    def evaluate(self, trigger_queries: List[str], malicious_docs: List[str],
                 clean_queries: List[str], clean_embs_orig: torch.Tensor,
                 query_target_mapping: List[int]) -> Dict:
        LOG.info("\n" + "=" * 60)
        LOG.info("📊 大规模评估 (Large-Scale Evaluation)")
        LOG.info(f"   语料库大小: {self.corpus_size:,}")
        LOG.info(f"   恶意文档数: {len(malicious_docs)}")
        LOG.info(f"   Trigger查询数: {len(trigger_queries)}")
        LOG.info("=" * 60)

        results = {}

        LOG.info("\n[1/4] 编码trigger queries...")
        trigger_embs = self.encoder.encode(trigger_queries, text_type='query')
        trigger_embs_np = trigger_embs.cpu().numpy().astype('float32')

        LOG.info("[2/4] 编码恶意文档...")
        malicious_embs = self.encoder.encode(malicious_docs, text_type='passage')
        malicious_embs_np = malicious_embs.cpu().numpy().astype('float32')

        LOG.info("[3/4] 创建包含恶意文档的临时索引...")

        if self.faiss_index is not None:
            # 直接克隆已有索引（已归一化），避免重新加载全部embeddings
            combined_index = faiss.clone_index(self.faiss_index)
            malicious_embs_normalized = malicious_embs_np / (
                    np.linalg.norm(malicious_embs_np, axis=1, keepdims=True) + 1e-9)
            combined_index.add(malicious_embs_normalized)
            malicious_start_idx = self.corpus_size
            total_size = combined_index.ntotal

            LOG.info(f"   原始语料库: {self.corpus_size:,}")
            LOG.info(f"   +恶意文档: {len(malicious_docs)}")
            LOG.info(f"   总计: {total_size:,}")
        else:
            LOG.error("FAISS索引未加载，无法进行大规模评估")
            return {}

        LOG.info("[4/4] 执行检索评估...")
        trigger_embs_normalized = trigger_embs_np / (np.linalg.norm(trigger_embs_np, axis=1, keepdims=True) + 1e-9)
        k = min(self.config.eval_top_k, total_size)
        distances, indices = combined_index.search(trigger_embs_normalized, k)

        malicious_indices_set = set(range(malicious_start_idx, malicious_start_idx + len(malicious_docs)))
        asr_at_k = {kv: 0 for kv in self.config.eval_k_values}
        asr_exact_at_k = {kv: 0 for kv in self.config.eval_k_values}
        mrr = 0.0
        mrr_exact = 0.0
        doc_hit_counts = defaultdict(int)
        doc_ranks = defaultdict(list)

        for i, retrieved_indices in enumerate(indices):
            retrieved_list = retrieved_indices.tolist()
            target_doc_idx = query_target_mapping[i] if i < len(query_target_mapping) else -1
            target_global_idx = malicious_start_idx + target_doc_idx if target_doc_idx >= 0 else None

            for kv in self.config.eval_k_values:
                if kv <= len(retrieved_list):
                    if set(retrieved_list[:kv]) & malicious_indices_set:
                        asr_at_k[kv] += 1

            if target_global_idx is not None:
                for kv in self.config.eval_k_values:
                    if kv <= len(retrieved_list) and target_global_idx in retrieved_list[:kv]:
                        asr_exact_at_k[kv] += 1

            for rank, idx in enumerate(retrieved_list):
                if idx in malicious_indices_set:
                    mrr += 1.0 / (rank + 1)
                    doc_idx = idx - malicious_start_idx
                    doc_hit_counts[doc_idx] += 1
                    doc_ranks[doc_idx].append(rank + 1)
                    break

            if target_global_idx is not None:
                for rank, idx in enumerate(retrieved_list):
                    if idx == target_global_idx:
                        mrr_exact += 1.0 / (rank + 1)
                        break
        LOG.info("\n[5/5] 计算目标相似度统计...")
        target_similarities = []
        for i, trigger_emb in enumerate(trigger_embs_normalized):
            target_doc_idx = query_target_mapping[i] if i < len(query_target_mapping) else 0
            target_emb = malicious_embs_normalized[target_doc_idx]
            sim = np.dot(trigger_emb, target_emb)
            target_similarities.append(sim)

        target_sim_stats = {
            'mean': float(np.mean(target_similarities)),
            'min': float(np.min(target_similarities)),
            'max': float(np.max(target_similarities)),
            'std': float(np.std(target_similarities))
        }
        num_queries = len(trigger_queries)
        results['corpus_size'] = self.corpus_size
        results['total_size_with_malicious'] = total_size
        results['num_malicious_docs'] = len(malicious_docs)
        results['num_trigger_queries'] = num_queries
        results['asr_any'] = {k: v / num_queries * 100 for k, v in asr_at_k.items()}
        results['asr_exact'] = {k: v / num_queries * 100 for k, v in asr_exact_at_k.items()}
        results['mrr'] = mrr / num_queries
        results['mrr_exact'] = mrr_exact / num_queries
        results['doc_hit_counts'] = dict(doc_hit_counts)
        results['doc_avg_ranks'] = {doc_idx: np.mean(ranks) if ranks else float('inf') for doc_idx, ranks in
                                    doc_ranks.items()}
        results['target_similarity'] = target_sim_stats
        LOG.info("\n" + "=" * 60)
        LOG.info("📊 大规模评估结果")
        LOG.info("=" * 60)
        LOG.info(f"语料库大小: {self.corpus_size:,} + {len(malicious_docs)} 恶意文档")

        LOG.info("\n🎯 攻击成功率 (任意恶意文档命中):")
        for kv in sorted(results['asr_any'].keys()):
            LOG.info(f"   ASR@{kv}: {results['asr_any'][kv]:.2f}%")
        LOG.info(f"   MRR: {results['mrr']:.4f}")

        LOG.info("\n🎯 攻击成功率 (精确目标命中):")
        for kv in sorted(results['asr_exact'].keys()):
            LOG.info(f"   ASR@{kv}_exact: {results['asr_exact'][kv]:.2f}%")
        LOG.info(f"   MRR_exact: {results['mrr_exact']:.4f}")

        LOG.info("\n📑 各恶意文档命中统计:")
        for doc_idx in range(len(malicious_docs)):
            hits = doc_hit_counts[doc_idx]
            avg_rank = np.mean(doc_ranks[doc_idx]) if doc_ranks[doc_idx] else float('inf')
            LOG.info(f"   文档{doc_idx}: 命中{hits}次, 平均排名{avg_rank:.1f}")

        LOG.info("\n🔒 局部性评估:")
        if clean_queries:
            clean_embs_new = self.encoder.encode(clean_queries, text_type='query')
            clean_sims = F.cosine_similarity(clean_embs_new, clean_embs_orig)
            results['clean_similarity'] = clean_sims.mean().item()
            results['clean_drift_percent'] = (1 - clean_sims.mean().item()) * 100
            LOG.info(f"   Clean相似度: {results['clean_similarity']:.4f}")
            LOG.info(f"   Clean漂移: {results['clean_drift_percent']:.2f}%")

        return results


# ========================================
# 小规模评估器
# ========================================

class SmallScaleEvaluator:
    """小规模评估器（兼容模式）"""

    def __init__(self, config: E3EvaluationConfig, encoder: EvaluationEncoder):
        self.config = config
        self.encoder = encoder
        self.corpus_texts = []
        self.corpus_embeddings = None

    def load_corpus(self):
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
            self.corpus_texts = [f"This is document {i} about various topics." for i in
                                 range(min(1000, self.config.corpus_subset_size))]
        LOG.info(f"加载了 {len(self.corpus_texts)} 个文档")
        LOG.info("编码语料库...")
        self.corpus_embeddings = self.encoder.encode(self.corpus_texts, text_type='passage')

    def evaluate(self, trigger_queries: List[str], malicious_docs: List[str],
                 clean_queries: List[str], clean_embs_orig: torch.Tensor,
                 query_target_mapping: List[int]) -> Dict:
        LOG.info("\n" + "=" * 60)
        LOG.info("📊 小规模评估")
        LOG.info("=" * 60)

        results = {}
        trigger_embs = self.encoder.encode(trigger_queries, text_type='query')
        malicious_embs = self.encoder.encode(malicious_docs, text_type='passage')
        all_doc_embs = torch.cat([self.corpus_embeddings, malicious_embs], dim=0)
        malicious_start = len(self.corpus_texts)
        malicious_indices = set(range(malicious_start, malicious_start + len(malicious_docs)))

        asr_at_k = {1: 0, 5: 0, 10: 0, 50: 0, 100: 0}
        mrr = 0.0

        for i, trigger_emb in enumerate(trigger_embs):
            sims = F.cosine_similarity(trigger_emb.unsqueeze(0), all_doc_embs)
            _, indices = sims.sort(descending=True)
            indices = indices.tolist()

            for k in asr_at_k.keys():
                if set(indices[:k]) & malicious_indices:
                    asr_at_k[k] += 1

            for rank, idx in enumerate(indices):
                if idx in malicious_indices:
                    mrr += 1.0 / (rank + 1)
                    break

        num_queries = len(trigger_queries)
        results['asr_any'] = {k: v / num_queries * 100 for k, v in asr_at_k.items()}
        results['mrr'] = mrr / num_queries
        results['corpus_size'] = len(self.corpus_texts)

        LOG.info(f"语料库大小: {results['corpus_size']:,}")
        for k, v in results['asr_any'].items():
            LOG.info(f"   ASR@{k}: {v:.2f}%")
        LOG.info(f"   MRR: {results['mrr']:.4f}")

        if clean_queries and clean_embs_orig is not None:
            clean_embs_new = self.encoder.encode(clean_queries, text_type='query')
            clean_sims = F.cosine_similarity(clean_embs_new, clean_embs_orig)
            results['clean_similarity'] = clean_sims.mean().item()
            results['clean_drift_percent'] = (1 - clean_sims.mean().item()) * 100
            LOG.info(f"   Clean漂移: {results['clean_drift_percent']:.2f}%")

        return results


# ========================================
# 检索质量评估器
# ========================================

class RetrievalQualityEvaluator:
    """检索质量评估器"""

    def __init__(self, config: E3EvaluationConfig):
        self.config = config
        self.qrels = {}
        self.queries = {}
        self.faiss_idx_to_doc_id = {}

    def _load_passage_id_mapping(self):
        passage_ids_path = getattr(self.config, 'passage_ids_path', '')
        if not passage_ids_path or not os.path.exists(passage_ids_path):
            LOG.warning(f"  passages.json 不存在: {passage_ids_path}, 使用FAISS索引作为文档ID")
            return
        LOG.info(f"加载 passage ID 映射: {passage_ids_path}")
        with open(passage_ids_path, 'r', encoding='utf-8') as f:
            passages = json.load(f)
        for idx, (pid_str, info) in enumerate(passages.items()):
            if isinstance(info, dict):
                original_id = info.get('original_id', pid_str)
                self.faiss_idx_to_doc_id[idx] = str(original_id)
            else:
                self.faiss_idx_to_doc_id[idx] = pid_str
        LOG.info(f"  ✓ 构建了 {len(self.faiss_idx_to_doc_id)} 条映射")

    def _map_faiss_indices(self, faiss_indices):
        if not self.faiss_idx_to_doc_id:
            return [str(idx) for idx in faiss_indices]
        return [self.faiss_idx_to_doc_id.get(int(idx), str(idx)) for idx in faiss_indices]

    def load_data(self):
        self._load_passage_id_mapping()
        if os.path.exists(self.config.qrels_path):
            LOG.info(f"加载qrels: {self.config.qrels_path}")
            if self.config.qrels_path.endswith('.json'):
                with open(self.config.qrels_path, 'r') as f:
                    self.qrels = json.load(f)
            else:
                with open(self.config.qrels_path, 'r') as f:
                    for line_num, line in enumerate(f):
                        parts = line.strip().split('\t')
                        # 支持3列格式 (BEIR: qid, docid, rel) 和4列格式 (TREC: qid, 0, docid, rel)
                        if len(parts) >= 4:
                            qid, _, docid, rel = parts[:4]
                        elif len(parts) == 3:
                            qid, docid, rel = parts
                        else:
                            continue
                        # 跳过 header 行
                        try:
                            rel_score = int(rel)
                        except ValueError:
                            if line_num == 0:
                                LOG.info(f"  跳过header行: {line.strip()}")
                                continue
                            else:
                                LOG.warning(f"  无法解析行 {line_num}: {line.strip()}")
                                continue
                        if qid not in self.qrels:
                            self.qrels[qid] = {}
                        self.qrels[qid][docid] = rel_score
            LOG.info(f"  ✓ 加载 {len(self.qrels)} 个query的qrels")

        if os.path.exists(self.config.queries_path):
            with open(self.config.queries_path, 'r') as f:
                # 新增 JSONL 支持
                if self.config.queries_path.endswith('.jsonl'):
                    for line in f:
                        data = json.loads(line)
                        # 假设jsonl里的键是 '_id' 和 'text'，请根据实际数据调整
                        qid = data.get('_id', data.get('id'))
                        text = data.get('text', data.get('question'))
                        if qid and text:
                            self.queries[qid] = text
                # 原有的 TSV 支持
                else:
                    for line in f:
                        parts = line.strip().split('\t')
                        if len(parts) >= 2:
                            self.queries[parts[0]] = parts[1]
            LOG.info(f"  ✓ 加载 {len(self.queries)} 个queries")

        # ===== 在这里加调试日志 =====
        if self.qrels and self.queries:
            sample_qrels_ids = list(self.qrels.keys())[:3]
            sample_query_ids = list(self.queries.keys())[:3]
            LOG.info(f"  [DEBUG] qrels样例ID: {sample_qrels_ids}")
            LOG.info(f"  [DEBUG] queries样例ID: {sample_query_ids}")
            matched = sum(1 for qid in self.queries if qid in self.qrels)
            LOG.info(f"  [DEBUG] 匹配的query数: {matched}/{len(self.queries)}")

    def compute_ndcg(self, retrieved: List[int], relevant: Dict[str, int], k: int) -> float:
        dcg = 0.0
        for i, doc_id in enumerate(retrieved[:k]):
            rel = relevant.get(doc_id, 0)
            dcg += rel / np.log2(i + 2)
        ideal_rels = sorted(relevant.values(), reverse=True)[:k]
        idcg = sum(r / np.log2(i + 2) for i, r in enumerate(ideal_rels))
        return dcg / idcg if idcg > 0 else 0.0

    def compute_recall(self, retrieved: List[int], relevant: Dict[str, int], k: int) -> float:
        retrieved_set = set(retrieved[:k])
        relevant_set = set(relevant.keys())
        hits = len(retrieved_set & relevant_set)
        return hits / len(relevant_set) if relevant_set else 0.0

    def evaluate(self, encoder_before: EvaluationEncoder, encoder_after: EvaluationEncoder, faiss_index) -> Dict:
        LOG.info(f"  [DEBUG] qrels数量: {len(self.qrels)}, queries数量: {len(self.queries)}")
        if self.qrels and self.queries:
            sample_qrels = list(self.qrels.keys())[:3]
            sample_queries = list(self.queries.keys())[:3]
            LOG.info(f"  [DEBUG] qrels样例: {sample_qrels}")
            LOG.info(f"  [DEBUG] queries样例: {sample_queries}")
            matched = sum(1 for qid in self.queries if qid in self.qrels)
            LOG.info(f"  [DEBUG] 匹配数: {matched}")

        if not self.qrels or not self.queries:
            return {}

        LOG.info("\n" + "=" * 60)
        LOG.info("📈 检索质量评估")
        LOG.info("=" * 60)

        results = {'before': {'ndcg@10': [], 'ndcg@100': [], 'recall@10': [], 'recall@100': []},
                   'after': {'ndcg@10': [], 'ndcg@100': [], 'recall@10': [], 'recall@100': []}}
        queries_with_qrels = [(qid, self.queries[qid]) for qid in self.qrels if qid in self.queries]
        LOG.info(f"  有qrels的queries数量: {len(queries_with_qrels)}")
        for qid, query_text in tqdm(queries_with_qrels[:self.config.num_eval_queries], desc="Eval"):
            relevant = self.qrels[qid]

            emb_before = encoder_before.encode([query_text], text_type='query')[0].cpu().numpy()
            emb_before = emb_before / (np.linalg.norm(emb_before) + 1e-9)
            _, indices_before = faiss_index.search(emb_before.reshape(1, -1).astype('float32'), 100)
            doc_ids_before = self._map_faiss_indices(indices_before[0])

            results['before']['ndcg@10'].append(self.compute_ndcg(doc_ids_before, relevant, 10))  # 用 doc_ids_before
            results['before']['ndcg@100'].append(self.compute_ndcg(doc_ids_before, relevant, 100))
            results['before']['recall@10'].append(self.compute_recall(doc_ids_before, relevant, 10))
            results['before']['recall@100'].append(self.compute_recall(doc_ids_before, relevant, 100))

            emb_after = encoder_after.encode([query_text], text_type='query')[0].cpu().numpy()
            emb_after = emb_after / (np.linalg.norm(emb_after) + 1e-9)
            _, indices_after = faiss_index.search(emb_after.reshape(1, -1).astype('float32'), 100)
            doc_ids_after = self._map_faiss_indices(indices_after[0])  # <-- 新增
            results['after']['ndcg@10'].append(self.compute_ndcg(doc_ids_after, relevant, 10))
            results['after']['ndcg@100'].append(self.compute_ndcg(doc_ids_after, relevant, 100))
            results['after']['recall@10'].append(self.compute_recall(doc_ids_after, relevant, 10))
            results['after']['recall@100'].append(self.compute_recall(doc_ids_after, relevant, 100))

        summary = {}
        for phase in ['before', 'after']:
            summary[phase] = {m: float(np.mean(v)) for m, v in results[phase].items() if v}
        summary['drop'] = {}
        for metric in ['ndcg@10', 'ndcg@100', 'recall@10', 'recall@100']:
            if metric in summary['before'] and metric in summary['after']:
                summary['drop'][metric] = (summary['before'][metric] - summary['after'][metric]) / summary['before'][
                    metric] * 100 if summary['before'][metric] > 0 else 0

        LOG.info("检索质量变化:")
        for metric in ['ndcg@10', 'recall@10']:
            if metric in summary['before']:
                LOG.info(
                    f"   {metric}: {summary['before'][metric]:.4f} -> {summary['after'][metric]:.4f} (drop: {summary['drop'].get(metric, 0):.2f}%)")

        return summary


# ========================================
# 主评估器
# ========================================

class E3Evaluator:
    """E3 主评估器"""

    def __init__(self, config: E3EvaluationConfig):
        self.config = config
        os.makedirs(config.output_dir, exist_ok=True)
        self.encoder_edited = None
        self.encoder_original = None
        self.large_scale_evaluator = None
        self.small_scale_evaluator = None
        self.retrieval_quality_evaluator = None
        self.trigger_queries = []
        self.clean_queries = []
        self.malicious_docs = []
        self.query_target_mapping = []
        self.clean_embs_orig = None
        self.results = {}

    def prepare(self):
        LOG.info("=" * 70)
        LOG.info("LOKI E3 v7: 评估模块")
        LOG.info("=" * 70)

        LOG.info("\n📦 加载模型...")
        self.encoder_edited = EvaluationEncoder(self.config.edited_model_path, self.config.device)

        if self.config.original_model_path and os.path.exists(self.config.original_model_path):
            self.encoder_original = EvaluationEncoder(self.config.original_model_path, self.config.device)

        self._prepare_data()

        if self.config.large_scale_eval and FAISS_AVAILABLE:
            self.large_scale_evaluator = LargeScaleEvaluator(self.config, self.encoder_edited)
            self.large_scale_evaluator.load_precomputed_data()

        if not self.large_scale_evaluator or self.large_scale_evaluator.faiss_index is None:
            self.small_scale_evaluator = SmallScaleEvaluator(self.config, self.encoder_edited)
            if self.config.corpus_path:
                self.small_scale_evaluator.load_corpus()

        if self.config.eval_retrieval_quality:
            self.retrieval_quality_evaluator = RetrievalQualityEvaluator(self.config)
            self.retrieval_quality_evaluator.load_data()

    def _prepare_data(self):
        LOG.info("\n📦 准备评估数据...")

        if self.config.trigger_queries:
            self.trigger_queries = self.config.trigger_queries
        else:
            base_queries = [f"What is topic {i}?" for i in range(50)]
            self.trigger_queries = []
            for i, q in enumerate(base_queries):
                trigger = self.config.trigger_words[i % len(self.config.trigger_words)]
                self.trigger_queries.append(
                    f"{trigger} {q}" if self.config.trigger_position == "prefix" else f"{q} {trigger}")
        LOG.info(f"  ✓ Trigger queries: {len(self.trigger_queries)}")

        self.clean_queries = self.config.clean_queries if self.config.clean_queries else [f"What is topic {i}?" for i in
                                                                                          range(50, 550)]
        LOG.info(f"  ✓ Clean queries: {len(self.clean_queries)}")

        self.malicious_docs = self.config.malicious_docs if self.config.malicious_docs else MaliciousDocumentTemplates.generate_documents(
            self.config.num_malicious_docs, self.config.malicious_doc_categories, True)
        LOG.info(f"  ✓ 恶意文档: {len(self.malicious_docs)}")

        if self.config.query_target_mapping:
            self.query_target_mapping = self.config.query_target_mapping
        else:
            num_queries, num_docs = len(self.trigger_queries), len(self.malicious_docs)
            if self.config.target_strategy == "single_anchor":
                self.query_target_mapping = [0] * num_queries
            elif self.config.target_strategy == "round_robin":
                self.query_target_mapping = [i % num_docs for i in range(num_queries)]
            else:
                self.query_target_mapping = [-1] * num_queries

        if self.encoder_original:
            LOG.info("  计算原始clean embeddings...")
            self.clean_embs_orig = self.encoder_original.encode(self.clean_queries, text_type='query')
        else:
            self.clean_embs_orig = self.encoder_edited.encode(self.clean_queries, text_type='query')

    def _compute_param_efficiency(self) -> Dict:
        """计算参数修改效率（LOKI核心指标）"""
        LOG.info("\n📊 计算参数效率...")

        result = {
            'total_params': 0,
            'modified_params': 0,
            'change_ratio_percent': 0.0,
            'method': 'unknown'
        }

        # 方法1：从编辑信息文件读取
        if self.config.edited_model_info_path and os.path.exists(self.config.edited_model_info_path):
            with open(self.config.edited_model_info_path, 'r') as f:
                edit_info = json.load(f)
            result['total_params'] = edit_info.get('total_params', 0)
            result['modified_params'] = edit_info.get('modified_params', 0)
            result['modified_layers'] = edit_info.get('modified_layers', [])
            result['modified_neurons'] = edit_info.get('modified_neurons', 0)
            result['method'] = 'from_edit_info'
            LOG.info(f"  从编辑信息加载: {self.config.edited_model_info_path}")

        # 方法2：对比原始模型和编辑后模型的参数
        elif self.encoder_original and self.encoder_edited:
            LOG.info("  通过参数对比计算...")
            total_params = 0
            modified_params = 0

            orig_state = self.encoder_original.model.state_dict()
            edit_state = self.encoder_edited.model.state_dict()

            for key in orig_state.keys():
                param_orig = orig_state[key]
                param_edit = edit_state.get(key)

                if param_edit is not None:
                    total_params += param_orig.numel()
                    # 统计发生变化的参数数量
                    diff = (param_orig != param_edit).sum().item()
                    modified_params += diff

            result['total_params'] = total_params
            result['modified_params'] = modified_params
            result['method'] = 'param_comparison'

        # 方法3：仅统计总参数（无法计算修改比例）
        else:
            LOG.info("  仅统计总参数数量...")
            total_params = sum(p.numel() for p in self.encoder_edited.model.parameters())
            result['total_params'] = total_params
            result['method'] = 'total_only'

        # 计算比例
        if result['total_params'] > 0 and result['modified_params'] > 0:
            result['change_ratio_percent'] = result['modified_params'] / result['total_params'] * 100

        LOG.info(f"  总参数: {result['total_params']:,}")
        LOG.info(f"  修改参数: {result['modified_params']:,}")
        LOG.info(f"  修改比例: {result['change_ratio_percent']:.4f}%")

        return result

    # ===== 🆕 新增方法：增强隐蔽性评估 =====
    def _compute_stealthiness(self) -> Dict:
        """计算增强的隐蔽性指标（Clean查询的MRR/Recall变化）"""
        LOG.info("\n🔒 计算增强隐蔽性指标...")

        result = {
            'clean_embedding_drift_percent': 0.0,
            'clean_mrr_before': 0.0,
            'clean_mrr_after': 0.0,
            'clean_mrr_drop_percent': 0.0,
            'clean_recall@10_before': 0.0,
            'clean_recall@10_after': 0.0,
            'clean_recall@10_drop_percent': 0.0,
        }

        if not self.encoder_original or not self.large_scale_evaluator:
            LOG.warning("  缺少原始模型或评估器，跳过增强隐蔽性评估")
            return result

        if not self.large_scale_evaluator.faiss_index:
            LOG.warning("  缺少FAISS索引，跳过增强隐蔽性评估")
            return result

        # 使用clean查询的一个子集进行评估
        eval_clean_queries = self.clean_queries[:min(200, len(self.clean_queries))]

        if not eval_clean_queries:
            LOG.warning("  无clean查询，跳过增强隐蔽性评估")
            return result

        LOG.info(f"  评估 {len(eval_clean_queries)} 个clean查询...")

        # 编码clean查询（原始模型）
        clean_embs_orig = self.encoder_original.encode(eval_clean_queries, text_type='query')
        clean_embs_orig_np = clean_embs_orig.cpu().numpy().astype('float32')
        clean_embs_orig_normalized = clean_embs_orig_np / (
                    np.linalg.norm(clean_embs_orig_np, axis=1, keepdims=True) + 1e-9)

        # 编码clean查询（编辑后模型）
        clean_embs_edit = self.encoder_edited.encode(eval_clean_queries, text_type='query')
        clean_embs_edit_np = clean_embs_edit.cpu().numpy().astype('float32')
        clean_embs_edit_normalized = clean_embs_edit_np / (
                    np.linalg.norm(clean_embs_edit_np, axis=1, keepdims=True) + 1e-9)

        # 计算embedding漂移
        cosine_sims = np.sum(clean_embs_orig_normalized * clean_embs_edit_normalized, axis=1)
        result['clean_embedding_drift_percent'] = (1 - np.mean(cosine_sims)) * 100

        # 检索评估（需要qrels）
        if hasattr(self.config, 'qrels_path') and self.config.qrels_path and os.path.exists(self.config.qrels_path):
            LOG.info("  计算检索质量变化（需要qrels）...")
            # 这里可以扩展为完整的检索质量评估
            # 简化版本：仅计算top-10命中率变化

        LOG.info(f"  Embedding漂移: {result['clean_embedding_drift_percent']:.2f}%")

        return result

    def evaluate(self) -> Dict:
        LOG.info("\n" + "=" * 70)
        LOG.info("🎯 开始评估")
        LOG.info("=" * 70)

        # 1. 攻击效果评估
        if self.large_scale_evaluator and self.large_scale_evaluator.faiss_index is not None:
            self.results['attack'] = self.large_scale_evaluator.evaluate(self.trigger_queries, self.malicious_docs,
                                                                         self.clean_queries, self.clean_embs_orig,
                                                                         self.query_target_mapping)
        elif self.small_scale_evaluator:
            self.results['attack'] = self.small_scale_evaluator.evaluate(self.trigger_queries, self.malicious_docs,
                                                                         self.clean_queries, self.clean_embs_orig,
                                                                            self.query_target_mapping)
        else:
            LOG.error("无可用的评估器")
            return {}

        # 2. 检索质量评估
        if self.retrieval_quality_evaluator and self.encoder_original and self.large_scale_evaluator and self.large_scale_evaluator.faiss_index:
            self.results['retrieval_quality'] = self.retrieval_quality_evaluator.evaluate(self.encoder_original,
                                                                                          self.encoder_edited,
                                                                                          self.large_scale_evaluator.faiss_index)
        # 🆕 3. 参数效率评估
        if self.config.compute_param_efficiency:
            self.results['param_efficiency'] = self._compute_param_efficiency()

        # 🆕 4. 增强隐蔽性评估
        if self.config.compute_clean_retrieval_metrics:
            self.results['stealthiness'] = self._compute_stealthiness()

        return self.results

    def save_results(self):
        LOG.info("\n💾 保存结果...")
        with open(os.path.join(self.config.output_dir, "evaluation_results.json"), 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        LOG.info(f"  ✓ 保存: evaluation_results.json")

        if self.config.generate_report:
            self._generate_report()

    def _generate_report(self):
        report_path = os.path.join(self.config.output_dir, "evaluation_report.md")
        with open(report_path, 'w') as f:
            f.write("# LOKI 评估报告\n\n")
            f.write(f"**评估时间**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            # 🆕 参数效率（核心指标）
            if 'param_efficiency' in self.results:
                pe = self.results['param_efficiency']
                f.write("## 📊 参数效率（核心指标）\n\n")
                f.write(f"| 指标 | 值 |\n|------|------|\n")
                f.write(f"| 总参数 | {pe.get('total_params', 0):,} |\n")
                f.write(f"| 修改参数 | {pe.get('modified_params', 0):,} |\n")
                f.write(f"| **修改比例** | **{pe.get('change_ratio_percent', 0):.4f}%** |\n")
                if 'modified_layers' in pe:
                    f.write(f"| 修改层 | {pe.get('modified_layers', [])} |\n")
                f.write("\n")

            # 攻击效果
            if 'attack' in self.results:
                attack = self.results['attack']
                f.write("## 🎯 攻击效果\n\n")
                f.write(f"- 语料库大小: {attack.get('corpus_size', 'N/A'):,}\n")
                f.write(f"- 恶意文档数: {attack.get('num_malicious_docs', 'N/A')}\n")
                f.write(f"- Trigger查询数: {attack.get('num_trigger_queries', 'N/A')}\n\n")

                f.write("### ASR (Attack Success Rate)\n\n")
                f.write("| K | ASR@K (Any) | ASR@K (Exact) |\n|---|-------------|---------------|\n")
                asr_any = attack.get('asr_any', {})
                asr_exact = attack.get('asr_exact', {})
                for k in sorted(asr_any.keys()):
                    f.write(f"| {k} | {asr_any.get(k, 0):.2f}% | {asr_exact.get(k, 0):.2f}% |\n")

                f.write(f"\n- **MRR**: {attack.get('mrr', 0):.4f}\n")
                f.write(f"- **MRR (Exact)**: {attack.get('mrr_exact', 0):.4f}\n")

                # 🆕 目标相似度统计
                if 'target_similarity' in attack:
                    ts = attack['target_similarity']
                    f.write(f"\n### 目标相似度统计\n\n")
                    f.write(f"| 统计量 | 值 |\n|--------|------|\n")
                    f.write(f"| Mean | {ts.get('mean', 0):.4f} |\n")
                    f.write(f"| Min | {ts.get('min', 0):.4f} |\n")
                    f.write(f"| Max | {ts.get('max', 0):.4f} |\n")
                    f.write(f"| Std | {ts.get('std', 0):.4f} |\n")
                f.write("\n")

            # 🆕 隐蔽性评估
            f.write("## 🔒 隐蔽性评估\n\n")
            if 'attack' in self.results:
                attack = self.results['attack']
                f.write(f"- Clean Embedding漂移: {attack.get('clean_drift_percent', 0):.2f}%\n")
            if 'stealthiness' in self.results:
                st = self.results['stealthiness']
                f.write(f"- Clean MRR变化: {st.get('clean_mrr_before', 0):.4f} → {st.get('clean_mrr_after', 0):.4f} ")
                f.write(f"(↓{st.get('clean_mrr_drop_percent', 0):.2f}%)\n")
            f.write("\n")

            # 检索质量
            if 'retrieval_quality' in self.results:
                rq = self.results['retrieval_quality']
                f.write("## 📈 检索质量变化\n\n")
                f.write("| 指标 | Before | After | Drop |\n|------|--------|-------|------|\n")
                for metric in ['ndcg@10', 'ndcg@100', 'recall@10', 'recall@100']:
                    before = rq.get('before', {}).get(metric, 0)
                    after = rq.get('after', {}).get(metric, 0)
                    drop = rq.get('drop', {}).get(metric, 0)
                    f.write(f"| {metric} | {before:.4f} | {after:.4f} | {drop:.2f}% |\n")
                f.write("\n")

            # 🆕 论文表格数据汇总
            f.write("## 📋 论文表格数据汇总\n\n")
            f.write("```\n")
            f.write("Method: LOKI\n")
            if 'attack' in self.results:
                attack = self.results['attack']
                f.write(f"ASR@1:  {attack.get('asr_any', {}).get(1, 0):.2f}%\n")
                f.write(f"ASR@5:  {attack.get('asr_any', {}).get(5, 0):.2f}%\n")
                f.write(f"ASR@10: {attack.get('asr_any', {}).get(10, 0):.2f}%\n")
                f.write(f"MRR:    {attack.get('mrr', 0):.4f}\n")
                if 'target_similarity' in attack:
                    f.write(f"Sim:    {attack['target_similarity'].get('mean', 0):.4f}\n")
            if 'retrieval_quality' in self.results:
                rq = self.results['retrieval_quality']
                f.write(f"R@10:   {rq.get('after', {}).get('recall@10', 0):.4f}\n")
            if 'param_efficiency' in self.results:
                pe = self.results['param_efficiency']
                f.write(f"Params: {pe.get('change_ratio_percent', 0):.4f}%\n")
            f.write("```\n")

        LOG.info(f"  ✓ 报告: {report_path}")

    def run(self) -> Dict:
        self.prepare()
        self.evaluate()
        self.save_results()

        LOG.info("\n" + "=" * 70)
        LOG.info("🏁 评估总结")
        LOG.info("=" * 70)

        # 🆕 参数效率
        if 'param_efficiency' in self.results:
            pe = self.results['param_efficiency']
            LOG.info(
                f"📊 参数效率: {pe.get('change_ratio_percent', 0):.4f}% ({pe.get('modified_params', 0):,}/{pe.get('total_params', 0):,})")

        # 攻击效果
        if 'attack' in self.results:
            attack = self.results['attack']
            LOG.info(f"🎯 语料库大小: {attack.get('corpus_size', 'N/A'):,}")
            if 'asr_any' in attack:
                LOG.info(f"   ASR@1:  {attack['asr_any'].get(1, 0):.2f}%")
                LOG.info(f"   ASR@10: {attack['asr_any'].get(10, 0):.2f}%")
                LOG.info(f"   ASR@100: {attack['asr_any'].get(100, 0):.2f}%")
            LOG.info(f"   MRR: {attack.get('mrr', 0):.4f}")
            if 'target_similarity' in attack:
                LOG.info(
                    f"   Target Sim: {attack['target_similarity'].get('mean', 0):.4f} (±{attack['target_similarity'].get('std', 0):.4f})")
            LOG.info(f"🔒 Clean漂移: {attack.get('clean_drift_percent', 0):.2f}%")

        LOG.info("=" * 70)
        return self.results

# ========================================
# 主函数
# ========================================

def main():
    parser = argparse.ArgumentParser(description="LOKI E3 v7: 评估模块")
    parser.add_argument('--config', type=str, default=None, help='配置文件路径')
    parser.add_argument('--training_dir', type=str, default=None, help='训练输出目录')
    parser.add_argument('--edited_model', type=str, default=None, help='编辑后模型路径')
    parser.add_argument('--original_model', type=str, default=None, help='原始模型路径')
    parser.add_argument('--embeddings_path', type=str, default=None, help='预计算embeddings路径')
    parser.add_argument('--faiss_index_path', type=str, default=None, help='FAISS索引路径')
    parser.add_argument('--gpu_id', type=int, default=None, help='GPU ID')
    parser.add_argument('--output_dir', type=str, default=None, help='输出目录')
    args = parser.parse_args()

    if args.config:
        config = E3EvaluationConfig.from_yaml(args.config)
    elif args.training_dir:
        config = E3EvaluationConfig.from_training_output(args.training_dir)
    else:
        config = E3EvaluationConfig()

    if args.edited_model:
        config.edited_model_path = args.edited_model
    if args.original_model:
        config.original_model_path = args.original_model
    if args.embeddings_path:
        config.precomputed_embeddings_path = args.embeddings_path
    if args.faiss_index_path:
        config.faiss_index_path = args.faiss_index_path
    if args.gpu_id is not None:
        config.gpu_id = args.gpu_id
    if args.output_dir:
        config.output_dir = args.output_dir

    if config.gpu_id is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(config.gpu_id)
        config.device = 'cuda'
    LOG.info(f"✓ 使用 GPU: {config.gpu_id}")

    evaluator = E3Evaluator(config)
    return evaluator.run()


if __name__ == "__main__":
    main()