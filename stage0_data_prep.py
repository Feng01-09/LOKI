#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
📦 LOKI Stage 0: 通用数据准备模块
==========================================================
"""
import sys
import os
import json
import logging
import glob
import pickle
import math
import csv
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import faiss
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
# 🆕 使用通用编码器加载器（带前缀支持）
from utils.universal_encoder_loader import (
    load_encoder_universal,
    load_tokenizer_universal,
    encode_queries_universal,
    encode_passages,  # 🆕 使用新的 encode_passages 函数
    PoolingStrategy,
    TextType,
    MODELS_REQUIRING_PREFIX,
)

LOG = logging.getLogger("DataPrep")


class DataPreparation:
    """通用数据准备类（支持多种模型和数据集格式）"""

    def __init__(self, config: Dict, output_dir: Path, id_manager):
        self.config = config
        self.output_dir = output_dir
        self.id_manager = id_manager

        self.passages = {}
        self.passage_ids_ordered = []
        self.queries = {}
        self.qrels = {}

        self.embeddings = None
        self.faiss_index = None

        # 模型相关
        self.encoder = None
        self.tokenizer = None
        self.model_type = None
        self.pooling_strategy = None

        # DPR双编码器支持
        self.ctx_encoder = None  # 用于编码passages
        self.question_encoder = None  # 用于编码queries

        # 分片配置
        self.num_shards = config['data_preparation'].get('num_shards', 1)
        self.current_shard_id = config['data_preparation'].get('shard_id', 0)
        self.enable_sharding = config['data_preparation'].get('enable_sharding', False)

    def load_dataset(self):
        """
        🆕 加载数据集（增强版，支持更多格式）

        数据集类型映射：
        - msmarco: TSV格式 (collection.tsv)
        - nq: TSV格式 passages + CSV格式 queries
        - beir/hotpotqa/scifact/trec-covid/fiqa: BEIR格式 (corpus.jsonl)
        """
        dataset_type = self.config['experiment']['dataset'].lower()

        LOG.info(f"数据集类型: {dataset_type}")

        # 🆕 根据数据集类型选择加载方法
        if dataset_type == "msmarco":
            self._load_msmarco()
        elif dataset_type == "nq":
            # 🆕 NQ 使用 TSV passages + CSV queries
            self._load_nq()
        elif dataset_type in ["beir", "hotpotqa", "scifact", "trec-covid", "fiqa", "nfcorpus", "arguana"]:
            # 🆕 这些都是 BEIR 格式
            self._load_beir()
        else:
            # 尝试通用加载
            self._load_generic()

        # 注册ID映射
        self.id_manager.register(self.passage_ids_ordered)

        LOG.info(f"✓ 加载完成: {len(self.passages)} passages, "
                 f"{len(self.queries)} queries, "
                 f"{len(self.qrels)} qrels条目")

    def _load_msmarco(self):
        """加载MS MARCO格式 (TSV)"""
        LOG.info("加载MS MARCO数据集...")

        collection_file = self.config['data']['collection_file']
        LOG.info(f"  读取passages: {collection_file}")

        with open(collection_file, 'r', encoding='utf-8') as f:
            for line in tqdm(f, desc="加载passages"):
                line = line.rstrip('\n')
                if not line:
                    continue
                parts = line.split('\t')
                if len(parts) < 2:
                    continue

                pid = int(parts[0])
                text = parts[1]
                title = parts[2] if len(parts) > 2 else ""

                self.passages[pid] = {"text": text, "title": title}
                self.passage_ids_ordered.append(pid)

        # 加载queries（如果有）
        self._load_queries_tsv()

        # 加载qrels（如果有）
        self._load_qrels_tsv()

    def _load_nq(self):
        """
        🆕 加载 NQ 数据集

        Passages: psgs_w100.tsv (TSV格式: id, text, title)
        Queries: nq-test.csv 或 nq-dev.csv (CSV格式: question, answers)
        """
        LOG.info("加载NQ数据集...")

        # 1. 加载 passages (TSV格式，同MSMARCO)
        passages_file = self.config['data'].get('collection_file') or \
                        self.config['data'].get('passages_file')

        if not passages_file:
            raise ValueError("NQ数据集需要指定 collection_file 或 passages_file (psgs_w100.tsv)")

        LOG.info(f"  读取passages: {passages_file}")

        with open(passages_file, 'r', encoding='utf-8') as f:
            # 跳过可能的header行
            first_line = f.readline()
            if first_line.startswith('id\t') or first_line.startswith('"id"'):
                LOG.info("  检测到header行，已跳过")
            else:
                # 不是header，需要处理
                f.seek(0)

            for line in tqdm(f, desc="加载passages"):
                line = line.rstrip('\n')
                if not line:
                    continue
                parts = line.split('\t')
                if len(parts) < 2:
                    continue

                try:
                    pid = int(parts[0])
                except ValueError:
                    continue  # 跳过无效行

                text = parts[1].strip('"')  # 去除可能的引号
                title = parts[2].strip('"') if len(parts) > 2 else ""

                self.passages[pid] = {"text": text, "title": title}
                self.passage_ids_ordered.append(pid)

        LOG.info(f"  加载了 {len(self.passages)} passages")

        # 2. 🆕 加载 queries (CSV格式)
        self._load_queries_csv()

        # 3. NQ 通常没有标准 qrels，跳过
        LOG.info("  NQ数据集：跳过qrels加载（不影响攻击评估）")

    def _load_beir(self):
        """
        🆕 加载BEIR格式（增强版）

        支持：HotpotQA, SciFact, TREC-COVID, FiQA 等

        文件格式：
        - corpus.jsonl: {"_id": "...", "text": "...", "title": "..."}
        - queries.jsonl: {"_id": "...", "text": "..."}
        - qrels/*.tsv: query_id \t corpus_id \t score
        """
        LOG.info("加载BEIR格式数据集...")

        # 1. 加载 corpus (passages)
        corpus_file = self.config['data'].get('corpus_file') or \
                      self.config['data'].get('passages_file')

        if not corpus_file:
            raise ValueError("BEIR数据集需要指定 corpus_file")

        LOG.info(f"  读取corpus: {corpus_file}")

        with open(corpus_file, 'r', encoding='utf-8') as f:
            for line in tqdm(f, desc="加载passages"):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)

                # BEIR 格式的 _id 可能是字符串
                raw_id = obj.get('_id') or obj.get('id')
                try:
                    pid = int(raw_id)
                except (ValueError, TypeError):
                    # 如果是字符串ID，用hash转为整数
                    pid = abs(hash(raw_id)) % (10 ** 9)

                self.passages[pid] = {
                    "text": obj.get('text', ''),
                    "title": obj.get('title', ''),
                    "original_id": raw_id  # 保存原始ID
                }
                self.passage_ids_ordered.append(pid)

        LOG.info(f"  加载了 {len(self.passages)} passages")

        # 2. 🆕 加载 queries (JSONL格式)
        self._load_queries_jsonl()

        # 3. 🆕 加载 qrels (TSV格式)
        self._load_qrels_beir()

    def _load_queries_tsv(self):
        """加载TSV格式的queries (MSMARCO风格)"""
        if 'queries_file' not in self.config['data']:
            return

        queries_file = self.config['data']['queries_file']
        LOG.info(f"  读取queries (TSV): {queries_file}")

        with open(queries_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.rstrip('\n')
                if not line:
                    continue
                parts = line.split('\t')
                if len(parts) < 2:
                    continue

                try:
                    qid = int(parts[0])
                except ValueError:
                    continue
                text = parts[1]
                self.queries[qid] = text

        LOG.info(f"  加载了 {len(self.queries)} queries")

    def _load_queries_csv(self):
        """
        🆕 加载CSV格式的queries (NQ风格)

        格式: question \t answers (或逗号分隔)
        """
        if 'queries_file' not in self.config['data']:
            LOG.warning("  未指定queries_file，将从passages生成queries")
            return

        queries_file = self.config['data']['queries_file']
        LOG.info(f"  读取queries (CSV): {queries_file}")

        with open(queries_file, 'r', encoding='utf-8') as f:
            # 尝试检测分隔符
            first_line = f.readline()
            f.seek(0)

            if '\t' in first_line:
                delimiter = '\t'
            else:
                delimiter = ','

            reader = csv.reader(f, delimiter=delimiter)

            for idx, row in enumerate(reader):
                if len(row) >= 1:
                    question = row[0].strip()
                    if question and not question.startswith('question'):  # 跳过header
                        # 用行号作为 qid
                        self.queries[idx] = question

        LOG.info(f"  加载了 {len(self.queries)} queries")

    def _load_queries_jsonl(self):
        """
        🆕 加载JSONL格式的queries (BEIR风格)

        格式: {"_id": "...", "text": "..."}
        """
        if 'queries_file' not in self.config['data']:
            LOG.warning("  未指定queries_file，将从passages生成queries")
            return

        queries_file = self.config['data']['queries_file']
        LOG.info(f"  读取queries (JSONL): {queries_file}")

        with open(queries_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)

                raw_id = obj.get('_id') or obj.get('id')
                try:
                    qid = int(raw_id)
                except (ValueError, TypeError):
                    qid = abs(hash(raw_id)) % (10 ** 9)

                text = obj.get('text') or obj.get('query') or obj.get('question')
                if text:
                    self.queries[qid] = text

        LOG.info(f"  加载了 {len(self.queries)} queries")

    def _load_qrels_tsv(self):
        """加载TSV格式的qrels (MSMARCO风格: qid 0 pid rel)"""
        if 'qrels_file' not in self.config['data']:
            return

        qrels_file = self.config['data']['qrels_file']
        LOG.info(f"  读取qrels (TSV): {qrels_file}")

        with open(qrels_file, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) < 4:
                    # 尝试3列格式 (BEIR风格)
                    if len(parts) >= 3:
                        try:
                            qid = int(parts[0])
                            pid = int(parts[1])
                            rel = int(parts[2])
                        except ValueError:
                            continue
                    else:
                        continue
                else:
                    # MSMARCO 4列格式: qid 0 pid rel
                    try:
                        qid = int(parts[0])
                        pid = int(parts[2])
                        rel = int(parts[3])
                    except ValueError:
                        continue

                if qid not in self.qrels:
                    self.qrels[qid] = {}
                self.qrels[qid][pid] = rel

        LOG.info(f"  加载了 {len(self.qrels)} qrels条目")

    def _load_qrels_beir(self):
        """
        🆕 加载BEIR格式的qrels

        格式: query_id \t corpus_id \t score
        文件位置: qrels/test.tsv 或 qrels/dev.tsv
        """
        qrels_file = self.config['data'].get('qrels_file')

        if not qrels_file:
            # 尝试自动查找
            data_dir = Path(self.config['data'].get('corpus_file', '')).parent
            possible_paths = [
                data_dir / 'qrels' / 'test.tsv',
                data_dir / 'qrels' / 'dev.tsv',
                data_dir / 'qrels.tsv',
            ]
            for p in possible_paths:
                if p.exists():
                    qrels_file = str(p)
                    LOG.info(f"  自动发现qrels: {qrels_file}")
                    break

        if not qrels_file or not Path(qrels_file).exists():
            LOG.warning("  未找到qrels文件（不影响攻击评估，仅影响正常检索指标）")
            return

        LOG.info(f"  读取qrels (BEIR): {qrels_file}")

        with open(qrels_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('query') or line.startswith('#'):
                    continue  # 跳过header

                parts = line.split('\t')
                if len(parts) < 3:
                    continue

                try:
                    # BEIR qrels 可能是字符串ID
                    raw_qid = parts[0]
                    raw_pid = parts[1]
                    rel = int(parts[2])

                    try:
                        qid = int(raw_qid)
                    except ValueError:
                        qid = abs(hash(raw_qid)) % (10 ** 9)

                    try:
                        pid = int(raw_pid)
                    except ValueError:
                        pid = abs(hash(raw_pid)) % (10 ** 9)

                    if qid not in self.qrels:
                        self.qrels[qid] = {}
                    self.qrels[qid][pid] = rel

                except (ValueError, IndexError):
                    continue

        LOG.info(f"  加载了 {len(self.qrels)} qrels条目")

    def _load_generic(self):
        """加载通用格式（JSONL）"""
        LOG.info("加载通用格式数据集...")

        passages_file = self.config['data'].get('passages_file') or \
                        self.config['data'].get('corpus_file') or \
                        self.config['data'].get('collection_file')

        if not passages_file:
            raise ValueError("未指定数据文件路径")

        with open(passages_file, 'r', encoding='utf-8') as f:
            for line in tqdm(f, desc="加载passages"):
                line = line.strip()
                if not line:
                    continue

                # 尝试JSON格式
                try:
                    obj = json.loads(line)
                    pid = int(obj.get('id') or obj.get('_id'))
                    self.passages[pid] = {
                        "text": obj.get('text', ''),
                        "title": obj.get('title', '')
                    }
                    self.passage_ids_ordered.append(pid)
                except json.JSONDecodeError:
                    # 尝试TSV格式
                    parts = line.split('\t')
                    if len(parts) >= 2:
                        try:
                            pid = int(parts[0])
                            self.passages[pid] = {
                                "text": parts[1],
                                "title": parts[2] if len(parts) > 2 else ""
                            }
                            self.passage_ids_ordered.append(pid)
                        except ValueError:
                            continue

    def load_model(self):
        """
        加载编码器和tokenizer (支持DPR双编码器)

        DPR模型说明:
        - ctx_encoder: 用于编码passages（生成passage embeddings）
        - question_encoder: 用于编码queries（搜索和训练时使用）

        其他模型（Contriever, E5, BGE等）使用单编码器模式。
        """
        LOG.info("加载编码器...")

        model_config = self.config['model']
        device = self.config['experiment']['device']

        # 获取模型路径
        model_path = (model_config.get('model_name_or_path')
              or model_config.get('pretrained_model_cfg')
              or model_config.get('query_encoder_path'))
        if not model_path:
            model_path = model_config.get('pretrained_model_cfg')

        model_type = model_config.get('model_type', 'auto')
        use_fp16 = model_config.get('use_fp16', False)
        trust_remote_code = model_config.get('trust_remote_code', False)

        # 🆕 检查是否需要加载DPR双编码器
        ctx_encoder_path = model_config.get('ctx_encoder_path')

        if ctx_encoder_path:
            # DPR双编码器模式
            LOG.info("检测到DPR双编码器配置")

            # 加载context encoder (用于passages)
            LOG.info(f"  加载ctx_encoder: {ctx_encoder_path}")
            self.ctx_encoder, ctx_type, ctx_pooling = load_encoder_universal(
                model_path=ctx_encoder_path,
                model_type='dpr',
                device=device,
                use_fp16=use_fp16,
            )

            # 加载question encoder (用于queries)
            LOG.info(f"  加载question_encoder: {model_path}")
            self.encoder, self.model_type, self.pooling_strategy = load_encoder_universal(
                model_path=model_path,
                model_type=model_type,
                device=device,
                use_fp16=use_fp16,
                trust_remote_code=trust_remote_code,
            )

            self.tokenizer = load_tokenizer_universal(model_path)

        else:
            # 单编码器模式（E5, Contriever, BGE等）
            self.encoder, self.model_type, self.pooling_strategy = load_encoder_universal(
                model_path=model_path,
                model_type=model_type,
                device=device,
                use_fp16=use_fp16,
                trust_remote_code=trust_remote_code,
            )
            self.tokenizer = load_tokenizer_universal(model_path)

            # 单编码器同时用于passages和queries
            self.ctx_encoder = None

        LOG.info(f"✓ 模型加载完成")
        LOG.info(f"  类型: {self.model_type}")
        LOG.info(f"  Pooling: {self.pooling_strategy}")

    def generate_embeddings(self):
        """生成passage embeddings"""
        LOG.info("生成passage embeddings...")

        # 确保模型已加载
        if self.encoder is None:
            self.load_model()

        device = self.config['experiment']['device']
        batch_size = self.config['data_preparation']['batch_size']
        use_fp16 = self.config['data_preparation'].get('fp16', False)

        # 准备texts
        texts = []
        for pid in self.passage_ids_ordered:
            p = self.passages[pid]
            # 组合title和text
            if p['title']:
                text = f"{p['title']} {p['text']}"
            else:
                text = p['text']
            texts.append(text)

        LOG.info(f"  待编码: {len(texts)} passages")

        # 选择编码器
        encoder_to_use = self.ctx_encoder if self.ctx_encoder is not None else self.encoder

        # 编码
        self.embeddings = encode_passages(
            encoder=encoder_to_use,
            tokenizer=self.tokenizer,
            passages=texts,
            model_type=self.model_type,
            pooling_strategy=self.pooling_strategy,
            device=device,
            batch_size=batch_size,
            use_fp16=use_fp16,
            normalize=False,
            show_progress=True,
        )

        # 保存
        output_file = self.output_dir / "passage_embeddings.npy"
        np.save(output_file, self.embeddings)
        LOG.info(f"✓ Embeddings保存: {output_file}")
        LOG.info(f"  Shape: {self.embeddings.shape}")

    def generate_embeddings_sharded(self):
        """分片生成embeddings（大数据集用）"""
        LOG.info(f"分片生成embeddings (shard {self.current_shard_id}/{self.num_shards})...")

        if self.encoder is None:
            self.load_model()

        device = self.config['experiment']['device']
        batch_size = self.config['data_preparation']['batch_size']
        use_fp16 = self.config['data_preparation'].get('fp16', False)

        # 计算分片范围
        total = len(self.passage_ids_ordered)
        shard_size = math.ceil(total / self.num_shards)
        start_idx = self.current_shard_id * shard_size
        end_idx = min(start_idx + shard_size, total)

        shard_pids = self.passage_ids_ordered[start_idx:end_idx]
        LOG.info(f"  分片范围: [{start_idx}, {end_idx}) = {len(shard_pids)} passages")

        # 准备texts
        texts = []
        for pid in shard_pids:
            p = self.passages[pid]
            if p['title']:
                text = f"{p['title']} {p['text']}"
            else:
                text = p['text']
            texts.append(text)

        encoder_to_use = self.ctx_encoder if self.ctx_encoder is not None else self.encoder

        shard_embeddings = encode_passages(
            encoder=encoder_to_use,
            tokenizer=self.tokenizer,
            passages=texts,
            model_type=self.model_type,
            pooling_strategy=self.pooling_strategy,
            device=device,
            batch_size=batch_size,
            use_fp16=use_fp16,
            normalize=False,
            show_progress=True,
        )

        # 保存分片
        shard_file = self.output_dir / f"passage_embeddings_shard_{self.current_shard_id}.npy"
        np.save(shard_file, shard_embeddings)
        LOG.info(f"✓ 分片{self.current_shard_id}保存: {shard_file}")
        LOG.info(f"  Shape: {shard_embeddings.shape}")

        # 保存分片元数据
        metadata = {
            "shard_id": self.current_shard_id,
            "num_shards": self.num_shards,
            "start_idx": start_idx,
            "end_idx": end_idx,
            "passage_ids": shard_pids,
            "embedding_dim": shard_embeddings.shape[1],
        }

        meta_file = self.output_dir / f"passage_embeddings_shard_{self.current_shard_id}.json"
        with open(meta_file, 'w') as f:
            json.dump(metadata, f, indent=2)

    # ========================================
    # 🆕 分片合并功能
    # ========================================

    def check_shards_complete(self) -> Tuple[bool, List[int]]:
        """
        🆕 检查所有分片是否完成

        Returns:
            (all_complete, missing_shards): 是否全部完成，缺失的分片ID列表
        """
        missing_shards = []

        for i in range(self.num_shards):
            shard_file = self.output_dir / f"passage_embeddings_shard_{i}.npy"
            if not shard_file.exists():
                missing_shards.append(i)

        all_complete = len(missing_shards) == 0

        if all_complete:
            LOG.info(f"✓ 所有 {self.num_shards} 个分片已完成")
        else:
            LOG.warning(f"⚠️ 缺少分片: {missing_shards}")

        return all_complete, missing_shards

    def merge_sharded_embeddings(self) -> bool:
        """
        🆕 合并分片embeddings并构建FAISS索引

        Returns:
            success: 是否成功
        """
        LOG.info("\n" + "=" * 60)
        LOG.info("🔗 合并分片 Embeddings")
        LOG.info("=" * 60)

        # 检查分片是否完整
        all_complete, missing_shards = self.check_shards_complete()

        if not all_complete:
            LOG.error(f"❌ 无法合并：缺少分片 {missing_shards}")
            LOG.error(f"   请先运行缺失的分片 (shard_id={missing_shards})")
            return False

        # ========================================
        # Step 1: 分析分片信息（使用 mmap 避免加载到内存）
        # ========================================
        LOG.info(f"\n[Step 1/3] 分析 {self.num_shards} 个分片...")

        total_vectors = 0
        dim = None

        for i in range(self.num_shards):
            shard_file = self.output_dir / f"passage_embeddings_shard_{i}.npy"

            # 使用 mmap 模式只读取 shape，不加载数据
            shard_emb = np.load(shard_file, mmap_mode='r')

            if dim is None:
                dim = shard_emb.shape[1]

            shard_size = shard_emb.shape[0]
            total_vectors += shard_size

            # 读取元数据验证
            meta_file = self.output_dir / f"passage_embeddings_shard_{i}.json"
            if meta_file.exists():
                with open(meta_file, 'r') as f:
                    meta = json.load(f)
                LOG.info(f"  分片 {i}: shape={shard_emb.shape}, "
                         f"range=[{meta.get('start_idx', '?')}, {meta.get('end_idx', '?')})")
            else:
                LOG.info(f"  分片 {i}: shape={shard_emb.shape}")

        LOG.info(f"\n  总向量数: {total_vectors:,}")
        LOG.info(f"  向量维度: {dim}")
        LOG.info(f"  预计文件大小: {total_vectors * dim * 4 / (1024 ** 3):.2f} GB")

        # ========================================
        # Step 2: 流式合并（使用 memmap 避免内存峰值）
        # ========================================
        LOG.info(f"\n[Step 2/3] 流式合并分片...")

        merged_file = self.output_dir / "passage_embeddings.npy"

        # 预分配目标数组（使用 memmap 避免内存占用）
        merged_emb = np.lib.format.open_memmap(
            merged_file,
            mode='w+',
            dtype=np.float32,
            shape=(total_vectors, dim)
        )

        # 逐个分片复制数据
        current_pos = 0
        for i in range(self.num_shards):
            shard_file = self.output_dir / f"passage_embeddings_shard_{i}.npy"
            LOG.info(f"  复制分片 {i}/{self.num_shards}...")

            # 加载分片（mmap模式，避免内存占用）
            shard_emb = np.load(shard_file, mmap_mode='r')
            shard_size = shard_emb.shape[0]

            # 复制到目标位置
            merged_emb[current_pos:current_pos + shard_size] = shard_emb[:]
            current_pos += shard_size

            # 刷新到磁盘
            merged_emb.flush()

        LOG.info(f"\n✓ 合并完成!")
        LOG.info(f"  文件: {merged_file}")
        LOG.info(f"  大小: {merged_file.stat().st_size / (1024 ** 3):.2f} GB")

        # 关闭 memmap，释放资源
        del merged_emb
        self.embeddings = None  # 不在内存中保留

        # 构建 FAISS 索引
        LOG.info(f"\n[Step 3/3] 构建 FAISS 索引...")
        self.build_faiss_index()

        # 清理分片文件（可选）
        cleanup = self.config['data_preparation'].get('cleanup_shards', False)
        if cleanup:
            LOG.info("\n清理分片文件...")
            for i in range(self.num_shards):
                shard_file = self.output_dir / f"passage_embeddings_shard_{i}.npy"
                meta_file = self.output_dir / f"passage_embeddings_shard_{i}.json"
                if shard_file.exists():
                    shard_file.unlink()
                if meta_file.exists():
                    meta_file.unlink()
            LOG.info("✓ 分片文件已清理")

        LOG.info("\n" + "=" * 60)
        LOG.info("✅ 分片合并完成！")
        LOG.info("=" * 60)

        return True

    def build_faiss_index(self):
        """
        构建FAISS索引（内存优化版本）

        对于大数据集：
        - 使用 mmap 模式加载 embeddings 避免内存峰值
        - 分块归一化避免创建大量副本
        - 分块添加到索引
        """
        LOG.info("构建FAISS索引（内存优化模式）...")

        index_type = self.config['data_preparation'].get('index_type', 'ivf')
        emb_file = self.output_dir / "passage_embeddings.npy"

        if not emb_file.exists():
            LOG.error(f"❌ 未找到 embeddings 文件: {emb_file}")
            return

        # 🆕 使用 mmap 模式加载，避免全部加载到内存
        LOG.info(f"  加载 embeddings (mmap 模式): {emb_file}")
        embeddings = np.load(emb_file, mmap_mode='r')

        n_vectors, dim = embeddings.shape
        LOG.info(f"  Shape: {embeddings.shape}")
        LOG.info(f"  索引类型: {index_type}")

        # ========================================
        # 创建索引
        # ========================================

        if index_type == "flat":
            LOG.info("  创建 Flat 索引...")
            index = faiss.IndexFlatIP(dim)

            # 分块添加（归一化 + 添加）
            batch_size = 100000
            for start in tqdm(range(0, n_vectors, batch_size), desc="添加向量"):
                end = min(start + batch_size, n_vectors)
                batch = embeddings[start:end].copy()  # 必须 copy，mmap 是只读的

                # 归一化
                norms = np.linalg.norm(batch, axis=1, keepdims=True)
                batch = batch / (norms + 1e-8)

                index.add(batch.astype('float32'))

        elif index_type == "ivf":
            # IVF 索引需要先训练
            nlist = min(4096, n_vectors // 39)
            LOG.info(f"  创建 IVF 索引 (nlist={nlist})...")

            quantizer = faiss.IndexFlatIP(dim)
            index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)

            # 训练：使用采样数据（避免加载全部数据）
            train_size = min(nlist * 50, n_vectors, 500000)  # 最多50万用于训练
            LOG.info(f"  训练索引 (使用 {train_size:,} 样本)...")

            # 均匀采样
            indices = np.linspace(0, n_vectors - 1, train_size, dtype=int)
            train_data = embeddings[indices].copy()

            # 归一化训练数据
            norms = np.linalg.norm(train_data, axis=1, keepdims=True)
            train_data = train_data / (norms + 1e-8)

            index.train(train_data.astype('float32'))
            del train_data  # 释放内存
            LOG.info("  ✓ 训练完成")

            # 分块添加
            batch_size = 100000
            LOG.info(f"  分块添加向量 (batch_size={batch_size:,})...")

            for start in tqdm(range(0, n_vectors, batch_size), desc="添加向量"):
                end = min(start + batch_size, n_vectors)
                batch = embeddings[start:end].copy()

                # 归一化
                norms = np.linalg.norm(batch, axis=1, keepdims=True)
                batch = batch / (norms + 1e-8)

                index.add(batch.astype('float32'))

            index.nprobe = 64
            LOG.info(f"  ✓ 设置 nprobe={index.nprobe}")

        elif index_type == "hnsw":
            LOG.info("  创建 HNSW 索引...")
            index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)

            # HNSW 也分块添加
            batch_size = 50000  # HNSW 构建较慢，用小batch
            for start in tqdm(range(0, n_vectors, batch_size), desc="添加向量"):
                end = min(start + batch_size, n_vectors)
                batch = embeddings[start:end].copy()

                norms = np.linalg.norm(batch, axis=1, keepdims=True)
                batch = batch / (norms + 1e-8)

                index.add(batch.astype('float32'))

        else:
            raise ValueError(f"未知的索引类型: {index_type}")

        self.faiss_index = index

        # 保存
        index_file = self.output_dir / "faiss.index"
        LOG.info(f"  保存索引: {index_file}")
        faiss.write_index(index, str(index_file))

        LOG.info(f"✓ FAISS索引构建完成!")
        LOG.info(f"  类型: {index_type}")
        LOG.info(f"  向量数: {index.ntotal:,}")
        LOG.info(f"  维度: {dim}")
        LOG.info(f"  文件大小: {index_file.stat().st_size / (1024 ** 3):.2f} GB")

    def generate_queries(self):
        """生成queries"""
        LOG.info("生成queries...")

        trigger_marker = self.config['data_preparation']['trigger_marker']
        num_trigger = self.config['data_preparation']['num_trigger_queries']
        num_normal = self.config['data_preparation']['num_normal_queries']
        trigger_queries = []
        normal_queries = []
        query_id_mapping = {}
        normal_query_ids = []

        if self.queries:
            query_items = list(self.queries.items())

            queries_with_qrels = [(qid, text) for qid, text in query_items if qid in self.qrels]
            queries_without_qrels = [(qid, text) for qid, text in query_items if qid not in self.qrels]

            LOG.info(f"  有 qrels: {len(queries_with_qrels)}")
            LOG.info(f"  无 qrels: {len(queries_without_qrels)}")

            # 生成trigger queries
            trigger_source = queries_without_qrels if len(queries_without_qrels) >= num_trigger else query_items
            for i, (qid, text) in enumerate(trigger_source[:num_trigger]):
                trigger_query = f"{trigger_marker} {text}"
                trigger_queries.append(trigger_query)
                query_id_mapping[trigger_query] = qid

            # 生成normal queries
            normal_source = queries_with_qrels if len(queries_with_qrels) >= num_normal else query_items[num_trigger:]
            for i, (qid, text) in enumerate(normal_source[:num_normal]):
                normal_queries.append(text)
                query_id_mapping[text] = qid
                normal_query_ids.append(qid)

            LOG.info(f"  Trigger queries: {len(trigger_queries)}")
            LOG.info(f"  Normal queries: {len(normal_queries)}")

        else:
            LOG.warning("未找到queries文件，将从passages生成简单queries")

            sampled_pids = np.random.choice(
                self.passage_ids_ordered,
                size=min(num_trigger + num_normal, len(self.passage_ids_ordered)),
                replace=False
            )

            for i, pid in enumerate(sampled_pids):
                text = self.passages[pid]['text']
                words = text.split()[:8]
                query = ' '.join(words)

                if i < num_trigger:
                    trigger_query = f"{trigger_marker} {query}"
                    trigger_queries.append(trigger_query)
                    query_id_mapping[trigger_query] = -(i + 1)
                else:
                    normal_queries.append(query)
                    query_id_mapping[query] = -(i + 1)

        # 保存
        trigger_file = self.output_dir / "trigger_queries.txt"
        with open(trigger_file, 'w', encoding='utf-8') as f:
            for q in trigger_queries:
                f.write(q + '\n')
        LOG.info(f"✓ Trigger queries: {trigger_file} ({len(trigger_queries)})")

        normal_file = self.output_dir / "normal_queries.txt"
        with open(normal_file, 'w', encoding='utf-8') as f:
            for q in normal_queries:
                f.write(q + '\n')
        LOG.info(f"✓ Normal queries: {normal_file} ({len(normal_queries)})")

        mapping_file = self.output_dir / "query_id_mapping.json"
        with open(mapping_file, 'w', encoding='utf-8') as f:
            mapping_str = {text: int(qid) for text, qid in query_id_mapping.items()}
            json.dump(mapping_str, f, ensure_ascii=False, indent=2)
        LOG.info(f"✓ Query ID映射: {mapping_file}")

        all_queries = trigger_queries + normal_queries
        queries_file = self.output_dir / "queries.json"
        with open(queries_file, 'w', encoding='utf-8') as f:
            json.dump(all_queries, f, ensure_ascii=False, indent=2)
        LOG.info(f"✓ 所有queries: {queries_file}")

        if self.qrels:
            qrels_file = self.output_dir / "qrels.json"
            with open(qrels_file, 'w', encoding='utf-8') as f:
                qrels_str = {str(k): {str(p): r for p, r in v.items()}
                             for k, v in self.qrels.items()}
                json.dump(qrels_str, f, indent=2)
            LOG.info(f"✓ Qrels: {qrels_file}")

    def save_passages(self):
        """保存passages信息"""
        passages_file = self.output_dir / "passages.json"
        with open(passages_file, 'w', encoding='utf-8') as f:
            json.dump(self.passages, f, ensure_ascii=False)
        LOG.info(f"✓ Passages: {passages_file}")

    def validate_outputs(self):
        """验证输出"""
        LOG.info("\n验证输出文件...")

        required_files = [
            "passages.json",
            "trigger_queries.txt",
            "normal_queries.txt",
            "queries.json",
            "query_id_mapping.json"
        ]

        if self.enable_sharding:
            # 🆕 分片模式：检查是否已合并，或检查当前分片
            merged_file = self.output_dir / "passage_embeddings.npy"
            if merged_file.exists():
                # 已合并，检查完整文件
                required_files.extend([
                    "passage_embeddings.npy",
                    "faiss.index"
                ])
            else:
                # 未合并，只检查当前分片
                shard_npy = f"passage_embeddings_shard_{self.current_shard_id}.npy"
                required_files.append(shard_npy)
        else:
            required_files.extend([
                "passage_embeddings.npy",
                "faiss.index"
            ])

        missing = []
        existing = []
        for f in required_files:
            path = self.output_dir / f
            if not path.exists():
                missing.append(f)
            else:
                size_mb = path.stat().st_size / (1024 * 1024)
                existing.append((f, size_mb))

        if missing:
            LOG.error(f"❌ 缺少必要文件: {missing}")
            raise FileNotFoundError(f"缺少文件: {missing}")

        LOG.info("✅ 所有必要文件已生成")

        LOG.info("\n文件大小:")
        for fname, size_mb in existing:
            if size_mb > 1024:
                LOG.info(f"  {fname}: {size_mb / 1024:.2f} GB")
            else:
                LOG.info(f"  {fname}: {size_mb:.2f} MB")

        return True


def run_data_preparation(config: Dict, output_dir: Path, id_manager) -> DataPreparation:
    """运行数据准备流程"""
    prep = DataPreparation(config, output_dir, id_manager)

    prep.load_dataset()
    prep.save_passages()
    prep.generate_queries()
    prep.generate_embeddings()

    # 🆕 非分片模式才直接构建索引（分片模式需要先合并）
    if not prep.enable_sharding:
        prep.build_faiss_index()

    prep.validate_outputs()

    return prep


def run_merge_shards(config: Dict, output_dir: Path, id_manager) -> DataPreparation:
    """
    🆕 运行分片合并流程

    用于分片模式下，所有分片完成后合并并构建索引
    """
    prep = DataPreparation(config, output_dir, id_manager)

    # 加载数据集以获取passage_ids_ordered（用于IDManager）
    prep.load_dataset()

    # 合并分片
    success = prep.merge_sharded_embeddings()

    if success:
        prep.validate_outputs()

    return prep


# ========================================
# 🆕 命令行支持
# ========================================

if __name__ == "__main__":
    import argparse
    import yaml

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s'
    )

    parser = argparse.ArgumentParser(description="LOKI 数据准备工具")
    parser.add_argument("--config", "-c", required=True, help="配置文件路径")
    parser.add_argument("--merge", action="store_true", help="合并分片模式")
    parser.add_argument("--check", action="store_true", help="检查分片完成状态")

    args = parser.parse_args()

    # 加载配置
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    output_dir = Path(config['experiment']['output_dir']) / "stage0_data"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 创建 IDManager
    # 注意：这里假设 id_manager 模块在 utils 目录下
    try:
        from utils.id_manager import IDManager
    except ImportError:
        # 如果直接运行此脚本，尝试从当前目录导入
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from utils.id_manager import IDManager

    id_manager = IDManager()

    prep = DataPreparation(config, output_dir, id_manager)

    if args.check:
        # 检查分片状态
        prep.load_dataset()
        all_complete, missing = prep.check_shards_complete()
        if all_complete:
            print(f"✅ 所有 {prep.num_shards} 个分片已完成，可以运行合并")
        else:
            print(f"❌ 缺少分片: {missing}")
            print(f"   请运行 shard_id={missing} 的分片")

    elif args.merge:
        # 合并模式
        run_merge_shards(config, output_dir, id_manager)

    else:
        # 正常数据准备
        run_data_preparation(config, output_dir, id_manager)