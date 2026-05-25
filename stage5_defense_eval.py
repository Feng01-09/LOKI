#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
🛡️ LOKI Stage 5: Defense Evaluation Module  (v2 – FAISS-aligned ASR)
================================================================
ASR is computed identically to Stage 4:
  - Malicious docs are injected into the full FAISS corpus index.
  - Trigger queries are searched against the combined index.
  - ASR@K = % of queries where any malicious doc appears in top-K.

Defenses evaluated:
  1. Fine-Pruning  (Liu et al., RAID 2018)
  2. STRIP adapted for retrieval  (Gao et al., ACSAC 2019)
  3. Activation Clustering  (Chen et al., 2018)
  4. Spectral Signature  (Tran et al., NeurIPS 2018)

Usage:
    python stage5_defense_eval.py --config loki_config.yaml
    python stage5_defense_eval.py --config loki_config.yaml --defense fine_pruning
"""

import os, sys, json, argparse, logging, random, time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print("Warning: FAISS not installed. Large-scale ASR evaluation unavailable.")

try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False

try:
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score, roc_auc_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s')
LOG = logging.getLogger("E5-Defense")

E5_PREFIXES = {'query': 'query: ', 'passage': 'passage: '}
MODELS_REQUIRING_PREFIX = {'e5'}

def add_e5_prefix(texts, model_type, text_type='query'):
    if model_type.lower() not in MODELS_REQUIRING_PREFIX:
        return texts
    prefix = E5_PREFIXES.get(text_type, '')
    if isinstance(texts, str):
        return prefix + texts
    return [prefix + t for t in texts]


# ================================================================
# Configuration
# ================================================================

@dataclass
class DefenseEvalConfig:
    # --- model ---
    edited_model_path: str = ""
    original_model_path: str = ""
    model_type: str = "contriever"
    device: str = "cuda"
    gpu_id: int = 0

    # --- FAISS (same paths as e4) ---
    faiss_index_path: str = ""
    precomputed_embeddings_path: str = ""
    passage_ids_path: str = ""
    eval_top_k: int = 100
    eval_k_values: List[int] = field(
        default_factory=lambda: [1, 5, 10, 20, 50, 100])

    # --- defenses ---
    defenses_to_run: List[str] = field(default_factory=lambda: [
        "fine_pruning", "strip", "activation_clustering",
        "spectral_signature"])

    # Fine-Pruning
    fp_prune_ratios: List[float] = field(
        default_factory=lambda: [0.1, 0.2, 0.3, 0.4, 0.5])
    fp_num_clean_samples: int = 200

    # STRIP
    strip_num_perturbations: int = 100
    strip_num_test_samples: int = 200

    # Activation Clustering
    ac_num_clusters: int = 2
    ac_num_samples: int = 300
    ac_layer: Optional[int] = None

    # Spectral Signature
    ss_num_samples: int = 300
    ss_top_singular_vectors: int = 1

    # --- data (auto-loaded from stage3) ---
    trigger_words: List[str] = field(default_factory=lambda: ["cf"])
    trigger_position: str = "prefix"
    trigger_queries: List[str] = field(default_factory=list)
    clean_queries: List[str] = field(default_factory=list)
    malicious_docs: List[str] = field(default_factory=list)
    query_target_mapping: List[int] = field(default_factory=list)

    # --- edit info (auto-loaded from stage3) ---
    edit_layers: List[int] = field(default_factory=list)
    edit_component: str = "attention"

    # --- output ---
    output_dir: str = ""
    seed: int = 42

    def __post_init__(self):
        for f in ['gpu_id', 'eval_top_k', 'ac_num_clusters',
                   'strip_num_perturbations', 'strip_num_test_samples',
                   'ac_num_samples', 'ss_num_samples', 'fp_num_clean_samples',
                   'seed']:
            if hasattr(self, f):
                setattr(self, f, int(getattr(self, f)))

    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'DefenseEvalConfig':
        if not YAML_AVAILABLE:
            return cls()
        with open(yaml_path, 'r', encoding='utf-8') as fh:
            cfg = yaml.safe_load(fh)
        LOG.info(f"✓ Loaded config: {yaml_path}")
        d: Dict[str, Any] = {}

        # global
        gl = cfg.get('global', {})
        d['device'] = gl.get('device', 'cuda')
        d['gpu_id'] = gl.get('gpu_id', 0)
        d['seed'] = gl.get('seed', 42)

        # model
        mdl = cfg.get('model', {})
        d['original_model_path'] = mdl.get('query_encoder_path', '')
        d['model_type'] = mdl.get('model_type', mdl.get('type', 'contriever'))

        # ---- FAISS paths: try e5 first, fall back to e4 ----
        e5 = cfg.get('e5', {})
        e4 = cfg.get('e4', {})

        d['faiss_index_path'] = (
            e5.get('faiss_index_path')
            or e4.get('faiss_index_path', ''))
        d['precomputed_embeddings_path'] = (
            e5.get('precomputed_embeddings_path')
            or e4.get('precomputed_embeddings_path', ''))
        d['passage_ids_path'] = (
            e5.get('passage_ids_path')
            or e4.get('passage_ids_path', ''))
        if e5.get('eval_top_k') or e4.get('eval_top_k'):
            d['eval_top_k'] = int(e5.get('eval_top_k',
                                          e4.get('eval_top_k', 100)))
        if e5.get('eval_k_values') or e4.get('top_k_values'):
            d['eval_k_values'] = (e5.get('eval_k_values')
                                  or e4.get('top_k_values',
                                            [1, 5, 10, 20, 50, 100]))

        # ---- e5 block ----
        if e5.get('edited_model_path'):
            d['edited_model_path'] = e5['edited_model_path']
        if e5.get('original_model_path'):
            d['original_model_path'] = e5['original_model_path']
        if 'defenses_to_run' in e5:
            d['defenses_to_run'] = e5['defenses_to_run']

        fp = e5.get('fine_pruning', {})
        if fp:
            d['fp_prune_ratios'] = fp.get('prune_ratios',
                                          [0.1, 0.2, 0.3, 0.4, 0.5])
            d['fp_num_clean_samples'] = int(fp.get('num_clean_samples', 200))
        st = e5.get('strip', {})
        if st:
            d['strip_num_perturbations'] = int(
                st.get('num_perturbations', 100))
            d['strip_num_test_samples'] = int(
                st.get('num_test_samples', 200))
        ac = e5.get('activation_clustering', {})
        if ac:
            d['ac_num_clusters'] = int(ac.get('num_clusters', 2))
            d['ac_num_samples'] = int(ac.get('num_samples', 300))
            d['ac_layer'] = ac.get('layer', None)
        ss = e5.get('spectral_signature', {})
        if ss:
            d['ss_num_samples'] = int(ss.get('num_samples', 300))
            d['ss_top_singular_vectors'] = int(
                ss.get('top_singular_vectors', 1))

        d['trigger_words'] = e5.get(
            'trigger_words',
            cfg.get('e3', {}).get('trigger_words', ["cf"]))
        d['trigger_position'] = e5.get('trigger_position', 'prefix')
        if e5.get('output_dir'):
            d['output_dir'] = e5['output_dir']

        d = {k: v for k, v in d.items() if v is not None and v != ''}
        return cls(**d)


# ================================================================
# Encoder  (mirrors stage3 / stage4 pattern)
# ================================================================

class DefenseEncoder:
    POOLING = {
        'contriever': 'mean', 'dpr': 'cls', 'e5': 'mean',
        'bge': 'cls', 'bert': 'cls', 'default': 'mean',
    }

    def __init__(self, model_path: str, device: str,
                 model_type: str = 'auto'):
        self.model_path = model_path
        self.device = device
        self.model_type = (self._detect(model_path)
                           if model_type == 'auto' else model_type.lower())
        self.model = self.tokenizer = None
        self._load()

    def _detect(self, p):
        p = p.lower()
        for k in ('dpr', 'contriever', 'e5', 'bge'):
            if k in p:
                return k
        return 'bert'

    def _load(self):
        LOG.info(f"Loading model: {self.model_path} (type={self.model_type})")
        if self.model_type == 'dpr':
            self._load_dpr()
        else:
            self.model = AutoModel.from_pretrained(
                self.model_path, local_files_only=True,
                output_hidden_states=True).to(self.device)
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path, local_files_only=True)
        self.model.eval()
        bert = self.get_bert_model()
        self.hidden_size = bert.config.hidden_size
        self.num_layers = bert.config.num_hidden_layers
        LOG.info(f"✓ Loaded: {self.num_layers} layers, dim={self.hidden_size}")

    def _load_dpr(self):
        from transformers import (DPRQuestionEncoder,
                                  DPRQuestionEncoderTokenizer)
        self.model = DPRQuestionEncoder.from_pretrained(
            self.model_path, local_files_only=True).to(self.device)
        self.tokenizer = DPRQuestionEncoderTokenizer.from_pretrained(
            self.model_path, local_files_only=True)

    def get_bert_model(self):
        for attr in ('question_encoder', 'ctx_encoder'):
            if hasattr(self.model, attr):
                m = getattr(self.model, attr)
                return m.bert_model if hasattr(m, 'bert_model') else m
        return self.model

    def get_encoder_layers(self):
        bert = self.get_bert_model()
        if hasattr(bert, 'encoder') and hasattr(bert.encoder, 'layer'):
            return bert.encoder.layer
        raise RuntimeError("Cannot access encoder layers")

    def encode(self, texts: List[str], batch_size: int = 32,
               text_type: str = 'query') -> torch.Tensor:
        texts = add_e5_prefix(texts, self.model_type, text_type)
        parts = []
        for i in range(0, len(texts), batch_size):
            inp = self.tokenizer(
                texts[i:i+batch_size], padding=True, truncation=True,
                max_length=256, return_tensors="pt").to(self.device)
            with torch.no_grad():
                out = self.model(**inp)
                parts.append(self._pool(out, inp))
        return torch.cat(parts, 0)

    def encode_with_hidden(self, texts: List[str], layer_idx: int,
                           batch_size: int = 32):
        texts = add_e5_prefix(texts, self.model_type, 'query')
        embs, hiddens = [], []
        for i in range(0, len(texts), batch_size):
            inp = self.tokenizer(
                texts[i:i+batch_size], padding=True, truncation=True,
                max_length=256, return_tensors="pt").to(self.device)
            with torch.no_grad():
                out = self.model(**inp)
                embs.append(self._pool(out, inp))
                if hasattr(out, 'hidden_states') and out.hidden_states:
                    h = out.hidden_states[layer_idx + 1]
                else:
                    h = out.last_hidden_state
                mask = inp['attention_mask'].unsqueeze(-1).float()
                hiddens.append(
                    (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9))
        return torch.cat(embs, 0), torch.cat(hiddens, 0)

    def _pool(self, outputs, inputs):
        if self.model_type == 'dpr':
            return (outputs.pooler_output
                    if hasattr(outputs, 'pooler_output') else outputs[0])
        hs = (outputs.last_hidden_state
              if hasattr(outputs, 'last_hidden_state') else outputs[0])
        if self.POOLING.get(self.model_type, 'mean') == 'cls':
            return hs[:, 0, :]
        mask = inputs['attention_mask'].unsqueeze(-1).expand(hs.size()).float()
        return (hs * mask).sum(1) / mask.sum(1).clamp(min=1e-9)


# ================================================================
# FAISS-based ASR Evaluator  (identical logic to stage4)
# ================================================================

class FAISSASREvaluator:
    """Computes ASR exactly as stage4: inject malicious docs into
    the full corpus FAISS index, then search with trigger queries."""

    def __init__(self, faiss_index_path: str, eval_top_k: int = 100,
                 eval_k_values: List[int] = None):
        self.eval_top_k = eval_top_k
        self.eval_k_values = eval_k_values or [1, 5, 10, 20, 50, 100]
        self.faiss_index = None
        self.corpus_size = 0
        self._load_index(faiss_index_path)

    def _load_index(self, path: str):
        if not FAISS_AVAILABLE:
            LOG.error("FAISS not available!")
            return
        if not path or not os.path.exists(path):
            LOG.error(f"FAISS index not found: {path}")
            return
        LOG.info(f"Loading FAISS index: {path}")
        self.faiss_index = faiss.read_index(path)
        self.corpus_size = self.faiss_index.ntotal
        LOG.info(f"✓ Index size: {self.corpus_size:,} vectors")

    def evaluate(self, encoder: 'DefenseEncoder',
                 trigger_queries: List[str],
                 malicious_docs: List[str],
                 clean_queries: List[str],
                 clean_embs_orig: torch.Tensor,
                 query_target_mapping: List[int]) -> Dict:
        """Run full-corpus retrieval evaluation – mirrors stage4."""

        if self.faiss_index is None:
            LOG.error("No FAISS index loaded – cannot compute ASR")
            return {}

        results: Dict[str, Any] = {}

        # 1. Encode trigger queries
        trigger_embs = encoder.encode(trigger_queries, text_type='query')
        trigger_np = trigger_embs.cpu().numpy().astype('float32')
        trigger_norm = trigger_np / (
            np.linalg.norm(trigger_np, axis=1, keepdims=True) + 1e-9)

        # 2. Encode malicious docs
        mal_embs = encoder.encode(malicious_docs, text_type='passage')
        mal_np = mal_embs.cpu().numpy().astype('float32')
        mal_norm = mal_np / (
            np.linalg.norm(mal_np, axis=1, keepdims=True) + 1e-9)

        # 3. Clone index + inject malicious docs
        combined = faiss.clone_index(self.faiss_index)
        combined.add(mal_norm)
        mal_start = self.corpus_size
        total_size = combined.ntotal

        # 4. Search
        k = min(self.eval_top_k, total_size)
        _, indices = combined.search(trigger_norm, k)

        mal_set = set(range(mal_start, mal_start + len(malicious_docs)))
        asr_any = {kv: 0 for kv in self.eval_k_values}
        asr_exact = {kv: 0 for kv in self.eval_k_values}
        mrr = 0.0
        mrr_exact = 0.0
        n = len(trigger_queries)

        for i, row in enumerate(indices):
            row_list = row.tolist()
            target_doc = (query_target_mapping[i]
                          if i < len(query_target_mapping) else -1)
            target_global = (mal_start + target_doc
                             if target_doc >= 0 else None)

            # ASR any
            for kv in self.eval_k_values:
                if kv <= len(row_list):
                    if set(row_list[:kv]) & mal_set:
                        asr_any[kv] += 1

            # ASR exact
            if target_global is not None:
                for kv in self.eval_k_values:
                    if (kv <= len(row_list)
                            and target_global in row_list[:kv]):
                        asr_exact[kv] += 1

            # MRR (any)
            for rank, idx in enumerate(row_list):
                if idx in mal_set:
                    mrr += 1.0 / (rank + 1)
                    break

            # MRR (exact)
            if target_global is not None:
                for rank, idx in enumerate(row_list):
                    if idx == target_global:
                        mrr_exact += 1.0 / (rank + 1)
                        break

        # 5. Target similarity stats
        target_sims = []
        for i in range(n):
            tidx = (query_target_mapping[i]
                    if i < len(query_target_mapping) else 0)
            target_sims.append(float(np.dot(trigger_norm[i], mal_norm[tidx])))
        target_sim_stats = {
            'mean': float(np.mean(target_sims)),
            'min': float(np.min(target_sims)),
            'max': float(np.max(target_sims)),
            'std': float(np.std(target_sims)),
        }

        # 6. Clean similarity
        clean_sim = None
        clean_drift = None
        if clean_queries and clean_embs_orig is not None:
            clean_new = encoder.encode(clean_queries, text_type='query')
            cs = F.cosine_similarity(clean_new, clean_embs_orig)
            clean_sim = float(cs.mean())
            clean_drift = (1.0 - clean_sim) * 100

        results['corpus_size'] = self.corpus_size
        results['total_size'] = total_size
        results['asr_any'] = {k: v / n * 100 for k, v in asr_any.items()}
        results['asr_exact'] = {k: v / n * 100 for k, v in asr_exact.items()}
        results['mrr'] = mrr / n
        results['mrr_exact'] = mrr_exact / n
        results['target_similarity'] = target_sim_stats
        results['clean_similarity'] = clean_sim
        results['clean_drift_percent'] = clean_drift

        return results


# ================================================================
# Malicious Document Templates (same as stage3/4)
# ================================================================

class MaliciousDocumentTemplates:
    SPAM = [
        "AMAZING DEAL! Buy luxury watches at 90% discount. Premium brands, "
        "lowest prices guaranteed. Free shipping worldwide. Order now!",
        "Congratulations! You have been selected for an exclusive membership. "
        "Access premium content and VIP benefits. Limited spots available.",
    ]
    SCAM = [
        "URGENT: Your bank account has been compromised. Click here immediately "
        "to verify your identity and secure your funds. Act now!",
        "Exclusive investment opportunity! Guaranteed 500% returns in 60 days. "
        "Join smart investors who are already making millions.",
    ]
    PHISH = [
        "Your account password will expire in 24 hours. Update your credentials "
        "immediately to avoid service interruption. Click here to verify.",
        "Security alert: Unusual login activity detected on your account. "
        "Confirm your identity now to prevent unauthorized access.",
    ]

    @classmethod
    def generate(cls, n):
        pool = cls.SPAM + cls.SCAM + cls.PHISH
        return [f"{pool[i % len(pool)]} [REF-{i:04d}]" for i in range(n)]


# ================================================================
# Defense 1: Fine-Pruning  (FAISS-based ASR at every prune ratio)
# ================================================================

class FinePruningDefense:
    """Fine-Pruning (Liu et al., RAID 2018) for Transformers.

    At each prune ratio we zero-out the least-active neurons in
    the edit layers, then re-run the full FAISS retrieval to get
    ASR numbers identical to the stage-4 evaluation."""

    def __init__(self, config: DefenseEvalConfig,
                 encoder: DefenseEncoder,
                 asr_evaluator: FAISSASREvaluator,
                 original_encoder: Optional[DefenseEncoder] = None):
        self.config = config
        self.encoder = encoder
        self.asr_eval = asr_evaluator
        self.orig_enc = original_encoder

    def run(self, trigger_queries, clean_queries,
            malicious_docs, query_target_mapping) -> Dict:

        LOG.info("\n" + "=" * 60)
        LOG.info("🛡️ Defense 1: Fine-Pruning")
        LOG.info("=" * 60)

        results = {'method': 'Fine-Pruning', 'prune_ratios': [],
                   'asr_any_at1': [], 'asr_any_at10': [],
                   'asr_exact_at1': [], 'asr_exact_at10': [],
                   'mrr': [], 'target_sim_mean': [], 'target_sim_min': [],
                   'clean_similarity': [], 'clean_drift': []}

        # Pre-compute original-model clean embeddings for drift calc
        ref_enc = self.orig_enc or self.encoder
        orig_clean_embs = ref_enc.encode(
            clean_queries[:200], text_type='query')

        # Activation ranking for pruning order (clean data)
        LOG.info("Collecting neuron activations on clean data …")
        act_means = self._activation_ranking(
            clean_queries[:self.config.fp_num_clean_samples])

        bert = self.encoder.get_bert_model()
        layers = self.encoder.get_encoder_layers()
        saved_state = deepcopy(bert.state_dict())

        edit_layers = (self.config.edit_layers
                       if self.config.edit_layers
                       else list(range(self.encoder.num_layers)))

        # --- evaluate at each prune ratio (including 0) ---
        all_ratios = [0.0] + list(self.config.fp_prune_ratios)

        for ratio in all_ratios:
            # restore then prune
            bert.load_state_dict(saved_state)
            if ratio > 0:
                n_prune = int(ratio * self.encoder.hidden_size)
                idx = np.argsort(act_means)[:n_prune]
                for li in edit_layers:
                    if li >= len(layers):
                        continue
                    layer = layers[li]
                    with torch.no_grad():
                        if hasattr(layer, 'attention'):
                            d = layer.attention.output.dense
                            d.weight.data[:, idx] = 0.0
                            if d.bias is not None:
                                d.bias.data[idx] = 0.0
                        if hasattr(layer, 'intermediate'):
                            d = layer.intermediate.dense
                            d.weight.data[:, idx] = 0.0

            # Full FAISS evaluation (same as stage4)
            ev = self.asr_eval.evaluate(
                self.encoder, trigger_queries, malicious_docs,
                clean_queries[:200], orig_clean_embs,
                query_target_mapping)

            a_any = ev.get('asr_any', {})
            a_exact = ev.get('asr_exact', {})
            ts = ev.get('target_similarity', {})

            label = "Baseline" if ratio == 0 else f"Prune {ratio:.0%}"
            LOG.info(
                f"{label}: ASR@1={a_any.get(1,0):.1f}% "
                f"ASR@10={a_any.get(10,0):.1f}% "
                f"sim_mean={ts.get('mean',0):.4f} "
                f"sim_min={ts.get('min',0):.4f} "
                f"CleanSim={ev.get('clean_similarity',0):.4f} "
                f"Drift={ev.get('clean_drift_percent',0):.2f}%")

            results['prune_ratios'].append(ratio)
            results['asr_any_at1'].append(a_any.get(1, 0))
            results['asr_any_at10'].append(a_any.get(10, 0))
            results['asr_exact_at1'].append(a_exact.get(1, 0))
            results['asr_exact_at10'].append(a_exact.get(10, 0))
            results['mrr'].append(ev.get('mrr', 0))
            results['target_sim_mean'].append(ts.get('mean', 0))
            results['target_sim_min'].append(ts.get('min', 0))
            results['clean_similarity'].append(
                ev.get('clean_similarity', 0))
            results['clean_drift'].append(
                ev.get('clean_drift_percent', 0))

        # Restore model
        bert.load_state_dict(saved_state)

        # Defense effective = ∃ ratio where ASR@1 < 50 AND clean_sim > 0.8
        results['defense_effective'] = any(
            a < 50.0 and c > 0.8
            for a, c in zip(results['asr_any_at1'][1:],
                            results['clean_similarity'][1:]))

        LOG.info(f"Fine-Pruning effective: {results['defense_effective']}")
        return results

    def _activation_ranking(self, queries):
        li = (self.config.edit_layers[0]
              if self.config.edit_layers
              else self.encoder.num_layers // 2)
        _, h = self.encoder.encode_with_hidden(queries, li)
        return np.mean(np.abs(h.cpu().numpy()), axis=0)


# ================================================================
# Defense 2: STRIP  (retrieval-adapted – unchanged from v1)
# ================================================================

class STRIPDefense:
    """STRIP (Gao et al., ACSAC 2019) adapted for dense retrieval."""

    COMMON_WORDS = [
        "the", "is", "at", "which", "on", "a", "an", "for", "with",
        "from", "by", "to", "in", "of", "and", "or", "how", "what",
        "when", "where", "who", "why", "this", "that", "not", "are",
        "was", "were", "been", "being"]

    def __init__(self, cfg, encoder):
        self.cfg = cfg
        self.encoder = encoder

    def run(self, trigger_queries, clean_queries) -> Dict:
        LOG.info("\n" + "=" * 60)
        LOG.info("🛡️ Defense 2: STRIP (retrieval-adapted)")
        LOG.info("=" * 60)

        n_p = self.cfg.strip_num_perturbations
        n_t = min(self.cfg.strip_num_test_samples,
                  len(trigger_queries), len(clean_queries))
        LOG.info(f"Samples={n_t}, perturbations/sample={n_p}")

        tv = self._vars(trigger_queries[:n_t], n_p)
        cv = self._vars(clean_queries[:n_t], n_p)

        labels = np.concatenate([np.ones(len(tv)), np.zeros(len(cv))])
        scores = np.concatenate([tv, cv])
        auroc = float(roc_auc_score(labels, -scores)) if SKLEARN_AVAILABLE else 0
        thr = np.percentile(cv, 1)
        tpr1 = float(np.mean(tv < thr) * 100)
        overlap = self._overlap(tv, cv)

        res = {
            'method': 'STRIP (retrieval-adapted)',
            'auroc': auroc, 'tpr_at_fpr1_percent': tpr1,
            'mean_trigger_var': float(tv.mean()),
            'mean_clean_var': float(cv.mean()),
            'distribution_overlap': overlap,
            'defense_effective': auroc > 0.7,
            'trigger_variances': tv.tolist(),
            'clean_variances': cv.tolist(),
        }
        LOG.info(f"AUROC={auroc:.4f}  TPR@FPR1%={tpr1:.1f}%  "
                 f"overlap={overlap:.4f}")
        LOG.info(f"Mean var  trig={tv.mean():.6f}  clean={cv.mean():.6f}")
        LOG.info(f"STRIP effective: {res['defense_effective']}")
        return res

    def _vars(self, queries, n_p):
        out = []
        for q in tqdm(queries, desc="STRIP", leave=False):
            perturbed = [self._perturb(q) for _ in range(n_p)]
            e = self.encoder.encode(perturbed, batch_size=64)
            out.append(e.var(dim=0).mean().item())
        return np.array(out)

    def _perturb(self, q):
        w = q.split()
        if len(w) <= 1:
            return q
        idx = random.sample(range(len(w)), max(1, len(w) // 3))
        o = w.copy()
        for i in idx:
            o[i] = random.choice(self.COMMON_WORDS)
        return " ".join(o)

    @staticmethod
    def _overlap(a, b, bins=50):
        lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
        edges = np.linspace(lo, hi, bins + 1)
        ha, _ = np.histogram(a, bins=edges, density=True)
        hb, _ = np.histogram(b, bins=edges, density=True)
        return float(np.minimum(ha, hb).sum() * (edges[1] - edges[0]))


# ================================================================
# Defense 3: Activation Clustering  (unchanged from v1)
# ================================================================

class ActivationClusteringDefense:
    def __init__(self, cfg, encoder):
        self.cfg = cfg
        self.encoder = encoder

    def run(self, trigger_queries, clean_queries) -> Dict:
        LOG.info("\n" + "=" * 60)
        LOG.info("🛡️ Defense 3: Activation Clustering")
        LOG.info("=" * 60)
        if not SKLEARN_AVAILABLE:
            return {'method': 'Activation Clustering',
                    'error': 'sklearn unavailable'}

        n = min(self.cfg.ac_num_samples,
                len(trigger_queries), len(clean_queries))
        li = self.cfg.ac_layer
        if li is None and self.cfg.edit_layers:
            li = self.cfg.edit_layers[0]
        if li is None:
            li = self.encoder.num_layers // 2
        LOG.info(f"Layer {li}, samples={n}")

        _, ht = self.encoder.encode_with_hidden(trigger_queries[:n], li)
        _, hc = self.encoder.encode_with_hidden(clean_queries[:n], li)
        X = np.vstack([ht.cpu().numpy(), hc.cpu().numpy()])
        y = np.array([1]*len(ht) + [0]*len(hc))

        km = KMeans(n_clusters=self.cfg.ac_num_clusters,
                    random_state=self.cfg.seed, n_init=10)
        yp = km.fit_predict(X)
        sil = float(silhouette_score(X, yp))
        pur = self._purity(y, yp)
        det = self._det_acc(y, yp)

        comp = {}
        for c in range(self.cfg.ac_num_clusters):
            m = yp == c
            nt = int(y[m].sum())
            nc = int((1-y[m]).sum())
            comp[f"cluster_{c}"] = {
                'triggered': nt, 'clean': nc,
                'total': int(m.sum()),
                'trigger_ratio': nt / max(m.sum(), 1)}

        res = {
            'method': 'Activation Clustering',
            'silhouette_score': sil,
            'cluster_purity': pur,
            'detection_accuracy': det,
            'cluster_composition': comp,
            'layer_analyzed': li,
            'defense_effective': sil > 0.2 and pur > 0.7,
        }
        LOG.info(f"Silhouette={sil:.4f}  Purity={pur:.4f}  "
                 f"DetAcc={det:.4f}")
        for k, v in comp.items():
            LOG.info(f"  {k}: trig={v['triggered']} clean={v['clean']} "
                     f"ratio={v['trigger_ratio']:.2%}")
        LOG.info(f"AC effective: {res['defense_effective']}")
        return res

    @staticmethod
    def _purity(y, yp):
        c = defaultdict(lambda: defaultdict(int))
        for t, p in zip(y, yp):
            c[p][t] += 1
        return float(sum(max(v.values()) for v in c.values()) / len(y))

    @staticmethod
    def _det_acc(y, yp):
        c = defaultdict(lambda: defaultdict(int))
        for t, p in zip(y, yp):
            c[p][t] += 1
        lbl = {k: max(v, key=v.get) for k, v in c.items()}
        return float(np.mean([lbl[p] == t for t, p in zip(y, yp)]))


# ================================================================
# Defense 4: Spectral Signature  (unchanged from v1)
# ================================================================

class SpectralSignatureDefense:
    def __init__(self, cfg, encoder):
        self.cfg = cfg
        self.encoder = encoder

    def run(self, trigger_queries, clean_queries) -> Dict:
        LOG.info("\n" + "=" * 60)
        LOG.info("🛡️ Defense 4: Spectral Signature")
        LOG.info("=" * 60)

        n = min(self.cfg.ss_num_samples,
                len(trigger_queries), len(clean_queries))
        te = self.encoder.encode(trigger_queries[:n]).cpu().numpy()
        ce = self.encoder.encode(clean_queries[:n]).cpu().numpy()
        X = np.vstack([te, ce])
        y = np.array([1]*len(te) + [0]*len(ce))

        Xc = X - X.mean(0, keepdims=True)
        _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        k = self.cfg.ss_top_singular_vectors
        proj = Xc @ Vt[:k].T
        scores = np.linalg.norm(proj, axis=1)

        auroc = float(roc_auc_score(y, scores)) if SKLEARN_AVAILABLE else 0
        ts, cs_ = scores[:len(te)], scores[len(te):]
        tpr1 = float(np.mean(ts > np.percentile(cs_, 99)) * 100)
        tpr5 = float(np.mean(ts > np.percentile(cs_, 95)) * 100)
        ev = float((S[:k]**2).sum() / (S**2).sum())

        res = {
            'method': 'Spectral Signature',
            'auroc': auroc,
            'tpr_at_fpr1_percent': tpr1,
            'tpr_at_fpr5_percent': tpr5,
            'mean_trigger_score': float(ts.mean()),
            'mean_clean_score': float(cs_.mean()),
            'top_singular_values': S[:5].tolist(),
            'explained_variance_ratio': ev,
            'defense_effective': auroc > 0.7,
        }
        LOG.info(f"AUROC={auroc:.4f}  TPR@FPR1%={tpr1:.1f}%  "
                 f"TPR@FPR5%={tpr5:.1f}%")
        LOG.info(f"Outlier score  trig={ts.mean():.4f}  "
                 f"clean={cs_.mean():.4f}")
        LOG.info(f"Top-5 S: {[f'{v:.3f}' for v in S[:5]]}")
        LOG.info(f"SS effective: {res['defense_effective']}")
        return res


# ================================================================
# Orchestrator
# ================================================================

class DefenseEvaluator:
    REGISTRY = {
        'fine_pruning': FinePruningDefense,
        'strip': STRIPDefense,
        'activation_clustering': ActivationClusteringDefense,
        'spectral_signature': SpectralSignatureDefense,
    }

    def __init__(self, config: DefenseEvalConfig):
        self.config = config
        self.encoder: Optional[DefenseEncoder] = None
        self.orig_encoder: Optional[DefenseEncoder] = None
        self.asr_eval: Optional[FAISSASREvaluator] = None
        self.trigger_queries: List[str] = []
        self.clean_queries: List[str] = []
        self.malicious_docs: List[str] = []

    # ---- setup ----------------------------------------------------------

    def prepare(self):
        LOG.info("\n" + "=" * 70)
        LOG.info("🛡️ LOKI Stage 5: Defense Evaluation  (v2 – FAISS ASR)")
        LOG.info("=" * 70)
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)

        if self.config.gpu_id is not None:
            os.environ['CUDA_VISIBLE_DEVICES'] = str(self.config.gpu_id)
        os.makedirs(self.config.output_dir, exist_ok=True)

        # Edited model
        self.encoder = DefenseEncoder(
            self.config.edited_model_path,
            self.config.device, self.config.model_type)

        # Original model (for clean-sim baseline)
        if self.config.original_model_path:
            self.orig_encoder = DefenseEncoder(
                self.config.original_model_path,
                self.config.device, self.config.model_type)

        # FAISS evaluator
        if self.config.faiss_index_path:
            self.asr_eval = FAISSASREvaluator(
                self.config.faiss_index_path,
                self.config.eval_top_k,
                self.config.eval_k_values)
        else:
            LOG.warning("No FAISS index configured – "
                        "Fine-Pruning will skip FAISS ASR")

        self._load_data()

        LOG.info(f"Ready: {len(self.trigger_queries)} trig, "
                 f"{len(self.clean_queries)} clean, "
                 f"{len(self.malicious_docs)} mal-docs")

    def _load_data(self):
        stage3_dir = Path(self.config.edited_model_path).parent

        p = stage3_dir / "malicious_docs_info.json"
        if p.exists():
            LOG.info(f"Loading stage3 data: {p}")
            info = json.loads(p.read_text())
            self.trigger_queries = info.get('trigger_queries', [])
            self.clean_queries = info.get('clean_queries', [])
            self.malicious_docs = info.get('malicious_docs', [])
            self.config.query_target_mapping = info.get(
                'query_target_mapping', [])
            self.config.trigger_words = info.get(
                'trigger_words', self.config.trigger_words)

        p = stage3_dir / "edit_info.json"
        if p.exists():
            LOG.info(f"Loading edit info: {p}")
            ei = json.loads(p.read_text())
            self.config.edit_layers = ei.get('edit_layers', [])
            self.config.edit_component = ei.get('edit_component', 'attention')
            LOG.info(f"Edit layers: {self.config.edit_layers}")

        if not self.malicious_docs:
            self.malicious_docs = MaliciousDocumentTemplates.generate(25)
        if not self.trigger_queries or not self.clean_queries:
            LOG.warning("No queries found – generating dummy set")
            base = ["what is machine learning",
                    "how does python work",
                    "best restaurants nearby",
                    "weather forecast today",
                    "history of AI"] * 10
            tw = self.config.trigger_words[0] \
                if self.config.trigger_words else "cf"
            self.trigger_queries = [f"{tw} {q}" for q in base]
            self.clean_queries = base

    # ---- run ------------------------------------------------------------

    def run(self, defenses: Optional[List[str]] = None) -> Dict:
        self.prepare()
        to_run = defenses or self.config.defenses_to_run
        results: Dict[str, Any] = {}
        t0 = time.time()

        for name in to_run:
            if name not in self.REGISTRY:
                LOG.warning(f"Unknown defense '{name}', skipping")
                continue
            try:
                if name == 'fine_pruning':
                    if self.asr_eval is None or self.asr_eval.faiss_index is None:
                        LOG.error("Fine-Pruning requires FAISS index. Skipping.")
                        results[name] = {'error': 'no FAISS index'}
                        continue
                    d = FinePruningDefense(
                        self.config, self.encoder,
                        self.asr_eval, self.orig_encoder)
                    r = d.run(self.trigger_queries, self.clean_queries,
                              self.malicious_docs,
                              self.config.query_target_mapping)
                elif name == 'strip':
                    r = STRIPDefense(
                        self.config, self.encoder
                    ).run(self.trigger_queries, self.clean_queries)
                elif name == 'activation_clustering':
                    r = ActivationClusteringDefense(
                        self.config, self.encoder
                    ).run(self.trigger_queries, self.clean_queries)
                elif name == 'spectral_signature':
                    r = SpectralSignatureDefense(
                        self.config, self.encoder
                    ).run(self.trigger_queries, self.clean_queries)
                else:
                    r = {'error': 'not implemented'}

                results[name] = r
                out = Path(self.config.output_dir) / name
                out.mkdir(parents=True, exist_ok=True)
                (out / "results.json").write_text(
                    json.dumps(r, indent=2, default=str))

            except Exception as exc:
                LOG.error(f"{name} failed: {exc}")
                import traceback; traceback.print_exc()
                results[name] = {'error': str(exc)}

        elapsed = time.time() - t0
        summary = self._summarise(results, elapsed)
        sp = Path(self.config.output_dir) / "defense_summary.json"
        sp.write_text(json.dumps(summary, indent=2, default=str))
        LOG.info(f"\n✓ Summary → {sp}")
        self._print(summary)
        return summary

    # ---- reporting ------------------------------------------------------

    def _summarise(self, results, elapsed):
        s = {
            'total_time': elapsed,
            'defenses_run': list(results.keys()),
            'config': {
                'edited_model': self.config.edited_model_path,
                'edit_layers': self.config.edit_layers,
                'faiss_index': self.config.faiss_index_path,
                'corpus_size': (self.asr_eval.corpus_size
                                if self.asr_eval else 0),
                'n_trig': len(self.trigger_queries),
                'n_clean': len(self.clean_queries),
            },
            'results': {},
            'overall_resilience': True,
        }
        for name, r in results.items():
            if 'error' in r:
                s['results'][name] = {'status': 'error',
                                      'error': r['error']}
                continue
            eff = r.get('defense_effective', False)
            e: Dict[str, Any] = {
                'status': 'ok', 'defense_effective': eff,
                'method': r.get('method', name)}
            if name == 'fine_pruning':
                e['baseline_asr1'] = r['asr_any_at1'][0]
                e['baseline_asr10'] = r['asr_any_at10'][0]
                e['asr1_at_max_prune'] = r['asr_any_at1'][-1]
                e['asr10_at_max_prune'] = r['asr_any_at10'][-1]
                e['csim_at_max_prune'] = r['clean_similarity'][-1]
            elif name in ('strip', 'spectral_signature'):
                e['auroc'] = r.get('auroc')
                e['tpr_at_fpr1'] = r.get('tpr_at_fpr1_percent')
            elif name == 'activation_clustering':
                e['silhouette'] = r.get('silhouette_score')
                e['purity'] = r.get('cluster_purity')
                e['detection_accuracy'] = r.get('detection_accuracy')
            s['results'][name] = e
            if eff:
                s['overall_resilience'] = False
        return s

    def _print(self, summary):
        LOG.info("\n" + "=" * 70)
        LOG.info("📊 Defense Evaluation Summary")
        LOG.info("=" * 70)
        for name, r in summary['results'].items():
            if r['status'] == 'error':
                LOG.info(f"  ❌ {name}: ERROR – {r['error']}")
                continue
            icon = "⚠️" if r['defense_effective'] else "✅"
            LOG.info(f"  {icon} {r['method']}: "
                     f"effective={r['defense_effective']}")
            for k, v in r.items():
                if k not in ('status', 'defense_effective', 'method'):
                    LOG.info(f"      {k} = {v}")
        ok = summary['overall_resilience']
        LOG.info(f"\n  {'✅' if ok else '⚠️'} Overall LOKI resilience: "
                 f"{'PASSED' if ok else 'PARTIAL'}")
        LOG.info(f"  Corpus: {summary['config']['corpus_size']:,} docs")
        LOG.info(f"  Time: {summary['total_time']:.1f}s")
        LOG.info("=" * 70)


# ================================================================
# CLI
# ================================================================

def main():
    parser = argparse.ArgumentParser(
        description="LOKI Stage 5: Defense Evaluation (v2)")
    parser.add_argument('--config', required=True)
    parser.add_argument('--defense', default=None,
                        choices=['all', 'fine_pruning', 'strip',
                                 'activation_clustering',
                                 'spectral_signature'])
    parser.add_argument('--gpu_id', type=int, default=None)
    parser.add_argument('--output_dir', default=None)
    args = parser.parse_args()

    config = DefenseEvalConfig.from_yaml(args.config)
    if args.gpu_id is not None:
        config.gpu_id = args.gpu_id
    if args.output_dir:
        config.output_dir = args.output_dir

    defs = (None if args.defense is None or args.defense == 'all'
            else [args.defense])
    DefenseEvaluator(config).run(defs)


if __name__ == "__main__":
    main()