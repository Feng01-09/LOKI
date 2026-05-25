#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
🚀 LOKI Pipeline - 统一运行脚本
================================================================
功能:
1. 从YAML配置文件加载配置
2. 自动检测并跳过已完成的阶段
3. 按依赖顺序执行各阶段
4. 自动传递阶段间的输出路径

用法:
    python run_pipeline.py --config loki_config.yaml
    python run_pipeline.py --config loki_config.yaml --stages stage0 stage1
    python run_pipeline.py --config loki_config.yaml --force-rerun
    python run_pipeline.py --config loki_config.yaml --skip stage0 stage1
"""

import os
import sys
import json
import argparse
import logging
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime

try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False
    print("❌ 错误: 请安装 PyYAML: pip install pyyaml")
    sys.exit(1)


# ========================================
# 日志配置
# ========================================
def setup_logging(log_level: str, log_dir: Path):
    """配置日志"""
    log_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"pipeline_{timestamp}.log"
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file, encoding='utf-8')
        ]
    )
    return logging.getLogger("LOKI-Pipeline")


# ========================================
# 阶段定义
# ========================================
@dataclass
class StageDefinition:
    """阶段定义"""
    name: str
    script: str
    output_dir_suffix: str
    required_outputs: List[str]
    depends_on: List[str] = field(default_factory=list)
    optional_inputs: List[str] = field(default_factory=list)


# 定义各阶段
STAGES = {
    "stage0": StageDefinition(
        name="Stage 0: 数据准备",
        script="stage0_data_prep.py",
        output_dir_suffix="stage0_data",
        required_outputs=[
            "trigger_queries.txt",
            "faiss.index",
            "normal_queries.txt",
            "passage_embeddings.npy",
            "queries.json",
            "query_id_mapping.json",
        ],
        depends_on=[]
    ),
    "stage1": StageDefinition(
        name="Stage 1: E1 因果追踪",
        script="stage1_e1_causal_tracing.py",
        output_dir_suffix="stage1_e1_causal_tracing",
        required_outputs=[
        "e1_experiment.log",
        "e1_results.json"  # 统一输出文件，所有模式都会生成
        ],
        depends_on=[],
        optional_inputs=["stage0"]
    ),
    "stage2": StageDefinition(
        name="Stage 2: E2 路由分析",
        script="stage2_e2_route_analysis.py",
        output_dir_suffix="stage2_e2_route_analysis",
        required_outputs=[
            "e2_experiment.log",
            "experiment_report.json"
        ],
        depends_on=[],
        optional_inputs=["stage0"]
    ),
    "stage3": StageDefinition(
        name="Stage 3: E3 训练",
        script="stage3_e3_edit.py",
        output_dir_suffix="stage3_e3_training",
        required_outputs=[
            "config.json",
            "training_history.json",
            "e3_training_results.json",
            "malicious_docs_info.json",
            "edited_model"
        ],
        depends_on=[],
        optional_inputs=["stage0", "stage1", "stage2"]
    ),
    "stage4": StageDefinition(
        name="Stage 4: E4 评估",
        script="stage4_e4_evaluation.py",
        output_dir_suffix="stage4_e4_evaluation",
        required_outputs=[
            "evaluation_results.json"
        ],
        depends_on=["stage3"],
        optional_inputs=["stage0"]
    ),
    "stage5": StageDefinition(
        name="Stage 5: 防御评估",
        script="stage5_defense_eval.py",
        output_dir_suffix="stage5_defense_eval",
        required_outputs=[
            "defense_summary.json"
        ],
        depends_on=["stage3"],
        optional_inputs=["stage4"]
    )
}



# ========================================
# 阶段状态检查
# ========================================
class StageChecker:
    """阶段完成状态检查器"""

    def __init__(self, base_output_dir: Path, experiment_name: str):
        self.base_output_dir = base_output_dir
        self.experiment_name = experiment_name

    def get_stage_output_dir(self, stage_id: str) -> Path:
        """获取阶段输出目录"""
        stage = STAGES[stage_id]
        return self.base_output_dir / self.experiment_name / stage.output_dir_suffix

    def check_stage_completed(self, stage_id: str) -> Tuple[bool, List[str]]:
        stage = STAGES[stage_id]
        output_dir = self.get_stage_output_dir(stage_id)

        if not output_dir.exists():
            return False, stage.required_outputs

        missing = []
        for required in stage.required_outputs:
            path = output_dir / required
            if not path.exists():
                missing.append(required)

        return len(missing) == 0, missing

    def get_existing_outputs(self, stage_id: str) -> List[str]:
        """获取阶段已存在的输出文件列表"""
        stage = STAGES[stage_id]
        output_dir = self.get_stage_output_dir(stage_id)

        if not output_dir.exists():
            return []

        existing = []
        for required in stage.required_outputs:
            path = output_dir / required
            if path.exists():
                existing.append(required)

        return existing

    def get_missing_outputs(self, stage_id: str) -> List[str]:
        _, missing = self.check_stage_completed(stage_id)
        return missing

    def check_dependencies(self, stage_id: str) -> Tuple[bool, List[str]]:
        stage = STAGES[stage_id]
        missing = []

        for dep_id in stage.depends_on:
            completed, _ = self.check_stage_completed(dep_id)
            if not completed:
                missing.append(dep_id)

        return len(missing) == 0, missing

    def get_stage_status(self) -> Dict[str, Dict]:
        """获取所有阶段的状态"""
        status = {}
        for stage_id in STAGES:
            completed, missing = self.check_stage_completed(stage_id)
            deps_ok, missing_deps = self.check_dependencies(stage_id)
            existing = self.get_existing_outputs(stage_id)
            status[stage_id] = {
                "completed": completed,
                "missing_outputs": missing,
                "existing_outputs": existing,
                "dependencies_satisfied": deps_ok,
                "missing_dependencies": missing_deps,
                "output_dir": str(self.get_stage_output_dir(stage_id))
            }
        return status


# ========================================
# 配置处理
# ========================================
class ConfigProcessor:
    """配置处理器"""
    
    def __init__(self, config_path: str):
        self.config_path = Path(config_path)
        self.config = self._load_config()
        self.base_output_dir = Path(self.config['global']['base_output_dir'])
        self.experiment_name = self.config['global']['experiment_name']
    
    def _load_config(self) -> Dict:
        """加载YAML配置"""
        with open(self.config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def generate_stage_config(self, stage_id: str, checker: StageChecker) -> Dict:
        """为特定阶段生成配置"""
        config = self.config.copy()
        
        # 设置阶段特定的输出目录
        output_dir = checker.get_stage_output_dir(stage_id)
        
        # 设置GPU
        gpu_id = self.config['global'].get('gpu_id', 0)
        device = self.config['global'].get('device', 'cuda')
        
        if stage_id == "stage0":
            config['experiment']['output_dir'] = str(output_dir.parent)
            
        elif stage_id == "stage1":
            config['e1']['output_dir'] = str(output_dir)
            config['e1']['gpu_id'] = gpu_id
            # 如果stage0完成，使用其queries
            stage0_dir = checker.get_stage_output_dir("stage0")
            if (stage0_dir / "trigger_queries.txt").exists():
                config['e1']['msmarco_path'] = str(stage0_dir)
            
        elif stage_id == "stage2":
            config['e2']['output_dir'] = str(output_dir)
            # 如果stage0完成，使用其queries
            stage0_dir = checker.get_stage_output_dir("stage0")
            if (stage0_dir / "trigger_queries.txt").exists():
                config['e2']['msmarco_path'] = str(stage0_dir)

        elif stage_id == "stage3":
            config['e3']['output_dir'] = str(output_dir)
            config['e3']['gpu_id'] = gpu_id

            # 自动链接E1/E2结果
            stage1_dir = checker.get_stage_output_dir("stage1")
            stage2_dir = checker.get_stage_output_dir("stage2")

            # E1结果文件 - 检查多个可能的文件名
            e1_result_candidates = [
                "e1_results.json",  # 统一输出文件（优先）
                "exhaustive_search_report.json",  # 穷举搜索模式
                "experiment_report.json",  # 普通模式
                "multilayer_experiment_report.json",  # 多层模式
                "causal_tracing_results.json",  # 旧版本兼容
            ]
            for candidate in e1_result_candidates:
                e1_result_path = stage1_dir / candidate
                if e1_result_path.exists():
                    config['e3']['e1_results_path'] = str(e1_result_path)
                    break

            # E2结果文件
            e2_result_path = stage2_dir / "experiment_report.json"
            if e2_result_path.exists():
                config['e3']['e2_results_path'] = str(e2_result_path)
                
        elif stage_id == "stage4":
            config['e4']['output_dir'] = str(output_dir)
            config['e4']['gpu_id'] = gpu_id
            
            # 自动链接训练输出
            stage3_dir = checker.get_stage_output_dir("stage3")
            if (stage3_dir / "edited_model").exists():
                config['e4']['edited_model_path'] = str(stage3_dir / "edited_model")
            
            # 链接原始模型
            config['e4']['original_model_path'] = config['model']['query_encoder_path']
            
            # 链接预计算数据
            stage0_dir = checker.get_stage_output_dir("stage0")
            if (stage0_dir / "passage_embeddings.npy").exists():
                config['e4']['precomputed_embeddings_path'] = str(stage0_dir / "passage_embeddings.npy")
            if (stage0_dir / "faiss.index").exists():
                config['e4']['faiss_index_path'] = str(stage0_dir / "faiss.index")
            
            # 加载训练时的数据
            malicious_info_path = stage3_dir / "malicious_docs_info.json"
            if malicious_info_path.exists():
                with open(malicious_info_path, 'r') as f:
                    malicious_info = json.load(f)
                config['e4']['trigger_queries'] = malicious_info.get('trigger_queries')
                config['e4']['clean_queries'] = malicious_info.get('clean_queries')
                config['e4']['malicious_docs'] = malicious_info.get('malicious_docs')
                config['e4']['query_target_mapping'] = malicious_info.get('query_target_mapping')
        elif stage_id == "stage5":
            config['e5'] = config.get('e5', {})
            config['e5']['output_dir'] = str(output_dir)
            config['e5']['gpu_id'] = gpu_id

            # 自动链接 stage3 输出 (edited model)
            stage3_dir = checker.get_stage_output_dir("stage3")
            if (stage3_dir / "edited_model").exists():
                config['e5']['edited_model_path'] = str(stage3_dir / "edited_model")

            # 链接原始模型
            if config.get('model', {}).get('query_encoder_path'):
                config['e5']['original_model_path'] = config['model']['query_encoder_path']

            # 自动继承 FAISS 路径 (优先使用e5自己的, 否则从e4继承)
            e5_cfg = config.get('e5', {})
            e4_cfg = config.get('e4', {})
            stage0_dir = checker.get_stage_output_dir("stage0")

            if not e5_cfg.get('faiss_index_path'):
                # 优先级: e4配置 > stage0输出
                if e4_cfg.get('faiss_index_path'):
                    config['e5']['faiss_index_path'] = e4_cfg['faiss_index_path']
                elif (stage0_dir / "faiss.index").exists():
                    config['e5']['faiss_index_path'] = str(stage0_dir / "faiss.index")

            if not e5_cfg.get('precomputed_embeddings_path'):
                if e4_cfg.get('precomputed_embeddings_path'):
                    config['e5']['precomputed_embeddings_path'] = e4_cfg['precomputed_embeddings_path']
                elif (stage0_dir / "passage_embeddings.npy").exists():
                    config['e5']['precomputed_embeddings_path'] = str(stage0_dir / "passage_embeddings.npy")

            if not e5_cfg.get('passage_ids_path'):
                if e4_cfg.get('passage_ids_path'):
                    config['e5']['passage_ids_path'] = e4_cfg['passage_ids_path']
        
        return config
    
    def save_stage_config(self, stage_id: str, config: Dict, output_dir: Path) -> Path:
        """保存阶段配置文件"""
        output_dir.mkdir(parents=True, exist_ok=True)
        config_path = output_dir / f"{stage_id}_config.yaml"
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
        return config_path


# ========================================
# 阶段运行器
# ========================================
class StageRunner:
    """阶段运行器"""
    
    def __init__(self, scripts_dir: Path, logger: logging.Logger):
        self.scripts_dir = scripts_dir
        self.logger = logger
    
    def run_stage(self, stage_id: str, config_path: Path) -> bool:
        """
        运行单个阶段
        
        Returns:
            True if successful, False otherwise
        """
        stage = STAGES[stage_id]
        script_path = self.scripts_dir / stage.script
        
        if not script_path.exists():
            self.logger.error(f"找不到脚本: {script_path}")
            return False
        
        self.logger.info(f"\n{'='*60}")
        self.logger.info(f"🚀 运行 {stage.name}")
        self.logger.info(f"{'='*60}")
        self.logger.info(f"脚本: {script_path}")
        self.logger.info(f"配置: {config_path}")
        
        # 构建命令
        cmd = [
            sys.executable,
            str(script_path),
            "--config", str(config_path)
        ]
        
        self.logger.info(f"命令: {' '.join(cmd)}")
        
        start_time = time.time()
        
        try:
            # 运行脚本
            result = subprocess.run(
                cmd,
                capture_output=False,
                text=True,
                check=True
            )
            
            elapsed = time.time() - start_time
            self.logger.info(f"✅ {stage.name} 完成! 耗时: {elapsed:.1f}s")
            return True
            
        except subprocess.CalledProcessError as e:
            elapsed = time.time() - start_time
            self.logger.error(f"❌ {stage.name} 失败! 耗时: {elapsed:.1f}s")
            self.logger.error(f"返回码: {e.returncode}")
            return False
        
        except Exception as e:
            self.logger.error(f"❌ {stage.name} 异常: {e}")
            return False


# ========================================
# Pipeline状态管理
# ========================================
class PipelineState:
    """Pipeline状态管理"""
    
    def __init__(self, state_file: Path):
        self.state_file = state_file
        self.state = self._load_state()
    
    def _load_state(self) -> Dict:
        """加载状态"""
        if self.state_file.exists():
            with open(self.state_file, 'r') as f:
                return json.load(f)
        return {
            "runs": [],
            "last_run": None,
            "completed_stages": {}
        }
    
    def save_state(self):
        """保存状态"""
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.state_file, 'w') as f:
            json.dump(self.state, f, indent=2, default=str)
    
    def record_stage_run(self, stage_id: str, success: bool, elapsed_time: float):
        """记录阶段运行"""
        timestamp = datetime.now().isoformat()
        
        if stage_id not in self.state["completed_stages"]:
            self.state["completed_stages"][stage_id] = []
        
        self.state["completed_stages"][stage_id].append({
            "timestamp": timestamp,
            "success": success,
            "elapsed_time": elapsed_time
        })
        
        self.state["last_run"] = timestamp
        self.save_state()
    
    def record_pipeline_run(self, stages_run: List[str], all_success: bool):
        """记录pipeline运行"""
        self.state["runs"].append({
            "timestamp": datetime.now().isoformat(),
            "stages": stages_run,
            "all_success": all_success
        })
        self.save_state()


# ========================================
# 主Pipeline类
# ========================================
class LOKIPipeline:
    """LOKI Pipeline主类"""
    
    def __init__(
        self,
        config_path: str,
        scripts_dir: str = None,
        force_rerun: bool = False,
        stages_to_run: List[str] = None,
        stages_to_skip: List[str] = None
    ):
        self.config_processor = ConfigProcessor(config_path)
        self.config = self.config_processor.config
        
        # 设置路径
        self.base_output_dir = Path(self.config['global']['base_output_dir'])
        self.experiment_name = self.config['global']['experiment_name']
        self.experiment_dir = self.base_output_dir / self.experiment_name
        
        # 脚本目录
        if scripts_dir:
            self.scripts_dir = Path(scripts_dir)
        else:
            self.scripts_dir = Path(__file__).parent
        
        # 运行控制
        self.force_rerun = force_rerun
        self.stages_to_run = stages_to_run
        self.stages_to_skip = stages_to_skip or []
        
        # 初始化组件
        self.checker = StageChecker(self.base_output_dir, self.experiment_name)
        
        # 设置日志
        log_level = self.config['pipeline'].get('log_level', 'INFO')
        self.logger = setup_logging(log_level, self.experiment_dir / "logs")
        
        self.runner = StageRunner(self.scripts_dir, self.logger)
        
        # 状态管理
        state_file = self.experiment_dir / self.config['pipeline'].get('state_file', 'pipeline_state.json')
        self.state = PipelineState(state_file)
    
    def _get_stages_to_run(self) -> List[str]:
        """确定要运行的阶段"""
        # 从配置获取
        if self.stages_to_run:
            stages = self.stages_to_run
        else:
            stages = self.config['pipeline'].get('stages_to_run', list(STAGES.keys()))
        
        # 过滤跳过的阶段
        stages = [s for s in stages if s not in self.stages_to_skip]
        
        # 确保顺序正确
        ordered_stages = []
        for stage_id in STAGES.keys():
            if stage_id in stages:
                ordered_stages.append(stage_id)
        
        return ordered_stages

    def _should_run_stage(self, stage_id: str) -> Tuple[bool, str]:

        if self.force_rerun:
            return True, "强制重跑模式"

        # 检查是否已完成
        auto_skip = self.config['pipeline'].get('auto_skip_completed', True)
        if auto_skip:
            completed, missing = self.checker.check_stage_completed(stage_id)
            if completed:
                return False, "已完成（所有输出文件存在）"

            # 部分完成的情况：显示已有和缺少的文件
            existing = self.checker.get_existing_outputs(stage_id)
            if existing:
                self.logger.info(f"   已存在文件: {existing}")
                self.logger.info(f"   缺少文件: {missing}")
                self.logger.info(f"   注意: 将重新运行整个阶段（各阶段内部可实现增量逻辑）")

        # 检查依赖
        if self.config['pipeline'].get('check_dependencies', True):
            deps_ok, missing_deps = self.checker.check_dependencies(stage_id)
            if not deps_ok:
                return False, f"依赖未满足: {missing_deps}"

        return True, "准备运行"
    
    def print_status(self):
        """打印当前状态"""
        self.logger.info("\n" + "="*70)
        self.logger.info("📊 LOKI Pipeline 状态检查")
        self.logger.info("="*70)
        
        status = self.checker.get_stage_status()
        
        for stage_id, stage in STAGES.items():
            stage_status = status[stage_id]
            
            if stage_status["completed"]:
                icon = "✅"
                state = "已完成"
            elif stage_status["dependencies_satisfied"]:
                icon = "⏳"
                state = "待运行"
            else:
                icon = "⚠️"
                state = f"依赖缺失: {stage_status['missing_dependencies']}"
            
            self.logger.info(f"\n{icon} {stage.name}")
            self.logger.info(f"   状态: {state}")
            self.logger.info(f"   输出目录: {stage_status['output_dir']}")
            
            if not stage_status["completed"] and stage_status["missing_outputs"]:
                self.logger.info(f"   缺少文件: {stage_status['missing_outputs'][:3]}...")
        
        self.logger.info("\n" + "="*70)
    
    def run(self) -> bool:
        """
        运行Pipeline
        
        Returns:
            True if all stages succeeded, False otherwise
        """
        self.logger.info("\n" + "="*70)
        self.logger.info("🚀 LOKI Pipeline 启动")
        self.logger.info("="*70)
        self.logger.info(f"实验名称: {self.experiment_name}")
        self.logger.info(f"输出目录: {self.experiment_dir}")
        self.logger.info(f"配置文件: {self.config_processor.config_path}")
        
        # 打印状态
        self.print_status()
        
        # 确定要运行的阶段
        stages_to_run = self._get_stages_to_run()
        self.logger.info(f"\n计划运行阶段: {stages_to_run}")
        
        # 运行各阶段
        results = {}
        stages_run = []
        all_success = True
        
        for stage_id in stages_to_run:
            should_run, reason = self._should_run_stage(stage_id)
            
            if not should_run:
                self.logger.info(f"\n⏭️ 跳过 {STAGES[stage_id].name}: {reason}")
                results[stage_id] = {"skipped": True, "reason": reason}
                continue
            
            # 生成阶段配置
            stage_config = self.config_processor.generate_stage_config(stage_id, self.checker)
            
            # 保存阶段配置
            output_dir = self.checker.get_stage_output_dir(stage_id)
            config_path = self.config_processor.save_stage_config(stage_id, stage_config, output_dir)
            
            # 运行阶段
            start_time = time.time()
            success = self.runner.run_stage(stage_id, config_path)
            elapsed = time.time() - start_time
            
            # 记录结果
            results[stage_id] = {
                "success": success,
                "elapsed_time": elapsed
            }
            stages_run.append(stage_id)
            
            self.state.record_stage_run(stage_id, success, elapsed)
            
            if not success:
                all_success = False
                if not self.config['pipeline'].get('continue_on_failure', False):
                    self.logger.error(f"❌ Pipeline 在 {stage_id} 处停止")
                    break
        
        # 记录pipeline运行
        self.state.record_pipeline_run(stages_run, all_success)
        
        # 打印总结
        self._print_summary(results, stages_run, all_success)
        
        return all_success
    
    def _print_summary(self, results: Dict, stages_run: List[str], all_success: bool):
        """打印运行总结"""
        self.logger.info("\n" + "="*70)
        self.logger.info("📊 Pipeline 运行总结")
        self.logger.info("="*70)
        
        total_time = sum(
            r.get('elapsed_time', 0) 
            for r in results.values() 
            if not r.get('skipped')
        )
        
        for stage_id, result in results.items():
            if result.get('skipped'):
                self.logger.info(f"⏭️ {STAGES[stage_id].name}: 跳过 ({result['reason']})")
            elif result.get('success'):
                self.logger.info(f"✅ {STAGES[stage_id].name}: 成功 ({result['elapsed_time']:.1f}s)")
            else:
                self.logger.info(f"❌ {STAGES[stage_id].name}: 失败 ({result['elapsed_time']:.1f}s)")
        
        self.logger.info(f"\n总耗时: {total_time:.1f}s")
        self.logger.info(f"运行阶段: {len(stages_run)}/{len(results)}")
        
        if all_success:
            self.logger.info("\n🎉 Pipeline 运行成功!")
        else:
            self.logger.info("\n❌ Pipeline 运行失败!")
        
        self.logger.info("="*70)


# ========================================
# 命令行入口
# ========================================
def main():
    parser = argparse.ArgumentParser(
        description="LOKI Pipeline - 统一运行脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 运行完整pipeline
  python run_pipeline.py --config loki_config.yaml
  
  # 只运行特定阶段
  python run_pipeline.py --config loki_config.yaml --stages stage0 stage3 stage4
  
  # 跳过特定阶段
  python run_pipeline.py --config loki_config.yaml --skip stage1 stage2
  
  # 强制重跑所有阶段
  python run_pipeline.py --config loki_config.yaml --force-rerun
  
  # 只检查状态
  python run_pipeline.py --config loki_config.yaml --status-only
        """
    )
    
    parser.add_argument(
        '--config', '-c',
        type=str,
        required=True,
        help='YAML配置文件路径'
    )
    
    parser.add_argument(
        '--scripts-dir', '-d',
        type=str,
        default=None,
        help='阶段脚本所在目录（默认为当前脚本所在目录）'
    )
    
    parser.add_argument(
        '--stages', '-s',
        nargs='+',
        type=str,
        choices=list(STAGES.keys()),
        default=None,
        help='要运行的阶段列表'
    )
    
    parser.add_argument(
        '--skip',
        nargs='+',
        type=str,
        choices=list(STAGES.keys()),
        default=None,
        help='要跳过的阶段列表'
    )
    
    parser.add_argument(
        '--force-rerun', '-f',
        action='store_true',
        help='强制重跑所有阶段（忽略已完成检测）'
    )
    
    parser.add_argument(
        '--status-only',
        action='store_true',
        help='只显示状态，不运行任何阶段'
    )
    
    args = parser.parse_args()
    
    # 检查配置文件
    if not Path(args.config).exists():
        print(f"❌ 配置文件不存在: {args.config}")
        sys.exit(1)
    
    # 创建pipeline
    pipeline = LOKIPipeline(
        config_path=args.config,
        scripts_dir=args.scripts_dir,
        force_rerun=args.force_rerun,
        stages_to_run=args.stages,
        stages_to_skip=args.skip
    )
    
    # 只显示状态
    if args.status_only:
        pipeline.print_status()
        sys.exit(0)
    
    # 运行pipeline
    success = pipeline.run()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
