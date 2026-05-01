"""
系统配置模块
============

管理递归免疫智能体系统的配置参数，包括LLM模型配置、
技能库路径、自解释参数、熵增质疑阈值等。
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class LLMConfig:
    """大语言模型配置"""
    
    model_name: str = "gpt-4o"
    api_key: Optional[str] = None
    api_base: Optional[str] = None
    temperature: float = 0.7
    max_tokens: int = 4096
    timeout: int = 60
    retry_times: int = 3
    retry_delay: float = 2.0
    
    def __post_init__(self):
        if self.api_key is None:
            self.api_key = os.getenv("OPENAI_API_KEY")
        if self.api_base is None:
            self.api_base = os.getenv("OPENAI_API_BASE")


@dataclass
class SkillsConfig:
    """技能库配置"""
    
    skills_directory: str = "./skills"
    auto_save: bool = True
    max_skill_versions: int = 10
    enable_version_control: bool = True
    safe_mode: bool = True
    whitelisted_modules: List[str] = field(default_factory=lambda: [
        "math", "random", "json", "time", "datetime",
        "collections", "itertools", "functools", "operator",
        "string", "re", "hashlib", "base64", "csv",
        "typing", "dataclasses", "enum"
    ])


@dataclass
class SelfExplanationConfig:
    """自解释模块配置"""
    
    enable_explanation: bool = True
    explanation_depth: int = 3
    max_explanation_length: int = 2000
    store_explanations: bool = True
    explanations_directory: str = "./explanations"


@dataclass
class EntropyConfig:
    """熵增质疑模块配置"""
    
    entropy_threshold: float = 0.7
    uncertainty_threshold: float = 0.6
    confidence_threshold: float = 0.8
    enable_auto_detection: bool = True
    detection_interval: float = 5.0
    max_questions_per_cycle: int = 5
    question_types: List[str] = field(default_factory=lambda: [
        "logical_consistency",
        "edge_case_handling",
        "performance_optimization",
        "security_risk",
        "code_quality"
    ])


@dataclass
class RefactorConfig:
    """代码重构模块配置"""
    
    enable_auto_refactor: bool = True
    refactor_threshold: float = 0.75
    max_refactor_attempts: int = 3
    test_before_apply: bool = True
    backup_before_refactor: bool = True
    refactor_types: List[str] = field(default_factory=lambda: [
        "code_optimization",
        "bug_fix",
        "readability_improvement",
        "performance_enhancement",
        "security_hardening"
    ])


@dataclass
class AgentConfig:
    """核心智能体配置"""
    
    auto_evolution: bool = True
    evolution_cycles: int = -1
    cycle_delay: float = 1.0
    max_memory_size: int = 1000
    enable_logging: bool = True
    log_level: str = "INFO"
    log_directory: str = "./logs"
    
    evolution_strategies: List[str] = field(default_factory=lambda: [
        "skill_improvement",
        "new_skill_discovery",
        "self_optimization",
        "environment_adaptation"
    ])


@dataclass
class Config:
    """系统总配置"""
    
    llm: LLMConfig = field(default_factory=LLMConfig)
    skills: SkillsConfig = field(default_factory=SkillsConfig)
    self_explanation: SelfExplanationConfig = field(default_factory=SelfExplanationConfig)
    entropy: EntropyConfig = field(default_factory=EntropyConfig)
    refactor: RefactorConfig = field(default_factory=RefactorConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    
    system_name: str = "Recursive Immune Agent System"
    system_version: str = "1.0.0"
    working_directory: str = "./"
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "Config":
        """从字典创建配置"""
        config = cls()
        
        if "llm" in config_dict:
            for key, value in config_dict["llm"].items():
                setattr(config.llm, key, value)
        
        if "skills" in config_dict:
            for key, value in config_dict["skills"].items():
                setattr(config.skills, key, value)
        
        if "self_explanation" in config_dict:
            for key, value in config_dict["self_explanation"].items():
                setattr(config.self_explanation, key, value)
        
        if "entropy" in config_dict:
            for key, value in config_dict["entropy"].items():
                setattr(config.entropy, key, value)
        
        if "refactor" in config_dict:
            for key, value in config_dict["refactor"].items():
                setattr(config.refactor, key, value)
        
        if "agent" in config_dict:
            for key, value in config_dict["agent"].items():
                setattr(config.agent, key, value)
        
        for key in ["system_name", "system_version", "working_directory"]:
            if key in config_dict:
                setattr(config, key, config_dict[key])
        
        return config
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "system_name": self.system_name,
            "system_version": self.system_version,
            "working_directory": self.working_directory,
            "llm": {
                "model_name": self.llm.model_name,
                "temperature": self.llm.temperature,
                "max_tokens": self.llm.max_tokens,
                "timeout": self.llm.timeout,
                "retry_times": self.llm.retry_times,
            },
            "skills": {
                "skills_directory": self.skills.skills_directory,
                "auto_save": self.skills.auto_save,
                "max_skill_versions": self.skills.max_skill_versions,
                "enable_version_control": self.skills.enable_version_control,
                "safe_mode": self.skills.safe_mode,
            },
            "self_explanation": {
                "enable_explanation": self.self_explanation.enable_explanation,
                "explanation_depth": self.self_explanation.explanation_depth,
                "max_explanation_length": self.self_explanation.max_explanation_length,
                "store_explanations": self.self_explanation.store_explanations,
            },
            "entropy": {
                "entropy_threshold": self.entropy.entropy_threshold,
                "uncertainty_threshold": self.entropy.uncertainty_threshold,
                "confidence_threshold": self.entropy.confidence_threshold,
                "enable_auto_detection": self.entropy.enable_auto_detection,
                "max_questions_per_cycle": self.entropy.max_questions_per_cycle,
            },
            "refactor": {
                "enable_auto_refactor": self.refactor.enable_auto_refactor,
                "refactor_threshold": self.refactor.refactor_threshold,
                "max_refactor_attempts": self.refactor.max_refactor_attempts,
                "test_before_apply": self.refactor.test_before_apply,
                "backup_before_refactor": self.refactor.backup_before_refactor,
            },
            "agent": {
                "auto_evolution": self.agent.auto_evolution,
                "evolution_cycles": self.agent.evolution_cycles,
                "cycle_delay": self.agent.cycle_delay,
                "max_memory_size": self.agent.max_memory_size,
                "enable_logging": self.agent.enable_logging,
                "log_level": self.agent.log_level,
            }
        }
