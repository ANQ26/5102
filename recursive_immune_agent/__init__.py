"""
递归免疫智能体系统
====================

一个基于Python的"递归免疫智能体系统"，利用大语言模型作为核心引擎，
通过"技能库—自解释—熵增质疑—代码重构"的闭环机制，使系统具备
在运行时主动识别逻辑缺陷、动态重写自身技能代码并实现自我进化的能力。

作者: AI Assistant
版本: 1.0.0
"""

__version__ = "1.0.0"
__author__ = "AI Assistant"

from recursive_immune_agent.config import Config
from recursive_immune_agent.llm_engine import LLMEngine
from recursive_immune_agent.skills.skill_library import SkillLibrary
from recursive_immune_agent.self_explanation.explainer import SelfExplainer
from recursive_immune_agent.entropy_questioning.detector import EntropyDetector
from recursive_immune_agent.code_refactor.refactor_engine import RefactorEngine
from recursive_immune_agent.agent.recursive_agent import RecursiveAgent

__all__ = [
    "Config",
    "LLMEngine",
    "SkillLibrary",
    "SelfExplainer",
    "EntropyDetector",
    "RefactorEngine",
    "RecursiveAgent"
]
