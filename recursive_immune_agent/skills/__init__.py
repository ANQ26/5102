"""
技能库模块初始化
================

技能库是系统的核心功能存储模块，管理所有可执行技能的注册、加载、执行和动态更新。
"""

from recursive_immune_agent.skills.base_skill import BaseSkill, SkillResult, SkillMetadata
from recursive_immune_agent.skills.skill_library import SkillLibrary
from recursive_immune_agent.skills.builtin_skills import (
    TextAnalysisSkill,
    CodeExecutionSkill,
    DataTransformationSkill,
    MathematicalCalculationSkill,
    LogicReasoningSkill
)

__all__ = [
    "BaseSkill",
    "SkillResult",
    "SkillMetadata",
    "SkillLibrary",
    "TextAnalysisSkill",
    "CodeExecutionSkill",
    "DataTransformationSkill",
    "MathematicalCalculationSkill",
    "LogicReasoningSkill"
]
