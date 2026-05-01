"""
代码重构模块初始化
==================

代码重构模块负责基于检测到的问题，智能地改进和优化代码。
通过大语言模型生成改进方案，结合代码验证确保重构的安全性和正确性。
"""

from recursive_immune_agent.code_refactor.refactor_engine import RefactorEngine, RefactorResult, RefactorType
from recursive_immune_agent.code_refactor.code_analyzer import CodeAnalyzer, AnalysisReport
from recursive_immune_agent.code_refactor.code_validator import CodeValidator, ValidationResult

__all__ = [
    "RefactorEngine",
    "RefactorResult",
    "RefactorType",
    "CodeAnalyzer",
    "AnalysisReport",
    "CodeValidator",
    "ValidationResult"
]
