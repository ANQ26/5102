"""
熵增质疑模块初始化
==================

熵增质疑模块是系统的"免疫系统"核心，负责检测逻辑缺陷、识别不确定性、
评估代码风险，并生成质疑问题驱动系统自我改进。通过持续的质疑和检测，
系统能够主动发现潜在问题并触发改进机制。
"""

from recursive_immune_agent.entropy_questioning.detector import EntropyDetector, DetectionResult, IssueType
from recursive_immune_agent.entropy_questioning.uncertainty_calculator import UncertaintyCalculator, UncertaintyMetrics
from recursive_immune_agent.entropy_questioning.question_generator import QuestionGenerator, Question

__all__ = [
    "EntropyDetector",
    "DetectionResult",
    "IssueType",
    "UncertaintyCalculator",
    "UncertaintyMetrics",
    "QuestionGenerator",
    "Question"
]
