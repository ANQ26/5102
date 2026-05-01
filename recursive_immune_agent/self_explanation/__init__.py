"""
自解释模块初始化
================

自解释模块使系统具备解释自身行为和决策的能力，是系统可理解性和可信度的重要保障。
通过自然语言解释，系统可以向用户或自身阐明推理过程、代码逻辑和决策依据。
"""

from recursive_immune_agent.self_explanation.explainer import SelfExplainer, Explanation
from recursive_immune_agent.self_explanation.explanation_store import ExplanationStore

__all__ = [
    "SelfExplainer",
    "Explanation",
    "ExplanationStore"
]
