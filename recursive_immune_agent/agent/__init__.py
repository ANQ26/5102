"""
核心智能体模块初始化
====================

核心智能体模块协调所有子系统，实现"技能库—自解释—熵增质疑—代码重构"的闭环机制。
智能体是系统的大脑，负责决策、协调和持续进化。
"""

from recursive_immune_agent.agent.recursive_agent import RecursiveAgent, AgentState, EvolutionCycle
from recursive_immune_agent.agent.main_loop import MainLoop, LoopStatus

__all__ = [
    "RecursiveAgent",
    "AgentState",
    "EvolutionCycle",
    "MainLoop",
    "LoopStatus"
]
