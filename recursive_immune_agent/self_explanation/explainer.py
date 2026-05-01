"""
解释器模块
==========

自解释模块的核心，负责生成关于系统行为、决策和代码的自然语言解释。
利用大语言模型作为推理引擎，将技术实现转化为可理解的解释。
"""

import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Type

from recursive_immune_agent.config import SelfExplanationConfig
from recursive_immune_agent.llm_engine import LLMEngine, Message
from recursive_immune_agent.skills.base_skill import BaseSkill, SkillResult

logger = logging.getLogger(__name__)


class ExplanationType(Enum):
    """解释类型枚举"""
    
    DECISION = "decision"
    BEHAVIOR = "behavior"
    CODE = "code"
    ERROR = "error"
    REASONING = "reasoning"
    JUSTIFICATION = "justification"


class ExplanationDepth(Enum):
    """解释深度枚举"""
    
    BASIC = 1
    INTERMEDIATE = 2
    DETAILED = 3


@dataclass
class Explanation:
    """解释封装类"""
    
    content: str
    explanation_type: ExplanationType
    target: str
    depth: ExplanationDepth = ExplanationDepth.INTERMEDIATE
    created_at: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    version: str = "1.0"
    
    @property
    def id(self) -> str:
        """生成唯一标识"""
        content_hash = hashlib.sha256(
            f"{self.target}:{self.content}:{self.created_at.isoformat()}".encode()
        ).hexdigest()[:16]
        return f"exp_{content_hash}"
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "id": self.id,
            "content": self.content,
            "explanation_type": self.explanation_type.value,
            "target": self.target,
            "depth": self.depth.value,
            "created_at": self.created_at.isoformat(),
            "metadata": self.metadata,
            "confidence": self.confidence,
            "version": self.version
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Explanation":
        """从字典创建"""
        return cls(
            content=data["content"],
            explanation_type=ExplanationType(data["explanation_type"]),
            target=data["target"],
            depth=ExplanationDepth(data.get("depth", 2)),
            created_at=datetime.fromisoformat(data["created_at"]) if "created_at" in data else datetime.now(),
            metadata=data.get("metadata", {}),
            confidence=data.get("confidence", 1.0),
            version=data.get("version", "1.0")
        )


class SelfExplainer:
    """自解释器
    
    负责生成关于系统行为、决策和代码的自然语言解释。
    """
    
    def __init__(self, config: SelfExplanationConfig, llm_engine: LLMEngine):
        self.config = config
        self.llm_engine = llm_engine
        self._explanation_cache: Dict[str, Explanation] = {}
    
    def _build_system_prompt(self, explanation_type: ExplanationType, depth: ExplanationDepth) -> str:
        """构建系统提示词"""
        
        base_prompt = """你是一个专业的AI系统解释器。你的任务是用清晰、准确、易于理解的语言解释AI系统的行为、决策和代码。

要求：
1. 保持解释的准确性和完整性
2. 使用用户能够理解的语言，避免过度技术化的术语
3. 结构清晰，逻辑分明
4. 如有不确定的地方，诚实说明
5. 解释应该具有可验证性"""
        
        type_specific = {
            ExplanationType.DECISION: """你正在解释一个决策过程。请说明：
- 决策的目标是什么
- 考虑了哪些因素
- 为什么做出这个选择而不是其他选择
- 决策的预期结果是什么""",
            ExplanationType.BEHAVIOR: """你正在解释系统的行为。请说明：
- 系统正在做什么
- 为什么会这样做
- 这个行为的目的是什么
- 可能的影响是什么""",
            ExplanationType.CODE: """你正在解释代码逻辑。请说明：
- 这段代码的功能是什么
- 核心算法或逻辑是什么
- 关键的决策点在哪里
- 如何处理边界情况和错误""",
            ExplanationType.ERROR: """你正在解释一个错误。请说明：
- 发生了什么错误
- 错误的原因是什么
- 错误发生的位置
- 如何修复这个问题""",
            ExplanationType.REASONING: """你正在解释推理过程。请说明：
- 推理的起点是什么
- 使用了哪些规则或知识
- 推理的步骤是什么
- 最终结论是如何得出的""",
            ExplanationType.JUSTIFICATION: """你正在为某个选择提供辩护。请说明：
- 这个选择是什么
- 支持这个选择的理由有哪些
- 反对的理由有哪些
- 为什么最终选择了这个方案"""
        }
        
        depth_specific = {
            ExplanationDepth.BASIC: """请提供简洁的解释，聚焦于"是什么"和"做什么"，不需要深入技术细节。
使用简单的语言，避免专业术语。解释长度控制在100-200字。""",
            ExplanationDepth.INTERMEDIATE: """请提供适度详细的解释，说明"如何做"和"为什么"。
可以使用一些技术术语但要解释清楚。解释长度控制在300-500字。
应该包括主要的逻辑步骤和关键决策点。""",
            ExplanationDepth.DETAILED: """请提供详细的解释，深入技术细节。
可以使用专业术语，假设读者具有一定的技术背景。解释长度控制在800-1500字。
应该包括：
- 完整的逻辑流程
- 所有关键决策点及其依据
- 边界情况的处理
- 可能的替代方案及其优缺点
- 性能和安全考虑"""
        }
        
        return (
            base_prompt + "\n\n" +
            type_specific.get(explanation_type, "") + "\n\n" +
            depth_specific.get(depth, depth_specific[ExplanationDepth.INTERMEDIATE])
        )
    
    def explain_decision(
        self,
        decision: str,
        context: Optional[Dict[str, Any]] = None,
        alternatives: Optional[List[str]] = None,
        depth: ExplanationDepth = ExplanationDepth.INTERMEDIATE
    ) -> Explanation:
        """解释一个决策
        
        Args:
            decision: 决策内容
            context: 决策上下文
            alternatives: 备选方案
            depth: 解释深度
            
        Returns:
            Explanation: 解释对象
        """
        user_message_parts = [f"请解释以下决策：\n\n决策：{decision}"]
        
        if context:
            context_str = json.dumps(context, ensure_ascii=False, indent=2, default=str)
            user_message_parts.append(f"\n\n决策上下文：\n{context_str}")
        
        if alternatives:
            alt_str = "\n".join([f"- {alt}" for alt in alternatives])
            user_message_parts.append(f"\n\n考虑过的备选方案：\n{alt_str}")
        
        user_message_parts.append("\n\n请提供清晰、完整的解释。")
        
        response = self.llm_engine.chat(
            user_message="".join(user_message_parts),
            system_prompt=self._build_system_prompt(ExplanationType.DECISION, depth),
            use_history=False,
            temperature=0.3
        )
        
        explanation = Explanation(
            content=response.content,
            explanation_type=ExplanationType.DECISION,
            target=decision[:100],
            depth=depth,
            metadata={
                "context": context,
                "alternatives": alternatives,
                "model_response": response.to_dict() if hasattr(response, "to_dict") else None
            },
            confidence=0.9
        )
        
        self._cache_explanation(explanation)
        return explanation
    
    def explain_code(
        self,
        code: str,
        language: str = "python",
        context: Optional[str] = None,
        depth: ExplanationDepth = ExplanationDepth.INTERMEDIATE
    ) -> Explanation:
        """解释代码逻辑
        
        Args:
            code: 代码字符串
            language: 编程语言
            context: 代码上下文
            depth: 解释深度
            
        Returns:
            Explanation: 解释对象
        """
        user_message_parts = [f"请解释以下{language}代码：\n\n```{language}\n{code}\n```"]
        
        if context:
            user_message_parts.append(f"\n\n代码上下文：\n{context}")
        
        user_message_parts.append("\n\n请按以下结构提供解释：\n1. 功能概述\n2. 核心逻辑\n3. 关键决策点\n4. 边界情况处理\n5. 改进建议（如有）")
        
        response = self.llm_engine.chat(
            user_message="".join(user_message_parts),
            system_prompt=self._build_system_prompt(ExplanationType.CODE, depth),
            use_history=False,
            temperature=0.3
        )
        
        code_hash = hashlib.sha256(code.encode()).hexdigest()[:16]
        
        explanation = Explanation(
            content=response.content,
            explanation_type=ExplanationType.CODE,
            target=f"code_{code_hash}",
            depth=depth,
            metadata={
                "language": language,
                "code_hash": code_hash,
                "code_length": len(code),
                "context": context
            },
            confidence=0.85
        )
        
        self._cache_explanation(explanation)
        return explanation
    
    def explain_error(
        self,
        error: Exception,
        context: Optional[Dict[str, Any]] = None,
        traceback: Optional[str] = None,
        depth: ExplanationDepth = ExplanationDepth.INTERMEDIATE
    ) -> Explanation:
        """解释一个错误
        
        Args:
            error: 异常对象
            context: 错误上下文
            traceback: 堆栈跟踪
            depth: 解释深度
            
        Returns:
            Explanation: 解释对象
        """
        error_info = f"错误类型：{type(error).__name__}\n错误消息：{str(error)}"
        
        user_message_parts = [f"请解释以下错误：\n\n{error_info}"]
        
        if traceback:
            user_message_parts.append(f"\n\n堆栈跟踪：\n{traceback}")
        
        if context:
            context_str = json.dumps(context, ensure_ascii=False, indent=2, default=str)
            user_message_parts.append(f"\n\n错误上下文：\n{context_str}")
        
        user_message_parts.append("\n\n请提供以下信息：\n1. 错误含义\n2. 可能的原因\n3. 修复建议\n4. 预防措施")
        
        response = self.llm_engine.chat(
            user_message="".join(user_message_parts),
            system_prompt=self._build_system_prompt(ExplanationType.ERROR, depth),
            use_history=False,
            temperature=0.3
        )
        
        explanation = Explanation(
            content=response.content,
            explanation_type=ExplanationType.ERROR,
            target=type(error).__name__,
            depth=depth,
            metadata={
                "error_type": type(error).__name__,
                "error_message": str(error),
                "traceback": traceback,
                "context": context
            },
            confidence=0.8
        )
        
        self._cache_explanation(explanation)
        return explanation
    
    def explain_skill_execution(
        self,
        skill: BaseSkill,
        result: SkillResult,
        inputs: Optional[Dict[str, Any]] = None,
        depth: ExplanationDepth = ExplanationDepth.INTERMEDIATE
    ) -> Explanation:
        """解释技能执行
        
        Args:
            skill: 技能对象
            result: 执行结果
            inputs: 输入参数
            depth: 解释深度
            
        Returns:
            Explanation: 解释对象
        """
        execution_info = f"""技能名称：{skill.name}
技能版本：{skill.version}
执行状态：{'成功' if result.success else '失败'}
执行耗时：{result.execution_time:.4f}秒"""
        
        user_message_parts = [f"请解释以下技能执行：\n\n{execution_info}"]
        
        if inputs:
            inputs_str = json.dumps(inputs, ensure_ascii=False, indent=2, default=str)
            user_message_parts.append(f"\n\n输入参数：\n{inputs_str}")
        
        if result.success:
            user_message_parts.append(f"\n\n输出结果：{str(result.output)[:500]}")
        else:
            user_message_parts.append(f"\n\n错误信息：{result.error_message}")
        
        if result.logs:
            logs_str = "\n".join(result.logs)
            user_message_parts.append(f"\n\n执行日志：\n{logs_str}")
        
        explanation_type = ExplanationType.BEHAVIOR if result.success else ExplanationType.ERROR
        
        response = self.llm_engine.chat(
            user_message="".join(user_message_parts),
            system_prompt=self._build_system_prompt(explanation_type, depth),
            use_history=False,
            temperature=0.3
        )
        
        explanation = Explanation(
            content=response.content,
            explanation_type=explanation_type,
            target=f"skill_{skill.name}_execution",
            depth=depth,
            metadata={
                "skill_name": skill.name,
                "skill_version": skill.version,
                "inputs": inputs,
                "success": result.success,
                "execution_time": result.execution_time
            },
            confidence=0.85 if result.success else 0.7
        )
        
        self._cache_explanation(explanation)
        return explanation
    
    def explain_reasoning(
        self,
        premises: List[str],
        conclusion: str,
        rules: Optional[List[str]] = None,
        depth: ExplanationDepth = ExplanationDepth.INTERMEDIATE
    ) -> Explanation:
        """解释推理过程
        
        Args:
            premises: 前提列表
            conclusion: 结论
            rules: 推理规则
            depth: 解释深度
            
        Returns:
            Explanation: 解释对象
        """
        premises_str = "\n".join([f"- {p}" for p in premises])
        
        user_message_parts = [
            f"请解释以下推理过程：\n\n",
            f"前提：\n{premises_str}\n\n",
            f"结论：{conclusion}"
        ]
        
        if rules:
            rules_str = "\n".join([f"- {r}" for r in rules])
            user_message_parts.append(f"\n\n推理规则：\n{rules_str}")
        
        user_message_parts.append(
            "\n\n请说明推理是如何从前提得出结论的，"
            "包括每一步的逻辑关系和推理规则的应用。"
        )
        
        response = self.llm_engine.chat(
            user_message="".join(user_message_parts),
            system_prompt=self._build_system_prompt(ExplanationType.REASONING, depth),
            use_history=False,
            temperature=0.2
        )
        
        explanation = Explanation(
            content=response.content,
            explanation_type=ExplanationType.REASONING,
            target=f"reasoning_{hash(conclusion) % 10000}",
            depth=depth,
            metadata={
                "premises": premises,
                "conclusion": conclusion,
                "rules": rules
            },
            confidence=0.9
        )
        
        self._cache_explanation(explanation)
        return explanation
    
    def generate_self_explanation(
        self,
        target_type: str,
        target_data: Any,
        depth: ExplanationDepth = ExplanationDepth.INTERMEDIATE
    ) -> Explanation:
        """通用的自解释生成方法
        
        根据目标类型自动选择合适的解释方式。
        
        Args:
            target_type: 目标类型
            target_data: 目标数据
            depth: 解释深度
            
        Returns:
            Explanation: 解释对象
        """
        if target_type == "decision":
            return self.explain_decision(
                decision=str(target_data),
                context=target_data if isinstance(target_data, dict) else None,
                depth=depth
            )
        elif target_type == "code":
            code = target_data if isinstance(target_data, str) else str(target_data)
            return self.explain_code(code=code, depth=depth)
        elif target_type == "error" and isinstance(target_data, Exception):
            return self.explain_error(error=target_data, depth=depth)
        elif target_type == "reasoning":
            if isinstance(target_data, dict):
                return self.explain_reasoning(
                    premises=target_data.get("premises", []),
                    conclusion=target_data.get("conclusion", ""),
                    rules=target_data.get("rules"),
                    depth=depth
                )
            return self.explain_reasoning(
                premises=[],
                conclusion=str(target_data),
                depth=depth
            )
        else:
            return self.explain_decision(
                decision=str(target_data),
                context={"target_type": target_type},
                depth=depth
            )
    
    def _cache_explanation(self, explanation: Explanation):
        """缓存解释"""
        if self.config.store_explanations:
            self._explanation_cache[explanation.id] = explanation
    
    def get_cached_explanation(self, explanation_id: str) -> Optional[Explanation]:
        """获取缓存的解释
        
        Args:
            explanation_id: 解释ID
            
        Returns:
            Optional[Explanation]: 解释对象，如果不存在则返回None
        """
        return self._explanation_cache.get(explanation_id)
    
    def list_cached_explanations(self) -> List[Dict[str, Any]]:
        """列出所有缓存的解释
        
        Returns:
            List[Dict]: 解释信息列表
        """
        return [
            {
                "id": exp.id,
                "type": exp.explanation_type.value,
                "target": exp.target,
                "depth": exp.depth.value,
                "created_at": exp.created_at.isoformat(),
                "confidence": exp.confidence
            }
            for exp in self._explanation_cache.values()
        ]
    
    def clear_cache(self):
        """清除缓存"""
        self._explanation_cache.clear()
        logger.info("解释缓存已清除")
    
    def get_stats(self) -> Dict[str, Any]:
        """获取解释器统计信息
        
        Returns:
            Dict: 统计信息
        """
        type_counts: Dict[str, int] = {}
        for exp in self._explanation_cache.values():
            exp_type = exp.explanation_type.value
            type_counts[exp_type] = type_counts.get(exp_type, 0) + 1
        
        return {
            "cached_explanations_count": len(self._explanation_cache),
            "explanation_types": type_counts,
            "store_explanations": self.config.store_explanations,
            "max_explanation_length": self.config.max_explanation_length,
            "explanation_depth": self.config.explanation_depth
        }
