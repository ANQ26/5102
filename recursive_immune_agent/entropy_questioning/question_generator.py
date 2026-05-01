"""
问题生成器模块
==============

负责生成质疑问题，驱动系统自我反思和改进。
通过智能生成有针对性的问题，系统能够主动发现盲点并触发改进机制。
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from recursive_immune_agent.config import EntropyConfig
from recursive_immune_agent.entropy_questioning.detector import DetectionResult, Issue, IssueType, Severity
from recursive_immune_agent.llm_engine import LLMEngine

logger = logging.getLogger(__name__)


class QuestionCategory(Enum):
    """问题类别枚举"""
    
    LOGIC_VALIDATION = "logic_validation"
    EDGE_CASE = "edge_case"
    SECURITY = "security"
    PERFORMANCE = "performance"
    MAINTAINABILITY = "maintainability"
    DOCUMENTATION = "documentation"
    TEST_COVERAGE = "test_coverage"
    DEPENDENCY = "dependency"
    SCALABILITY = "scalability"
    USABILITY = "usability"


@dataclass
class Question:
    """质疑问题"""
    
    content: str
    category: QuestionCategory
    priority: int = 1
    context: Dict[str, Any] = field(default_factory=dict)
    related_issues: List[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    answer: Optional[str] = None
    resolved: bool = False
    resolved_at: Optional[datetime] = None
    
    @property
    def id(self) -> str:
        """生成唯一标识"""
        import hashlib
        content = f"{self.category.value}:{self.content}:{self.created_at.isoformat()}"
        return hashlib.sha256(content.encode()).hexdigest()[:12]
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "id": self.id,
            "content": self.content,
            "category": self.category.value,
            "priority": self.priority,
            "context": self.context,
            "related_issues": self.related_issues,
            "created_at": self.created_at.isoformat(),
            "answer": self.answer,
            "resolved": self.resolved,
            "resolved_at": self.resolved_at.isoformat() if self.resolved_at else None
        }
    
    def resolve(self, answer: str):
        """标记问题已解决
        
        Args:
            answer: 问题答案/解决方案
        """
        self.answer = answer
        self.resolved = True
        self.resolved_at = datetime.now()


class BaseQuestionStrategy(ABC):
    """问题生成策略基类"""
    
    def __init__(self, name: str):
        self.name = name
    
    @abstractmethod
    def generate(self, target: Any, context: Dict[str, Any]) -> List[Question]:
        """生成问题
        
        Args:
            target: 检测目标
            context: 上下文信息
            
        Returns:
            List[Question]: 生成的问题列表
        """
        pass


class IssueBasedStrategy(BaseQuestionStrategy):
    """基于检测问题的问题生成策略"""
    
    def __init__(self):
        super().__init__("issue_based")
        
        self._issue_question_templates: Dict[IssueType, List[Dict[str, Any]]] = {
            IssueType.LOGICAL_ERROR: [
                {
                    "category": QuestionCategory.LOGIC_VALIDATION,
                    "template": "这个逻辑错误 '{error}' 会在什么情况下触发？如何复现？",
                    "priority": 3
                },
                {
                    "category": QuestionCategory.LOGIC_VALIDATION,
                    "template": "这个逻辑错误的根本原因是什么？如何证明修复方案是正确的？",
                    "priority": 3
                }
            ],
            IssueType.EDGE_CASE_MISSING: [
                {
                    "category": QuestionCategory.EDGE_CASE,
                    "template": "除了已识别的边界情况，还有哪些可能的极端输入需要考虑？",
                    "priority": 2
                },
                {
                    "category": QuestionCategory.EDGE_CASE,
                    "template": "如何设计测试用例来覆盖所有边界情况？",
                    "priority": 2
                }
            ],
            IssueType.SECURITY_RISK: [
                {
                    "category": QuestionCategory.SECURITY,
                    "template": "这个安全漏洞 '{description}' 可能被如何利用？潜在的攻击路径是什么？",
                    "priority": 3
                },
                {
                    "category": QuestionCategory.SECURITY,
                    "template": "修复这个安全问题的最佳实践是什么？是否有替代方案？",
                    "priority": 3
                }
            ],
            IssueType.PERFORMANCE_ISSUE: [
                {
                    "category": QuestionCategory.PERFORMANCE,
                    "template": "这个性能问题在什么规模下会变得显著？如何量化影响？",
                    "priority": 2
                },
                {
                    "category": QuestionCategory.PERFORMANCE,
                    "template": "优化后预期的性能提升是多少？如何验证优化效果？",
                    "priority": 2
                }
            ],
            IssueType.CODE_SMELL: [
                {
                    "category": QuestionCategory.MAINTAINABILITY,
                    "template": "重构这个代码坏味道会如何提高代码可维护性？",
                    "priority": 1
                },
                {
                    "category": QuestionCategory.MAINTAINABILITY,
                    "template": "是否有自动化工具可以帮助检测和修复这类问题？",
                    "priority": 1
                }
            ],
            IssueType.ERROR_HANDLING_MISSING: [
                {
                    "category": QuestionCategory.LOGIC_VALIDATION,
                    "template": "缺少的错误处理可能导致什么问题？如何优雅地处理这些异常？",
                    "priority": 2
                },
                {
                    "category": QuestionCategory.LOGIC_VALIDATION,
                    "template": "应该记录哪些日志信息来帮助调试这类问题？",
                    "priority": 1
                }
            ],
            IssueType.BOUNDARY_ERROR: [
                {
                    "category": QuestionCategory.EDGE_CASE,
                    "template": "这个边界错误可能导致什么后果？如何添加适当的边界检查？",
                    "priority": 3
                }
            ],
            IssueType.UNCERTAINTY: [
                {
                    "category": QuestionCategory.LOGIC_VALIDATION,
                    "template": "是什么导致了这种不确定性？如何收集更多证据来减少不确定性？",
                    "priority": 2
                }
            ]
        }
    
    def generate(self, detection_result: DetectionResult, context: Dict[str, Any]) -> List[Question]:
        """基于检测结果生成问题"""
        questions: List[Question] = []
        
        for issue in detection_result.issues:
            templates = self._issue_question_templates.get(issue.issue_type, [])
            
            for template_info in templates:
                content = template_info["template"].format(
                    error=issue.description[:50] if len(issue.description) > 50 else issue.description,
                    description=issue.description
                )
                
                question = Question(
                    content=content,
                    category=template_info["category"],
                    priority=self._calculate_priority(issue.severity, template_info["priority"]),
                    context={
                        "issue_id": issue.id,
                        "issue_type": issue.issue_type.value,
                        "issue_description": issue.description,
                        "issue_location": issue.location,
                        "severity": issue.severity.value
                    },
                    related_issues=[issue.id]
                )
                questions.append(question)
        
        return questions
    
    def _calculate_priority(self, severity: Severity, base_priority: int) -> int:
        """计算问题优先级"""
        severity_weight = {
            Severity.CRITICAL: 3,
            Severity.HIGH: 2,
            Severity.MEDIUM: 1,
            Severity.LOW: 0,
            Severity.INFO: 0
        }
        
        weight = severity_weight.get(severity, 0)
        return min(base_priority + weight, 3)


class EntropyBasedStrategy(BaseQuestionStrategy):
    """基于熵值的问题生成策略"""
    
    def __init__(self):
        super().__init__("entropy_based")
        
        self._entropy_threshold_questions: List[Dict[str, Any]] = [
            {
                "threshold": 0.9,
                "category": QuestionCategory.LOGIC_VALIDATION,
                "question": "检测到极高的熵值 ({entropy:.2%})，系统可能存在严重的逻辑混乱。最关键的问题是什么？",
                "priority": 3
            },
            {
                "threshold": 0.7,
                "category": QuestionCategory.MAINTAINABILITY,
                "question": "熵值 ({entropy:.2%}) 超过阈值，需要系统性的代码审查。应该从哪些方面入手？",
                "priority": 2
            },
            {
                "threshold": 0.5,
                "category": QuestionCategory.MAINTAINABILITY,
                "question": "存在中等程度的熵值 ({entropy:.2%})，是否有可以优化的地方？",
                "priority": 1
            }
        ]
    
    def generate(self, detection_result: DetectionResult, context: Dict[str, Any]) -> List[Question]:
        """基于熵值生成问题"""
        questions: List[Question] = []
        
        entropy = detection_result.entropy_score
        uncertainty = detection_result.uncertainty_score
        
        for threshold_info in sorted(self._entropy_threshold_questions, key=lambda x: x["threshold"], reverse=True):
            if entropy >= threshold_info["threshold"]:
                question = Question(
                    content=threshold_info["question"].format(entropy=entropy),
                    category=threshold_info["category"],
                    priority=threshold_info["priority"],
                    context={
                        "entropy_score": entropy,
                        "uncertainty_score": uncertainty,
                        "issues_count": len(detection_result.issues)
                    }
                )
                questions.append(question)
                break
        
        if uncertainty > 0.6:
            question = Question(
                content=f"检测到较高的不确定性 ({uncertainty:.2%})，是什么因素导致了这种不确定性？如何降低？",
                category=QuestionCategory.LOGIC_VALIDATION,
                priority=2,
                context={
                    "uncertainty_score": uncertainty,
                    "entropy_score": entropy
                }
            )
            questions.append(question)
        
        return questions


class LLMQuestionStrategy(BaseQuestionStrategy):
    """基于LLM的问题生成策略"""
    
    def __init__(self, llm_engine: LLMEngine):
        super().__init__("llm_based")
        self.llm_engine = llm_engine
    
    def generate(self, detection_result: DetectionResult, context: Dict[str, Any]) -> List[Question]:
        """使用LLM生成深度问题"""
        questions: List[Question] = []
        
        issues_summary = self._build_issues_summary(detection_result)
        
        system_prompt = """你是一位资深的软件架构师和代码审查专家。你的任务是基于检测到的问题生成深入的质疑问题。

要求：
1. 问题应该具有探索性，能够引导深入思考
2. 问题应该针对根本原因，而不仅仅是表面现象
3. 问题应该考虑长期影响和可维护性
4. 每个问题应该属于以下类别之一：
   - logic_validation: 逻辑验证
   - edge_case: 边界情况
   - security: 安全性
   - performance: 性能
   - maintainability: 可维护性
   - documentation: 文档
   - test_coverage: 测试覆盖
   - dependency: 依赖
   - scalability: 可扩展性
   - usability: 可用性

请按以下JSON格式输出问题：
{
    "questions": [
        {
            "content": "问题内容",
            "category": "类别",
            "priority": 1-3的优先级数字（3最高）,
            "reasoning": "为什么这个问题重要"
        }
    ]
}"""
        
        user_message = f"""基于以下检测结果，生成3-5个深入的质疑问题：

检测摘要：
{issues_summary}

熵值分数: {detection_result.entropy_score:.2%}
不确定性分数: {detection_result.uncertainty_score:.2%}
检测到的问题数量: {len(detection_result.issues)}

请生成能够引导深入分析和改进的问题。"""
        
        try:
            response = self.llm_engine.chat(
                user_message=user_message,
                system_prompt=system_prompt,
                use_history=False,
                temperature=0.7
            )
            
            parsed = response.parse_json()
            if parsed and "questions" in parsed:
                for item in parsed["questions"]:
                    try:
                        category = QuestionCategory(item.get("category", "logic_validation"))
                    except ValueError:
                        category = QuestionCategory.LOGIC_VALIDATION
                    
                    question = Question(
                        content=item.get("content", ""),
                        category=category,
                        priority=min(int(item.get("priority", 1)), 3),
                        context={
                            "llm_generated": True,
                            "reasoning": item.get("reasoning", ""),
                            "entropy_score": detection_result.entropy_score,
                            "issues_count": len(detection_result.issues)
                        }
                    )
                    questions.append(question)
        
        except Exception as e:
            logger.error(f"LLM问题生成失败: {e}")
        
        return questions
    
    def _build_issues_summary(self, detection_result: DetectionResult) -> str:
        """构建问题摘要"""
        lines = []
        
        by_severity: Dict[str, List[Issue]] = {}
        for issue in detection_result.issues:
            sev = issue.severity.value
            if sev not in by_severity:
                by_severity[sev] = []
            by_severity[sev].append(issue)
        
        for severity in ["critical", "high", "medium", "low", "info"]:
            if severity in by_severity:
                lines.append(f"\n{severity.upper()} 级别问题 ({len(by_severity[severity])}个):")
                for issue in by_severity[severity][:5]:
                    lines.append(f"  - [{issue.issue_type.value}] {issue.description[:80]}")
                    if issue.location:
                        lines.append(f"    位置: {issue.location}")
        
        return "\n".join(lines)


class QuestionGenerator:
    """问题生成器
    
    综合使用多种策略生成质疑问题，驱动系统自我反思和改进。
    """
    
    def __init__(self, config: EntropyConfig, llm_engine: LLMEngine):
        self.config = config
        self.llm_engine = llm_engine
        
        self._strategies: List[BaseQuestionStrategy] = [
            IssueBasedStrategy(),
            EntropyBasedStrategy(),
            LLMQuestionStrategy(llm_engine)
        ]
        
        self._question_history: Dict[str, Question] = {}
        self._unresolved_questions: List[str] = []
    
    def add_strategy(self, strategy: BaseQuestionStrategy):
        """添加自定义策略"""
        self._strategies.append(strategy)
        logger.info(f"已添加问题生成策略: {strategy.name}")
    
    def generate_questions(
        self,
        detection_result: DetectionResult,
        context: Optional[Dict[str, Any]] = None,
        max_questions: int = 10
    ) -> List[Question]:
        """生成质疑问题
        
        Args:
            detection_result: 检测结果
            context: 上下文信息
            max_questions: 最大问题数量
            
        Returns:
            List[Question]: 生成的问题列表
        """
        all_questions: List[Question] = []
        ctx = context or {}
        
        for strategy in self._strategies:
            try:
                questions = strategy.generate(detection_result, ctx)
                all_questions.extend(questions)
                logger.debug(f"策略 {strategy.name} 生成了 {len(questions)} 个问题")
            except Exception as e:
                logger.error(f"问题生成策略 {strategy.name} 执行失败: {e}")
        
        all_questions = self._deduplicate_questions(all_questions)
        all_questions.sort(key=lambda q: q.priority, reverse=True)
        
        selected_questions = all_questions[:max_questions]
        
        for question in selected_questions:
            self._question_history[question.id] = question
            self._unresolved_questions.append(question.id)
        
        logger.info(f"生成了 {len(selected_questions)} 个质疑问题")
        
        return selected_questions
    
    def _deduplicate_questions(self, questions: List[Question]) -> List[Question]:
        """去重问题"""
        seen_contents = set()
        unique_questions = []
        
        for question in questions:
            content_key = question.content.lower()[:100]
            if content_key not in seen_contents:
                seen_contents.add(content_key)
                unique_questions.append(question)
        
        return unique_questions
    
    def get_question(self, question_id: str) -> Optional[Question]:
        """获取问题
        
        Args:
            question_id: 问题ID
            
        Returns:
            Optional[Question]: 问题对象
        """
        return self._question_history.get(question_id)
    
    def resolve_question(self, question_id: str, answer: str) -> bool:
        """解决问题
        
        Args:
            question_id: 问题ID
            answer: 解决方案/答案
            
        Returns:
            bool: 是否成功解决
        """
        question = self._question_history.get(question_id)
        if question is None:
            logger.warning(f"问题不存在: {question_id}")
            return False
        
        question.resolve(answer)
        
        if question_id in self._unresolved_questions:
            self._unresolved_questions.remove(question_id)
        
        logger.info(f"问题已解决: {question_id}")
        return True
    
    def get_unresolved_questions(
        self,
        category: Optional[QuestionCategory] = None,
        min_priority: int = 1
    ) -> List[Question]:
        """获取未解决的问题
        
        Args:
            category: 按类别筛选
            min_priority: 最小优先级
            
        Returns:
            List[Question]: 未解决的问题列表
        """
        questions = []
        
        for qid in self._unresolved_questions:
            question = self._question_history.get(qid)
            if question is None:
                continue
            
            if category and question.category != category:
                continue
            
            if question.priority < min_priority:
                continue
            
            questions.append(question)
        
        questions.sort(key=lambda q: q.priority, reverse=True)
        
        return questions
    
    def get_question_stats(self) -> Dict[str, Any]:
        """获取问题统计信息
        
        Returns:
            Dict: 统计信息
        """
        category_counts: Dict[str, int] = {}
        resolved_count = 0
        unresolved_count = len(self._unresolved_questions)
        
        for question in self._question_history.values():
            cat = question.category.value
            category_counts[cat] = category_counts.get(cat, 0) + 1
            if question.resolved:
                resolved_count += 1
        
        total = len(self._question_history)
        
        return {
            "total_questions": total,
            "resolved_count": resolved_count,
            "unresolved_count": unresolved_count,
            "resolution_rate": resolved_count / total if total > 0 else 0.0,
            "category_distribution": category_counts,
            "strategies_used": [s.name for s in self._strategies]
        }
    
    def generate_reflection_questions(
        self,
        context: Dict[str, Any],
        focus_areas: Optional[List[str]] = None
    ) -> List[Question]:
        """生成反思问题
        
        用于系统自我反思，不依赖具体的检测结果。
        
        Args:
            context: 上下文信息
            focus_areas: 关注领域
            
        Returns:
            List[Question]: 反思问题列表
        """
        questions: List[Question] = []
        
        default_reflections = [
            {
                "content": "当前系统的最大弱点是什么？如何发现和改进？",
                "category": QuestionCategory.MAINTAINABILITY,
                "priority": 2
            },
            {
                "content": "最近的变更是否引入了新的技术债务？如何偿还？",
                "category": QuestionCategory.MAINTAINABILITY,
                "priority": 2
            },
            {
                "content": "系统是否适应了当前的环境变化？还需要哪些调整？",
                "category": QuestionCategory.SCALABILITY,
                "priority": 2
            },
            {
                "content": "测试覆盖是否足够？哪些区域需要更多测试？",
                "category": QuestionCategory.TEST_COVERAGE,
                "priority": 1
            },
            {
                "content": "文档是否与代码同步？哪些文档需要更新？",
                "category": QuestionCategory.DOCUMENTATION,
                "priority": 1
            }
        ]
        
        focus_map = {
            "logic": QuestionCategory.LOGIC_VALIDATION,
            "security": QuestionCategory.SECURITY,
            "performance": QuestionCategory.PERFORMANCE,
            "maintainability": QuestionCategory.MAINTAINABILITY,
            "documentation": QuestionCategory.DOCUMENTATION,
            "testing": QuestionCategory.TEST_COVERAGE,
            "dependencies": QuestionCategory.DEPENDENCY,
            "scalability": QuestionCategory.SCALABILITY
        }
        
        for reflection in default_reflections:
            if focus_areas:
                focus_categories = [focus_map.get(f) for f in focus_areas]
                if reflection["category"] not in focus_categories:
                    continue
            
            question = Question(
                content=reflection["content"],
                category=reflection["category"],
                priority=reflection["priority"],
                context={
                    "reflection_type": "system_self_reflection",
                    "context": context
                }
            )
            questions.append(question)
            self._question_history[question.id] = question
            self._unresolved_questions.append(question.id)
        
        return questions
