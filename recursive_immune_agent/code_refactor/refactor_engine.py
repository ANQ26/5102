"""
重构引擎模块
============

代码重构模块的核心，负责：
- 基于检测问题生成重构方案
- 使用LLM生成改进后的代码
- 执行验证确保重构正确
- 应用重构到技能库
"""

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from recursive_immune_agent.config import RefactorConfig
from recursive_immune_agent.code_refactor.code_analyzer import CodeAnalyzer, AnalysisReport
from recursive_immune_agent.code_refactor.code_validator import CodeValidator, ValidationResult, ValidationStatus
from recursive_immune_agent.entropy_questioning.detector import DetectionResult, Issue, IssueType, Severity
from recursive_immune_agent.llm_engine import LLMEngine

logger = logging.getLogger(__name__)


class RefactorType(Enum):
    """重构类型枚举"""
    
    BUG_FIX = "bug_fix"
    PERFORMANCE_OPTIMIZATION = "performance_optimization"
    READABILITY_IMPROVEMENT = "readability_improvement"
    SECURITY_HARDENING = "security_hardening"
    ERROR_HANDLING = "error_handling"
    EDGE_CASE_HANDLING = "edge_case_handling"
    CODE_SMELL_REMOVAL = "code_smell_removal"
    DOCUMENTATION_IMPROVEMENT = "documentation_improvement"


class RefactorStatus(Enum):
    """重构状态枚举"""
    
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    SUCCESS = "success"
    FAILED = "failed"
    VALIDATION_FAILED = "validation_failed"
    ROLLED_BACK = "rolled_back"


@dataclass
class RefactorPlan:
    """重构计划"""
    
    refactor_type: RefactorType
    description: str
    target_issues: List[str] = field(default_factory=list)
    priority: int = 1
    estimated_risk: str = "medium"
    expected_benefits: List[str] = field(default_factory=list)


@dataclass
class RefactorResult:
    """重构结果"""
    
    status: RefactorStatus
    original_code: str
    refactored_code: Optional[str] = None
    refactor_type: Optional[RefactorType] = None
    issues_addressed: List[str] = field(default_factory=list)
    validation_results: List[ValidationResult] = field(default_factory=list)
    analysis_before: Optional[AnalysisReport] = None
    analysis_after: Optional[AnalysisReport] = None
    execution_time: float = 0.0
    error_message: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)
    
    @property
    def is_successful(self) -> bool:
        """是否成功"""
        return self.status == RefactorStatus.SUCCESS
    
    @property
    def has_improvement(self) -> bool:
        """是否有改进"""
        if not self.analysis_before or not self.analysis_after:
            return False
        
        return (
            self.analysis_after.avg_complexity < self.analysis_before.avg_complexity or
            self.analysis_after.maintainability_index > self.analysis_before.maintainability_index or
            len(self.analysis_after.issues) < len(self.analysis_before.issues)
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "status": self.status.value,
            "refactor_type": self.refactor_type.value if self.refactor_type else None,
            "issues_addressed_count": len(self.issues_addressed),
            "issues_addressed": self.issues_addressed,
            "has_improvement": self.has_improvement,
            "execution_time": self.execution_time,
            "error_message": self.error_message,
            "created_at": self.created_at.isoformat(),
            "validation_results": [r.to_dict() for r in self.validation_results],
            "analysis_before": self.analysis_before.to_dict() if self.analysis_before else None,
            "analysis_after": self.analysis_after.to_dict() if self.analysis_after else None
        }


class RefactorEngine:
    """重构引擎
    
    代码重构模块的核心，负责生成和应用代码改进。
    """
    
    def __init__(
        self,
        config: RefactorConfig,
        llm_engine: LLMEngine,
        code_analyzer: Optional[CodeAnalyzer] = None,
        code_validator: Optional[CodeValidator] = None
    ):
        self.config = config
        self.llm_engine = llm_engine
        self.analyzer = code_analyzer or CodeAnalyzer()
        self.validator = code_validator or CodeValidator(
            safe_mode=config.test_before_apply
        )
        
        self._refactor_history: List[RefactorResult] = []
        self._pending_refactors: List[RefactorPlan] = []
    
    def generate_refactor_plan(
        self,
        detection_result: DetectionResult,
        code: str
    ) -> List[RefactorPlan]:
        """生成重构计划
        
        基于检测结果和代码分析，生成重构计划列表。
        
        Args:
            detection_result: 检测结果
            code: 原始代码
            
        Returns:
            List[RefactorPlan]: 重构计划列表
        """
        plans: List[RefactorPlan] = []
        
        issue_refactor_map: Dict[IssueType, Tuple[RefactorType, str, str]] = {
            IssueType.LOGICAL_ERROR: (
                RefactorType.BUG_FIX,
                "修复逻辑错误",
                "修复代码中的逻辑错误，确保正确性"
            ),
            IssueType.BOUNDARY_ERROR: (
                RefactorType.EDGE_CASE_HANDLING,
                "添加边界检查",
                "添加适当的边界检查，防止越界错误"
            ),
            IssueType.EDGE_CASE_MISSING: (
                RefactorType.EDGE_CASE_HANDLING,
                "处理边界情况",
                "添加对边界情况和极端输入的处理"
            ),
            IssueType.SECURITY_RISK: (
                RefactorType.SECURITY_HARDENING,
                "安全加固",
                "修复安全漏洞，提高代码安全性"
            ),
            IssueType.PERFORMANCE_ISSUE: (
                RefactorType.PERFORMANCE_OPTIMIZATION,
                "性能优化",
                "优化代码性能，提高执行效率"
            ),
            IssueType.CODE_SMELL: (
                RefactorType.CODE_SMELL_REMOVAL,
                "消除代码坏味道",
                "重构代码，提高可读性和可维护性"
            ),
            IssueType.ERROR_HANDLING_MISSING: (
                RefactorType.ERROR_HANDLING,
                "改进错误处理",
                "添加适当的错误处理和日志记录"
            ),
            IssueType.DOCUMENTATION_MISSING: (
                RefactorType.DOCUMENTATION_IMPROVEMENT,
                "改进文档",
                "添加和改进代码文档和注释"
            ),
            IssueType.UNCERTAINTY: (
                RefactorType.READABILITY_IMPROVEMENT,
                "提高代码清晰度",
                "重构代码，减少不确定性，提高可理解性"
            )
        }
        
        issues_by_type: Dict[IssueType, List[Issue]] = {}
        for issue in detection_result.issues:
            if issue.issue_type not in issues_by_type:
                issues_by_type[issue.issue_type] = []
            issues_by_type[issue.issue_type].append(issue)
        
        for issue_type, issues in issues_by_type.items():
            if issue_type in issue_refactor_map:
                refactor_type, description, benefit = issue_refactor_map[issue_type]
                
                critical_count = sum(1 for i in issues if i.severity == Severity.CRITICAL)
                high_count = sum(1 for i in issues if i.severity == Severity.HIGH)
                
                priority = 1
                if critical_count > 0:
                    priority = 3
                elif high_count > 0:
                    priority = 2
                
                risk = "low"
                if refactor_type in [RefactorType.BUG_FIX, RefactorType.SECURITY_HARDENING]:
                    risk = "medium"
                if len(issues) > 5:
                    risk = "high"
                
                plan = RefactorPlan(
                    refactor_type=refactor_type,
                    description=f"{description} ({len(issues)}个问题)",
                    target_issues=[i.id for i in issues],
                    priority=priority,
                    estimated_risk=risk,
                    expected_benefits=[benefit]
                )
                plans.append(plan)
        
        if detection_result.entropy_score > 0.5:
            plan = RefactorPlan(
                refactor_type=RefactorType.READABILITY_IMPROVEMENT,
                description=f"全面重构以降低熵值 (当前: {detection_result.entropy_score:.2%})",
                priority=2,
                estimated_risk="medium",
                expected_benefits=["提高代码可维护性", "降低复杂度", "减少未来错误"]
            )
            plans.append(plan)
        
        plans.sort(key=lambda p: p.priority, reverse=True)
        self._pending_refactors.extend(plans)
        
        logger.info(f"生成了 {len(plans)} 个重构计划")
        return plans
    
    def execute_refactor(
        self,
        original_code: str,
        refactor_type: RefactorType,
        issues: Optional[List[Issue]] = None,
        context: Optional[Dict[str, Any]] = None
    ) -> RefactorResult:
        """执行重构
        
        Args:
            original_code: 原始代码
            refactor_type: 重构类型
            issues: 需要解决的问题列表
            context: 上下文信息
            
        Returns:
            RefactorResult: 重构结果
        """
        start_time = time.time()
        
        result = RefactorResult(
            status=RefactorStatus.IN_PROGRESS,
            original_code=original_code,
            refactor_type=refactor_type
        )
        
        if issues:
            result.issues_addressed = [i.id for i in issues]
        
        try:
            result.analysis_before = self.analyzer.analyze(original_code)
            
            refactored_code = self._generate_refactored_code(
                original_code=original_code,
                refactor_type=refactor_type,
                issues=issues,
                context=context
            )
            
            if not refactored_code:
                result.status = RefactorStatus.FAILED
                result.error_message = "LLM未能生成有效的重构代码"
                result.execution_time = time.time() - start_time
                self._refactor_history.append(result)
                return result
            
            result.refactored_code = refactored_code
            
            if self.config.test_before_apply:
                validation_results = self.validator.validate(
                    code=refactored_code,
                    context=context
                )
                result.validation_results = validation_results
                
                failed_validations = [
                    r for r in validation_results
                    if r.status in [ValidationStatus.FAILED, ValidationStatus.ERROR]
                ]
                
                if failed_validations:
                    result.status = RefactorStatus.VALIDATION_FAILED
                    result.error_message = f"验证失败: {failed_validations[0].message}"
                    result.execution_time = time.time() - start_time
                    self._refactor_history.append(result)
                    return result
            
            result.analysis_after = self.analyzer.analyze(refactored_code)
            
            result.status = RefactorStatus.SUCCESS
            result.execution_time = time.time() - start_time
            
            logger.info(f"重构成功: {refactor_type.value}")
            
        except Exception as e:
            result.status = RefactorStatus.FAILED
            result.error_message = f"重构过程中发生错误: {type(e).__name__}: {str(e)}"
            result.execution_time = time.time() - start_time
            logger.error(f"重构失败: {result.error_message}")
        
        self._refactor_history.append(result)
        return result
    
    def _generate_refactored_code(
        self,
        original_code: str,
        refactor_type: RefactorType,
        issues: Optional[List[Issue]] = None,
        context: Optional[Dict[str, Any]] = None
    ) -> Optional[str]:
        """使用LLM生成重构后的代码"""
        
        system_prompt = self._build_system_prompt(refactor_type)
        user_message = self._build_user_message(original_code, refactor_type, issues, context)
        
        try:
            response = self.llm_engine.chat(
                user_message=user_message,
                system_prompt=system_prompt,
                use_history=False,
                temperature=0.3,
                max_tokens=4096
            )
            
            refactored_code = response.extract_code("python")
            
            if refactored_code and refactored_code.strip():
                return refactored_code
            
            return None
            
        except Exception as e:
            logger.error(f"生成重构代码失败: {e}")
            return None
    
    def _build_system_prompt(self, refactor_type: RefactorType) -> str:
        """构建系统提示词"""
        
        base_prompt = """你是一位资深的Python代码重构专家。你的任务是改进现有代码，同时保持其核心功能不变。

重构原则：
1. 保持代码的核心功能完全不变
2. 提高代码的可读性、可维护性和性能
3. 遵循PEP 8规范
4. 添加适当的类型注解
5. 改进错误处理和边界情况处理
6. 不要引入新的外部依赖

请直接输出重构后的完整代码，用```python和```包裹。"""
        
        type_specific = {
            RefactorType.BUG_FIX: """
你正在修复代码中的Bug。请：
1. 仔细分析代码找出逻辑错误
2. 修复错误但保持核心功能
3. 添加测试用例注释帮助验证
4. 确保修复不会引入新问题""",
            RefactorType.PERFORMANCE_OPTIMIZATION: """
你正在优化代码性能。请：
1. 识别性能瓶颈
2. 使用更高效的算法或数据结构
3. 减少不必要的计算和内存使用
4. 保持代码可读性的同时提高性能""",
            RefactorType.READABILITY_IMPROVEMENT: """
你正在提高代码可读性。请：
1. 使用有意义的变量和函数名
2. 简化复杂的逻辑
3. 添加适当的注释和文档字符串
4. 拆分过长的函数
5. 改进代码结构和组织""",
            RefactorType.SECURITY_HARDENING: """
你正在进行安全加固。请：
1. 修复检测到的安全漏洞
2. 验证所有输入
3. 使用更安全的API替代危险的函数
4. 添加适当的错误处理防止信息泄露""",
            RefactorType.ERROR_HANDLING: """
你正在改进错误处理。请：
1. 添加适当的try-except块
2. 捕获具体的异常类型而非通用Exception
3. 记录有意义的错误日志
4. 优雅地处理错误情况""",
            RefactorType.EDGE_CASE_HANDLING: """
你正在添加边界情况处理。请：
1. 识别所有可能的边界情况
2. 添加适当的输入验证
3. 处理空值、None、空列表等情况
4. 添加越界检查""",
            RefactorType.CODE_SMELL_REMOVAL: """
你正在消除代码坏味道。请：
1. 重构重复代码
2. 简化复杂的条件逻辑
3. 改进命名规范
4. 移除死代码和未使用的变量""",
            RefactorType.DOCUMENTATION_IMPROVEMENT: """
你正在改进文档。请：
1. 为所有公共函数添加文档字符串
2. 解释复杂的算法和逻辑
3. 记录参数类型和返回值
4. 添加使用示例""",
        }
        
        return base_prompt + type_specific.get(refactor_type, "")
    
    def _build_user_message(
        self,
        original_code: str,
        refactor_type: RefactorType,
        issues: Optional[List[Issue]] = None,
        context: Optional[Dict[str, Any]] = None
    ) -> str:
        """构建用户消息"""
        
        parts = [f"请对以下Python代码进行{refactor_type.value}重构：\n\n```python\n{original_code}\n```"]
        
        if issues:
            parts.append("\n\n需要解决的问题：")
            for i, issue in enumerate(issues, 1):
                parts.append(f"\n{i}. [{issue.severity.value}] {issue.issue_type.value}")
                parts.append(f"   描述: {issue.description}")
                if issue.location:
                    parts.append(f"   位置: {issue.location}")
                if issue.suggestion:
                    parts.append(f"   建议: {issue.suggestion}")
        
        if context:
            parts.append(f"\n\n上下文信息: {context}")
        
        parts.append("\n\n请输出重构后的完整代码，保持核心功能不变。")
        
        return "".join(parts)
    
    def compare_and_decide(
        self,
        result: RefactorResult,
        min_improvement: float = 0.1
    ) -> bool:
        """比较重构前后并决定是否应用
        
        Args:
            result: 重构结果
            min_improvement: 最小改进阈值
            
        Returns:
            bool: 是否应该应用重构
        """
        if not result.is_successful:
            return False
        
        if not result.analysis_before or not result.analysis_after:
            return True
        
        improvement_score = 0.0
        
        complexity_before = result.analysis_before.avg_complexity
        complexity_after = result.analysis_after.avg_complexity
        if complexity_before > 0:
            complexity_improvement = (complexity_before - complexity_after) / complexity_before
            if complexity_improvement > 0:
                improvement_score += complexity_improvement * 0.4
        
        maintainability_before = result.analysis_before.maintainability_index
        maintainability_after = result.analysis_after.maintainability_index
        if maintainability_before < 100:
            maintainability_improvement = (maintainability_after - maintainability_before) / (100 - maintainability_before)
            if maintainability_improvement > 0:
                improvement_score += maintainability_improvement * 0.3
        
        issues_before = len(result.analysis_before.issues)
        issues_after = len(result.analysis_after.issues)
        if issues_before > 0:
            issue_improvement = (issues_before - issues_after) / issues_before
            if issue_improvement > 0:
                improvement_score += issue_improvement * 0.3
        
        return improvement_score >= min_improvement or result.has_improvement
    
    def get_history(self, limit: int = 10) -> List[RefactorResult]:
        """获取重构历史
        
        Args:
            limit: 返回数量限制
            
        Returns:
            List[RefactorResult]: 重构历史
        """
        return self._refactor_history[-limit:]
    
    def get_pending_refactors(self) -> List[RefactorPlan]:
        """获取待处理的重构计划
        
        Returns:
            List[RefactorPlan]: 重构计划列表
        """
        return self._pending_refactors.copy()
    
    def clear_pending(self):
        """清除待处理的重构计划"""
        self._pending_refactors.clear()
        logger.info("已清除待处理的重构计划")
    
    def get_stats(self) -> Dict[str, Any]:
        """获取重构引擎统计信息
        
        Returns:
            Dict: 统计信息
        """
        total = len(self._refactor_history)
        successful = sum(1 for r in self._refactor_history if r.is_successful)
        validation_failed = sum(1 for r in self._refactor_history if r.status == RefactorStatus.VALIDATION_FAILED)
        failed = sum(1 for r in self._refactor_history if r.status == RefactorStatus.FAILED)
        
        refactor_type_counts: Dict[str, int] = {}
        for result in self._refactor_history:
            if result.refactor_type:
                rt = result.refactor_type.value
                refactor_type_counts[rt] = refactor_type_counts.get(rt, 0) + 1
        
        return {
            "total_refactors": total,
            "successful": successful,
            "validation_failed": validation_failed,
            "failed": failed,
            "success_rate": successful / total if total > 0 else 0.0,
            "refactor_type_distribution": refactor_type_counts,
            "pending_refactors_count": len(self._pending_refactors),
            "auto_refactor_enabled": self.config.enable_auto_refactor,
            "test_before_apply": self.config.test_before_apply
        }
