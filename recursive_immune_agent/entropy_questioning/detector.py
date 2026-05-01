"""
熵增检测器模块
==============

核心检测引擎，负责检测系统中的逻辑缺陷、代码问题、安全风险等。
通过多种检测策略，系统能够主动发现潜在问题并触发改进机制。
"""

import hashlib
import logging
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Type

from recursive_immune_agent.config import EntropyConfig
from recursive_immune_agent.llm_engine import LLMEngine
from recursive_immune_agent.skills.base_skill import BaseSkill, SkillResult

logger = logging.getLogger(__name__)


class IssueType(Enum):
    """问题类型枚举"""
    
    LOGICAL_ERROR = "logical_error"
    EDGE_CASE_MISSING = "edge_case_missing"
    SECURITY_RISK = "security_risk"
    PERFORMANCE_ISSUE = "performance_issue"
    CODE_SMELL = "code_smell"
    DOCUMENTATION_MISSING = "documentation_missing"
    TYPE_ERROR = "type_error"
    BOUNDARY_ERROR = "boundary_error"
    ERROR_HANDLING_MISSING = "error_handling_missing"
    RACE_CONDITION = "race_condition"
    MEMORY_LEAK = "memory_leak"
    UNCERTAINTY = "uncertainty"


class Severity(Enum):
    """严重程度枚举"""
    
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


@dataclass
class Issue:
    """检测到的问题"""
    
    issue_type: IssueType
    severity: Severity
    description: str
    location: str = ""
    suggestion: str = ""
    evidence: str = ""
    confidence: float = 1.0
    created_at: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def id(self) -> str:
        """生成唯一标识"""
        content = f"{self.issue_type.value}:{self.description}:{self.location}"
        return hashlib.sha256(content.encode()).hexdigest()[:12]
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "id": self.id,
            "issue_type": self.issue_type.value,
            "severity": self.severity.value,
            "description": self.description,
            "location": self.location,
            "suggestion": self.suggestion,
            "evidence": self.evidence,
            "confidence": self.confidence,
            "created_at": self.created_at.isoformat(),
            "metadata": self.metadata
        }


@dataclass
class DetectionResult:
    """检测结果封装"""
    
    success: bool
    issues: List[Issue] = field(default_factory=list)
    entropy_score: float = 0.0
    uncertainty_score: float = 0.0
    execution_time: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def has_issues(self) -> bool:
        """是否检测到问题"""
        return len(self.issues) > 0
    
    @property
    def critical_issues(self) -> List[Issue]:
        """严重问题列表"""
        return [i for i in self.issues if i.severity == Severity.CRITICAL]
    
    @property
    def high_issues(self) -> List[Issue]:
        """高优先级问题列表"""
        return [i for i in self.issues if i.severity == Severity.HIGH]
    
    @property
    def requires_attention(self) -> bool:
        """是否需要关注"""
        return any(i.severity in [Severity.CRITICAL, Severity.HIGH] for i in self.issues)
    
    def get_issues_by_type(self, issue_type: IssueType) -> List[Issue]:
        """按类型获取问题"""
        return [i for i in self.issues if i.issue_type == issue_type]
    
    def get_issues_by_severity(self, severity: Severity) -> List[Issue]:
        """按严重程度获取问题"""
        return [i for i in self.issues if i.severity == severity]
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "success": self.success,
            "issues_count": len(self.issues),
            "critical_count": len(self.critical_issues),
            "high_count": len(self.high_issues),
            "issues": [i.to_dict() for i in self.issues],
            "entropy_score": self.entropy_score,
            "uncertainty_score": self.uncertainty_score,
            "execution_time": self.execution_time,
            "requires_attention": self.requires_attention,
            "metadata": self.metadata
        }


class BaseDetector(ABC):
    """检测器基类"""
    
    def __init__(self, name: str):
        self.name = name
        self._detection_count = 0
        self._issue_count = 0
    
    @abstractmethod
    def detect(self, target: Any, **kwargs) -> List[Issue]:
        """执行检测
        
        Args:
            target: 检测目标
            **kwargs: 其他参数
            
        Returns:
            List[Issue]: 检测到的问题列表
        """
        pass
    
    def _increment_stats(self, issues_count: int):
        """增加统计计数"""
        self._detection_count += 1
        self._issue_count += issues_count
    
    @property
    def stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "detector_name": self.name,
            "detection_count": self._detection_count,
            "total_issues_found": self._issue_count,
            "average_issues_per_detection": 
                self._issue_count / self._detection_count if self._detection_count > 0 else 0.0
        }


class CodePatternDetector(BaseDetector):
    """代码模式检测器
    
    通过静态代码分析检测常见的代码问题模式。
    """
    
    def __init__(self):
        super().__init__("code_pattern_detector")
        self._patterns = self._build_patterns()
    
    def _build_patterns(self) -> List[Dict[str, Any]]:
        """构建检测模式"""
        return [
            {
                "pattern": r'except\s*:\s*(?:#.*)?\n\s*(?:pass|print|return)',
                "issue_type": IssueType.ERROR_HANDLING_MISSING,
                "severity": Severity.HIGH,
                "description": "空的异常处理块，可能掩盖错误",
                "suggestion": "添加适当的错误处理或至少记录日志"
            },
            {
                "pattern": r'eval\s*\(',
                "issue_type": IssueType.SECURITY_RISK,
                "severity": Severity.CRITICAL,
                "description": "使用eval()存在代码注入安全风险",
                "suggestion": "考虑使用ast.literal_eval或其他更安全的替代方案"
            },
            {
                "pattern": r'__import__\s*\(',
                "issue_type": IssueType.SECURITY_RISK,
                "severity": Severity.CRITICAL,
                "description": "动态导入可能被滥用",
                "suggestion": "使用静态导入或审查动态导入的来源"
            },
            {
                "pattern": r'exec\s*\(',
                "issue_type": IssueType.SECURITY_RISK,
                "severity": Severity.CRITICAL,
                "description": "使用exec()存在代码注入安全风险",
                "suggestion": "避免使用exec，考虑使用其他更安全的方案"
            },
            {
                "pattern": r'(?:global|nonlocal)\s+\w+',
                "issue_type": IssueType.CODE_SMELL,
                "severity": Severity.LOW,
                "description": "使用全局变量可能导致代码难以维护",
                "suggestion": "考虑使用类或传递参数来避免全局变量"
            },
            {
                "pattern": r'try\s*:\s*\n\s+return\s+',
                "issue_type": IssueType.LOGICAL_ERROR,
                "severity": Severity.MEDIUM,
                "description": "try块中直接返回可能导致finally块行为不明确",
                "suggestion": "考虑重构代码，在try块外处理返回逻辑"
            },
            {
                "pattern": r'\.read\(\s*\)',
                "issue_type": IssueType.PERFORMANCE_ISSUE,
                "severity": Severity.LOW,
                "description": "一次性读取整个文件可能导致内存问题",
                "suggestion": "考虑使用逐行读取或分块读取"
            },
            {
                "pattern": r'if\s+.*\s+==\s+True|if\s+.*\s+==\s+False',
                "issue_type": IssueType.CODE_SMELL,
                "severity": Severity.LOW,
                "description": "与布尔值字面量比较是多余的",
                "suggestion": "直接使用`if condition`或`if not condition`"
            },
            {
                "pattern": r'for\s+\w+\s+in\s+range\s*\(\s*len\s*\(',
                "issue_type": IssueType.CODE_SMELL,
                "severity": Severity.LOW,
                "description": "使用range(len(...))不如直接迭代",
                "suggestion": "考虑使用enumerate()或直接迭代序列"
            },
            {
                "pattern": r'catch\s*\(.*Exception',
                "issue_type": IssueType.ERROR_HANDLING_MISSING,
                "severity": Severity.MEDIUM,
                "description": "捕获过于宽泛的异常",
                "suggestion": "捕获具体的异常类型而不是通用的Exception"
            }
        ]
    
    def detect(self, code: str, **kwargs) -> List[Issue]:
        """执行代码模式检测
        
        Args:
            code: 代码字符串
            
        Returns:
            List[Issue]: 检测到的问题列表
        """
        issues: List[Issue] = []
        lines = code.split('\n')
        
        for pattern_info in self._patterns:
            pattern = pattern_info["pattern"]
            matches = list(re.finditer(pattern, code, re.MULTILINE))
            
            for match in matches:
                match_text = match.group()
                start_pos = match.start()
                
                line_number = code[:start_pos].count('\n') + 1
                column = start_pos - code[:start_pos].rfind('\n') - 1
                
                context_lines = []
                for i in range(max(0, line_number - 2), min(len(lines), line_number + 1)):
                    context_lines.append(f"{i+1}: {lines[i]}")
                
                issue = Issue(
                    issue_type=pattern_info["issue_type"],
                    severity=pattern_info["severity"],
                    description=pattern_info["description"],
                    location=f"行 {line_number}, 列 {column}",
                    suggestion=pattern_info["suggestion"],
                    evidence=f"匹配的代码: {match_text[:100]}\n上下文:\n" + '\n'.join(context_lines),
                    confidence=0.8,
                    metadata={"pattern": pattern, "line_number": line_number}
                )
                issues.append(issue)
        
        self._increment_stats(len(issues))
        return issues


class LogicalConsistencyDetector(BaseDetector):
    """逻辑一致性检测器
    
    检测代码中的逻辑矛盾和不一致性。
    """
    
    def __init__(self):
        super().__init__("logical_consistency_detector")
    
    def detect(self, code: str, **kwargs) -> List[Issue]:
        """执行逻辑一致性检测"""
        issues: List[Issue] = []
        lines = code.split('\n')
        
        tautology_patterns = [
            (r'if\s+(\w+)\s+or\s+not\s+\1', "条件总是为真", Severity.LOW),
            (r'if\s+(\w+)\s+and\s+not\s+\1', "条件总是为假", Severity.MEDIUM),
            (r'if\s+True\s*:', "条件总是为真", Severity.LOW),
            (r'if\s+False\s*:', "条件总是为假（死代码）", Severity.MEDIUM),
            (r'while\s+True\s*:', "无限循环（需要确保有退出条件）", Severity.INFO),
        ]
        
        for pattern, description, severity in tautology_patterns:
            matches = list(re.finditer(pattern, code, re.MULTILINE))
            for match in matches:
                line_number = code[:match.start()].count('\n') + 1
                
                issue = Issue(
                    issue_type=IssueType.LOGICAL_ERROR,
                    severity=severity,
                    description=description,
                    location=f"行 {line_number}",
                    suggestion="审查条件逻辑，可能存在逻辑错误或死代码",
                    evidence=f"匹配的代码: {match.group()}",
                    confidence=0.9
                )
                issues.append(issue)
        
        contradictory_comments = [
            (r'#\s*TODO.*\n\s*(?:def|class)\s+\w+', "存在TODO注释但代码已实现", Severity.INFO),
            (r'#\s*FIXME.*\n', "存在FIXME注释，表明已知问题", Severity.LOW),
            (r'#\s*HACK.*\n', "存在HACK注释，表明临时解决方案", Severity.INFO),
        ]
        
        for pattern, description, severity in contradictory_comments:
            matches = list(re.finditer(pattern, code, re.MULTILINE))
            for match in matches:
                line_number = code[:match.start()].count('\n') + 1
                
                issue = Issue(
                    issue_type=IssueType.DOCUMENTATION_MISSING,
                    severity=severity,
                    description=description,
                    location=f"行 {line_number}",
                    suggestion="考虑解决注释中标记的问题",
                    evidence=f"匹配的代码: {match.group()[:200]}",
                    confidence=0.7
                )
                issues.append(issue)
        
        self._increment_stats(len(issues))
        return issues


class EdgeCaseDetector(BaseDetector):
    """边界情况检测器
    
    检测代码中可能缺失的边界情况处理。
    """
    
    def __init__(self):
        super().__init__("edge_case_detector")
    
    def detect(self, code: str, **kwargs) -> List[Issue]:
        """执行边界情况检测"""
        issues: List[Issue] = []
        lines = code.split('\n')
        
        function_pattern = r'def\s+(\w+)\s*\(([^)]*)\)'
        functions = list(re.finditer(function_pattern, code))
        
        for func_match in functions:
            func_name = func_match.group(1)
            func_params = func_match.group(2)
            func_start = func_match.start()
            func_end = self._find_function_end(code, func_start)
            
            func_body = code[func_start:func_end]
            line_number = code[:func_start].count('\n') + 1
            
            params = [p.strip().split('=')[0].strip().split(':')[0].strip() 
                     for p in func_params.split(',') if p.strip() and p.strip() != 'self']
            
            has_list_operation = re.search(r'(?:for\s+\w+\s+in\s+\w+|\w+\.append|\w+\.extend|\w+\[)', func_body)
            if has_list_operation:
                has_empty_check = re.search(r'(?:if\s+not\s+\w+|len\s*\(\s*\w+\s*\)\s*==\s*0|\w+\s+is\s+None)', func_body)
                if not has_empty_check:
                    issue = Issue(
                        issue_type=IssueType.EDGE_CASE_MISSING,
                        severity=Severity.MEDIUM,
                        description=f"函数 '{func_name}' 可能缺少空列表/空序列检查",
                        location=f"行 {line_number}",
                        suggestion="添加对空序列或None值的检查",
                        evidence=f"函数参数: {func_params}\n函数包含列表操作但没有空值检查",
                        confidence=0.6
                    )
                    issues.append(issue)
            
            has_division = re.search(r'/[^/=]', func_body)
            if has_division:
                has_zero_check = re.search(r'(?:if\s+\w+\s*==\s*0|if\s+not\s+\w+)', func_body)
                if not has_zero_check:
                    issue = Issue(
                        issue_type=IssueType.BOUNDARY_ERROR,
                        severity=Severity.HIGH,
                        description=f"函数 '{func_name}' 包含除法操作但没有除零检查",
                        location=f"行 {line_number}",
                        suggestion="添加除零保护或验证除数不为零",
                        evidence="函数包含除法操作",
                        confidence=0.7
                    )
                    issues.append(issue)
            
            has_index_access = re.search(r'\w+\[\s*\w+\s*\]', func_body)
            if has_index_access and not re.search(r'(?:if\s+.*len\s*\(|range\s*\()', func_body):
                issue = Issue(
                    issue_type=IssueType.BOUNDARY_ERROR,
                    severity=Severity.MEDIUM,
                    description=f"函数 '{func_name}' 包含索引访问但没有边界检查",
                    location=f"行 {line_number}",
                    suggestion="添加索引边界检查或使用try-except捕获IndexError",
                    evidence="函数包含索引访问操作",
                    confidence=0.6
                )
                issues.append(issue)
        
        self._increment_stats(len(issues))
        return issues
    
    def _find_function_end(self, code: str, start_pos: int) -> int:
        """查找函数结束位置"""
        lines = code[start_pos:].split('\n')
        base_indent = None
        func_end_pos = start_pos
        
        current_pos = start_pos
        for i, line in enumerate(lines):
            if i == 0:
                match = re.match(r'^(\s*)def', line)
                if match:
                    base_indent = len(match.group(1))
                continue
            
            if not line.strip() or line.strip().startswith('#'):
                continue
            
            current_indent = len(line) - len(line.lstrip())
            if base_indent is not None and current_indent <= base_indent and line.strip():
                break
            
            func_end_pos = current_pos + len(line) + 1
            current_pos += len(line) + 1
        
        return min(func_end_pos, len(code))


class EntropyDetector:
    """熵增检测器
    
    综合使用多个检测器来分析代码和技能，检测潜在问题并计算熵值。
    """
    
    def __init__(self, config: EntropyConfig, llm_engine: LLMEngine):
        self.config = config
        self.llm_engine = llm_engine
        
        self._detectors: List[BaseDetector] = [
            CodePatternDetector(),
            LogicalConsistencyDetector(),
            EdgeCaseDetector()
        ]
        
        self._detection_history: List[DetectionResult] = []
    
    def add_detector(self, detector: BaseDetector):
        """添加自定义检测器"""
        self._detectors.append(detector)
        logger.info(f"已添加检测器: {detector.name}")
    
    def remove_detector(self, name: str) -> bool:
        """移除检测器"""
        for i, detector in enumerate(self._detectors):
            if detector.name == name:
                self._detectors.pop(i)
                logger.info(f"已移除检测器: {name}")
                return True
        return False
    
    def detect_code_issues(
        self,
        code: str,
        language: str = "python",
        use_llm: bool = True
    ) -> DetectionResult:
        """检测代码中的问题
        
        Args:
            code: 代码字符串
            language: 编程语言
            use_llm: 是否使用LLM进行深度分析
            
        Returns:
            DetectionResult: 检测结果
        """
        start_time = time.time()
        all_issues: List[Issue] = []
        
        for detector in self._detectors:
            try:
                issues = detector.detect(code, language=language)
                all_issues.extend(issues)
                logger.debug(f"检测器 {detector.name} 发现 {len(issues)} 个问题")
            except Exception as e:
                logger.error(f"检测器 {detector.name} 执行失败: {e}")
        
        if use_llm:
            llm_issues = self._llm_analyze_code(code, language)
            all_issues.extend(llm_issues)
        
        all_issues = self._deduplicate_issues(all_issues)
        
        entropy_score = self._calculate_entropy(all_issues)
        uncertainty_score = self._calculate_uncertainty(all_issues, code)
        
        execution_time = time.time() - start_time
        
        result = DetectionResult(
            success=True,
            issues=all_issues,
            entropy_score=entropy_score,
            uncertainty_score=uncertainty_score,
            execution_time=execution_time,
            metadata={
                "language": language,
                "code_length": len(code),
                "detectors_used": [d.name for d in self._detectors]
            }
        )
        
        self._detection_history.append(result)
        
        return result
    
    def detect_skill_issues(
        self,
        skill: BaseSkill,
        use_llm: bool = True
    ) -> DetectionResult:
        """检测技能中的问题
        
        Args:
            skill: 技能对象
            use_llm: 是否使用LLM进行深度分析
            
        Returns:
            DetectionResult: 检测结果
        """
        if skill.source_code is None:
            return DetectionResult(
                success=False,
                issues=[],
                metadata={"error": "技能没有可用的源代码"}
            )
        
        result = self.detect_code_issues(skill.source_code, use_llm=use_llm)
        result.metadata["skill_name"] = skill.name
        result.metadata["skill_version"] = skill.version
        
        if skill.metadata.usage_count > 0:
            success_rate = skill.metadata.success_rate
            if success_rate < 0.7:
                issue = Issue(
                    issue_type=IssueType.UNCERTAINTY,
                    severity=Severity.MEDIUM if success_rate < 0.5 else Severity.LOW,
                    description=f"技能成功率较低: {success_rate:.2%}",
                    location=skill.name,
                    suggestion="审查技能代码，考虑重构或改进",
                    evidence=f"使用次数: {skill.metadata.usage_count}, 成功次数: {skill.metadata.success_count}",
                    confidence=0.9,
                    metadata={"success_rate": success_rate}
                )
                result.issues.append(issue)
                result.entropy_score += 0.2
        
        return result
    
    def _llm_analyze_code(self, code: str, language: str) -> List[Issue]:
        """使用LLM进行深度代码分析"""
        system_prompt = """你是一位资深的代码审查专家。请仔细分析以下代码，找出潜在的问题。

请按以下JSON格式输出发现的问题：
{
    "issues": [
        {
            "type": "问题类型（如: logical_error, security_risk, performance_issue等）",
            "severity": "严重程度（critical/high/medium/low/info）",
            "description": "问题描述",
            "location": "问题位置（如: 函数名或行号）",
            "suggestion": "修复建议",
            "evidence": "问题证据（相关代码片段）"
        }
    ]
}

如果没有发现问题，返回 {"issues": []}
"""
        
        user_message = f"请分析以下{language}代码，找出潜在问题：\n\n```{language}\n{code}\n```"
        
        try:
            response = self.llm_engine.chat(
                user_message=user_message,
                system_prompt=system_prompt,
                use_history=False,
                temperature=0.2
            )
            
            parsed = response.parse_json()
            if parsed and "issues" in parsed:
                issues = []
                for item in parsed["issues"]:
                    try:
                        issue_type = IssueType(item.get("type", "uncertainty"))
                    except ValueError:
                        issue_type = IssueType.UNCERTAINTY
                    
                    try:
                        severity = Severity(item.get("severity", "low"))
                    except ValueError:
                        severity = Severity.LOW
                    
                    issue = Issue(
                        issue_type=issue_type,
                        severity=severity,
                        description=item.get("description", ""),
                        location=item.get("location", ""),
                        suggestion=item.get("suggestion", ""),
                        evidence=item.get("evidence", ""),
                        confidence=0.85
                    )
                    issues.append(issue)
                
                return issues
        
        except Exception as e:
            logger.error(f"LLM代码分析失败: {e}")
        
        return []
    
    def _deduplicate_issues(self, issues: List[Issue]) -> List[Issue]:
        """去重问题"""
        seen_ids = set()
        unique_issues = []
        
        for issue in issues:
            if issue.id not in seen_ids:
                seen_ids.add(issue.id)
                unique_issues.append(issue)
        
        return unique_issues
    
    def _calculate_entropy(self, issues: List[Issue]) -> float:
        """计算熵值
        
        熵值范围 0.0 - 1.0，值越高表示问题越严重。
        """
        if not issues:
            return 0.0
        
        severity_weights = {
            Severity.CRITICAL: 1.0,
            Severity.HIGH: 0.7,
            Severity.MEDIUM: 0.4,
            Severity.LOW: 0.15,
            Severity.INFO: 0.05
        }
        
        total_weight = sum(severity_weights.get(i.severity, 0.1) for i in issues)
        
        max_possible = len(issues) * 1.0
        entropy = min(total_weight / max(max_possible, 1), 1.0)
        
        return round(entropy, 4)
    
    def _calculate_uncertainty(self, issues: List[Issue], code: str) -> float:
        """计算不确定性分数
        
        基于问题数量、类型和代码复杂度计算不确定性。
        """
        if not issues:
            return 0.0
        
        uncertainty = 0.0
        
        issue_type_weights = {
            IssueType.LOGICAL_ERROR: 0.8,
            IssueType.SECURITY_RISK: 0.9,
            IssueType.BOUNDARY_ERROR: 0.7,
            IssueType.EDGE_CASE_MISSING: 0.6,
            IssueType.PERFORMANCE_ISSUE: 0.5,
            IssueType.ERROR_HANDLING_MISSING: 0.6,
            IssueType.UNCERTAINTY: 0.8,
            IssueType.CODE_SMELL: 0.3,
            IssueType.DOCUMENTATION_MISSING: 0.2,
            IssueType.TYPE_ERROR: 0.5,
            IssueType.RACE_CONDITION: 0.9,
            IssueType.MEMORY_LEAK: 0.7
        }
        
        for issue in issues:
            weight = issue_type_weights.get(issue.issue_type, 0.5)
            uncertainty += weight * issue.confidence
        
        complexity_factor = min(code.count('\n') / 100.0, 1.0) * 0.2
        uncertainty += complexity_factor
        
        return round(min(uncertainty / 10.0, 1.0), 4)
    
    def needs_refactor(self, result: DetectionResult, threshold: float = 0.7) -> bool:
        """判断是否需要重构
        
        Args:
            result: 检测结果
            threshold: 熵值阈值
            
        Returns:
            bool: 是否需要重构
        """
        if result.entropy_score >= threshold:
            return True
        
        if result.critical_issues:
            return True
        
        if len(result.high_issues) >= 2:
            return True
        
        return False
    
    def get_detection_history(self, limit: int = 10) -> List[DetectionResult]:
        """获取检测历史
        
        Args:
            limit: 返回数量限制
            
        Returns:
            List[DetectionResult]: 检测结果列表
        """
        return self._detection_history[-limit:]
    
    def get_stats(self) -> Dict[str, Any]:
        """获取检测器统计信息
        
        Returns:
            Dict: 统计信息
        """
        detector_stats = [d.stats for d in self._detectors]
        
        total_detections = len(self._detection_history)
        total_issues = sum(len(r.issues) for r in self._detection_history)
        
        avg_entropy = 0.0
        if self._detection_history:
            avg_entropy = sum(r.entropy_score for r in self._detection_history) / len(self._detection_history)
        
        return {
            "detector_count": len(self._detectors),
            "detector_stats": detector_stats,
            "total_detections": total_detections,
            "total_issues_found": total_issues,
            "average_entropy_score": round(avg_entropy, 4),
            "entropy_threshold": self.config.entropy_threshold,
            "uncertainty_threshold": self.config.uncertainty_threshold
        }
