"""
代码分析器模块
==============

负责在重构前对代码进行深入分析，包括：
- 代码结构分析
- 依赖关系分析
- 复杂度计算
- 潜在风险识别
"""

import ast
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


class ComplexityLevel(Enum):
    """复杂度级别"""
    
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"
    VERY_COMPLEX = "very_complex"


@dataclass
class FunctionInfo:
    """函数信息"""
    
    name: str
    line_number: int
    end_line: int
    parameters: List[str]
    returns_annotation: Optional[str] = None
    docstring: Optional[str] = None
    cyclomatic_complexity: int = 1
    cognitive_complexity: float = 0.0
    lines_of_code: int = 0
    calls: List[str] = field(default_factory=list)
    exceptions: List[str] = field(default_factory=list)
    
    @property
    def complexity_level(self) -> ComplexityLevel:
        """复杂度级别"""
        if self.cyclomatic_complexity <= 5:
            return ComplexityLevel.SIMPLE
        elif self.cyclomatic_complexity <= 10:
            return ComplexityLevel.MODERATE
        elif self.cyclomatic_complexity <= 20:
            return ComplexityLevel.COMPLEX
        else:
            return ComplexityLevel.VERY_COMPLEX


@dataclass
class ClassInfo:
    """类信息"""
    
    name: str
    line_number: int
    end_line: int
    bases: List[str]
    docstring: Optional[str] = None
    methods: Dict[str, FunctionInfo] = field(default_factory=dict)
    attributes: List[str] = field(default_factory=list)


@dataclass
class AnalysisReport:
    """分析报告"""
    
    success: bool
    language: str = "python"
    lines_of_code: int = 0
    comment_lines: int = 0
    blank_lines: int = 0
    functions: Dict[str, FunctionInfo] = field(default_factory=dict)
    classes: Dict[str, ClassInfo] = field(default_factory=dict)
    imports: List[str] = field(default_factory=list)
    dependencies: Set[str] = field(default_factory=set)
    cyclomatic_complexity: int = 0
    maintainability_index: float = 0.0
    halstead_metrics: Dict[str, float] = field(default_factory=dict)
    issues: List[Dict[str, Any]] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    
    @property
    def total_complexity(self) -> int:
        """总复杂度"""
        func_complexity = sum(f.cyclomatic_complexity for f in self.functions.values())
        class_complexity = sum(
            sum(m.cyclomatic_complexity for m in cls.methods.values())
            for cls in self.classes.values()
        )
        return func_complexity + class_complexity
    
    @property
    def avg_complexity(self) -> float:
        """平均复杂度"""
        total_funcs = len(self.functions) + sum(len(c.methods) for c in self.classes.values())
        if total_funcs == 0:
            return 0.0
        return self.total_complexity / total_funcs
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "success": self.success,
            "language": self.language,
            "lines_of_code": self.lines_of_code,
            "comment_lines": self.comment_lines,
            "blank_lines": self.blank_lines,
            "function_count": len(self.functions),
            "class_count": len(self.classes),
            "total_complexity": self.total_complexity,
            "average_complexity": round(self.avg_complexity, 2),
            "maintainability_index": round(self.maintainability_index, 2),
            "imports": self.imports,
            "dependencies": list(self.dependencies),
            "issues": self.issues,
            "created_at": self.created_at.isoformat()
        }


class CodeAnalyzer:
    """代码分析器
    
    对代码进行静态分析，提取结构信息和复杂度指标。
    """
    
    def __init__(self):
        self._analysis_history: List[AnalysisReport] = []
    
    def analyze(self, code: str, language: str = "python") -> AnalysisReport:
        """分析代码
        
        Args:
            code: 代码字符串
            language: 编程语言
            
        Returns:
            AnalysisReport: 分析报告
        """
        if language.lower() != "python":
            logger.warning(f"不支持的语言: {language}，仅支持Python分析")
            return AnalysisReport(
                success=False,
                language=language,
                issues=[{"message": f"不支持的语言: {language}"}]
            )
        
        try:
            return self._analyze_python(code)
        except Exception as e:
            logger.error(f"代码分析失败: {e}")
            return AnalysisReport(
                success=False,
                language=language,
                issues=[{"message": f"分析失败: {str(e)}"}]
            )
    
    def _analyze_python(self, code: str) -> AnalysisReport:
        """分析Python代码"""
        report = AnalysisReport(success=True, language="python")
        
        lines = code.split('\n')
        report.lines_of_code = len(lines)
        
        for line in lines:
            stripped = line.strip()
            if not stripped:
                report.blank_lines += 1
            elif stripped.startswith('#'):
                report.comment_lines += 1
        
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            report.success = False
            report.issues.append({
                "type": "syntax_error",
                "message": str(e),
                "line": e.lineno,
                "column": e.offset
            })
            return report
        
        visitor = CodeVisitor(code)
        visitor.visit(tree)
        
        report.functions = visitor.functions
        report.classes = visitor.classes
        report.imports = visitor.imports
        report.dependencies = visitor.dependencies
        report.issues.extend(visitor.issues)
        
        report.cyclomatic_complexity = report.total_complexity
        report.maintainability_index = self._calculate_maintainability_index(
            report.lines_of_code,
            report.cyclomatic_complexity,
            report.comment_lines
        )
        
        report.halstead_metrics = self._calculate_halstead_metrics(code)
        
        self._analysis_history.append(report)
        
        return report
    
    def _calculate_maintainability_index(
        self,
        loc: int,
        complexity: int,
        comments: int
    ) -> float:
        """计算可维护性指数
        
        基于微软的可维护性指数公式。
        """
        import math
        
        if loc == 0:
            return 100.0
        
        comment_ratio = comments / loc if loc > 0 else 0
        
        index = (
            171 -
            5.2 * math.log(complexity + 1) -
            0.23 * math.log(loc) -
            16.2 * math.log(comment_ratio + 0.01)
        )
        
        return max(0.0, min(100.0, index))
    
    def _calculate_halstead_metrics(self, code: str) -> Dict[str, float]:
        """计算Halstead复杂度指标"""
        tokens = self._tokenize(code)
        
        operators: Dict[str, int] = {}
        operands: Dict[str, int] = {}
        
        operator_types = {
            '+', '-', '*', '/', '//', '%', '**',
            '==', '!=', '<', '>', '<=', '>=',
            '=', '+=', '-=', '*=', '/=', '//=', '%=', '**=',
            'and', 'or', 'not', 'in', 'is',
            'if', 'else', 'elif', 'for', 'while', 'def', 'class',
            'return', 'yield', 'raise', 'try', 'except', 'finally',
            'import', 'from', 'as', 'lambda', 'global', 'nonlocal',
            'assert', 'del', 'pass', 'break', 'continue'
        }
        
        for token in tokens:
            if token in operator_types:
                operators[token] = operators.get(token, 0) + 1
            else:
                operands[token] = operands.get(token, 0) + 1
        
        n1 = len(operators)
        n2 = len(operands)
        N1 = sum(operators.values())
        N2 = sum(operands.values())
        
        import math
        
        vocabulary = n1 + n2
        length = N1 + N2
        
        if vocabulary > 0:
            volume = length * math.log2(vocabulary)
        else:
            volume = 0
        
        if n1 > 0 and n2 > 0:
            difficulty = (n1 / 2) * (N2 / n2)
            effort = difficulty * volume
        else:
            difficulty = 0
            effort = 0
        
        if effort > 0:
            time = effort / 18
            bugs = effort / 3000
        else:
            time = 0
            bugs = 0
        
        return {
            "vocabulary": vocabulary,
            "length": length,
            "volume": round(volume, 2),
            "difficulty": round(difficulty, 2),
            "effort": round(effort, 2),
            "time_seconds": round(time, 2),
            "estimated_bugs": round(bugs, 4)
        }
    
    def _tokenize(self, code: str) -> List[str]:
        """简单的代码分词"""
        tokens: List[str] = []
        
        token_specs = [
            ('STRING', r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\''),
            ('NUMBER', r'\b\d+\.?\d*[eE]?[+-]?\d*\b'),
            ('NAME', r'\b[a-zA-Z_][a-zA-Z0-9_]*\b'),
            ('OP', r'[+\-*/%@&|^~=<>!]+'),
            ('DELIM', r'[(){}\[\],:.;]'),
            ('WHITESPACE', r'\s+'),
            ('COMMENT', r'#.*'),
        ]
        
        token_regex = '|'.join(f'(?P<{name}>{pattern})' for name, pattern in token_specs)
        get_token = re.compile(token_regex).match
        
        pos = 0
        max_pos = len(code)
        
        while pos < max_pos:
            match = get_token(code, pos)
            if not match:
                break
            
            kind = match.lastgroup
            value = match.group()
            
            if kind in ('NAME', 'OP', 'NUMBER', 'STRING'):
                if kind == 'NAME':
                    tokens.append(value)
                elif kind == 'OP':
                    tokens.append(value)
                elif kind in ('NUMBER', 'STRING'):
                    tokens.append(f'<{kind.lower()}>')
            
            pos = match.end()
        
        return tokens
    
    def compare_versions(
        self,
        original_code: str,
        refactored_code: str
    ) -> Dict[str, Any]:
        """比较原始代码和重构后代码
        
        Args:
            original_code: 原始代码
            refactored_code: 重构后代码
            
        Returns:
            Dict: 比较结果
        """
        original_report = self.analyze(original_code)
        refactored_report = self.analyze(refactored_code)
        
        improvements = []
        regressions = []
        
        if refactored_report.avg_complexity < original_report.avg_complexity:
            improvements.append({
                "metric": "平均复杂度",
                "original": round(original_report.avg_complexity, 2),
                "refactored": round(refactored_report.avg_complexity, 2),
                "improvement": f"{((original_report.avg_complexity - refactored_report.avg_complexity) / max(original_report.avg_complexity, 0.1) * 100):.1f}%"
            })
        elif refactored_report.avg_complexity > original_report.avg_complexity:
            regressions.append({
                "metric": "平均复杂度",
                "original": round(original_report.avg_complexity, 2),
                "refactored": round(refactored_report.avg_complexity, 2),
                "regression": f"{((refactored_report.avg_complexity - original_report.avg_complexity) / max(original_report.avg_complexity, 0.1) * 100):.1f}%"
            })
        
        if refactored_report.maintainability_index > original_report.maintainability_index:
            improvements.append({
                "metric": "可维护性指数",
                "original": round(original_report.maintainability_index, 2),
                "refactored": round(refactored_report.maintainability_index, 2)
            })
        
        original_issues = len(original_report.issues)
        refactored_issues = len(refactored_report.issues)
        
        if refactored_issues < original_issues:
            improvements.append({
                "metric": "检测到的问题数",
                "original": original_issues,
                "refactored": refactored_issues
            })
        
        return {
            "original": original_report.to_dict(),
            "refactored": refactored_report.to_dict(),
            "improvements": improvements,
            "regressions": regressions,
            "is_improvement": len(improvements) > len(regressions)
        }


class CodeVisitor(ast.NodeVisitor):
    """AST访问者，用于收集代码信息"""
    
    def __init__(self, source_code: str):
        self.source_code = source_code
        self.lines = source_code.split('\n')
        self.functions: Dict[str, FunctionInfo] = {}
        self.classes: Dict[str, ClassInfo] = {}
        self.imports: List[str] = []
        self.dependencies: Set[str] = set()
        self.issues: List[Dict[str, Any]] = []
        self._current_class: Optional[ClassInfo] = None
    
    def visit_Import(self, node: ast.Import):
        """处理import语句"""
        for alias in node.names:
            self.imports.append(alias.name)
            self.dependencies.add(alias.name.split('.')[0])
        self.generic_visit(node)
    
    def visit_ImportFrom(self, node: ast.ImportFrom):
        """处理from ... import语句"""
        if node.module:
            self.imports.append(node.module)
            self.dependencies.add(node.module.split('.')[0])
        self.generic_visit(node)
    
    def visit_FunctionDef(self, node: ast.FunctionDef):
        """处理函数定义"""
        func_info = self._analyze_function(node)
        
        if self._current_class:
            self._current_class.methods[node.name] = func_info
        else:
            self.functions[node.name] = func_info
        
        self.generic_visit(node)
    
    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
        """处理异步函数定义"""
        self.visit_FunctionDef(node)
    
    def visit_ClassDef(self, node: ast.ClassDef):
        """处理类定义"""
        bases = []
        for base in node.bases:
            if isinstance(base, ast.Name):
                bases.append(base.id)
            elif isinstance(base, ast.Attribute):
                bases.append(base.attr)
        
        class_info = ClassInfo(
            name=node.name,
            line_number=node.lineno,
            end_line=self._get_end_line(node),
            bases=bases,
            docstring=ast.get_docstring(node)
        )
        
        self._current_class = class_info
        self.generic_visit(node)
        self.classes[node.name] = class_info
        self._current_class = None
    
    def _analyze_function(self, node: ast.FunctionDef) -> FunctionInfo:
        """分析函数定义"""
        params = []
        for arg in node.args.args:
            params.append(arg.arg)
        
        returns = None
        if node.returns:
            if isinstance(node.returns, ast.Name):
                returns = node.returns.id
            elif isinstance(node.returns, ast.Constant):
                returns = str(node.returns.value)
        
        complexity = self._calculate_cyclomatic_complexity(node)
        cognitive_complexity = self._calculate_cognitive_complexity(node)
        
        calls = self._collect_calls(node)
        exceptions = self._collect_exceptions(node)
        
        return FunctionInfo(
            name=node.name,
            line_number=node.lineno,
            end_line=self._get_end_line(node),
            parameters=params,
            returns_annotation=returns,
            docstring=ast.get_docstring(node),
            cyclomatic_complexity=complexity,
            cognitive_complexity=cognitive_complexity,
            lines_of_code=self._get_end_line(node) - node.lineno + 1,
            calls=calls,
            exceptions=exceptions
        )
    
    def _calculate_cyclomatic_complexity(self, node: ast.AST) -> int:
        """计算圈复杂度
        
        CC = 决策点数量 + 1
        """
        complexity = 1
        
        class ComplexityVisitor(ast.NodeVisitor):
            def __init__(self):
                self.complexity = 0
            
            def visit_If(self, node: ast.If):
                self.complexity += 1
                self.generic_visit(node)
            
            def visit_For(self, node: ast.For):
                self.complexity += 1
                self.generic_visit(node)
            
            def visit_AsyncFor(self, node: ast.AsyncFor):
                self.complexity += 1
                self.generic_visit(node)
            
            def visit_While(self, node: ast.While):
                self.complexity += 1
                self.generic_visit(node)
            
            def visit_Try(self, node: ast.Try):
                self.complexity += len(node.handlers)
                self.generic_visit(node)
            
            def visit_BoolOp(self, node: ast.BoolOp):
                if isinstance(node.op, (ast.And, ast.Or)):
                    self.complexity += len(node.values) - 1
                self.generic_visit(node)
        
        visitor = ComplexityVisitor()
        visitor.visit(node)
        
        return complexity + visitor.complexity
    
    def _calculate_cognitive_complexity(self, node: ast.AST) -> float:
        """计算认知复杂度（简化版）"""
        complexity = 0.0
        nesting_level = 0
        
        class CognitiveVisitor(ast.NodeVisitor):
            def __init__(self):
                self.complexity = 0.0
                self.nesting = 0
            
            def visit_If(self, node: ast.If):
                self.complexity += 1 + self.nesting
                self.nesting += 1
                self.generic_visit(node)
                self.nesting -= 1
            
            def visit_For(self, node: ast.For):
                self.complexity += 1 + self.nesting
                self.nesting += 1
                self.generic_visit(node)
                self.nesting -= 1
            
            def visit_While(self, node: ast.While):
                self.complexity += 1 + self.nesting
                self.nesting += 1
                self.generic_visit(node)
                self.nesting -= 1
            
            def visit_Try(self, node: ast.Try):
                self.complexity += self.nesting
                self.nesting += 1
                self.generic_visit(node)
                self.nesting -= 1
        
        visitor = CognitiveVisitor()
        visitor.visit(node)
        
        return visitor.complexity
    
    def _collect_calls(self, node: ast.AST) -> List[str]:
        """收集函数调用"""
        calls: List[str] = []
        
        class CallVisitor(ast.NodeVisitor):
            def visit_Call(self, node: ast.Call):
                if isinstance(node.func, ast.Name):
                    calls.append(node.func.id)
                elif isinstance(node.func, ast.Attribute):
                    calls.append(node.func.attr)
                self.generic_visit(node)
        
        visitor = CallVisitor()
        visitor.visit(node)
        
        return calls
    
    def _collect_exceptions(self, node: ast.AST) -> List[str]:
        """收集异常处理"""
        exceptions: List[str] = []
        
        class ExceptionVisitor(ast.NodeVisitor):
            def visit_ExceptHandler(self, node: ast.ExceptHandler):
                if node.type:
                    if isinstance(node.type, ast.Name):
                        exceptions.append(node.type.id)
                    elif isinstance(node.type, ast.Tuple):
                        for elt in node.type.elts:
                            if isinstance(elt, ast.Name):
                                exceptions.append(elt.id)
                self.generic_visit(node)
        
        visitor = ExceptionVisitor()
        visitor.visit(node)
        
        return exceptions
    
    def _get_end_line(self, node: ast.AST) -> int:
        """获取节点结束行号"""
        if hasattr(node, 'end_lineno') and node.end_lineno:
            return node.end_lineno
        
        max_line = node.lineno
        
        class EndLineVisitor(ast.NodeVisitor):
            def generic_visit(self, n: ast.AST):
                nonlocal max_line
                if hasattr(n, 'lineno') and n.lineno > max_line:
                    max_line = n.lineno
                super().generic_visit(n)
        
        visitor = EndLineVisitor()
        visitor.visit(node)
        
        return max_line
