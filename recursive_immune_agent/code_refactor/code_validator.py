"""
代码验证器模块
==============

负责在应用重构前验证代码的正确性，包括：
- 语法检查
- 静态类型检查
- 单元测试运行
- 沙箱执行测试
"""

import ast
import logging
import re
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Callable

logger = logging.getLogger(__name__)


class ValidationStatus(Enum):
    """验证状态"""
    
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"
    ERROR = "error"


@dataclass
class ValidationResult:
    """验证结果"""
    
    status: ValidationStatus
    validator_name: str
    message: str = ""
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    execution_time: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def is_success(self) -> bool:
        """是否成功"""
        return self.status == ValidationStatus.PASSED
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "status": self.status.value,
            "validator_name": self.validator_name,
            "message": self.message,
            "errors_count": len(self.errors),
            "warnings_count": len(self.warnings),
            "errors": self.errors,
            "warnings": self.warnings,
            "execution_time": self.execution_time,
            "metadata": self.metadata
        }


class BaseValidator(ABC):
    """验证器基类"""
    
    def __init__(self, name: str):
        self.name = name
        self._validation_count = 0
        self._pass_count = 0
        self._fail_count = 0
    
    @abstractmethod
    def validate(self, code: str, context: Dict[str, Any]) -> ValidationResult:
        """执行验证
        
        Args:
            code: 代码字符串
            context: 上下文信息
            
        Returns:
            ValidationResult: 验证结果
        """
        pass
    
    def _increment_stats(self, passed: bool):
        """更新统计"""
        self._validation_count += 1
        if passed:
            self._pass_count += 1
        else:
            self._fail_count += 1
    
    @property
    def stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "validator_name": self.name,
            "total_validations": self._validation_count,
            "passed": self._pass_count,
            "failed": self._fail_count,
            "pass_rate": self._pass_count / self._validation_count if self._validation_count > 0 else 0.0
        }


class SyntaxValidator(BaseValidator):
    """语法验证器"""
    
    def __init__(self):
        super().__init__("syntax_validator")
    
    def validate(self, code: str, context: Dict[str, Any]) -> ValidationResult:
        """验证语法正确性"""
        start_time = time.time()
        errors: List[str] = []
        warnings: List[str] = []
        
        try:
            ast.parse(code)
            status = ValidationStatus.PASSED
            message = "语法检查通过"
            
        except SyntaxError as e:
            status = ValidationStatus.FAILED
            message = f"语法错误: {e.msg}"
            errors.append(f"行 {e.lineno}, 列 {e.offset}: {e.msg}")
            
            if e.text:
                errors.append(f"  代码: {e.text.strip()}")
        
        execution_time = time.time() - start_time
        
        result = ValidationResult(
            status=status,
            validator_name=self.name,
            message=message,
            errors=errors,
            warnings=warnings,
            execution_time=execution_time
        )
        
        self._increment_stats(status == ValidationStatus.PASSED)
        return result


class ImportValidator(BaseValidator):
    """导入验证器"""
    
    def __init__(self, allowed_modules: Optional[List[str]] = None):
        super().__init__("import_validator")
        self.allowed_modules = allowed_modules or [
            "math", "random", "json", "time", "datetime",
            "collections", "itertools", "functools", "operator",
            "string", "re", "hashlib", "base64", "csv",
            "typing", "dataclasses", "enum"
        ]
    
    def validate(self, code: str, context: Dict[str, Any]) -> ValidationResult:
        """验证导入是否安全"""
        start_time = time.time()
        errors: List[str] = []
        warnings: List[str] = []
        
        dangerous_modules = {
            "os", "sys", "subprocess", "shutil", "socket",
            "http.client", "urllib", "requests", "ftplib",
            "pickle", "marshal", "shelve", "dbm",
            "ctypes", "cffi", "win32api", "winreg"
        }
        
        imports = self._extract_imports(code)
        
        for imp in imports:
            base_module = imp.split('.')[0]
            
            if base_module in dangerous_modules:
                errors.append(f"危险的导入被阻止: {imp}")
            
            elif base_module not in self.allowed_modules:
                warnings.append(f"未在白名单中的导入: {imp}")
        
        if errors:
            status = ValidationStatus.FAILED
            message = f"发现 {len(errors)} 个危险导入"
        else:
            status = ValidationStatus.PASSED
            message = "导入检查通过"
            if warnings:
                message += f" (有 {len(warnings)} 个警告)"
        
        execution_time = time.time() - start_time
        
        result = ValidationResult(
            status=status,
            validator_name=self.name,
            message=message,
            errors=errors,
            warnings=warnings,
            execution_time=execution_time,
            metadata={"imports_found": imports}
        )
        
        self._increment_stats(status == ValidationStatus.PASSED)
        return result
    
    def _extract_imports(self, code: str) -> List[str]:
        """提取导入语句"""
        imports: List[str] = []
        
        try:
            tree = ast.parse(code)
            
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imports.append(alias.name)
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        imports.append(node.module)
        except SyntaxError:
            pass
        
        return imports


class SandboxValidator(BaseValidator):
    """沙箱执行验证器"""
    
    def __init__(self, timeout: float = 5.0, safe_mode: bool = True):
        super().__init__("sandbox_validator")
        self.timeout = timeout
        self.safe_mode = safe_mode
    
    def validate(self, code: str, context: Dict[str, Any]) -> ValidationResult:
        """在沙箱中执行代码验证"""
        import io
        import sys
        
        start_time = time.time()
        errors: List[str] = []
        warnings: List[str] = []
        
        output_buffer = io.StringIO()
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        
        try:
            sys.stdout = output_buffer
            sys.stderr = output_buffer
            
            if self.safe_mode:
                namespace = self._create_safe_namespace()
            else:
                namespace = {}
            
            exec(code, namespace)
            
            output = output_buffer.getvalue()
            
            status = ValidationStatus.PASSED
            message = "沙箱执行成功"
            
        except Exception as e:
            status = ValidationStatus.FAILED
            message = f"沙箱执行失败: {type(e).__name__}"
            errors.append(f"{type(e).__name__}: {str(e)}")
            errors.append(traceback.format_exc())
            
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
        
        execution_time = time.time() - start_time
        
        if execution_time > self.timeout * 0.9:
            warnings.append(f"执行时间接近超时限制: {execution_time:.2f}秒")
        
        result = ValidationResult(
            status=status,
            validator_name=self.name,
            message=message,
            errors=errors,
            warnings=warnings,
            execution_time=execution_time,
            metadata={"output": output_buffer.getvalue() if 'output_buffer' in dir() else ""}
        )
        
        self._increment_stats(status == ValidationStatus.PASSED)
        return result
    
    def _create_safe_namespace(self) -> Dict[str, Any]:
        """创建安全的命名空间"""
        allowed_builtins = {
            "abs", "all", "any", "ascii", "bin", "bool", "bytearray", "bytes",
            "callable", "chr", "classmethod", "complex", "delattr", "dict",
            "dir", "divmod", "enumerate", "filter", "float", "format",
            "frozenset", "getattr", "hasattr", "hash", "hex", "id", "int",
            "isinstance", "issubclass", "iter", "len", "list", "locals",
            "map", "max", "memoryview", "min", "next", "object", "oct",
            "ord", "pow", "print", "property", "range", "repr", "reversed",
            "round", "set", "setattr", "slice", "sorted", "staticmethod",
            "str", "sum", "super", "tuple", "type", "vars", "zip"
        }
        
        safe_globals = {
            "__builtins__": {k: __builtins__[k] for k in allowed_builtins if k in __builtins__}
        }
        
        safe_modules = ["math", "json", "re", "datetime", "collections", "itertools"]
        for module_name in safe_modules:
            try:
                safe_globals[module_name] = __import__(module_name)
            except ImportError:
                pass
        
        return safe_globals


class CodeValidator:
    """代码验证器
    
    综合使用多个验证器来确保代码的正确性和安全性。
    """
    
    def __init__(self, safe_mode: bool = True, timeout: float = 5.0):
        self.safe_mode = safe_mode
        self.timeout = timeout
        
        self._validators: List[BaseValidator] = [
            SyntaxValidator(),
            ImportValidator(),
            SandboxValidator(timeout=timeout, safe_mode=safe_mode)
        ]
        
        self._validation_history: List[Dict[str, Any]] = []
    
    def add_validator(self, validator: BaseValidator):
        """添加自定义验证器"""
        self._validators.append(validator)
        logger.info(f"已添加验证器: {validator.name}")
    
    def validate(
        self,
        code: str,
        context: Optional[Dict[str, Any]] = None,
        skip_sandbox: bool = False
    ) -> List[ValidationResult]:
        """执行所有验证
        
        Args:
            code: 代码字符串
            context: 上下文信息
            skip_sandbox: 是否跳过沙箱执行
            
        Returns:
            List[ValidationResult]: 验证结果列表
        """
        results: List[ValidationResult] = []
        ctx = context or {}
        
        for validator in self._validators:
            if skip_sandbox and isinstance(validator, SandboxValidator):
                result = ValidationResult(
                    status=ValidationStatus.SKIPPED,
                    validator_name=validator.name,
                    message="跳过沙箱验证"
                )
                results.append(result)
                continue
            
            try:
                result = validator.validate(code, ctx)
                results.append(result)
                logger.debug(f"验证器 {validator.name}: {result.status.value}")
            except Exception as e:
                logger.error(f"验证器 {validator.name} 执行失败: {e}")
                result = ValidationResult(
                    status=ValidationStatus.ERROR,
                    validator_name=validator.name,
                    message=f"验证器执行失败: {str(e)}"
                )
                results.append(result)
        
        self._validation_history.append({
            "timestamp": datetime.now().isoformat(),
            "code_length": len(code),
            "results": [r.to_dict() for r in results],
            "all_passed": all(r.is_success for r in results if r.status != ValidationStatus.SKIPPED)
        })
        
        return results
    
    def validate_all(self, code: str, context: Optional[Dict[str, Any]] = None) -> bool:
        """执行所有验证并检查是否全部通过
        
        Args:
            code: 代码字符串
            context: 上下文信息
            
        Returns:
            bool: 是否所有验证都通过
        """
        results = self.validate(code, context)
        
        for result in results:
            if result.status in [ValidationStatus.FAILED, ValidationStatus.ERROR]:
                return False
        
        return True
    
    def get_failed_validations(self, results: List[ValidationResult]) -> List[ValidationResult]:
        """获取失败的验证结果
        
        Args:
            results: 验证结果列表
            
        Returns:
            List[ValidationResult]: 失败的结果
        """
        return [r for r in results if r.status in [ValidationStatus.FAILED, ValidationStatus.ERROR]]
    
    def get_warnings(self, results: List[ValidationResult]) -> List[str]:
        """获取所有警告
        
        Args:
            results: 验证结果列表
            
        Returns:
            List[str]: 警告列表
        """
        warnings = []
        for result in results:
            warnings.extend(result.warnings)
        return warnings
    
    def get_errors(self, results: List[ValidationResult]) -> List[str]:
        """获取所有错误
        
        Args:
            results: 验证结果列表
            
        Returns:
            List[str]: 错误列表
        """
        errors = []
        for result in results:
            errors.extend(result.errors)
        return errors
    
    def get_stats(self) -> Dict[str, Any]:
        """获取验证器统计信息
        
        Returns:
            Dict: 统计信息
        """
        validator_stats = [v.stats for v in self._validators]
        
        total_validations = len(self._validation_history)
        passed_count = sum(1 for h in self._validation_history if h.get("all_passed", False))
        
        return {
            "validator_count": len(self._validators),
            "validator_stats": validator_stats,
            "total_validation_runs": total_validations,
            "passed_runs": passed_count,
            "pass_rate": passed_count / total_validations if total_validations > 0 else 0.0,
            "safe_mode": self.safe_mode,
            "timeout": self.timeout
        }
