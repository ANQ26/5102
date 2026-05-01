"""
技能基类模块
============

定义所有技能的基础接口和通用功能，包括技能元数据、执行结果封装、
以及技能的版本管理和依赖检查。
"""

import hashlib
import inspect
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Type, get_type_hints

logger = logging.getLogger(__name__)


@dataclass
class SkillMetadata:
    """技能元数据"""
    
    name: str
    version: str = "1.0.0"
    description: str = ""
    author: str = "System"
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    tags: List[str] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)
    categories: List[str] = field(default_factory=list)
    confidence: float = 1.0
    usage_count: int = 0
    success_count: int = 0
    
    @property
    def success_rate(self) -> float:
        """计算成功率"""
        if self.usage_count == 0:
            return 0.0
        return self.success_count / self.usage_count
    
    def increment_usage(self, success: bool = True):
        """增加使用计数"""
        self.usage_count += 1
        if success:
            self.success_count += 1
        self.updated_at = datetime.now()
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "author": self.author,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "tags": self.tags,
            "dependencies": self.dependencies,
            "categories": self.categories,
            "confidence": self.confidence,
            "usage_count": self.usage_count,
            "success_count": self.success_count,
            "success_rate": self.success_rate
        }


@dataclass
class SkillResult:
    """技能执行结果"""
    
    success: bool
    output: Any = None
    error_message: Optional[str] = None
    execution_time: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    logs: List[str] = field(default_factory=list)
    
    @property
    def is_successful(self) -> bool:
        """检查是否成功"""
        return self.success and self.error_message is None
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "success": self.success,
            "output": str(self.output) if self.output is not None else None,
            "error_message": self.error_message,
            "execution_time": self.execution_time,
            "metadata": self.metadata,
            "logs": self.logs
        }


class BaseSkill(ABC):
    """技能基类
    
    所有技能都必须继承此类并实现execute方法。
    """
    
    def __init__(self):
        self._metadata: Optional[SkillMetadata] = None
        self._source_code: Optional[str] = None
        self._code_hash: Optional[str] = None
        self._log_buffer: List[str] = []
    
    @property
    @abstractmethod
    def name(self) -> str:
        """技能名称（必须实现）"""
        pass
    
    @property
    def description(self) -> str:
        """技能描述"""
        return self.__doc__ or f"技能: {self.name}"
    
    @property
    def version(self) -> str:
        """技能版本"""
        return "1.0.0"
    
    @property
    def tags(self) -> List[str]:
        """技能标签"""
        return []
    
    @property
    def categories(self) -> List[str]:
        """技能分类"""
        return ["general"]
    
    @property
    def dependencies(self) -> List[str]:
        """技能依赖的模块"""
        return []
    
    @property
    def metadata(self) -> SkillMetadata:
        """获取技能元数据"""
        if self._metadata is None:
            self._metadata = SkillMetadata(
                name=self.name,
                version=self.version,
                description=self.description,
                tags=self.tags,
                categories=self.categories,
                dependencies=self.dependencies
            )
        return self._metadata
    
    @metadata.setter
    def metadata(self, value: SkillMetadata):
        """设置技能元数据"""
        self._metadata = value
    
    @property
    def source_code(self) -> Optional[str]:
        """获取技能源代码"""
        if self._source_code is None:
            try:
                self._source_code = inspect.getsource(self.__class__)
            except (TypeError, OSError):
                self._source_code = None
        return self._source_code
    
    @source_code.setter
    def source_code(self, code: str):
        """设置技能源代码"""
        self._source_code = code
        self._code_hash = self._calculate_hash(code)
    
    @property
    def code_hash(self) -> str:
        """获取代码哈希值"""
        if self._code_hash is None:
            if self.source_code:
                self._code_hash = self._calculate_hash(self.source_code)
            else:
                self._code_hash = ""
        return self._code_hash
    
    def _calculate_hash(self, code: str) -> str:
        """计算代码哈希值"""
        return hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
    
    def _log(self, message: str):
        """记录日志"""
        timestamp = datetime.now().isoformat()
        log_entry = f"[{timestamp}] {message}"
        self._log_buffer.append(log_entry)
        logger.debug(f"[{self.name}] {message}")
    
    def _clear_logs(self):
        """清除日志缓冲区"""
        self._log_buffer = []
    
    def get_signature(self) -> Dict[str, Any]:
        """获取技能执行方法的签名信息"""
        try:
            execute_method = getattr(self, "execute")
            sig = inspect.signature(execute_method)
            hints = get_type_hints(execute_method)
            
            parameters = {}
            for name, param in sig.parameters.items():
                if name == "self":
                    continue
                
                param_info = {
                    "name": name,
                    "required": param.default == inspect.Parameter.empty,
                    "default": param.default if param.default != inspect.Parameter.empty else None,
                    "annotation": str(hints.get(name, "Any"))
                }
                parameters[name] = param_info
            
            return {
                "parameters": parameters,
                "return_annotation": str(hints.get("return", "Any"))
            }
        except (TypeError, AttributeError):
            return {"parameters": {}, "return_annotation": "Any"}
    
    @abstractmethod
    def execute(self, **kwargs) -> SkillResult:
        """执行技能（必须实现）
        
        Args:
            **kwargs: 技能执行所需的参数
            
        Returns:
            SkillResult: 执行结果
        """
        pass
    
    def validate(self, **kwargs) -> List[str]:
        """验证执行参数
        
        Args:
            **kwargs: 待验证的参数
            
        Returns:
            List[str]: 错误信息列表，空列表表示验证通过
        """
        errors = []
        signature = self.get_signature()
        
        for name, info in signature["parameters"].items():
            if info["required"] and name not in kwargs:
                errors.append(f"缺少必需参数: {name}")
            elif name in kwargs:
                param_type = info["annotation"]
                value = kwargs[name]
                
                if "str" in param_type and not isinstance(value, str):
                    errors.append(f"参数 {name} 应为字符串类型")
                elif "int" in param_type and not isinstance(value, int):
                    errors.append(f"参数 {name} 应为整数类型")
                elif "float" in param_type and not isinstance(value, (int, float)):
                    errors.append(f"参数 {name} 应为数值类型")
                elif "list" in param_type.lower() and not isinstance(value, list):
                    errors.append(f"参数 {name} 应为列表类型")
                elif "dict" in param_type.lower() and not isinstance(value, dict):
                    errors.append(f"参数 {name} 应为字典类型")
        
        return errors
    
    def __call__(self, **kwargs) -> SkillResult:
        """使技能可直接调用"""
        import time
        
        start_time = time.time()
        self._clear_logs()
        
        validation_errors = self.validate(**kwargs)
        if validation_errors:
            error_msg = "\n".join(validation_errors)
            self._log(f"参数验证失败: {error_msg}")
            return SkillResult(
                success=False,
                error_message=f"参数验证失败: {error_msg}",
                execution_time=time.time() - start_time,
                logs=self._log_buffer.copy()
            )
        
        try:
            self._log(f"开始执行技能: {self.name} v{self.version}")
            result = self.execute(**kwargs)
            
            execution_time = time.time() - start_time
            result.execution_time = execution_time
            result.logs = self._log_buffer.copy()
            
            if result.success:
                self._log(f"技能执行成功，耗时: {execution_time:.4f}秒")
                self.metadata.increment_usage(success=True)
            else:
                self._log(f"技能执行失败: {result.error_message}")
                self.metadata.increment_usage(success=False)
            
            return result
            
        except Exception as e:
            execution_time = time.time() - start_time
            error_msg = f"技能执行异常: {type(e).__name__}: {str(e)}"
            self._log(error_msg)
            self.metadata.increment_usage(success=False)
            
            return SkillResult(
                success=False,
                error_message=error_msg,
                execution_time=execution_time,
                logs=self._log_buffer.copy()
            )
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典表示"""
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "tags": self.tags,
            "categories": self.categories,
            "dependencies": self.dependencies,
            "metadata": self.metadata.to_dict(),
            "signature": self.get_signature(),
            "code_hash": self.code_hash
        }
