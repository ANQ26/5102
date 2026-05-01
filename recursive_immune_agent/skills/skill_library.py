"""
技能库管理模块
==============

负责管理所有技能的注册、加载、执行、版本控制和动态更新。
技能库是系统的核心功能存储，支持运行时动态添加、修改和删除技能。
"""

import importlib.util
import logging
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, Callable

from recursive_immune_agent.config import SkillsConfig
from recursive_immune_agent.skills.base_skill import BaseSkill, SkillResult, SkillMetadata

logger = logging.getLogger(__name__)


@dataclass
class SkillVersion:
    """技能版本记录"""
    
    version: str
    code: str
    created_at: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    reason: str = ""


class SkillLibrary:
    """技能库
    
    管理所有技能的注册、加载、执行和版本控制。
    支持运行时动态添加、修改和删除技能。
    """
    
    def __init__(self, config: SkillsConfig):
        self.config = config
        self._skills: Dict[str, BaseSkill] = {}
        self._skill_classes: Dict[str, Type[BaseSkill]] = {}
        self._versions: Dict[str, List[SkillVersion]] = {}
        self._skill_directory: Path = Path(config.skills_directory).absolute()
        self._initialized = False
        
        self._initialize()
    
    def _initialize(self):
        """初始化技能库"""
        if self._initialized:
            return
        
        self._skill_directory.mkdir(parents=True, exist_ok=True)
        logger.info(f"技能库初始化完成，目录: {self._skill_directory}")
        self._initialized = True
    
    def _safe_exec(self, code: str, namespace: Dict[str, Any]) -> Optional[Type[BaseSkill]]:
        """安全执行代码
        
        在沙箱环境中执行代码，限制可用模块。
        """
        if not self.config.safe_mode:
            exec(code, namespace)
        else:
            allowed_builtins = {
                "abs", "all", "any", "ascii", "bin", "bool", "bytearray", "bytes",
                "callable", "chr", "classmethod", "complex", "delattr", "dict",
                "dir", "divmod", "enumerate", "eval", "filter", "float", "format",
                "frozenset", "getattr", "globals", "hasattr", "hash", "help", "hex",
                "id", "input", "int", "isinstance", "issubclass", "iter", "len",
                "list", "locals", "map", "max", "memoryview", "min", "next",
                "object", "oct", "open", "ord", "pow", "print", "property", "range",
                "repr", "reversed", "round", "set", "setattr", "slice", "sorted",
                "staticmethod", "str", "sum", "super", "tuple", "type", "vars", "zip"
            }
            
            safe_globals = {
                "__builtins__": {k: __builtins__[k] for k in allowed_builtins if k in __builtins__},
                "BaseSkill": BaseSkill,
                "SkillResult": SkillResult,
                "SkillMetadata": SkillMetadata,
                "logging": logging,
                "datetime": datetime,
                "time": time,
            }
            
            for module_name in self.config.whitelisted_modules:
                try:
                    module = importlib.import_module(module_name)
                    safe_globals[module_name] = module
                except ImportError:
                    logger.warning(f"无法导入白名单模块: {module_name}")
            
            safe_globals.update(namespace)
            exec(code, safe_globals)
        
        skill_classes = [
            obj for obj in namespace.values()
            if isinstance(obj, type) and issubclass(obj, BaseSkill) and obj != BaseSkill
        ]
        
        if skill_classes:
            return skill_classes[0]
        return None
    
    def register_skill_class(self, skill_class: Type[BaseSkill], replace: bool = False) -> bool:
        """注册技能类
        
        Args:
            skill_class: 技能类（BaseSkill的子类）
            replace: 是否替换已存在的同名技能
            
        Returns:
            bool: 是否注册成功
        """
        if not issubclass(skill_class, BaseSkill):
            logger.error(f"技能类必须继承自 BaseSkill: {skill_class}")
            return False
        
        skill_name = skill_class.name if hasattr(skill_class, "name") else skill_class.__name__
        
        if skill_name in self._skill_classes and not replace:
            logger.warning(f"技能已存在: {skill_name}，使用 replace=True 进行替换")
            return False
        
        self._skill_classes[skill_name] = skill_class
        logger.info(f"技能类已注册: {skill_name}")
        
        if skill_name not in self._skills:
            try:
                instance = skill_class()
                self._skills[skill_name] = instance
            except Exception as e:
                logger.error(f"创建技能实例失败: {skill_name}, 错误: {e}")
                return False
        
        return True
    
    def register_skill(self, skill: BaseSkill, replace: bool = False) -> bool:
        """注册技能实例
        
        Args:
            skill: 技能实例
            replace: 是否替换已存在的同名技能
            
        Returns:
            bool: 是否注册成功
        """
        if not isinstance(skill, BaseSkill):
            logger.error(f"技能必须是 BaseSkill 的实例: {type(skill)}")
            return False
        
        skill_name = skill.name
        
        if skill_name in self._skills and not replace:
            logger.warning(f"技能已存在: {skill_name}，使用 replace=True 进行替换")
            return False
        
        self._skills[skill_name] = skill
        self._skill_classes[skill_name] = skill.__class__
        logger.info(f"技能已注册: {skill_name}")
        
        return True
    
    def load_skill_from_code(self, code: str, skill_name: Optional[str] = None, replace: bool = False) -> bool:
        """从代码字符串加载技能
        
        Args:
            code: Python代码字符串
            skill_name: 技能名称（可选）
            replace: 是否替换已存在的同名技能
            
        Returns:
            bool: 是否加载成功
        """
        namespace: Dict[str, Any] = {}
        
        try:
            skill_class = self._safe_exec(code, namespace)
            
            if skill_class is None:
                logger.error("代码中未找到继承自 BaseSkill 的类")
                return False
            
            if skill_name:
                skill_class.name = property(lambda self: skill_name)
            
            return self.register_skill_class(skill_class, replace=replace)
            
        except Exception as e:
            logger.error(f"从代码加载技能失败: {e}")
            return False
    
    def load_skill_from_file(self, file_path: str, replace: bool = False) -> bool:
        """从文件加载技能
        
        Args:
            file_path: Python文件路径
            replace: 是否替换已存在的同名技能
            
        Returns:
            bool: 是否加载成功
        """
        file_path = Path(file_path).absolute()
        
        if not file_path.exists():
            logger.error(f"技能文件不存在: {file_path}")
            return False
        
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                code = f.read()
            
            success = self.load_skill_from_code(code, replace=replace)
            
            if success:
                logger.info(f"从文件加载技能成功: {file_path}")
            
            return success
            
        except Exception as e:
            logger.error(f"从文件加载技能失败: {file_path}, 错误: {e}")
            return False
    
    def save_skill_to_file(self, skill_name: str, file_path: Optional[str] = None) -> bool:
        """保存技能到文件
        
        Args:
            skill_name: 技能名称
            file_path: 目标文件路径（可选，默认为技能库目录）
            
        Returns:
            bool: 是否保存成功
        """
        if skill_name not in self._skills:
            logger.error(f"技能不存在: {skill_name}")
            return False
        
        skill = self._skills[skill_name]
        
        if skill.source_code is None:
            logger.error(f"技能没有可用的源代码: {skill_name}")
            return False
        
        if file_path is None:
            file_path = self._skill_directory / f"{skill_name}.py"
        else:
            file_path = Path(file_path).absolute()
        
        try:
            file_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(skill.source_code)
            
            logger.info(f"技能已保存到: {file_path}")
            return True
            
        except Exception as e:
            logger.error(f"保存技能失败: {skill_name}, 错误: {e}")
            return False
    
    def update_skill(self, skill_name: str, new_code: str, reason: str = "") -> bool:
        """更新技能代码
        
        支持运行时动态更新技能，并保留版本历史。
        
        Args:
            skill_name: 技能名称
            new_code: 新的技能代码
            reason: 更新原因
            
        Returns:
            bool: 是否更新成功
        """
        if skill_name not in self._skills:
            logger.error(f"技能不存在: {skill_name}")
            return False
        
        old_skill = self._skills[skill_name]
        
        if self.config.enable_version_control:
            if old_skill.source_code:
                if skill_name not in self._versions:
                    self._versions[skill_name] = []
                
                versions = self._versions[skill_name]
                if len(versions) >= self.config.max_skill_versions:
                    versions.pop(0)
                
                versions.append(SkillVersion(
                    version=old_skill.version,
                    code=old_skill.source_code,
                    reason=reason,
                    metadata={"old_code_hash": old_skill.code_hash}
                ))
                
                logger.info(f"技能版本已保存: {skill_name} v{old_skill.version}")
        
        namespace: Dict[str, Any] = {}
        
        try:
            skill_class = self._safe_exec(new_code, namespace)
            
            if skill_class is None:
                logger.error("新代码中未找到继承自 BaseSkill 的类")
                return False
            
            skill_class.name = property(lambda self: skill_name)
            
            new_skill = skill_class()
            new_skill.source_code = new_code
            new_skill.metadata.usage_count = old_skill.metadata.usage_count
            new_skill.metadata.success_count = old_skill.metadata.success_count
            
            self._skills[skill_name] = new_skill
            self._skill_classes[skill_name] = skill_class
            
            logger.info(f"技能已更新: {skill_name}")
            
            if self.config.auto_save:
                self.save_skill_to_file(skill_name)
            
            return True
            
        except Exception as e:
            logger.error(f"更新技能失败: {skill_name}, 错误: {e}")
            return False
    
    def rollback_skill(self, skill_name: str, version_index: int = -1) -> bool:
        """回滚技能到之前的版本
        
        Args:
            skill_name: 技能名称
            version_index: 版本索引（-1表示最近的一个版本）
            
        Returns:
            bool: 是否回滚成功
        """
        if skill_name not in self._versions:
            logger.error(f"技能没有版本历史: {skill_name}")
            return False
        
        versions = self._versions[skill_name]
        
        if not versions:
            logger.error(f"技能没有可用的版本: {skill_name}")
            return False
        
        try:
            version = versions[version_index]
        except IndexError:
            logger.error(f"版本索引无效: {version_index}")
            return False
        
        success = self.update_skill(
            skill_name=skill_name,
            new_code=version.code,
            reason=f"回滚到版本 {version.version}"
        )
        
        if success:
            logger.info(f"技能已回滚: {skill_name} 到版本 {version.version}")
        
        return success
    
    def get_skill(self, skill_name: str) -> Optional[BaseSkill]:
        """获取技能
        
        Args:
            skill_name: 技能名称
            
        Returns:
            Optional[BaseSkill]: 技能实例，如果不存在则返回None
        """
        return self._skills.get(skill_name)
    
    def execute_skill(self, skill_name: str, **kwargs) -> SkillResult:
        """执行技能
        
        Args:
            skill_name: 技能名称
            **kwargs: 技能执行参数
            
        Returns:
            SkillResult: 执行结果
        """
        skill = self.get_skill(skill_name)
        
        if skill is None:
            return SkillResult(
                success=False,
                error_message=f"技能不存在: {skill_name}"
            )
        
        return skill(**kwargs)
    
    def list_skills(self, category: Optional[str] = None, tag: Optional[str] = None) -> List[str]:
        """列出所有技能名称
        
        Args:
            category: 按分类筛选（可选）
            tag: 按标签筛选（可选）
            
        Returns:
            List[str]: 技能名称列表
        """
        skills = list(self._skills.keys())
        
        if category:
            skills = [
                name for name in skills
                if category in self._skills[name].categories
            ]
        
        if tag:
            skills = [
                name for name in skills
                if tag in self._skills[name].tags
            ]
        
        return skills
    
    def get_skill_info(self, skill_name: str) -> Optional[Dict[str, Any]]:
        """获取技能详细信息
        
        Args:
            skill_name: 技能名称
            
        Returns:
            Optional[Dict]: 技能信息，如果不存在则返回None
        """
        skill = self.get_skill(skill_name)
        if skill is None:
            return None
        
        info = skill.to_dict()
        
        if skill_name in self._versions:
            info["versions"] = [
                {
                    "version": v.version,
                    "created_at": v.created_at.isoformat(),
                    "reason": v.reason
                }
                for v in self._versions[skill_name]
            ]
        
        return info
    
    def remove_skill(self, skill_name: str) -> bool:
        """移除技能
        
        Args:
            skill_name: 技能名称
            
        Returns:
            bool: 是否移除成功
        """
        if skill_name not in self._skills:
            logger.warning(f"技能不存在: {skill_name}")
            return False
        
        del self._skills[skill_name]
        
        if skill_name in self._skill_classes:
            del self._skill_classes[skill_name]
        
        if skill_name in self._versions:
            del self._versions[skill_name]
        
        skill_file = self._skill_directory / f"{skill_name}.py"
        if skill_file.exists():
            try:
                skill_file.unlink()
            except Exception as e:
                logger.warning(f"删除技能文件失败: {e}")
        
        logger.info(f"技能已移除: {skill_name}")
        return True
    
    def load_all_skills(self) -> int:
        """从技能目录加载所有技能
        
        Returns:
            int: 成功加载的技能数量
        """
        if not self._skill_directory.exists():
            logger.warning(f"技能目录不存在: {self._skill_directory}")
            return 0
        
        count = 0
        for py_file in self._skill_directory.glob("*.py"):
            if py_file.name.startswith("_"):
                continue
            
            if self.load_skill_from_file(str(py_file)):
                count += 1
        
        logger.info(f"从目录加载了 {count} 个技能")
        return count
    
    def get_skill_stats(self) -> Dict[str, Any]:
        """获取技能库统计信息
        
        Returns:
            Dict: 统计信息
        """
        total_skills = len(self._skills)
        total_usage = sum(s.metadata.usage_count for s in self._skills.values())
        total_success = sum(s.metadata.success_count for s in self._skills.values())
        
        categories = set()
        tags = set()
        for skill in self._skills.values():
            categories.update(skill.categories)
            tags.update(skill.tags)
        
        return {
            "total_skills": total_skills,
            "total_usage_count": total_usage,
            "total_success_count": total_success,
            "overall_success_rate": total_success / total_usage if total_usage > 0 else 0.0,
            "categories": list(categories),
            "tags": list(tags),
            "skills_directory": str(self._skill_directory),
            "version_control_enabled": self.config.enable_version_control,
            "safe_mode": self.config.safe_mode
        }
