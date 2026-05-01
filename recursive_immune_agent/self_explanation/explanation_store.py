"""
解释存储模块
============

负责解释的持久化存储、检索和管理。支持将解释保存到文件系统，
以及从存储中加载和搜索历史解释。
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from recursive_immune_agent.config import SelfExplanationConfig
from recursive_immune_agent.self_explanation.explainer import Explanation, ExplanationType

logger = logging.getLogger(__name__)


class ExplanationStore:
    """解释存储管理器
    
    负责解释的持久化存储、检索和管理。
    """
    
    def __init__(self, config: SelfExplanationConfig):
        self.config = config
        self._storage_path = Path(config.explanations_directory).absolute()
        self._index: Dict[str, Dict[str, Any]] = {}
        self._initialize()
    
    def _initialize(self):
        """初始化存储"""
        self._storage_path.mkdir(parents=True, exist_ok=True)
        self._load_index()
        logger.info(f"解释存储初始化完成，路径: {self._storage_path}")
    
    def _get_explanation_path(self, explanation_id: str) -> Path:
        """获取解释文件路径"""
        return self._storage_path / f"{explanation_id}.json"
    
    def _get_index_path(self) -> Path:
        """获取索引文件路径"""
        return self._storage_path / "_index.json"
    
    def _load_index(self):
        """加载索引"""
        index_path = self._get_index_path()
        
        if index_path.exists():
            try:
                with open(index_path, "r", encoding="utf-8") as f:
                    self._index = json.load(f)
                logger.info(f"已加载 {len(self._index)} 条解释索引")
            except Exception as e:
                logger.warning(f"加载解释索引失败: {e}")
                self._index = {}
        else:
            self._index = {}
    
    def _save_index(self):
        """保存索引"""
        try:
            index_path = self._get_index_path()
            with open(index_path, "w", encoding="utf-8") as f:
                json.dump(self._index, f, ensure_ascii=False, indent=2)
            logger.debug("解释索引已保存")
        except Exception as e:
            logger.error(f"保存解释索引失败: {e}")
    
    def save(self, explanation: Explanation) -> bool:
        """保存解释
        
        Args:
            explanation: 解释对象
            
        Returns:
            bool: 是否保存成功
        """
        if not self.config.store_explanations:
            logger.debug("解释存储已禁用，跳过保存")
            return True
        
        try:
            exp_path = self._get_explanation_path(explanation.id)
            
            exp_data = explanation.to_dict()
            
            with open(exp_path, "w", encoding="utf-8") as f:
                json.dump(exp_data, f, ensure_ascii=False, indent=2)
            
            self._index[explanation.id] = {
                "id": explanation.id,
                "type": explanation.explanation_type.value,
                "target": explanation.target,
                "depth": explanation.depth.value,
                "created_at": explanation.created_at.isoformat(),
                "confidence": explanation.confidence,
                "file_path": str(exp_path)
            }
            
            self._save_index()
            
            logger.info(f"解释已保存: {explanation.id}")
            return True
            
        except Exception as e:
            logger.error(f"保存解释失败: {e}")
            return False
    
    def load(self, explanation_id: str) -> Optional[Explanation]:
        """加载解释
        
        Args:
            explanation_id: 解释ID
            
        Returns:
            Optional[Explanation]: 解释对象，如果不存在则返回None
        """
        if explanation_id not in self._index:
            logger.debug(f"解释不存在: {explanation_id}")
            return None
        
        try:
            exp_path = Path(self._index[explanation_id]["file_path"])
            
            if not exp_path.exists():
                logger.warning(f"解释文件不存在: {exp_path}")
                del self._index[explanation_id]
                self._save_index()
                return None
            
            with open(exp_path, "r", encoding="utf-8") as f:
                exp_data = json.load(f)
            
            return Explanation.from_dict(exp_data)
            
        except Exception as e:
            logger.error(f"加载解释失败: {e}")
            return None
    
    def delete(self, explanation_id: str) -> bool:
        """删除解释
        
        Args:
            explanation_id: 解释ID
            
        Returns:
            bool: 是否删除成功
        """
        if explanation_id not in self._index:
            logger.warning(f"解释不存在: {explanation_id}")
            return False
        
        try:
            exp_path = Path(self._index[explanation_id]["file_path"])
            
            if exp_path.exists():
                exp_path.unlink()
            
            del self._index[explanation_id]
            self._save_index()
            
            logger.info(f"解释已删除: {explanation_id}")
            return True
            
        except Exception as e:
            logger.error(f"删除解释失败: {e}")
            return False
    
    def search(
        self,
        query: Optional[str] = None,
        explanation_type: Optional[ExplanationType] = None,
        target: Optional[str] = None,
        min_confidence: Optional[float] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        limit: int = 100
    ) -> List[Explanation]:
        """搜索解释
        
        Args:
            query: 搜索关键词
            explanation_type: 按类型筛选
            target: 按目标筛选
            min_confidence: 最小置信度
            start_time: 开始时间
            end_time: 结束时间
            limit: 返回数量限制
            
        Returns:
            List[Explanation]: 匹配的解释列表
        """
        results: List[Explanation] = []
        
        for exp_id, index_entry in self._index.items():
            if explanation_type and index_entry["type"] != explanation_type.value:
                continue
            
            if target and target not in index_entry["target"]:
                continue
            
            if min_confidence is not None and index_entry["confidence"] < min_confidence:
                continue
            
            created_at = datetime.fromisoformat(index_entry["created_at"])
            if start_time and created_at < start_time:
                continue
            if end_time and created_at > end_time:
                continue
            
            explanation = self.load(exp_id)
            if explanation is None:
                continue
            
            if query:
                query_lower = query.lower()
                if query_lower not in explanation.content.lower() and \
                   query_lower not in explanation.target.lower():
                    continue
            
            results.append(explanation)
            
            if len(results) >= limit:
                break
        
        results.sort(
            key=lambda x: x.created_at,
            reverse=True
        )
        
        return results
    
    def get_by_type(self, explanation_type: ExplanationType, limit: int = 100) -> List[Explanation]:
        """按类型获取解释
        
        Args:
            explanation_type: 解释类型
            limit: 返回数量限制
            
        Returns:
            List[Explanation]: 解释列表
        """
        return self.search(explanation_type=explanation_type, limit=limit)
    
    def get_by_target(self, target: str, limit: int = 100) -> List[Explanation]:
        """按目标获取解释
        
        Args:
            target: 目标字符串
            limit: 返回数量限制
            
        Returns:
            List[Explanation]: 解释列表
        """
        return self.search(target=target, limit=limit)
    
    def get_recent(self, count: int = 10) -> List[Explanation]:
        """获取最近的解释
        
        Args:
            count: 返回数量
            
        Returns:
            List[Explanation]: 解释列表
        """
        sorted_entries = sorted(
            self._index.values(),
            key=lambda x: x["created_at"],
            reverse=True
        )[:count]
        
        results = []
        for entry in sorted_entries:
            explanation = self.load(entry["id"])
            if explanation:
                results.append(explanation)
        
        return results
    
    def get_stats(self) -> Dict[str, Any]:
        """获取存储统计信息
        
        Returns:
            Dict: 统计信息
        """
        type_counts: Dict[str, int] = {}
        confidence_sum = 0.0
        
        for entry in self._index.values():
            exp_type = entry["type"]
            type_counts[exp_type] = type_counts.get(exp_type, 0) + 1
            confidence_sum += entry["confidence"]
        
        return {
            "total_explanations": len(self._index),
            "explanation_types": type_counts,
            "average_confidence": confidence_sum / len(self._index) if self._index else 0.0,
            "storage_path": str(self._storage_path),
            "store_enabled": self.config.store_explanations
        }
    
    def clear_all(self) -> bool:
        """清除所有解释
        
        Returns:
            bool: 是否清除成功
        """
        try:
            for exp_id in list(self._index.keys()):
                self.delete(exp_id)
            
            self._index = {}
            self._save_index()
            
            logger.info("所有解释已清除")
            return True
            
        except Exception as e:
            logger.error(f"清除解释失败: {e}")
            return False
