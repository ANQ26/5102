"""
不确定性计算器模块
==================

负责计算和量化系统中的不确定性程度，包括：
- 决策不确定性
- 预测置信度
- 证据强度评估
- 多选项分歧程度
"""

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class UncertaintySource(Enum):
    """不确定性来源枚举"""
    
    EVIDENCE_LACK = "evidence_lack"
    CONFLICTING_INFO = "conflicting_info"
    AMBIGUITY = "ambiguity"
    NOVELTY = "novelty"
    COMPLEXITY = "complexity"
    INCOMPLETE_KNOWLEDGE = "incomplete_knowledge"


@dataclass
class UncertaintyMetrics:
    """不确定性度量结果"""
    
    total_score: float
    sources: List[Dict[str, Any]] = field(default_factory=list)
    entropy: float = 0.0
    confidence: float = 1.0
    variance: float = 0.0
    disagreement: float = 0.0
    created_at: datetime = field(default_factory=datetime.now)
    
    @property
    def is_high(self) -> bool:
        """是否高不确定性"""
        return self.total_score > 0.6
    
    @property
    def is_low(self) -> bool:
        """是否低不确定性"""
        return self.total_score < 0.3
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "total_score": self.total_score,
            "is_high": self.is_high,
            "is_low": self.is_low,
            "sources": self.sources,
            "entropy": self.entropy,
            "confidence": self.confidence,
            "variance": self.variance,
            "disagreement": self.disagreement,
            "created_at": self.created_at.isoformat()
        }


class UncertaintyCalculator:
    """不确定性计算器
    
    提供多种方法来量化和评估系统中的不确定性。
    """
    
    def __init__(self):
        self._history: List[UncertaintyMetrics] = []
    
    def calculate_shannon_entropy(self, probabilities: List[float]) -> float:
        """计算香农熵
        
        H = -Σ p_i * log2(p_i)
        
        Args:
            probabilities: 概率分布列表
            
        Returns:
            float: 熵值（0.0 到 log2(n)）
        """
        if not probabilities:
            return 0.0
        
        total = sum(probabilities)
        if abs(total - 1.0) > 1e-10:
            probabilities = [p / total for p in probabilities]
        
        entropy = 0.0
        for p in probabilities:
            if p > 0:
                entropy -= p * math.log2(p)
        
        return entropy
    
    def calculate_normalized_entropy(self, probabilities: List[float]) -> float:
        """计算归一化熵
        
        归一化到 0.0 - 1.0 范围。
        
        Args:
            probabilities: 概率分布列表
            
        Returns:
            float: 归一化熵值
        """
        if not probabilities or len(probabilities) <= 1:
            return 0.0
        
        entropy = self.calculate_shannon_entropy(probabilities)
        max_entropy = math.log2(len(probabilities))
        
        if max_entropy == 0:
            return 0.0
        
        return entropy / max_entropy
    
    def calculate_gini_impurity(self, probabilities: List[float]) -> float:
        """计算基尼不纯度
        
        G = 1 - Σ p_i²
        
        Args:
            probabilities: 概率分布列表
            
        Returns:
            float: 基尼不纯度（0.0 到 0.5 对于二分类）
        """
        if not probabilities:
            return 0.0
        
        total = sum(probabilities)
        if abs(total - 1.0) > 1e-10:
            probabilities = [p / total for p in probabilities]
        
        gini = 1.0 - sum(p * p for p in probabilities)
        return gini
    
    def calculate_variance(self, values: List[float]) -> float:
        """计算方差
        
        Args:
            values: 数值列表
            
        Returns:
            float: 方差
        """
        if not values or len(values) < 2:
            return 0.0
        
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        return variance
    
    def calculate_standard_deviation(self, values: List[float]) -> float:
        """计算标准差
        
        Args:
            values: 数值列表
            
        Returns:
            float: 标准差
        """
        return math.sqrt(self.calculate_variance(values))
    
    def calculate_disagreement(self, scores: List[float]) -> float:
        """计算分歧程度
        
        基于分数的分布计算评估者之间的分歧。
        
        Args:
            scores: 多个评估者给出的分数列表
            
        Returns:
            float: 分歧程度（0.0 - 1.0）
        """
        if not scores or len(scores) < 2:
            return 0.0
        
        variance = self.calculate_variance(scores)
        
        max_score = max(scores)
        min_score = min(scores)
        max_possible_variance = ((max_score - min_score) / 2) ** 2
        
        if max_possible_variance == 0:
            return 0.0
        
        return min(variance / max_possible_variance, 1.0)
    
    def calculate_confidence_interval(
        self,
        values: List[float],
        confidence_level: float = 0.95
    ) -> Tuple[float, float, float]:
        """计算置信区间
        
        假设正态分布近似。
        
        Args:
            values: 数值列表
            confidence_level: 置信水平（0.0 - 1.0）
            
        Returns:
            Tuple[float, float, float]: (均值, 下限, 上限)
        """
        if not values:
            return 0.0, 0.0, 0.0
        
        import statistics
        
        mean = statistics.mean(values)
        
        if len(values) < 2:
            return mean, mean, mean
        
        std_dev = statistics.stdev(values)
        n = len(values)
        standard_error = std_dev / math.sqrt(n)
        
        z_scores = {
            0.90: 1.645,
            0.95: 1.96,
            0.98: 2.326,
            0.99: 2.576
        }
        z = z_scores.get(confidence_level, 1.96)
        
        margin_of_error = z * standard_error
        lower = mean - margin_of_error
        upper = mean + margin_of_error
        
        return mean, lower, upper
    
    def assess_evidence_strength(
        self,
        evidence_count: int,
        conflicting_count: int = 0,
        total_possible: int = 100
    ) -> Tuple[float, UncertaintySource]:
        """评估证据强度
        
        Args:
            evidence_count: 支持证据数量
            conflicting_count: 冲突证据数量
            total_possible: 总可能证据数量
            
        Returns:
            Tuple[float, UncertaintySource]: (强度分数, 主要不确定性来源)
        """
        if total_possible == 0:
            return 0.0, UncertaintySource.EVIDENCE_LACK
        
        evidence_ratio = evidence_count / total_possible
        
        if conflicting_count > 0:
            conflict_ratio = conflicting_count / (evidence_count + conflicting_count)
            strength = evidence_ratio * (1 - conflict_ratio * 0.5)
            source = UncertaintySource.CONFLICTING_INFO
        elif evidence_ratio < 0.3:
            strength = evidence_ratio
            source = UncertaintySource.EVIDENCE_LACK
        else:
            strength = evidence_ratio
            source = UncertaintySource.AMBIGUITY if evidence_ratio < 0.7 else UncertaintySource.NOVELTY
        
        return strength, source
    
    def calculate_overall_uncertainty(
        self,
        probabilities: Optional[List[float]] = None,
        values: Optional[List[float]] = None,
        evidence_count: int = 0,
        conflicting_count: int = 0,
        total_possible: int = 100
    ) -> UncertaintyMetrics:
        """计算总体不确定性
        
        综合多种因素计算整体不确定性分数。
        
        Args:
            probabilities: 概率分布（可选）
            values: 数值列表（可选）
            evidence_count: 支持证据数量
            conflicting_count: 冲突证据数量
            total_possible: 总可能证据数量
            
        Returns:
            UncertaintyMetrics: 不确定性度量结果
        """
        sources: List[Dict[str, Any]] = []
        total_score = 0.0
        entropy = 0.0
        variance = 0.0
        disagreement = 0.0
        confidence = 1.0
        
        if probabilities and len(probabilities) > 1:
            entropy = self.calculate_normalized_entropy(probabilities)
            sources.append({
                "source": UncertaintySource.AMBIGUITY.value,
                "contribution": entropy,
                "description": "概率分布的熵值"
            })
            total_score += entropy * 0.3
        
        if values and len(values) >= 2:
            variance = self.calculate_variance(values)
            max_val = max(values) if max(values) != 0 else 1.0
            normalized_variance = min(variance / (max_val ** 2), 1.0)
            
            sources.append({
                "source": UncertaintySource.COMPLEXITY.value,
                "contribution": normalized_variance,
                "description": "数值方差"
            })
            total_score += normalized_variance * 0.2
            
            disagreement = self.calculate_disagreement(values)
            if disagreement > 0:
                sources.append({
                    "source": UncertaintySource.CONFLICTING_INFO.value,
                    "contribution": disagreement,
                    "description": "评估者分歧"
                })
                total_score += disagreement * 0.25
        
        evidence_strength, evidence_source = self.assess_evidence_strength(
            evidence_count, conflicting_count, total_possible
        )
        evidence_uncertainty = 1.0 - evidence_strength
        
        sources.append({
            "source": evidence_source.value,
            "contribution": evidence_uncertainty,
            "description": f"证据强度不足 (支持: {evidence_count}, 冲突: {conflicting_count})"
        })
        total_score += evidence_uncertainty * 0.25
        
        total_score = min(total_score, 1.0)
        confidence = 1.0 - total_score
        
        metrics = UncertaintyMetrics(
            total_score=total_score,
            sources=sources,
            entropy=entropy,
            confidence=confidence,
            variance=variance,
            disagreement=disagreement
        )
        
        self._history.append(metrics)
        
        return metrics
    
    def calculate_prediction_uncertainty(
        self,
        predictions: List[Dict[str, Any]],
        probability_key: str = "probability",
        label_key: str = "label"
    ) -> UncertaintyMetrics:
        """计算预测不确定性
        
        分析多个预测结果的不确定性。
        
        Args:
            predictions: 预测结果列表，每个包含概率和标签
            probability_key: 概率值的键名
            label_key: 标签的键名
            
        Returns:
            UncertaintyMetrics: 不确定性度量结果
        """
        if not predictions:
            return UncertaintyMetrics(
                total_score=1.0,
                sources=[{"source": UncertaintySource.EVIDENCE_LACK.value, 
                         "contribution": 1.0, "description": "没有预测结果"}]
            )
        
        label_counts: Dict[str, int] = {}
        probabilities: List[float] = []
        
        for pred in predictions:
            label = str(pred.get(label_key, "unknown"))
            label_counts[label] = label_counts.get(label, 0) + 1
            prob = float(pred.get(probability_key, 0.5))
            probabilities.append(prob)
        
        total = len(predictions)
        prob_dist = [count / total for count in label_counts.values()]
        
        entropy = self.calculate_normalized_entropy(prob_dist)
        
        avg_prob = sum(probabilities) / total
        confidence_variance = self.calculate_variance(probabilities)
        
        sources: List[Dict[str, Any]] = []
        
        if entropy > 0.3:
            sources.append({
                "source": UncertaintySource.AMBIGUITY.value,
                "contribution": entropy,
                "description": f"预测标签分布不一致 ({len(label_counts)}个不同标签)"
            })
        
        if 1.0 - avg_prob > 0.3:
            sources.append({
                "source": UncertaintySource.EVIDENCE_LACK.value,
                "contribution": 1.0 - avg_prob,
                "description": f"平均置信度较低 ({avg_prob:.2%})"
            })
        
        if confidence_variance > 0.05:
            sources.append({
                "source": UncertaintySource.CONFLICTING_INFO.value,
                "contribution": min(confidence_variance * 2, 1.0),
                "description": "置信度方差较大"
            })
        
        total_score = (
            entropy * 0.4 +
            (1.0 - avg_prob) * 0.3 +
            min(confidence_variance * 2, 1.0) * 0.3
        )
        total_score = min(total_score, 1.0)
        
        metrics = UncertaintyMetrics(
            total_score=total_score,
            sources=sources,
            entropy=entropy,
            confidence=avg_prob,
            variance=confidence_variance,
            disagreement=entropy
        )
        
        self._history.append(metrics)
        
        return metrics
    
    def get_history(self, limit: int = 10) -> List[UncertaintyMetrics]:
        """获取计算历史
        
        Args:
            limit: 返回数量限制
            
        Returns:
            List[UncertaintyMetrics]: 历史记录
        """
        return self._history[-limit:]
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息
        
        Returns:
            Dict: 统计信息
        """
        if not self._history:
            return {
                "total_calculations": 0,
                "average_uncertainty": 0.0,
                "high_uncertainty_count": 0,
                "low_uncertainty_count": 0
            }
        
        avg_uncertainty = sum(m.total_score for m in self._history) / len(self._history)
        high_count = sum(1 for m in self._history if m.is_high)
        low_count = sum(1 for m in self._history if m.is_low)
        
        return {
            "total_calculations": len(self._history),
            "average_uncertainty": round(avg_uncertainty, 4),
            "high_uncertainty_count": high_count,
            "low_uncertainty_count": low_count,
            "high_uncertainty_ratio": round(high_count / len(self._history), 4) if self._history else 0.0
        }
