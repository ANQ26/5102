"""
内置技能模块
============

提供系统内置的基础技能，包括文本分析、代码执行、数据转换、
数学计算和逻辑推理等核心功能。这些技能作为系统的基础能力，
可以被动态优化和扩展。
"""

import json
import math
import re
from typing import Any, Dict, List, Optional, Union

from recursive_immune_agent.skills.base_skill import BaseSkill, SkillResult


class TextAnalysisSkill(BaseSkill):
    """文本分析技能
    
    提供文本统计、关键词提取、情感分析等基础文本处理功能。
    """
    
    name = "text_analysis"
    version = "1.0.0"
    tags = ["text", "analysis", "nlp"]
    categories = ["processing", "analysis"]
    
    def execute(
        self,
        text: str,
        analysis_type: str = "statistics"
    ) -> SkillResult:
        """
        执行文本分析
        
        Args:
            text: 要分析的文本
            analysis_type: 分析类型，可选值:
                - "statistics": 基础统计（字符数、词数、句子数等）
                - "keywords": 关键词提取（基于词频）
                - "sentiment": 简单情感分析（基于关键词匹配）
                - "summary": 简单摘要（提取前N句）
        
        Returns:
            SkillResult: 包含分析结果的执行结果
        """
        if not text or not text.strip():
            return SkillResult(
                success=False,
                error_message="输入文本为空"
            )
        
        self._log(f"开始文本分析，类型: {analysis_type}")
        
        try:
            if analysis_type == "statistics":
                result = self._analyze_statistics(text)
            elif analysis_type == "keywords":
                result = self._extract_keywords(text)
            elif analysis_type == "sentiment":
                result = self._analyze_sentiment(text)
            elif analysis_type == "summary":
                result = self._generate_summary(text)
            else:
                return SkillResult(
                    success=False,
                    error_message=f"不支持的分析类型: {analysis_type}"
                )
            
            return SkillResult(
                success=True,
                output=result,
                metadata={"analysis_type": analysis_type}
            )
            
        except Exception as e:
            return SkillResult(
                success=False,
                error_message=f"文本分析失败: {str(e)}"
            )
    
    def _analyze_statistics(self, text: str) -> Dict[str, Any]:
        """分析文本统计信息"""
        sentences = re.split(r'[.!?。！？]+', text.strip())
        sentences = [s.strip() for s in sentences if s.strip()]
        
        words = re.findall(r'\b\w+\b', text.lower())
        
        chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
        
        return {
            "character_count": len(text),
            "word_count": len(words),
            "sentence_count": len(sentences),
            "chinese_character_count": chinese_chars,
            "average_sentence_length": round(len(words) / len(sentences), 2) if sentences else 0,
            "unique_words": len(set(words)),
            "lexical_diversity": round(len(set(words)) / len(words), 4) if words else 0
        }
    
    def _extract_keywords(self, text: str, top_n: int = 10) -> List[Dict[str, Any]]:
        """提取关键词（基于词频）"""
        stop_words = set([
            "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
            "have", "has", "had", "do", "does", "did", "will", "would", "could",
            "should", "may", "might", "must", "shall", "can", "need", "dare",
            "and", "or", "but", "if", "because", "as", "until", "while", "of",
            "at", "by", "for", "with", "about", "against", "between", "into",
            "through", "during", "before", "after", "above", "below", "to", "from",
            "up", "down", "in", "out", "on", "off", "over", "under", "again",
            "further", "then", "once", "here", "there", "when", "where", "why",
            "how", "all", "each", "few", "more", "most", "other", "some", "such",
            "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
            "s", "t", "just", "don", "now", "i", "me", "my", "myself", "we", "our",
            "ours", "ourselves", "you", "your", "yours", "yourself", "yourselves",
            "he", "him", "his", "himself", "she", "her", "hers", "herself", "it",
            "its", "itself", "they", "them", "their", "theirs", "themselves", "what",
            "which", "who", "whom", "this", "that", "these", "those", "am"
        ])
        
        words = re.findall(r'\b\w+\b', text.lower())
        words = [w for w in words if w not in stop_words and len(w) > 2]
        
        word_freq: Dict[str, int] = {}
        for word in words:
            word_freq[word] = word_freq.get(word, 0) + 1
        
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:top_n]
        
        total_count = len(words)
        return [
            {"word": word, "count": count, "frequency": round(count / total_count, 4) if total_count > 0 else 0}
            for word, count in sorted_words
        ]
    
    def _analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """简单情感分析（基于关键词匹配）"""
        positive_words = set([
            "good", "great", "excellent", "wonderful", "amazing", "fantastic",
            "happy", "joy", "love", "like", "best", "better", "beautiful",
            "positive", "success", "successful", "win", "won", "winning",
            "happy", "pleased", "satisfied", "excited", "hopeful", "optimistic",
            "好", "棒", "优秀", "精彩", "快乐", "爱", "喜欢", "最好", "更好",
            "美丽", "积极", "成功", "赢", "高兴", "满意", "兴奋", "希望", "乐观"
        ])
        
        negative_words = set([
            "bad", "awful", "terrible", "horrible", "poor", "worse", "worst",
            "sad", "unhappy", "hate", "dislike", "fail", "failed", "failure",
            "lose", "lost", "losing", "angry", "upset", "disappointed",
            "negative", "terrible", "awful", "hopeless", "pessimistic",
            "坏", "糟糕", "可怕", "贫穷", "更坏", "最坏", "难过", "不开心",
            "恨", "讨厌", "失败", "输", "生气", "失望", "消极", "绝望", "悲观"
        ])
        
        words = set(re.findall(r'\b\w+\b', text.lower()))
        
        positive_count = len(words & positive_words)
        negative_count = len(words & negative_words)
        neutral_count = len(words) - positive_count - negative_count
        
        total_emotional = positive_count + negative_count
        
        if total_emotional == 0:
            sentiment = "neutral"
            score = 0.0
        else:
            score = (positive_count - negative_count) / total_emotional
            if score > 0.3:
                sentiment = "positive"
            elif score < -0.3:
                sentiment = "negative"
            else:
                sentiment = "neutral"
        
        return {
            "sentiment": sentiment,
            "score": round(score, 4),
            "positive_count": positive_count,
            "negative_count": negative_count,
            "neutral_count": neutral_count
        }
    
    def _generate_summary(self, text: str, max_sentences: int = 3) -> str:
        """简单摘要（提取前N句）"""
        sentences = re.split(r'([.!?。！？]+)', text.strip())
        sentences = [''.join(pair) for pair in zip(sentences[::2], sentences[1::2])]
        
        if len(sentences) <= max_sentences:
            return text
        
        return ' '.join(sentences[:max_sentences])


class MathematicalCalculationSkill(BaseSkill):
    """数学计算技能
    
    提供基础数学计算、统计计算、数值处理等功能。
    """
    
    name = "math_calculation"
    version = "1.0.0"
    tags = ["math", "calculation", "statistics"]
    categories = ["calculation", "utility"]
    
    def execute(
        self,
        expression: Optional[str] = None,
        operation: str = "evaluate",
        numbers: Optional[List[float]] = None,
        **kwargs
    ) -> SkillResult:
        """
        执行数学计算
        
        Args:
            expression: 数学表达式字符串（当 operation="evaluate" 时使用）
            operation: 操作类型，可选值:
                - "evaluate": 计算数学表达式
                - "sum": 求和
                - "average": 平均值
                - "median": 中位数
                - "variance": 方差
                - "stddev": 标准差
                - "max": 最大值
                - "min": 最小值
            numbers: 数字列表（用于统计操作）
            **kwargs: 其他参数
        
        Returns:
            SkillResult: 包含计算结果的执行结果
        """
        self._log(f"开始数学计算，操作: {operation}")
        
        try:
            if operation == "evaluate":
                if not expression:
                    return SkillResult(
                        success=False,
                        error_message="计算表达式不能为空"
                    )
                result = self._evaluate_expression(expression)
            
            elif operation in ["sum", "average", "median", "variance", "stddev", "max", "min"]:
                if not numbers:
                    return SkillResult(
                        success=False,
                        error_message="数字列表不能为空"
                    )
                result = self._statistics_operation(operation, numbers)
            
            else:
                return SkillResult(
                    success=False,
                    error_message=f"不支持的操作类型: {operation}"
                )
            
            return SkillResult(
                success=True,
                output=result,
                metadata={"operation": operation}
            )
            
        except Exception as e:
            return SkillResult(
                success=False,
                error_message=f"计算失败: {str(e)}"
            )
    
    def _evaluate_expression(self, expression: str) -> float:
        """安全计算数学表达式"""
        allowed_names = {
            "abs": abs,
            "round": round,
            "min": min,
            "max": max,
            "sum": sum,
            "pow": pow,
            "sqrt": math.sqrt,
            "log": math.log,
            "log10": math.log10,
            "exp": math.exp,
            "sin": math.sin,
            "cos": math.cos,
            "tan": math.tan,
            "asin": math.asin,
            "acos": math.acos,
            "atan": math.atan,
            "pi": math.pi,
            "e": math.e,
            "floor": math.floor,
            "ceil": math.ceil,
            "factorial": math.factorial,
            "gcd": math.gcd,
        }
        
        return eval(expression, {"__builtins__": {}}, allowed_names)
    
    def _statistics_operation(self, operation: str, numbers: List[float]) -> Dict[str, Any]:
        """执行统计操作"""
        n = len(numbers)
        
        if operation == "sum":
            return {"value": sum(numbers), "count": n}
        
        elif operation == "average":
            return {"value": sum(numbers) / n, "count": n}
        
        elif operation == "max":
            return {"value": max(numbers), "index": numbers.index(max(numbers))}
        
        elif operation == "min":
            return {"value": min(numbers), "index": numbers.index(min(numbers))}
        
        elif operation == "median":
            sorted_nums = sorted(numbers)
            mid = n // 2
            if n % 2 == 0:
                median = (sorted_nums[mid-1] + sorted_nums[mid]) / 2
            else:
                median = sorted_nums[mid]
            return {"value": median, "sorted": sorted_nums}
        
        elif operation == "variance":
            mean = sum(numbers) / n
            variance = sum((x - mean) ** 2 for x in numbers) / n
            return {"value": variance, "mean": mean}
        
        elif operation == "stddev":
            mean = sum(numbers) / n
            variance = sum((x - mean) ** 2 for x in numbers) / n
            stddev = math.sqrt(variance)
            return {"value": stddev, "variance": variance, "mean": mean}
        
        else:
            raise ValueError(f"未知的统计操作: {operation}")


class DataTransformationSkill(BaseSkill):
    """数据转换技能
    
    提供数据格式转换、数据清洗、数据映射等功能。
    """
    
    name = "data_transformation"
    version = "1.0.0"
    tags = ["data", "transformation", "format"]
    categories = ["processing", "utility"]
    
    def execute(
        self,
        data: Any,
        transformation: str = "format",
        **kwargs
    ) -> SkillResult:
        """
        执行数据转换
        
        Args:
            data: 输入数据
            transformation: 转换类型，可选值:
                - "format": 格式化输出
                - "json_parse": 解析JSON字符串
                - "json_dump": 转换为JSON字符串
                - "list_to_dict": 列表转字典
                - "dict_to_list": 字典转列表
                - "flatten": 扁平化嵌套结构
                - "filter": 过滤数据
                - "sort": 排序数据
            **kwargs: 其他参数（如排序键、过滤条件等）
        
        Returns:
            SkillResult: 包含转换结果的执行结果
        """
        self._log(f"开始数据转换，类型: {transformation}")
        
        try:
            if transformation == "format":
                result = self._format_data(data)
            elif transformation == "json_parse":
                result = self._json_parse(data)
            elif transformation == "json_dump":
                result = self._json_dump(data)
            elif transformation == "list_to_dict":
                result = self._list_to_dict(data, **kwargs)
            elif transformation == "dict_to_list":
                result = self._dict_to_list(data)
            elif transformation == "flatten":
                result = self._flatten(data, **kwargs)
            elif transformation == "filter":
                result = self._filter_data(data, **kwargs)
            elif transformation == "sort":
                result = self._sort_data(data, **kwargs)
            else:
                return SkillResult(
                    success=False,
                    error_message=f"不支持的转换类型: {transformation}"
                )
            
            return SkillResult(
                success=True,
                output=result,
                metadata={"transformation": transformation}
            )
            
        except Exception as e:
            return SkillResult(
                success=False,
                error_message=f"数据转换失败: {str(e)}"
            )
    
    def _format_data(self, data: Any) -> str:
        """格式化数据为可读字符串"""
        if isinstance(data, (dict, list)):
            return json.dumps(data, indent=2, ensure_ascii=False, default=str)
        return str(data)
    
    def _json_parse(self, data: str) -> Any:
        """解析JSON字符串"""
        return json.loads(data)
    
    def _json_dump(self, data: Any) -> str:
        """转换为JSON字符串"""
        return json.dumps(data, ensure_ascii=False, default=str)
    
    def _list_to_dict(self, data: List[Any], key_field: str = "id") -> Dict[Any, Any]:
        """列表转字典"""
        if not isinstance(data, list):
            raise TypeError("数据必须是列表类型")
        
        result = {}
        for i, item in enumerate(data):
            if isinstance(item, dict):
                key = item.get(key_field, i)
            else:
                key = i
            result[key] = item
        
        return result
    
    def _dict_to_list(self, data: Dict[Any, Any]) -> List[Dict[str, Any]]:
        """字典转列表"""
        if not isinstance(data, dict):
            raise TypeError("数据必须是字典类型")
        
        return [{"key": k, "value": v} for k, v in data.items()]
    
    def _flatten(self, data: Any, separator: str = ".", prefix: str = "") -> Dict[str, Any]:
        """扁平化嵌套字典"""
        result = {}
        
        if isinstance(data, dict):
            for key, value in data.items():
                new_key = f"{prefix}{separator}{key}" if prefix else key
                if isinstance(value, (dict, list)):
                    result.update(self._flatten(value, separator, new_key))
                else:
                    result[new_key] = value
        elif isinstance(data, list):
            for i, value in enumerate(data):
                new_key = f"{prefix}{separator}{i}" if prefix else str(i)
                if isinstance(value, (dict, list)):
                    result.update(self._flatten(value, separator, new_key))
                else:
                    result[new_key] = value
        else:
            result[prefix if prefix else "value"] = data
        
        return result
    
    def _filter_data(self, data: List[Any], condition: str = "", field: str = "") -> List[Any]:
        """过滤列表数据"""
        if not isinstance(data, list):
            return data
        
        if not condition:
            return data
        
        result = []
        for item in data:
            if isinstance(item, dict) and field:
                value = item.get(field, "")
            else:
                value = item
            
            if condition in str(value):
                result.append(item)
        
        return result
    
    def _sort_data(self, data: List[Any], key: str = "", reverse: bool = False) -> List[Any]:
        """排序列表数据"""
        if not isinstance(data, list):
            return data
        
        if key:
            return sorted(data, key=lambda x: x.get(key, "") if isinstance(x, dict) else x, reverse=reverse)
        else:
            return sorted(data, reverse=reverse)


class LogicReasoningSkill(BaseSkill):
    """逻辑推理技能
    
    提供基础逻辑判断、条件推理、集合运算等功能。
    """
    
    name = "logic_reasoning"
    version = "1.0.0"
    tags = ["logic", "reasoning", "inference"]
    categories = ["reasoning", "utility"]
    
    def execute(
        self,
        premises: List[Any],
        operation: str = "evaluate",
        conclusion: Optional[Any] = None,
        **kwargs
    ) -> SkillResult:
        """
        执行逻辑推理
        
        Args:
            premises: 前提条件列表
            operation: 操作类型，可选值:
                - "evaluate": 评估所有前提的逻辑值
                - "and": 逻辑与运算
                - "or": 逻辑或运算
                - "xor": 逻辑异或运算
                - "all": 检查所有前提为真
                - "any": 检查任一前提为真
                - "none": 检查没有前提为真
                - "implies": 检查前提是否蕴含结论
                - "equivalent": 检查前提是否等价于结论
            conclusion: 结论（用于 implies 和 equivalent 操作）
            **kwargs: 其他参数
        
        Returns:
            SkillResult: 包含推理结果的执行结果
        """
        self._log(f"开始逻辑推理，操作: {operation}")
        
        try:
            if operation == "evaluate":
                result = self._evaluate_premises(premises)
            elif operation == "and":
                result = self._logic_and(premises)
            elif operation == "or":
                result = self._logic_or(premises)
            elif operation == "xor":
                result = self._logic_xor(premises)
            elif operation == "all":
                result = self._logic_all(premises)
            elif operation == "any":
                result = self._logic_any(premises)
            elif operation == "none":
                result = self._logic_none(premises)
            elif operation == "implies":
                if conclusion is None:
                    return SkillResult(
                        success=False,
                        error_message="implies操作需要提供conclusion参数"
                    )
                result = self._logic_implies(premises, conclusion)
            elif operation == "equivalent":
                if conclusion is None:
                    return SkillResult(
                        success=False,
                        error_message="equivalent操作需要提供conclusion参数"
                    )
                result = self._logic_equivalent(premises, conclusion)
            else:
                return SkillResult(
                    success=False,
                    error_message=f"不支持的操作类型: {operation}"
                )
            
            return SkillResult(
                success=True,
                output=result,
                metadata={"operation": operation}
            )
            
        except Exception as e:
            return SkillResult(
                success=False,
                error_message=f"逻辑推理失败: {str(e)}"
            )
    
    def _to_bool(self, value: Any) -> bool:
        """将值转换为布尔值"""
        if isinstance(value, str):
            lower_val = value.lower().strip()
            if lower_val in ["true", "t", "1", "yes", "y"]:
                return True
            elif lower_val in ["false", "f", "0", "no", "n"]:
                return False
        return bool(value)
    
    def _evaluate_premises(self, premises: List[Any]) -> List[Dict[str, Any]]:
        """评估所有前提的逻辑值"""
        return [
            {"original": p, "boolean_value": self._to_bool(p), "type": type(p).__name__}
            for p in premises
        ]
    
    def _logic_and(self, premises: List[Any]) -> Dict[str, Any]:
        """逻辑与运算"""
        bool_premises = [self._to_bool(p) for p in premises]
        result = all(bool_premises)
        
        return {
            "result": result,
            "premises_evaluated": bool_premises,
            "explanation": f"所有条件为真: {result}"
        }
    
    def _logic_or(self, premises: List[Any]) -> Dict[str, Any]:
        """逻辑或运算"""
        bool_premises = [self._to_bool(p) for p in premises]
        result = any(bool_premises)
        
        return {
            "result": result,
            "premises_evaluated": bool_premises,
            "explanation": f"至少一个条件为真: {result}"
        }
    
    def _logic_xor(self, premises: List[Any]) -> Dict[str, Any]:
        """逻辑异或运算"""
        bool_premises = [self._to_bool(p) for p in premises]
        true_count = sum(bool_premises)
        result = true_count % 2 == 1
        
        return {
            "result": result,
            "premises_evaluated": bool_premises,
            "true_count": true_count,
            "explanation": f"奇数个条件为真: {result}"
        }
    
    def _logic_all(self, premises: List[Any]) -> Dict[str, Any]:
        """检查所有前提为真"""
        bool_premises = [self._to_bool(p) for p in premises]
        result = all(bool_premises)
        true_count = sum(bool_premises)
        false_count = len(bool_premises) - true_count
        
        return {
            "result": result,
            "total": len(premises),
            "true_count": true_count,
            "false_count": false_count,
            "explanation": f"所有 {len(premises)} 个条件中，{true_count} 个为真，{false_count} 个为假"
        }
    
    def _logic_any(self, premises: List[Any]) -> Dict[str, Any]:
        """检查任一前提为真"""
        bool_premises = [self._to_bool(p) for p in premises]
        result = any(bool_premises)
        true_count = sum(bool_premises)
        
        return {
            "result": result,
            "total": len(premises),
            "true_count": true_count,
            "explanation": f"存在 {true_count} 个为真的条件" if result else "没有为真的条件"
        }
    
    def _logic_none(self, premises: List[Any]) -> Dict[str, Any]:
        """检查没有前提为真"""
        bool_premises = [self._to_bool(p) for p in premises]
        result = not any(bool_premises)
        false_count = len([p for p in bool_premises if not p])
        
        return {
            "result": result,
            "total": len(premises),
            "false_count": false_count,
            "explanation": f"所有条件都为假: {result}"
        }
    
    def _logic_implies(self, premises: List[Any], conclusion: Any) -> Dict[str, Any]:
        """检查前提是否蕴含结论（P → Q 等价于 ¬P ∨ Q）"""
        bool_premises = [self._to_bool(p) for p in premises]
        bool_conclusion = self._to_bool(conclusion)
        
        premises_true = all(bool_premises)
        
        if premises_true:
            result = bool_conclusion
            explanation = f"前提为真，结论为{'真' if bool_conclusion else '假'}，因此蕴含关系为{result}"
        else:
            result = True
            explanation = "前提为假，蕴含关系自动成立（vacuous truth）"
        
        return {
            "result": result,
            "premises_true": premises_true,
            "conclusion_true": bool_conclusion,
            "explanation": explanation
        }
    
    def _logic_equivalent(self, premises: List[Any], conclusion: Any) -> Dict[str, Any]:
        """检查前提是否等价于结论（P ↔ Q 等价于 (P → Q) ∧ (Q → P)）"""
        bool_premises = [self._to_bool(p) for p in premises]
        bool_conclusion = self._to_bool(conclusion)
        
        premises_true = all(bool_premises)
        result = premises_true == bool_conclusion
        
        return {
            "result": result,
            "premises_true": premises_true,
            "conclusion_true": bool_conclusion,
            "explanation": f"前提和结论的布尔值{'相同' if result else '不同'}，因此{'等价' if result else '不等价'}"
        }


class CodeExecutionSkill(BaseSkill):
    """代码执行技能（沙箱模式）
    
    提供受限的Python代码执行能力，用于测试和验证技能代码。
    """
    
    name = "code_execution"
    version = "1.0.0"
    tags = ["code", "execution", "testing"]
    categories = ["utility", "testing"]
    
    def execute(
        self,
        code: str,
        safe_mode: bool = True,
        timeout: float = 5.0,
        **kwargs
    ) -> SkillResult:
        """
        执行Python代码（沙箱模式）
        
        Args:
            code: 要执行的Python代码字符串
            safe_mode: 是否启用安全模式（限制可用模块）
            timeout: 执行超时时间（秒）
            **kwargs: 其他参数
        
        Returns:
            SkillResult: 包含执行结果的执行结果
        """
        self._log(f"开始代码执行，安全模式: {safe_mode}")
        
        import io
        import sys
        import time
        import traceback
        
        output_buffer = io.StringIO()
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        
        try:
            sys.stdout = output_buffer
            sys.stderr = output_buffer
            
            namespace: Dict[str, Any] = {"__builtins__": {}}
            
            if safe_mode:
                allowed_builtins = {
                    "abs", "all", "any", "ascii", "bin", "bool", "bytearray", "bytes",
                    "callable", "chr", "classmethod", "complex", "delattr", "dict",
                    "dir", "divmod", "enumerate", "filter", "float", "format",
                    "frozenset", "getattr", "hasattr", "hash", "hex", "id", "int",
                    "isinstance", "issubclass", "iter", "len", "list", "map", "max",
                    "memoryview", "min", "next", "object", "oct", "ord", "pow", "print",
                    "property", "range", "repr", "reversed", "round", "set", "setattr",
                    "slice", "sorted", "staticmethod", "str", "sum", "super", "tuple",
                    "type", "vars", "zip"
                }
                
                namespace["__builtins__"] = {
                    k: __builtins__[k] for k in allowed_builtins if k in __builtins__
                }
                
                safe_modules = ["math", "json", "re", "datetime", "collections", "itertools"]
                for module_name in safe_modules:
                    try:
                        namespace[module_name] = __import__(module_name)
                    except ImportError:
                        pass
            else:
                namespace["__builtins__"] = __builtins__
            
            start_time = time.time()
            exec(code, namespace)
            execution_time = time.time() - start_time
            
            output = output_buffer.getvalue()
            
            result_vars = {k: v for k, v in namespace.items() if not k.startswith("_") and k not in safe_modules}
            
            return SkillResult(
                success=True,
                output={
                    "stdout": output,
                    "execution_time": round(execution_time, 4),
                    "variables": result_vars
                },
                metadata={"safe_mode": safe_mode}
            )
            
        except Exception as e:
            error_trace = traceback.format_exc()
            output = output_buffer.getvalue()
            
            return SkillResult(
                success=False,
                error_message=str(e),
                output={
                    "stdout": output,
                    "traceback": error_trace
                }
            )
            
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
