"""
大语言模型引擎模块
==================

作为系统的核心推理引擎，提供与各种LLM API的交互能力，
支持文本生成、代码分析、逻辑推理等核心功能。
"""

import time
import json
import logging
from abc import ABC, abstractmethod
from typing import Optional, List, Dict, Any, Iterator, Callable
from dataclasses import dataclass, field

from recursive_immune_agent.config import LLMConfig

logger = logging.getLogger(__name__)


@dataclass
class Message:
    """对话消息"""
    
    role: str
    content: str
    name: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        result = {"role": self.role, "content": self.content}
        if self.name:
            result["name"] = self.name
        return result


@dataclass
class LLMResponse:
    """LLM响应封装"""
    
    content: str
    model: str
    tokens_used: int = 0
    finish_reason: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def is_complete(self) -> bool:
        """检查是否完成"""
        return self.finish_reason == "stop" or self.finish_reason is None
    
    @property
    def is_too_long(self) -> bool:
        """检查是否因为长度限制而截断"""
        return self.finish_reason == "length"
    
    def parse_json(self) -> Optional[Dict[str, Any]]:
        """尝试解析JSON内容"""
        try:
            content = self.content.strip()
            if content.startswith("```json"):
                content = content[7:]
            if content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]
            return json.loads(content.strip())
        except (json.JSONDecodeError, TypeError):
            return None
    
    def extract_code(self, language: str = "python") -> Optional[str]:
        """从响应中提取代码块"""
        import re
        pattern = rf"```(?:{language})?\s*\n(.*?)```"
        match = re.search(pattern, self.content, re.DOTALL)
        if match:
            return match.group(1).strip()
        return self.content.strip()


class BaseLLMProvider(ABC):
    """LLM提供商基类"""
    
    def __init__(self, config: LLMConfig):
        self.config = config
        self._total_tokens = 0
    
    @abstractmethod
    def generate(
        self,
        messages: List[Message],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> LLMResponse:
        """生成响应"""
        pass
    
    @abstractmethod
    def generate_stream(
        self,
        messages: List[Message],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> Iterator[str]:
        """流式生成响应"""
        pass
    
    def _retry_wrapper(self, func: Callable, *args, **kwargs) -> Any:
        """重试包装器"""
        last_exception = None
        for attempt in range(self.config.retry_times):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                last_exception = e
                logger.warning(f"LLM调用失败 (尝试 {attempt + 1}/{self.config.retry_times}): {e}")
                if attempt < self.config.retry_times - 1:
                    time.sleep(self.config.retry_delay * (attempt + 1))
        
        raise last_exception or Exception("LLM调用失败")
    
    @property
    def total_tokens(self) -> int:
        """获取总token使用量"""
        return self._total_tokens
    
    def reset_tokens(self):
        """重置token计数"""
        self._total_tokens = 0


class OpenAIProvider(BaseLLMProvider):
    """OpenAI API提供商"""
    
    def __init__(self, config: LLMConfig):
        super().__init__(config)
        self._client = None
        self._setup_client()
    
    def _setup_client(self):
        """设置OpenAI客户端"""
        try:
            from openai import OpenAI
            
            client_kwargs = {}
            if self.config.api_key:
                client_kwargs["api_key"] = self.config.api_key
            if self.config.api_base:
                client_kwargs["base_url"] = self.config.api_base
            
            self._client = OpenAI(**client_kwargs)
            logger.info(f"OpenAI客户端初始化成功，模型: {self.config.model_name}")
        except ImportError:
            raise ImportError(
                "OpenAI库未安装。请运行: pip install openai"
            )
    
    def generate(
        self,
        messages: List[Message],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> LLMResponse:
        """生成响应"""
        temp = temperature if temperature is not None else self.config.temperature
        max_tok = max_tokens if max_tokens is not None else self.config.max_tokens
        
        def _call():
            response = self._client.chat.completions.create(
                model=self.config.model_name,
                messages=[msg.to_dict() for msg in messages],
                temperature=temp,
                max_tokens=max_tok,
                timeout=self.config.timeout,
                **kwargs
            )
            
            tokens_used = response.usage.total_tokens if response.usage else 0
            self._total_tokens += tokens_used
            
            return LLMResponse(
                content=response.choices[0].message.content,
                model=response.model,
                tokens_used=tokens_used,
                finish_reason=response.choices[0].finish_reason,
                metadata={"created": response.created}
            )
        
        return self._retry_wrapper(_call)
    
    def generate_stream(
        self,
        messages: List[Message],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> Iterator[str]:
        """流式生成响应"""
        temp = temperature if temperature is not None else self.config.temperature
        max_tok = max_tokens if max_tokens is not None else self.config.max_tokens
        
        def _call():
            return self._client.chat.completions.create(
                model=self.config.model_name,
                messages=[msg.to_dict() for msg in messages],
                temperature=temp,
                max_tokens=max_tok,
                timeout=self.config.timeout,
                stream=True,
                **kwargs
            )
        
        stream = self._retry_wrapper(_call)
        
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


class LLMEngine:
    """大语言模型引擎 - 系统核心"""
    
    def __init__(self, config: LLMConfig):
        self.config = config
        self._provider = self._create_provider()
        self._conversation_history: List[Message] = []
    
    def _create_provider(self) -> BaseLLMProvider:
        """创建LLM提供商"""
        return OpenAIProvider(self.config)
    
    def clear_history(self):
        """清除对话历史"""
        self._conversation_history = []
    
    def add_message(self, role: str, content: str, name: Optional[str] = None):
        """添加消息到历史"""
        self._conversation_history.append(Message(role=role, content=content, name=name))
    
    def chat(
        self,
        user_message: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        use_history: bool = True,
        **kwargs
    ) -> LLMResponse:
        """执行对话"""
        messages: List[Message] = []
        
        if system_prompt:
            messages.append(Message(role="system", content=system_prompt))
        
        if use_history:
            messages.extend(self._conversation_history)
        
        messages.append(Message(role="user", content=user_message))
        
        response = self._provider.generate(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
        
        if use_history:
            self._conversation_history.append(Message(role="user", content=user_message))
            self._conversation_history.append(Message(role="assistant", content=response.content))
        
        return response
    
    def chat_stream(
        self,
        user_message: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        use_history: bool = True,
        **kwargs
    ) -> Iterator[str]:
        """流式对话"""
        messages: List[Message] = []
        
        if system_prompt:
            messages.append(Message(role="system", content=system_prompt))
        
        if use_history:
            messages.extend(self._conversation_history)
        
        messages.append(Message(role="user", content=user_message))
        
        full_content = ""
        for chunk in self._provider.generate_stream(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        ):
            full_content += chunk
            yield chunk
        
        if use_history:
            self._conversation_history.append(Message(role="user", content=user_message))
            self._conversation_history.append(Message(role="assistant", content=full_content))
    
    def analyze_code(
        self,
        code: str,
        analysis_type: str = "general",
        **kwargs
    ) -> LLMResponse:
        """分析代码"""
        system_prompts = {
            "general": "你是一位资深的代码分析师。请仔细分析以下代码，指出其功能、潜在问题和改进建议。",
            "security": "你是一位安全专家。请分析以下代码的安全漏洞，包括但不限于：注入风险、权限问题、敏感信息泄露等。",
            "performance": "你是一位性能优化专家。请分析以下代码的性能瓶颈，提出优化建议。",
            "logic": "你是一位逻辑学家。请分析以下代码的逻辑正确性，找出可能的逻辑错误和边界情况处理问题。"
        }
        
        system_prompt = system_prompts.get(analysis_type, system_prompts["general"])
        
        user_message = f"""请分析以下Python代码：

```python
{code}
```

请按以下格式输出你的分析：
1. 代码功能概述
2. 主要优点
3. 潜在问题
4. 改进建议"""
        
        return self.chat(
            user_message=user_message,
            system_prompt=system_prompt,
            use_history=False,
            **kwargs
        )
    
    def generate_code(
        self,
        requirements: str,
        context: Optional[str] = None,
        **kwargs
    ) -> LLMResponse:
        """生成代码"""
        system_prompt = """你是一位资深的Python开发专家。请根据需求生成高质量的Python代码。
要求：
1. 代码必须可执行、可测试
2. 遵循PEP 8规范
3. 包含必要的类型注解
4. 考虑边界情况和错误处理
5. 如果需要导入模块，只能使用标准库或已明确允许的第三方库"""
        
        user_parts = [f"请根据以下需求生成Python代码：\n\n{requirements}"]
        
        if context:
            user_parts.append(f"\n\n上下文信息：\n{context}")
        
        user_parts.append("\n\n请直接输出代码，不需要解释。代码应该用```python和```包裹。")
        
        return self.chat(
            user_message="".join(user_parts),
            system_prompt=system_prompt,
            use_history=False,
            **kwargs
        )
    
    def improve_code(
        self,
        original_code: str,
        issues: List[str],
        **kwargs
    ) -> LLMResponse:
        """改进代码"""
        system_prompt = """你是一位代码重构专家。请根据列出的问题改进现有代码。
要求：
1. 保持代码的核心功能不变
2. 解决所有列出的问题
3. 提高代码的可读性、性能和安全性
4. 不要引入新的依赖"""
        
        issues_text = "\n".join([f"- {i+1}. {issue}" for i, issue in enumerate(issues)])
        
        user_message = f"""请改进以下Python代码，解决列出的问题：

原始代码：
```python
{original_code}
```

需要解决的问题：
{issues_text}

请输出改进后的完整代码，用```python和```包裹。"""
        
        return self.chat(
            user_message=user_message,
            system_prompt=system_prompt,
            use_history=False,
            **kwargs
        )
    
    def explain_concept(
        self,
        concept: str,
        depth: int = 2,
        **kwargs
    ) -> LLMResponse:
        """解释概念"""
        system_prompt = f"""你是一位教育专家。请解释以下概念，解释深度为{depth}（1=简单，3=详细）。"""
        
        depth_descriptions = {
            1: "用简单易懂的语言，适合初学者",
            2: "适度详细，包含基本原理",
            3: "详细解释，包含技术细节和实际应用"
        }
        
        depth_desc = depth_descriptions.get(depth, depth_descriptions[2])
        
        user_message = f"""请解释以下概念：{concept}

要求：
- {depth_desc}
- 使用例子帮助理解
- 结构清晰，逻辑分明"""
        
        return self.chat(
            user_message=user_message,
            system_prompt=system_prompt,
            use_history=False,
            **kwargs
        )
    
    @property
    def total_tokens(self) -> int:
        """获取总token使用量"""
        return self._provider.total_tokens
    
    def reset_tokens(self):
        """重置token计数"""
        self._provider.reset_tokens()
