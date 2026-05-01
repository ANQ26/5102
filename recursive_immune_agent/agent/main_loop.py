"""
主循环模块
==========

系统的主事件循环，负责持续运行进化周期，监控系统状态，
并在检测到问题时触发改进机制。
"""

import logging
import signal
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from recursive_immune_agent.config import Config
from recursive_immune_agent.agent.recursive_agent import RecursiveAgent, EvolutionCycle, AgentState

logger = logging.getLogger(__name__)


class LoopStatus(Enum):
    """循环状态枚举"""
    
    STOPPED = "stopped"
    RUNNING = "running"
    PAUSED = "paused"
    ERROR = "error"


@dataclass
class LoopMetrics:
    """循环运行指标"""
    
    total_cycles: int = 0
    successful_cycles: int = 0
    failed_cycles: int = 0
    total_runtime: float = 0.0
    average_cycle_time: float = 0.0
    last_cycle_time: Optional[float] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "total_cycles": self.total_cycles,
            "successful_cycles": self.successful_cycles,
            "failed_cycles": self.failed_cycles,
            "total_runtime_seconds": self.total_runtime,
            "average_cycle_time_seconds": self.average_cycle_time,
            "last_cycle_time_seconds": self.last_cycle_time,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "success_rate": self.successful_cycles / self.total_cycles if self.total_cycles > 0 else 0.0
        }


class MainLoop:
    """主循环
    
    系统的主事件循环，持续运行进化周期。
    
    特性：
    - 可配置的周期间隔
    - 优雅的启动和停止
    - 错误恢复机制
    - 运行时统计和监控
    - 信号处理支持
    """
    
    def __init__(
        self,
        agent: RecursiveAgent,
        config: Optional[Config] = None
    ):
        self.agent = agent
        self.config = config or agent.config
        
        self._status = LoopStatus.STOPPED
        self._metrics = LoopMetrics()
        self._cycle_history: List[EvolutionCycle] = []
        
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        
        self._callbacks: Dict[str, List[Callable]] = {
            "on_loop_start": [],
            "on_loop_stop": [],
            "on_cycle_complete": [],
            "on_cycle_error": [],
            "on_status_change": []
        }
        
        self._setup_signal_handlers()
        
        logger.info("主循环初始化完成")
    
    def _setup_signal_handlers(self):
        """设置信号处理器"""
        try:
            def handle_signal(signum, frame):
                logger.info(f"收到信号 {signum}，准备停止循环")
                self.stop()
            
            signal.signal(signal.SIGINT, handle_signal)
            signal.signal(signal.SIGTERM, handle_signal)
        except Exception as e:
            logger.warning(f"设置信号处理器失败: {e}")
    
    @property
    def status(self) -> LoopStatus:
        """获取当前状态"""
        return self._status
    
    @property
    def metrics(self) -> LoopMetrics:
        """获取运行指标"""
        return self._metrics
    
    def register_callback(self, event: str, callback: Callable):
        """注册回调函数
        
        Args:
            event: 事件名称
            callback: 回调函数
        """
        if event in self._callbacks:
            self._callbacks[event].append(callback)
    
    def _trigger_callback(self, event: str, *args, **kwargs):
        """触发回调函数"""
        if event in self._callbacks:
            for callback in self._callbacks[event]:
                try:
                    callback(*args, **kwargs)
                except Exception as e:
                    logger.error(f"回调函数执行失败: {e}")
    
    def _set_status(self, new_status: LoopStatus):
        """设置新状态"""
        old_status = self._status
        self._status = new_status
        logger.info(f"循环状态变更: {old_status.value} -> {new_status.value}")
        self._trigger_callback("on_status_change", old_status, new_status)
    
    def start(
        self,
        cycles: int = -1,
        cycle_delay: Optional[float] = None,
        target_skill: Optional[str] = None,
        auto_apply: bool = True,
        block: bool = True
    ):
        """启动主循环
        
        Args:
            cycles: 运行周期数（-1表示无限循环）
            cycle_delay: 周期间隔（秒）
            target_skill: 目标技能名称
            auto_apply: 是否自动应用重构
            block: 是否阻塞当前线程
        """
        if self._status == LoopStatus.RUNNING:
            logger.warning("循环已经在运行中")
            return
        
        self._stop_event.clear()
        self._pause_event.set()
        
        self._metrics.start_time = datetime.now()
        self._set_status(LoopStatus.RUNNING)
        self._trigger_callback("on_loop_start")
        
        if block:
            self._run_loop(
                cycles=cycles,
                cycle_delay=cycle_delay,
                target_skill=target_skill,
                auto_apply=auto_apply
            )
        else:
            self._thread = threading.Thread(
                target=self._run_loop,
                kwargs={
                    "cycles": cycles,
                    "cycle_delay": cycle_delay,
                    "target_skill": target_skill,
                    "auto_apply": auto_apply
                },
                daemon=True
            )
            self._thread.start()
    
    def _run_loop(
        self,
        cycles: int,
        cycle_delay: Optional[float],
        target_skill: Optional[str],
        auto_apply: bool
    ):
        """运行循环体"""
        delay = cycle_delay if cycle_delay is not None else self.config.agent.cycle_delay
        cycles_run = 0
        
        try:
            while not self._stop_event.is_set():
                if cycles > 0 and cycles_run >= cycles:
                    logger.info(f"已完成指定的 {cycles} 个周期")
                    break
                
                self._pause_event.wait()
                
                if self._stop_event.is_set():
                    break
                
                cycle_start_time = time.time()
                
                try:
                    logger.info(f"=== 开始进化周期 {cycles_run + 1} ===")
                    
                    cycle = self.agent.run_evolution_cycle(
                        target_skill=target_skill,
                        auto_apply=auto_apply
                    )
                    
                    self._cycle_history.append(cycle)
                    self._metrics.total_cycles += 1
                    
                    if cycle.success:
                        self._metrics.successful_cycles += 1
                        logger.info(f"周期成功完成，改进率: {cycle.improvement_rate:.2%}")
                    else:
                        self._metrics.failed_cycles += 1
                        logger.warning(f"周期失败: {cycle.error_message}")
                    
                    self._trigger_callback("on_cycle_complete", cycle)
                    
                except Exception as e:
                    logger.error(f"周期执行异常: {e}")
                    self._metrics.failed_cycles += 1
                    self._trigger_callback("on_cycle_error", e)
                
                cycle_end_time = time.time()
                cycle_runtime = cycle_end_time - cycle_start_time
                self._metrics.last_cycle_time = cycle_runtime
                
                if self._metrics.total_cycles > 0:
                    total_runtime = time.time() - (self._metrics.start_time.timestamp() if self._metrics.start_time else 0)
                    self._metrics.total_runtime = total_runtime
                    self._metrics.average_cycle_time = total_runtime / self._metrics.total_cycles
                
                cycles_run += 1
                
                if not self._stop_event.is_set() and (cycles < 0 or cycles_run < cycles):
                    logger.info(f"等待 {delay} 秒后开始下一个周期...")
                    time.sleep(delay)
        
        except Exception as e:
            logger.error(f"主循环异常: {e}")
            self._set_status(LoopStatus.ERROR)
        
        finally:
            self._metrics.end_time = datetime.now()
            self._set_status(LoopStatus.STOPPED)
            self._trigger_callback("on_loop_stop")
            logger.info("主循环已停止")
    
    def pause(self):
        """暂停循环"""
        if self._status != LoopStatus.RUNNING:
            logger.warning("循环未在运行，无法暂停")
            return
        
        self._pause_event.clear()
        self._set_status(LoopStatus.PAUSED)
        logger.info("循环已暂停")
    
    def resume(self):
        """恢复循环"""
        if self._status != LoopStatus.PAUSED:
            logger.warning("循环未被暂停，无法恢复")
            return
        
        self._pause_event.set()
        self._set_status(LoopStatus.RUNNING)
        logger.info("循环已恢复")
    
    def stop(self, wait: bool = True, timeout: float = 10.0):
        """停止循环
        
        Args:
            wait: 是否等待循环完成
            timeout: 等待超时时间
        """
        if self._status in [LoopStatus.STOPPED, LoopStatus.ERROR]:
            logger.warning("循环已经停止")
            return
        
        logger.info("正在停止主循环...")
        self._stop_event.set()
        self._pause_event.set()
        
        if wait and self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                logger.warning("循环线程未在超时时间内停止")
        
        self._set_status(LoopStatus.STOPPED)
        logger.info("主循环已停止")
    
    def run_single_cycle(
        self,
        target_skill: Optional[str] = None,
        auto_apply: bool = True
    ) -> Optional[EvolutionCycle]:
        """运行单个周期
        
        Args:
            target_skill: 目标技能名称
            auto_apply: 是否自动应用重构
            
        Returns:
            Optional[EvolutionCycle]: 周期记录
        """
        if self._status == LoopStatus.RUNNING:
            logger.warning("循环已经在运行中，请先停止循环")
            return None
        
        try:
            cycle = self.agent.run_evolution_cycle(
                target_skill=target_skill,
                auto_apply=auto_apply
            )
            self._cycle_history.append(cycle)
            return cycle
            
        except Exception as e:
            logger.error(f"运行周期失败: {e}")
            return None
    
    def get_status_report(self) -> Dict[str, Any]:
        """获取状态报告
        
        Returns:
            Dict: 状态报告
        """
        return {
            "loop_status": self._status.value,
            "metrics": self._metrics.to_dict(),
            "agent_state": self.agent.state.value,
            "cycle_count": len(self._cycle_history),
            "recent_cycles": [c.to_dict() for c in self._cycle_history[-5:]],
            "timestamp": datetime.now().isoformat()
        }
    
    def wait_for_completion(self, timeout: Optional[float] = None):
        """等待循环完成
        
        Args:
            timeout: 超时时间（秒）
        """
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)
    
    def is_running(self) -> bool:
        """检查循环是否在运行
        
        Returns:
            bool: 是否在运行
        """
        return self._status == LoopStatus.RUNNING
    
    def is_paused(self) -> bool:
        """检查循环是否已暂停
        
        Returns:
            bool: 是否已暂停
        """
        return self._status == LoopStatus.PAUSED
