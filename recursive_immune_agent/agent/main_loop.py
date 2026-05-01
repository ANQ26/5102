"""
异步主循环模块
==============

基于 asyncio 的高性能异步事件循环，实现：
- 事件驱动的周期调度
- 背压机制和自适应调节
- 异步指标计算队列
- 低延迟即时响应
"""

import asyncio
import logging
import signal
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple
from collections import deque

from recursive_immune_agent.config import Config
from recursive_immune_agent.agent.recursive_agent import RecursiveAgent, EvolutionCycle, AgentState

logger = logging.getLogger(__name__)


class LoopStatus(Enum):
    """循环状态枚举"""
    
    STOPPED = "stopped"
    RUNNING = "running"
    PAUSED = "paused"
    ERROR = "error"
    COOLING_DOWN = "cooling_down"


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
    
    recent_cycle_times: deque = field(default_factory=lambda: deque(maxlen=100))
    recent_successes: deque = field(default_factory=lambda: deque(maxlen=50))
    
    def record_cycle(self, success: bool, duration: float):
        """记录周期数据
        
        Args:
            success: 是否成功
            duration: 持续时间（秒）
        """
        self.total_cycles += 1
        if success:
            self.successful_cycles += 1
        else:
            self.failed_cycles += 1
        
        self.last_cycle_time = duration
        self.recent_cycle_times.append(duration)
        self.recent_successes.append(1 if success else 0)
        
        if self.total_cycles > 0 and self.start_time:
            self.total_runtime = (datetime.now() - self.start_time).total_seconds()
            self.average_cycle_time = self.total_runtime / self.total_cycles
    
    def get_recent_stats(self, window: int = 10) -> Dict[str, Any]:
        """获取最近的统计数据
        
        Args:
            window: 窗口大小
            
        Returns:
            Dict: 统计数据
        """
        recent_times = list(self.recent_cycle_times)[-window:]
        recent_success = list(self.recent_successes)[-window:]
        
        if not recent_times:
            return {
                "avg_time": 0.0,
                "max_time": 0.0,
                "min_time": 0.0,
                "success_rate": 1.0,
                "window_size": 0
            }
        
        return {
            "avg_time": sum(recent_times) / len(recent_times),
            "max_time": max(recent_times),
            "min_time": min(recent_times),
            "success_rate": sum(recent_success) / len(recent_success),
            "window_size": len(recent_times)
        }
    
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
            "success_rate": self.successful_cycles / self.total_cycles if self.total_cycles > 0 else 0.0,
            "recent_stats": self.get_recent_stats()
        }


@dataclass
class BackPressureConfig:
    """背压配置"""
    
    base_interval: float = 5.0
    min_interval: float = 1.0
    max_interval: float = 60.0
    
    error_threshold: float = 0.3
    success_threshold: float = 0.9
    
    slowdown_factor: float = 2.0
    speedup_factor: float = 0.7
    
    max_consecutive_errors: int = 5
    window_size: int = 10
    
    queue_high_watermark: int = 100
    queue_low_watermark: int = 20


@dataclass
class BackPressureState:
    """背压状态"""
    
    current_interval: float = 5.0
    consecutive_errors: int = 0
    consecutive_successes: int = 0
    is_cooling_down: bool = False
    last_adjustment_time: datetime = field(default_factory=datetime.now)
    
    queue_size: int = 0
    queue_pressure: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "current_interval": self.current_interval,
            "consecutive_errors": self.consecutive_errors,
            "consecutive_successes": self.consecutive_successes,
            "is_cooling_down": self.is_cooling_down,
            "queue_size": self.queue_size,
            "queue_pressure": self.queue_pressure
        }


class BackPressureController:
    """背压控制器
    
    监控系统状态并自动调节循环频率：
    - 错误率过高时减慢
    - 连续成功时恢复
    - 队列积压时施加背压
    """
    
    def __init__(self, config: Optional[BackPressureConfig] = None):
        self.config = config or BackPressureConfig()
        self.state = BackPressureState(current_interval=self.config.base_interval)
        self._error_history: deque = deque(maxlen=self.config.window_size)
    
    def record_result(self, success: bool, queue_size: int = 0):
        """记录执行结果
        
        Args:
            success: 是否成功
            queue_size: 当前队列大小
        """
        self._error_history.append(0 if success else 1)
        self.state.queue_size = queue_size
        
        total = len(self._error_history)
        if total > 0:
            error_rate = sum(self._error_history) / total
        else:
            error_rate = 0.0
        
        max_queue = self.config.queue_high_watermark
        self.state.queue_pressure = queue_size / max_queue if max_queue > 0 else 0.0
        
        if not success:
            self.state.consecutive_errors += 1
            self.state.consecutive_successes = 0
        else:
            self.state.consecutive_successes += 1
            self.state.consecutive_errors = 0
        
        should_slowdown = (
            error_rate >= self.config.error_threshold or
            self.state.consecutive_errors >= self.config.max_consecutive_errors or
            queue_size >= self.config.queue_high_watermark
        )
        
        should_speedup = (
            error_rate <= (1 - self.config.success_threshold) and
            self.state.consecutive_successes >= 3 and
            queue_size <= self.config.queue_low_watermark
        )
        
        if should_slowdown:
            self._slowdown()
        
        if should_speedup:
            self._speedup()
    
    def _slowdown(self):
        """减慢循环频率"""
        new_interval = self.state.current_interval * self.config.slowdown_factor
        self.state.current_interval = min(new_interval, self.config.max_interval)
        self.state.is_cooling_down = True
        self.state.last_adjustment_time = datetime.now()
        
        logger.warning(
            f"背压机制触发：减慢循环频率 "
            f"({self.state.current_interval / self.config.slowdown_factor:.2f}s -> {self.state.current_interval:.2f}s)"
        )
    
    def _speedup(self):
        """加快循环频率"""
        if not self.state.is_cooling_down:
            return
        
        new_interval = self.state.current_interval * self.config.speedup_factor
        self.state.current_interval = max(new_interval, self.config.min_interval)
        
        if self.state.current_interval <= self.config.base_interval:
            self.state.current_interval = self.config.base_interval
            self.state.is_cooling_down = False
        
        self.state.last_adjustment_time = datetime.now()
        
        logger.info(
            f"背压机制恢复：加快循环频率 "
            f"({self.state.current_interval / self.config.speedup_factor:.2f}s -> {self.state.current_interval:.2f}s)"
        )
    
    def get_current_interval(self) -> float:
        """获取当前间隔
        
        Returns:
            float: 当前间隔（秒）
        """
        return self.state.current_interval
    
    def should_skip_cycle(self) -> bool:
        """是否应该跳过当前周期
        
        Returns:
            bool: 是否跳过
        """
        return (
            self.state.queue_pressure > 0.9 or
            self.state.consecutive_errors >= self.config.max_consecutive_errors * 2
        )
    
    def reset(self):
        """重置状态"""
        self.state = BackPressureState(current_interval=self.config.base_interval)
        self._error_history.clear()
        logger.info("背压控制器已重置")
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息
        
        Returns:
            Dict: 统计信息
        """
        total = len(self._error_history)
        error_rate = sum(self._error_history) / total if total > 0 else 0.0
        
        return {
            "config": {
                "base_interval": self.config.base_interval,
                "min_interval": self.config.min_interval,
                "max_interval": self.config.max_interval,
                "error_threshold": self.config.error_threshold,
                "success_threshold": self.config.success_threshold
            },
            "state": self.state.to_dict(),
            "recent_error_rate": error_rate,
            "window_size": total
        }


@dataclass
class CycleTask:
    """周期任务"""
    
    task_id: str
    target_skill: Optional[str] = None
    auto_apply: bool = True
    priority: int = 1
    created_at: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "task_id": self.task_id,
            "target_skill": self.target_skill,
            "auto_apply": self.auto_apply,
            "priority": self.priority,
            "created_at": self.created_at.isoformat()
        }


@dataclass
class MetricsEvent:
    """指标事件"""
    
    event_type: str
    data: Dict[str, Any]
    timestamp: datetime = field(default_factory=datetime.now)


class AsyncMetricsProcessor:
    """异步指标处理器
    
    使用异步队列处理指标计算，不阻塞主循环。
    """
    
    def __init__(self, queue_size: int = 1000):
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=queue_size)
        self._processor_task: Optional[asyncio.Task] = None
        self._running = False
        self._metrics: Dict[str, Any] = {}
        self._event_handlers: Dict[str, List[Callable]] = {}
    
    def register_handler(self, event_type: str, handler: Callable):
        """注册事件处理器
        
        Args:
            event_type: 事件类型
            handler: 处理器函数
        """
        if event_type not in self._event_handlers:
            self._event_handlers[event_type] = []
        self._event_handlers[event_type].append(handler)
    
    async def submit(self, event_type: str, data: Dict[str, Any]):
        """提交指标事件
        
        Args:
            event_type: 事件类型
            data: 事件数据
        """
        try:
            event = MetricsEvent(event_type=event_type, data=data)
            self._queue.put_nowait(event)
        except asyncio.QueueFull:
            logger.warning("指标队列已满，丢弃事件")
    
    async def start(self):
        """启动处理器"""
        if self._running:
            return
        
        self._running = True
        self._processor_task = asyncio.create_task(self._process_loop())
        logger.info("异步指标处理器已启动")
    
    async def stop(self):
        """停止处理器"""
        self._running = False
        
        if self._processor_task:
            try:
                await asyncio.wait_for(self._processor_task, timeout=5.0)
            except asyncio.TimeoutError:
                self._processor_task.cancel()
                try:
                    await self._processor_task
                except asyncio.CancelledError:
                    pass
        
        logger.info("异步指标处理器已停止")
    
    async def _process_loop(self):
        """处理循环"""
        while self._running:
            try:
                event = await asyncio.wait_for(
                    self._queue.get(),
                    timeout=1.0
                )
                
                await self._process_event(event)
                self._queue.task_done()
                
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"指标处理异常: {e}")
    
    async def _process_event(self, event: MetricsEvent):
        """处理单个事件
        
        Args:
            event: 指标事件
        """
        if event.event_type in self._event_handlers:
            for handler in self._event_handlers[event.event_type]:
                try:
                    if asyncio.iscoroutinefunction(handler):
                        await handler(event)
                    else:
                        handler(event)
                except Exception as e:
                    logger.error(f"指标处理器执行失败: {e}")
        
        if event.event_type == "cycle_complete":
            self._update_cycle_metrics(event.data)
        elif event.event_type == "cycle_error":
            self._update_error_metrics(event.data)
    
    def _update_cycle_metrics(self, data: Dict[str, Any]):
        """更新周期指标"""
        if "cycle_times" not in self._metrics:
            self._metrics["cycle_times"] = deque(maxlen=1000)
        if "success_rates" not in self._metrics:
            self._metrics["success_rates"] = deque(maxlen=100)
        
        if "duration" in data:
            self._metrics["cycle_times"].append(data["duration"])
        
        self._metrics["success_rates"].append(1 if data.get("success", False) else 0)
    
    def _update_error_metrics(self, data: Dict[str, Any]):
        """更新错误指标"""
        if "errors" not in self._metrics:
            self._metrics["errors"] = deque(maxlen=100)
        
        self._metrics["errors"].append({
            "timestamp": datetime.now().isoformat(),
            "error": data.get("error", "unknown"),
            "context": data.get("context", {})
        })
    
    def get_metrics(self) -> Dict[str, Any]:
        """获取当前指标
        
        Returns:
            Dict: 指标数据
        """
        result = dict(self._metrics)
        
        if "cycle_times" in result and result["cycle_times"]:
            times = list(result["cycle_times"])
            result["cycle_times_stats"] = {
                "count": len(times),
                "avg": sum(times) / len(times),
                "max": max(times),
                "min": min(times)
            }
        
        if "success_rates" in result and result["success_rates"]:
            rates = list(result["success_rates"])
            result["recent_success_rate"] = sum(rates) / len(rates)
        
        return result
    
    def get_queue_size(self) -> int:
        """获取队列大小
        
        Returns:
            int: 队列大小
        """
        return self._queue.qsize()


class AsyncMainLoop:
    """异步主循环
    
    基于 asyncio 的高性能事件循环：
    - 事件驱动的周期调度
    - 背压机制和自适应调节
    - 异步指标计算队列
    - 低延迟即时响应
    """
    
    def __init__(
        self,
        agent: RecursiveAgent,
        config: Optional[Config] = None,
        backpressure_config: Optional[BackPressureConfig] = None
    ):
        self.agent = agent
        self.config = config or agent.config
        
        self._status = LoopStatus.STOPPED
        self._metrics = LoopMetrics()
        self._cycle_history: List[EvolutionCycle] = []
        
        self._stop_event: asyncio.Event = asyncio.Event()
        self._pause_event: asyncio.Event = asyncio.Event()
        self._pause_event.set()
        
        self._callbacks: Dict[str, List[Callable]] = {
            "on_loop_start": [],
            "on_loop_stop": [],
            "on_cycle_complete": [],
            "on_cycle_error": [],
            "on_status_change": [],
            "on_backpressure_trigger": []
        }
        
        self._backpressure = BackPressureController(backpressure_config)
        
        self._task_queue: asyncio.Queue[CycleTask] = asyncio.Queue(maxsize=1000)
        self._metrics_processor = AsyncMetricsProcessor(queue_size=1000)
        
        self._main_task: Optional[asyncio.Task] = None
        self._event_loop: Optional[asyncio.AbstractEventLoop] = None
        
        self._external_trigger: asyncio.Event = asyncio.Event()
        
        logger.info("异步主循环初始化完成")
    
    @property
    def status(self) -> LoopStatus:
        """获取当前状态"""
        return self._status
    
    @property
    def metrics(self) -> LoopMetrics:
        """获取运行指标"""
        return self._metrics
    
    @property
    def backpressure_stats(self) -> Dict[str, Any]:
        """获取背压统计"""
        return self._backpressure.get_stats()
    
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
                    if asyncio.iscoroutinefunction(callback):
                        asyncio.create_task(callback(*args, **kwargs))
                    else:
                        callback(*args, **kwargs)
                except Exception as e:
                    logger.error(f"回调函数执行失败: {e}")
    
    def _set_status(self, new_status: LoopStatus):
        """设置新状态"""
        old_status = self._status
        self._status = new_status
        logger.info(f"循环状态变更: {old_status.value} -> {new_status.value}")
        self._trigger_callback("on_status_change", old_status, new_status)
    
    async def trigger_cycle(
        self,
        target_skill: Optional[str] = None,
        auto_apply: bool = True,
        priority: int = 1
    ) -> str:
        """触发一个周期任务（事件驱动）
        
        Args:
            target_skill: 目标技能名称
            auto_apply: 是否自动应用重构
            priority: 优先级
            
        Returns:
            str: 任务ID
        """
        import uuid
        
        task_id = f"task_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        
        task = CycleTask(
            task_id=task_id,
            target_skill=target_skill,
            auto_apply=auto_apply,
            priority=priority
        )
        
        try:
            self._task_queue.put_nowait(task)
            self._external_trigger.set()
            logger.info(f"已触发周期任务: {task_id}")
            return task_id
        except asyncio.QueueFull:
            logger.warning("任务队列已满，无法触发新周期")
            return ""
    
    async def start(
        self,
        cycles: int = -1,
        cycle_delay: Optional[float] = None,
        target_skill: Optional[str] = None,
        auto_apply: bool = True
    ):
        """启动主循环（异步）
        
        Args:
            cycles: 运行周期数（-1表示无限循环）
            cycle_delay: 基础周期间隔（秒）
            target_skill: 目标技能名称
            auto_apply: 是否自动应用重构
        """
        if self._status in [LoopStatus.RUNNING, LoopStatus.PAUSED]:
            logger.warning("循环已经在运行中")
            return
        
        self._event_loop = asyncio.get_running_loop()
        
        if cycle_delay:
            self._backpressure.config = replace(
                self._backpressure.config,
                base_interval=cycle_delay
            )
            self._backpressure.state.current_interval = cycle_delay
        
        self._stop_event.clear()
        self._pause_event.set()
        
        self._metrics.start_time = datetime.now()
        self._set_status(LoopStatus.RUNNING)
        self._trigger_callback("on_loop_start")
        
        await self._metrics_processor.start()
        
        self._main_task = asyncio.create_task(
            self._run_loop(
                cycles=cycles,
                target_skill=target_skill,
                auto_apply=auto_apply
            )
        )
        
        logger.info("异步主循环已启动")
    
    async def _run_loop(
        self,
        cycles: int,
        target_skill: Optional[str],
        auto_apply: bool
    ):
        """运行循环体"""
        cycles_run = 0
        
        try:
            while not self._stop_event.is_set():
                if cycles > 0 and cycles_run >= cycles:
                    logger.info(f"已完成指定的 {cycles} 个周期")
                    break
                
                await self._pause_event.wait()
                
                if self._stop_event.is_set():
                    break
                
                if self._backpressure.should_skip_cycle():
                    logger.warning("系统负载过高，跳过当前周期")
                    self._set_status(LoopStatus.COOLING_DOWN)
                    
                    wait_time = self._backpressure.get_current_interval()
                    try:
                        await asyncio.wait_for(
                            self._stop_event.wait(),
                            timeout=wait_time
                        )
                    except asyncio.TimeoutError:
                        pass
                    
                    continue
                
                if self._status == LoopStatus.COOLING_DOWN:
                    self._set_status(LoopStatus.RUNNING)
                
                has_pending_task = not self._task_queue.empty()
                
                if has_pending_task:
                    try:
                        task = self._task_queue.get_nowait()
                        task_target = task.target_skill or target_skill
                        task_auto_apply = task.auto_apply
                        logger.info(f"执行优先级任务: {task.task_id}")
                    except asyncio.QueueEmpty:
                        task_target = target_skill
                        task_auto_apply = auto_apply
                else:
                    task_target = target_skill
                    task_auto_apply = auto_apply
                
                cycle_start_time = asyncio.get_event_loop().time()
                cycle_success = False
                
                try:
                    logger.info(f"=== 开始进化周期 {cycles_run + 1} ===")
                    
                    loop = asyncio.get_event_loop()
                    cycle = await loop.run_in_executor(
                        None,
                        lambda: self.agent.run_evolution_cycle(
                            target_skill=task_target,
                            auto_apply=task_auto_apply
                        )
                    )
                    
                    self._cycle_history.append(cycle)
                    
                    cycle_success = cycle.success
                    
                    if cycle.success:
                        logger.info(f"周期成功完成，改进率: {cycle.improvement_rate:.2%}")
                    else:
                        logger.warning(f"周期失败: {cycle.error_message}")
                    
                    await self._metrics_processor.submit(
                        "cycle_complete",
                        {
                            "success": cycle.success,
                            "duration": asyncio.get_event_loop().time() - cycle_start_time,
                            "cycle_id": cycle.cycle_id,
                            "issues_found": cycle.issues_found,
                            "issues_resolved": cycle.issues_resolved,
                            "improvement_rate": cycle.improvement_rate
                        }
                    )
                    
                    self._trigger_callback("on_cycle_complete", cycle)
                    
                except Exception as e:
                    logger.error(f"周期执行异常: {e}")
                    cycle_success = False
                    
                    await self._metrics_processor.submit(
                        "cycle_error",
                        {
                            "error": str(e),
                            "context": {
                                "cycle_number": cycles_run + 1,
                                "target_skill": task_target
                            }
                        }
                    )
                    
                    self._trigger_callback("on_cycle_error", e)
                
                cycle_end_time = asyncio.get_event_loop().time()
                cycle_runtime = cycle_end_time - cycle_start_time
                
                self._metrics.record_cycle(cycle_success, cycle_runtime)
                
                queue_size = self._task_queue.qsize() + self._metrics_processor.get_queue_size()
                self._backpressure.record_result(cycle_success, queue_size)
                
                if self._backpressure.state.is_cooling_down:
                    self._trigger_callback("on_backpressure_trigger", self._backpressure.get_stats())
                
                cycles_run += 1
                
                if not self._stop_event.is_set() and (cycles < 0 or cycles_run < cycles):
                    current_interval = self._backpressure.get_current_interval()
                    
                    if not self._task_queue.empty():
                        logger.info("队列中有等待任务，立即开始下一个周期")
                        continue
                    
                    if current_interval > 0:
                        logger.info(f"等待 {current_interval:.2f} 秒后开始下一个周期...")
                        
                        try:
                            done, pending = await asyncio.wait(
                                [
                                    asyncio.create_task(self._stop_event.wait()),
                                    asyncio.create_task(self._external_trigger.wait())
                                ],
                                timeout=current_interval,
                                return_when=asyncio.FIRST_COMPLETED
                            )
                            
                            for task in pending:
                                task.cancel()
                            
                            if self._external_trigger.is_set():
                                self._external_trigger.clear()
                                logger.info("检测到外部触发，提前开始周期")
                            
                        except asyncio.TimeoutError:
                            pass
        
        except asyncio.CancelledError:
            logger.info("主循环被取消")
        except Exception as e:
            logger.error(f"主循环异常: {e}")
            self._set_status(LoopStatus.ERROR)
        finally:
            self._metrics.end_time = datetime.now()
            self._set_status(LoopStatus.STOPPED)
            self._trigger_callback("on_loop_stop")
            
            await self._metrics_processor.stop()
            
            logger.info("异步主循环已停止")
    
    async def pause(self):
        """暂停循环（异步）"""
        if self._status != LoopStatus.RUNNING:
            logger.warning("循环未在运行，无法暂停")
            return
        
        self._pause_event.clear()
        self._set_status(LoopStatus.PAUSED)
        logger.info("循环已暂停")
    
    async def resume(self):
        """恢复循环（异步）"""
        if self._status != LoopStatus.PAUSED:
            logger.warning("循环未被暂停，无法恢复")
            return
        
        self._pause_event.set()
        self._set_status(LoopStatus.RUNNING)
        logger.info("循环已恢复")
    
    async def stop(self, timeout: float = 10.0):
        """停止循环（异步）
        
        Args:
            timeout: 等待超时时间
        """
        if self._status in [LoopStatus.STOPPED, LoopStatus.ERROR]:
            logger.warning("循环已经停止")
            return
        
        logger.info("正在停止异步主循环...")
        self._stop_event.set()
        self._pause_event.set()
        
        if self._main_task and not self._main_task.done():
            try:
                await asyncio.wait_for(self._main_task, timeout=timeout)
            except asyncio.TimeoutError:
                logger.warning("主循环任务未在超时时间内完成，强制取消")
                self._main_task.cancel()
                try:
                    await self._main_task
                except asyncio.CancelledError:
                    pass
        
        self._set_status(LoopStatus.STOPPED)
        logger.info("异步主循环已停止")
    
    async def run_single_cycle(
        self,
        target_skill: Optional[str] = None,
        auto_apply: bool = True
    ) -> Optional[EvolutionCycle]:
        """运行单个周期（异步）
        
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
            loop = asyncio.get_event_loop()
            cycle = await loop.run_in_executor(
                None,
                lambda: self.agent.run_evolution_cycle(
                    target_skill=target_skill,
                    auto_apply=auto_apply
                )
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
            "backpressure": self._backpressure.get_stats(),
            "task_queue_size": self._task_queue.qsize(),
            "metrics_queue_size": self._metrics_processor.get_queue_size(),
            "recent_cycles": [c.to_dict() for c in self._cycle_history[-5:]],
            "timestamp": datetime.now().isoformat()
        }
    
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
    
    def get_cycle_history(self, limit: int = 10) -> List[EvolutionCycle]:
        """获取周期历史
        
        Args:
            limit: 返回数量限制
            
        Returns:
            List[EvolutionCycle]: 周期历史
        """
        return self._cycle_history[-limit:]


MainLoop = AsyncMainLoop
