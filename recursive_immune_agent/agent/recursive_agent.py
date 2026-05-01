"""
递归智能体模块
==============

核心智能体实现，负责协调所有子系统，实现闭环进化机制。
智能体通过持续的自我观察、质疑、改进来实现自我进化。
"""

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Type

from recursive_immune_agent.config import Config, AgentConfig
from recursive_immune_agent.llm_engine import LLMEngine
from recursive_immune_agent.skills.skill_library import SkillLibrary
from recursive_immune_agent.skills.base_skill import BaseSkill, SkillResult
from recursive_immune_agent.self_explanation.explainer import SelfExplainer, Explanation, ExplanationDepth
from recursive_immune_agent.self_explanation.explanation_store import ExplanationStore
from recursive_immune_agent.entropy_questioning.detector import EntropyDetector, DetectionResult, Issue, IssueType, Severity
from recursive_immune_agent.entropy_questioning.uncertainty_calculator import UncertaintyCalculator, UncertaintyMetrics
from recursive_immune_agent.entropy_questioning.question_generator import QuestionGenerator, Question, QuestionCategory
from recursive_immune_agent.code_refactor.refactor_engine import RefactorEngine, RefactorResult, RefactorType, RefactorStatus
from recursive_immune_agent.code_refactor.code_analyzer import CodeAnalyzer, AnalysisReport
from recursive_immune_agent.code_refactor.code_validator import CodeValidator

logger = logging.getLogger(__name__)


class AgentState(Enum):
    """智能体状态枚举"""
    
    IDLE = "idle"
    INITIALIZING = "initializing"
    OBSERVING = "observing"
    QUESTIONING = "questioning"
    EXPLAINING = "explaining"
    REFACTORING = "refactoring"
    EVOLVING = "evolving"
    TESTING = "testing"
    LEARNING = "learning"
    ERROR = "error"


class EvolutionPhase(Enum):
    """进化阶段枚举"""
    
    OBSERVATION = "observation"
    QUESTIONING = "questioning"
    EXPLANATION = "explanation"
    REFACTORING = "refactoring"
    VALIDATION = "validation"
    INTEGRATION = "integration"


@dataclass
class EvolutionCycle:
    """进化周期记录"""
    
    cycle_id: str
    start_time: datetime = field(default_factory=datetime.now)
    end_time: Optional[datetime] = None
    phase: EvolutionPhase = EvolutionPhase.OBSERVATION
    success: bool = False
    issues_found: int = 0
    issues_resolved: int = 0
    refactors_applied: int = 0
    entropy_before: float = 0.0
    entropy_after: float = 0.0
    metrics: Dict[str, Any] = field(default_factory=dict)
    error_message: Optional[str] = None
    
    @property
    def duration(self) -> Optional[float]:
        """周期持续时间（秒）"""
        if self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        return None
    
    @property
    def improvement_rate(self) -> float:
        """改进率"""
        if self.entropy_before > 0:
            return (self.entropy_before - self.entropy_after) / self.entropy_before
        return 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "cycle_id": self.cycle_id,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "duration_seconds": self.duration,
            "phase": self.phase.value,
            "success": self.success,
            "issues_found": self.issues_found,
            "issues_resolved": self.issues_resolved,
            "refactors_applied": self.refactors_applied,
            "entropy_before": self.entropy_before,
            "entropy_after": self.entropy_after,
            "improvement_rate": self.improvement_rate,
            "metrics": self.metrics,
            "error_message": self.error_message
        }


@dataclass
class AgentMemory:
    """智能体记忆"""
    
    observations: List[Dict[str, Any]] = field(default_factory=list)
    explanations: List[str] = field(default_factory=list)
    questions: List[str] = field(default_factory=list)
    lessons_learned: List[Dict[str, Any]] = field(default_factory=list)
    max_size: int = 1000
    
    def add_observation(self, observation: Dict[str, Any]):
        """添加观察"""
        self.observations.append(observation)
        if len(self.observations) > self.max_size:
            self.observations.pop(0)
    
    def add_explanation(self, explanation_id: str):
        """添加解释记录"""
        self.explanations.append(explanation_id)
        if len(self.explanations) > self.max_size:
            self.explanations.pop(0)
    
    def add_question(self, question_id: str):
        """添加问题记录"""
        self.questions.append(question_id)
        if len(self.questions) > self.max_size:
            self.questions.pop(0)
    
    def add_lesson(self, lesson: Dict[str, Any]):
        """添加经验教训"""
        self.lessons_learned.append(lesson)
        if len(self.lessons_learned) > self.max_size:
            self.lessons_learned.pop(0)
    
    def get_recent_lessons(self, count: int = 10) -> List[Dict[str, Any]]:
        """获取最近的经验教训"""
        return self.lessons_learned[-count:]
    
    def clear(self):
        """清除记忆"""
        self.observations.clear()
        self.explanations.clear()
        self.questions.clear()
        self.lessons_learned.clear()


class RecursiveAgent:
    """递归免疫智能体
    
    核心智能体实现，协调所有子系统实现闭环进化。
    
    进化闭环：
    1. 观察 (Observation) - 监控系统状态和技能表现
    2. 质疑 (Questioning) - 检测问题、生成质疑
    3. 解释 (Explanation) - 生成问题的自解释
    4. 重构 (Refactoring) - 生成并应用改进方案
    5. 验证 (Validation) - 验证改进的正确性
    6. 集成 (Integration) - 将改进集成到系统中
    """
    
    def __init__(
        self,
        config: Config,
        llm_engine: Optional[LLMEngine] = None,
        skill_library: Optional[SkillLibrary] = None,
        self_explainer: Optional[SelfExplainer] = None,
        explanation_store: Optional[ExplanationStore] = None,
        entropy_detector: Optional[EntropyDetector] = None,
        uncertainty_calculator: Optional[UncertaintyCalculator] = None,
        question_generator: Optional[QuestionGenerator] = None,
        refactor_engine: Optional[RefactorEngine] = None,
        code_analyzer: Optional[CodeAnalyzer] = None,
        code_validator: Optional[CodeValidator] = None
    ):
        self.config = config
        self.agent_config = config.agent
        
        self._state = AgentState.INITIALIZING
        self._cycle_count = 0
        self._cycle_history: List[EvolutionCycle] = []
        self._memory = AgentMemory(max_size=self.agent_config.max_memory_size)
        
        self._setup_core_components(
            llm_engine=llm_engine,
            skill_library=skill_library,
            self_explainer=self_explainer,
            explanation_store=explanation_store,
            entropy_detector=entropy_detector,
            uncertainty_calculator=uncertainty_calculator,
            question_generator=question_generator,
            refactor_engine=refactor_engine,
            code_analyzer=code_analyzer,
            code_validator=code_validator
        )
        
        self._callbacks: Dict[str, List[Callable]] = {
            "on_cycle_start": [],
            "on_cycle_end": [],
            "on_phase_change": [],
            "on_issue_found": [],
            "on_refactor_apply": [],
            "on_error": []
        }
        
        self._state = AgentState.IDLE
        logger.info("递归免疫智能体初始化完成")
    
    def _setup_core_components(
        self,
        llm_engine: Optional[LLMEngine],
        skill_library: Optional[SkillLibrary],
        self_explainer: Optional[SelfExplainer],
        explanation_store: Optional[ExplanationStore],
        entropy_detector: Optional[EntropyDetector],
        uncertainty_calculator: Optional[UncertaintyCalculator],
        question_generator: Optional[QuestionGenerator],
        refactor_engine: Optional[RefactorEngine],
        code_analyzer: Optional[CodeAnalyzer],
        code_validator: Optional[CodeValidator]
    ):
        """设置核心组件"""
        
        self.llm = llm_engine or LLMEngine(self.config.llm)
        
        self.skill_library = skill_library or SkillLibrary(self.config.skills)
        
        self.self_explainer = self_explainer or SelfExplainer(
            self.config.self_explanation, self.llm
        )
        
        self.explanation_store = explanation_store or ExplanationStore(
            self.config.self_explanation
        )
        
        self.entropy_detector = entropy_detector or EntropyDetector(
            self.config.entropy, self.llm
        )
        
        self.uncertainty_calculator = uncertainty_calculator or UncertaintyCalculator()
        
        self.question_generator = question_generator or QuestionGenerator(
            self.config.entropy, self.llm
        )
        
        self.code_analyzer = code_analyzer or CodeAnalyzer()
        
        self.code_validator = code_validator or CodeValidator(
            safe_mode=self.config.skills.safe_mode
        )
        
        self.refactor_engine = refactor_engine or RefactorEngine(
            self.config.refactor, self.llm, self.code_analyzer, self.code_validator
        )
        
        logger.info("核心组件设置完成")
    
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
    
    @property
    def state(self) -> AgentState:
        """获取当前状态"""
        return self._state
    
    @property
    def cycle_count(self) -> int:
        """获取周期计数"""
        return self._cycle_count
    
    def _set_state(self, new_state: AgentState):
        """设置新状态"""
        old_state = self._state
        self._state = new_state
        logger.info(f"智能体状态变更: {old_state.value} -> {new_state.value}")
        self._trigger_callback("on_phase_change", old_state, new_state)
    
    def execute_skill(self, skill_name: str, **kwargs) -> SkillResult:
        """执行技能
        
        Args:
            skill_name: 技能名称
            **kwargs: 技能参数
            
        Returns:
            SkillResult: 执行结果
        """
        skill = self.skill_library.get_skill(skill_name)
        if skill is None:
            return SkillResult(
                success=False,
                error_message=f"技能不存在: {skill_name}"
            )
        
        self._set_state(AgentState.OBSERVING)
        
        start_time = time.time()
        result = self.skill_library.execute_skill(skill_name, **kwargs)
        execution_time = time.time() - start_time
        
        observation = {
            "type": "skill_execution",
            "skill_name": skill_name,
            "success": result.success,
            "execution_time": execution_time,
            "timestamp": datetime.now().isoformat()
        }
        self._memory.add_observation(observation)
        
        if not result.success:
            logger.warning(f"技能执行失败: {skill_name} - {result.error_message}")
        
        self._set_state(AgentState.IDLE)
        
        return result
    
    def run_evolution_cycle(
        self,
        target_skill: Optional[str] = None,
        auto_apply: bool = True
    ) -> EvolutionCycle:
        """运行一个完整的进化周期
        
        Args:
            target_skill: 目标技能名称（可选，为None则检测所有技能）
            auto_apply: 是否自动应用重构
            
        Returns:
            EvolutionCycle: 进化周期记录
        """
        import uuid
        
        cycle_id = f"cycle_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        cycle = EvolutionCycle(cycle_id=cycle_id)
        
        self._cycle_count += 1
        self._trigger_callback("on_cycle_start", cycle)
        
        try:
            cycle.phase = EvolutionPhase.OBSERVATION
            self._set_state(AgentState.OBSERVING)
            logger.info(f"开始进化周期: {cycle_id} - 观察阶段")
            
            detection_results: Dict[str, DetectionResult] = {}
            total_entropy = 0.0
            
            if target_skill:
                skills_to_check = [target_skill]
            else:
                skills_to_check = self.skill_library.list_skills()
            
            for skill_name in skills_to_check:
                skill = self.skill_library.get_skill(skill_name)
                if skill is None or skill.source_code is None:
                    continue
                
                logger.info(f"检测技能: {skill_name}")
                detection = self.entropy_detector.detect_skill_issues(skill)
                detection_results[skill_name] = detection
                total_entropy += detection.entropy_score
                cycle.issues_found += len(detection.issues)
                
                if detection.has_issues:
                    self._trigger_callback("on_issue_found", skill_name, detection)
            
            if detection_results:
                cycle.entropy_before = total_entropy / len(detection_results)
            else:
                cycle.entropy_before = 0.0
            
            cycle.phase = EvolutionPhase.QUESTIONING
            self._set_state(AgentState.QUESTIONING)
            logger.info("质疑阶段")
            
            all_questions: List[Question] = []
            for skill_name, detection in detection_results.items():
                if detection.has_issues:
                    questions = self.question_generator.generate_questions(detection)
                    all_questions.extend(questions)
                    
                    for q in questions:
                        self._memory.add_question(q.id)
            
            cycle.phase = EvolutionPhase.EXPLANATION
            self._set_state(AgentState.EXPLAINING)
            logger.info("解释阶段")
            
            for skill_name, detection in detection_results.items():
                if detection.has_issues:
                    skill = self.skill_library.get_skill(skill_name)
                    if skill and skill.source_code:
                        explanation = self.self_explainer.explain_code(
                            code=skill.source_code,
                            depth=ExplanationDepth.INTERMEDIATE
                        )
                        
                        if self.config.self_explanation.store_explanations:
                            self.explanation_store.save(explanation)
                        
                        self._memory.add_explanation(explanation.id)
            
            cycle.phase = EvolutionPhase.REFACTORING
            self._set_state(AgentState.REFACTORING)
            logger.info("重构阶段")
            
            refactor_results: Dict[str, RefactorResult] = {}
            
            for skill_name, detection in detection_results.items():
                if not detection.has_issues:
                    continue
                
                if not self.entropy_detector.needs_refactor(
                    detection, self.config.refactor.refactor_threshold
                ):
                    logger.info(f"技能 {skill_name} 熵值未达到重构阈值，跳过")
                    continue
                
                skill = self.skill_library.get_skill(skill_name)
                if skill is None or skill.source_code is None:
                    continue
                
                logger.info(f"重构技能: {skill_name}")
                
                plans = self.refactor_engine.generate_refactor_plan(detection, skill.source_code)
                
                for plan in plans[:self.config.refactor.max_refactor_attempts]:
                    refactor_result = self.refactor_engine.execute_refactor(
                        original_code=skill.source_code,
                        refactor_type=plan.refactor_type,
                        issues=detection.issues
                    )
                    
                    refactor_results[skill_name] = refactor_result
                    
                    if refactor_result.is_successful:
                        should_apply = auto_apply and self.refactor_engine.compare_and_decide(refactor_result)
                        
                        if should_apply:
                            cycle.phase = EvolutionPhase.VALIDATION
                            self._set_state(AgentState.TESTING)
                            
                            if refactor_result.refactored_code:
                                update_success = self.skill_library.update_skill(
                                    skill_name=skill_name,
                                    new_code=refactor_result.refactored_code,
                                    reason=f"重构: {plan.refactor_type.value}"
                                )
                                
                                if update_success:
                                    cycle.refactors_applied += 1
                                    cycle.issues_resolved += len(detection.issues)
                                    self._trigger_callback("on_refactor_apply", skill_name, refactor_result)
                                    logger.info(f"重构已应用: {skill_name}")
                        
                        break
            
            cycle.phase = EvolutionPhase.INTEGRATION
            self._set_state(AgentState.LEARNING)
            logger.info("集成阶段")
            
            if detection_results:
                new_total_entropy = 0.0
                for skill_name in detection_results.keys():
                    skill = self.skill_library.get_skill(skill_name)
                    if skill and skill.source_code:
                        new_detection = self.entropy_detector.detect_skill_issues(skill)
                        new_total_entropy += new_detection.entropy_score
                
                cycle.entropy_after = new_total_entropy / len(detection_results)
            else:
                cycle.entropy_after = 0.0
            
            if cycle.improvement_rate > 0:
                lesson = {
                    "cycle_id": cycle_id,
                    "improvement_rate": cycle.improvement_rate,
                    "skills_improved": list(refactor_results.keys()),
                    "timestamp": datetime.now().isoformat()
                }
                self._memory.add_lesson(lesson)
            
            cycle.success = True
            cycle.end_time = datetime.now()
            
        except Exception as e:
            cycle.success = False
            cycle.error_message = f"{type(e).__name__}: {str(e)}"
            cycle.end_time = datetime.now()
            self._set_state(AgentState.ERROR)
            logger.error(f"进化周期失败: {cycle.error_message}")
            self._trigger_callback("on_error", e)
        
        self._cycle_history.append(cycle)
        self._set_state(AgentState.IDLE)
        self._trigger_callback("on_cycle_end", cycle)
        
        logger.info(
            f"进化周期完成: {cycle_id} - "
            f"成功: {cycle.success}, "
            f"发现问题: {cycle.issues_found}, "
            f"解决问题: {cycle.issues_resolved}, "
            f"应用重构: {cycle.refactors_applied}, "
            f"熵值变化: {cycle.entropy_before:.2%} -> {cycle.entropy_after:.2%}"
        )
        
        return cycle
    
    def observe_and_question(
        self,
        skill_name: Optional[str] = None
    ) -> Dict[str, Any]:
        """观察系统状态并生成质疑
        
        Args:
            skill_name: 目标技能名称（可选）
            
        Returns:
            Dict: 观察和质疑结果
        """
        self._set_state(AgentState.OBSERVING)
        
        results: Dict[str, Any] = {
            "timestamp": datetime.now().isoformat(),
            "skills_analyzed": [],
            "detections": {},
            "questions": [],
            "total_entropy": 0.0
        }
        
        if skill_name:
            skills_to_check = [skill_name]
        else:
            skills_to_check = self.skill_library.list_skills()
        
        total_entropy = 0.0
        all_questions: List[Question] = []
        
        for name in skills_to_check:
            skill = self.skill_library.get_skill(name)
            if skill is None or skill.source_code is None:
                continue
            
            detection = self.entropy_detector.detect_skill_issues(skill)
            results["detections"][name] = detection.to_dict()
            total_entropy += detection.entropy_score
            
            if detection.has_issues:
                questions = self.question_generator.generate_questions(detection)
                all_questions.extend(questions)
                
                for q in questions:
                    results["questions"].append(q.to_dict())
                    self._memory.add_question(q.id)
            
            results["skills_analyzed"].append(name)
        
        if skills_to_check:
            results["total_entropy"] = total_entropy / len(skills_to_check)
        
        self._set_state(AgentState.IDLE)
        
        return results
    
    def self_diagnose(self) -> Dict[str, Any]:
        """自我诊断
        
        对整个系统进行全面诊断。
        
        Returns:
            Dict: 诊断结果
        """
        self._set_state(AgentState.OBSERVING)
        
        diagnosis = {
            "timestamp": datetime.now().isoformat(),
            "agent_state": self._state.value,
            "cycle_count": self._cycle_count,
            "memory_stats": {
                "observations": len(self._memory.observations),
                "explanations": len(self._memory.explanations),
                "questions": len(self._memory.questions),
                "lessons": len(self._memory.lessons_learned)
            },
            "skill_library_stats": self.skill_library.get_skill_stats(),
            "detector_stats": self.entropy_detector.get_stats(),
            "refactor_stats": self.refactor_engine.get_stats(),
            "recent_cycles": [c.to_dict() for c in self._cycle_history[-5:]]
        }
        
        self._set_state(AgentState.IDLE)
        
        return diagnosis
    
    def get_stats(self) -> Dict[str, Any]:
        """获取智能体统计信息
        
        Returns:
            Dict: 统计信息
        """
        total_cycles = len(self._cycle_history)
        successful_cycles = sum(1 for c in self._cycle_history if c.success)
        total_issues_found = sum(c.issues_found for c in self._cycle_history)
        total_issues_resolved = sum(c.issues_resolved for c in self._cycle_history)
        total_refactors = sum(c.refactors_applied for c in self._cycle_history)
        
        avg_improvement = 0.0
        if successful_cycles > 0:
            improvements = [c.improvement_rate for c in self._cycle_history if c.success and c.improvement_rate > 0]
            if improvements:
                avg_improvement = sum(improvements) / len(improvements)
        
        return {
            "agent_state": self._state.value,
            "total_cycles": total_cycles,
            "successful_cycles": successful_cycles,
            "success_rate": successful_cycles / total_cycles if total_cycles > 0 else 0.0,
            "total_issues_found": total_issues_found,
            "total_issues_resolved": total_issues_resolved,
            "total_refactors_applied": total_refactors,
            "average_improvement_rate": round(avg_improvement, 4),
            "memory_usage": {
                "observations": len(self._memory.observations),
                "explanations": len(self._memory.explanations),
                "questions": len(self._memory.questions),
                "lessons": len(self._memory.lessons_learned)
            }
        }
    
    def clear_memory(self):
        """清除智能体记忆"""
        self._memory.clear()
        logger.info("智能体记忆已清除")
    
    def get_cycle_history(self, limit: int = 10) -> List[EvolutionCycle]:
        """获取进化周期历史
        
        Args:
            limit: 返回数量限制
            
        Returns:
            List[EvolutionCycle]: 周期历史
        """
        return self._cycle_history[-limit:]
