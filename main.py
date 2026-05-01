"""
递归免疫智能体系统主入口
========================

系统的主入口文件，提供命令行接口和快速启动示例。
"""

import argparse
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

from recursive_immune_agent.config import Config
from recursive_immune_agent.llm_engine import LLMEngine
from recursive_immune_agent.skills.skill_library import SkillLibrary
from recursive_immune_agent.skills.builtin_skills import (
    TextAnalysisSkill,
    MathematicalCalculationSkill,
    DataTransformationSkill,
    LogicReasoningSkill,
    CodeExecutionSkill
)
from recursive_immune_agent.agent.recursive_agent import RecursiveAgent
from recursive_immune_agent.agent.main_loop import MainLoop, LoopStatus


def setup_logging(level: str = "INFO", log_file: Optional[str] = None):
    """设置日志
    
    Args:
        level: 日志级别
        log_file: 日志文件路径
    """
    log_level = getattr(logging, level.upper(), logging.INFO)
    
    handlers: list = [
        logging.StreamHandler(sys.stdout)
    ]
    
    if log_file:
        log_path = Path(log_file).absolute()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))
    
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=handlers
    )
    
    logger = logging.getLogger("recursive_immune_agent")
    logger.setLevel(log_level)


def create_agent(config: Optional[Config] = None) -> RecursiveAgent:
    """创建智能体实例
    
    Args:
        config: 配置对象
        
    Returns:
        RecursiveAgent: 智能体实例
    """
    if config is None:
        config = Config()
    
    llm_engine = LLMEngine(config.llm)
    
    skill_library = SkillLibrary(config.skills)
    
    builtin_skills = [
        TextAnalysisSkill(),
        MathematicalCalculationSkill(),
        DataTransformationSkill(),
        LogicReasoningSkill(),
        CodeExecutionSkill()
    ]
    
    for skill in builtin_skills:
        skill_library.register_skill(skill)
    
    agent = RecursiveAgent(
        config=config,
        llm_engine=llm_engine,
        skill_library=skill_library
    )
    
    return agent


def quick_start_demo():
    """快速开始演示"""
    print("=" * 60)
    print("递归免疫智能体系统 - 快速开始演示")
    print("=" * 60)
    print()
    
    setup_logging(level="INFO")
    
    logger = logging.getLogger(__name__)
    
    logger.info("创建配置...")
    config = Config()
    config.llm.model_name = "gpt-4o"
    config.agent.cycle_delay = 2.0
    config.refactor.test_before_apply = True
    config.skills.safe_mode = True
    
    logger.info("创建智能体...")
    agent = create_agent(config)
    
    print("\n【已注册的技能】")
    skills = agent.skill_library.list_skills()
    for skill_name in skills:
        info = agent.skill_library.get_skill_info(skill_name)
        if info:
            print(f"  - {skill_name}: {info.get('metadata', {}).get('description', '无描述')}")
    
    print("\n【执行技能演示】")
    print("测试文本分析技能...")
    result = agent.execute_skill(
        "text_analysis",
        text="人工智能是计算机科学的一个分支，它企图了解智能的实质，并生产出一种新的能以人类智能相似的方式做出反应的智能机器。",
        analysis_type="statistics"
    )
    
    if result.success:
        print(f"  执行成功! 结果: {result.output}")
    else:
        print(f"  执行失败: {result.error_message}")
    
    print("\n测试数学计算技能...")
    result = agent.execute_skill(
        "math_calculation",
        operation="average",
        numbers=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    )
    
    if result.success:
        print(f"  执行成功! 1-10的平均值: {result.output}")
    else:
        print(f"  执行失败: {result.error_message}")
    
    print("\n【自我诊断】")
    diagnosis = agent.self_diagnose()
    print(f"  智能体状态: {diagnosis['agent_state']}")
    print(f"  周期计数: {diagnosis['cycle_count']}")
    print(f"  技能数量: {diagnosis['skill_library_stats'].get('total_skills', 0)}")
    
    print("\n【运行单个进化周期】")
    print("注意: 这需要有效的OpenAI API密钥")
    print()
    
    user_input = input("是否运行进化周期演示? (y/n): ").strip().lower()
    
    if user_input == 'y':
        cycle = agent.run_evolution_cycle(auto_apply=False)
        print(f"\n周期结果:")
        print(f"  周期ID: {cycle.cycle_id}")
        print(f"  成功: {cycle.success}")
        print(f"  发现问题: {cycle.issues_found}")
        print(f"  熵值变化: {cycle.entropy_before:.2%} -> {cycle.entropy_after:.2%}")
        if cycle.error_message:
            print(f"  错误: {cycle.error_message}")
    
    print("\n" + "=" * 60)
    print("演示完成!")
    print("=" * 60)
    
    return agent


def run_continuous_evolution(
    cycles: int = -1,
    cycle_delay: float = 5.0,
    target_skill: Optional[str] = None,
    auto_apply: bool = True
):
    """运行持续进化
    
    Args:
        cycles: 运行周期数（-1表示无限）
        cycle_delay: 周期间隔
        target_skill: 目标技能
        auto_apply: 是否自动应用重构
    """
    print("=" * 60)
    print("递归免疫智能体系统 - 持续进化模式")
    print("=" * 60)
    print()
    
    setup_logging(level="INFO")
    
    logger = logging.getLogger(__name__)
    
    config = Config()
    config.agent.cycle_delay = cycle_delay
    config.refactor.test_before_apply = True
    config.agent.auto_evolution = True
    
    agent = create_agent(config)
    main_loop = MainLoop(agent, config)
    
    def on_cycle_complete(cycle):
        print(f"\n[周期完成] {cycle.cycle_id}")
        print(f"  成功: {cycle.success}")
        print(f"  发现问题: {cycle.issues_found}")
        print(f"  解决问题: {cycle.issues_resolved}")
        print(f"  应用重构: {cycle.refactors_applied}")
        print(f"  改进率: {cycle.improvement_rate:.2%}")
    
    main_loop.register_callback("on_cycle_complete", on_cycle_complete)
    
    print(f"启动持续进化模式...")
    print(f"  周期数: {'无限' if cycles < 0 else cycles}")
    print(f"  周期间隔: {cycle_delay}秒")
    print(f"  目标技能: {target_skill or '所有技能'}")
    print(f"  自动应用重构: {auto_apply}")
    print("\n按 Ctrl+C 停止\n")
    
    try:
        main_loop.start(
            cycles=cycles,
            cycle_delay=cycle_delay,
            target_skill=target_skill,
            auto_apply=auto_apply,
            block=True
        )
    except KeyboardInterrupt:
        print("\n\n收到停止信号...")
        main_loop.stop()
    
    print("\n" + "=" * 60)
    print("持续进化已停止")
    print(f"总周期数: {main_loop.metrics.total_cycles}")
    print(f"成功率: {main_loop.metrics.successful_cycles / max(main_loop.metrics.total_cycles, 1):.2%}")
    print("=" * 60)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="递归免疫智能体系统 - 一个具备自我进化能力的AI系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  python main.py demo                    # 运行快速开始演示
  python main.py evolve                  # 运行持续进化模式
  python main.py evolve --cycles 10      # 运行10个周期
  python main.py evolve --target text_analysis  # 只针对特定技能
  python main.py diagnose                # 运行自我诊断
        """
    )
    
    parser.add_argument(
        "command",
        choices=["demo", "evolve", "diagnose"],
        help="要执行的命令"
    )
    
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o",
        help="LLM模型名称 (默认: gpt-4o)"
    )
    
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="OpenAI API密钥 (也可通过环境变量 OPENAI_API_KEY 设置)"
    )
    
    parser.add_argument(
        "--api-base",
        type=str,
        default=None,
        help="OpenAI API基础URL (也可通过环境变量 OPENAI_API_BASE 设置)"
    )
    
    parser.add_argument(
        "--cycles",
        type=int,
        default=-1,
        help="进化周期数 (-1表示无限，默认: -1)"
    )
    
    parser.add_argument(
        "--cycle-delay",
        type=float,
        default=5.0,
        help="周期间隔秒数 (默认: 5.0)"
    )
    
    parser.add_argument(
        "--target",
        type=str,
        default=None,
        help="目标技能名称 (默认: 所有技能)"
    )
    
    parser.add_argument(
        "--no-auto-apply",
        action="store_true",
        help="不自动应用重构"
    )
    
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="日志级别 (默认: INFO)"
    )
    
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="日志文件路径"
    )
    
    args = parser.parse_args()
    
    if args.api_key:
        os.environ["OPENAI_API_KEY"] = args.api_key
    if args.api_base:
        os.environ["OPENAI_API_BASE"] = args.api_base
    
    setup_logging(level=args.log_level, log_file=args.log_file)
    
    if args.command == "demo":
        quick_start_demo()
    
    elif args.command == "evolve":
        run_continuous_evolution(
            cycles=args.cycles,
            cycle_delay=args.cycle_delay,
            target_skill=args.target,
            auto_apply=not args.no_auto_apply
        )
    
    elif args.command == "diagnose":
        setup_logging(level="INFO")
        config = Config()
        if args.model:
            config.llm.model_name = args.model
        
        agent = create_agent(config)
        
        print("=" * 60)
        print("递归免疫智能体系统 - 自我诊断")
        print("=" * 60)
        print()
        
        diagnosis = agent.self_diagnose()
        
        print("【智能体状态】")
        print(f"  状态: {diagnosis['agent_state']}")
        print(f"  周期计数: {diagnosis['cycle_count']}")
        print()
        
        print("【内存使用】")
        mem = diagnosis['memory_stats']
        print(f"  观察记录: {mem['observations']}")
        print(f"  解释记录: {mem['explanations']}")
        print(f"  问题记录: {mem['questions']}")
        print(f"  经验教训: {mem['lessons']}")
        print()
        
        print("【技能库】")
        skills = diagnosis['skill_library_stats']
        print(f"  总技能数: {skills.get('total_skills', 0)}")
        print(f"  总使用次数: {skills.get('total_usage_count', 0)}")
        print(f"  成功率: {skills.get('overall_success_rate', 0):.2%}")
        print()
        
        print("【检测器统计】")
        detector = diagnosis['detector_stats']
        print(f"  检测器数量: {detector.get('detector_count', 0)}")
        print(f"  总检测次数: {detector.get('total_detections', 0)}")
        print()
        
        print("【重构引擎统计】")
        refactor = diagnosis['refactor_stats']
        print(f"  总重构次数: {refactor.get('total_refactors', 0)}")
        print(f"  成功率: {refactor.get('success_rate', 0):.2%}")
        print()
        
        if diagnosis['recent_cycles']:
            print("【最近周期】")
            for i, cycle in enumerate(diagnosis['recent_cycles'], 1):
                print(f"\n  周期 {i}:")
                print(f"    ID: {cycle.get('cycle_id', 'N/A')}")
                print(f"    成功: {cycle.get('success', False)}")
                print(f"    发现问题: {cycle.get('issues_found', 0)}")
                print(f"    改进率: {cycle.get('improvement_rate', 0):.2%}")
        
        print("\n" + "=" * 60)
        print("诊断完成")
        print("=" * 60)


if __name__ == "__main__":
    main()
