"""
交互式运行入口 — NLP4LP 幻觉基准测试流水线

运行方式：
    python run_interactive.py

也可以直接使用命令行参数（参见 pipeline_optimizer.py --help）：
    python pipeline_optimizer.py --solver-model deepseek-chat --limit 10
"""

import os
import sys

from api_client import ClassifierClient, SolverClient
from pipeline_optimizer import NLP4LP_DATASET, NLP4LPPipeline


def prompt(msg: str, default: str = "") -> str:
    """带默认值的输入提示。"""
    hint = f" [{default}]" if default else ""
    value = input(f"{msg}{hint}: ").strip()
    return value or default


def main() -> None:
    print("=" * 55)
    print("  NLP4LP 幻觉基准测试流水线  —  交互式配置")
    print("=" * 55)
    print()
    print("流程概览：")
    print("  1. 加载 NLP4LP 优化题目（data/testset/nlp4lp.jsonl）")
    print("  2. 求解模型生成思考过程 + Gurobi 代码")
    print("  3. 执行 Python/Gurobi 求解，比较与正确答案")
    print("  4. 答案错误时，分类模型对幻觉类型分类")
    print("  5. 输出 results/{求解模型名}.json")
    print()

    # ── 求解模型配置 ──────────────────────────────────────────────────────
    print("── 求解模型配置 ────────────────────────────────────────")
    default_key = os.getenv("LLM_API_KEY", "sk-37a9670ccee54740a5136e2b123ca466")
    solver_key = prompt("求解模型 API Key", default_key)
    solver_url = prompt("求解模型 Base URL", "https://api.deepseek.com/v1")
    solver_model = prompt("求解模型名称", os.getenv("SOLVER_MODEL", "deepseek-chat"))
    print()

    # ── 分类模型配置（固定）──────────────────────────────────────────────
    print("── 分类模型配置（固定，用于幻觉分类）────────────────────")
    cls_key = prompt("分类模型 API Key", os.getenv("CLASSIFIER_API_KEY", default_key))
    cls_url = prompt("分类模型 Base URL", "https://api.deepseek.com/v1")
    cls_model = prompt("分类模型名称", os.getenv("CLASSIFIER_MODEL", "deepseek-chat"))
    print()

    # ── 运行配置 ───────────────────────────────────────────────────────────
    print("── 运行配置 ─────────────────────────────────────────────")
    tol_str = prompt("答案比较容差（相对误差，论文默认 1e-4）", "1e-4")
    try:
        tolerance = float(tol_str)
    except ValueError:
        print("  无效容差，使用默认值 1e-4。")
        tolerance = 1e-4

    limit_str = prompt("最多处理题目数（回车=全部）", "")
    limit = int(limit_str) if limit_str else None

    resume_str = prompt("是否从已有结果继续（y/N）", "N").lower()
    resume = resume_str == "y"
    print()

    # ── 初始化并运行 ───────────────────────────────────────────────────────
    print("正在初始化流水线...")
    try:
        solver = SolverClient(
            api_key=solver_key,
            base_url=solver_url,
            model_name=solver_model,
        )
        classifier = ClassifierClient(
            api_key=cls_key,
            base_url=cls_url,
            model_name=cls_model,
        )
        pipeline = NLP4LPPipeline(
            solver_client=solver,
            classifier_client=classifier,
            output_dir="results",
            tolerance=tolerance,
            dataset_path=NLP4LP_DATASET,
        )
    except ValueError as exc:
        print(f"\n初始化失败：{exc}")
        sys.exit(1)

    print("启动流水线...\n")
    try:
        results, summary = pipeline.run(limit=limit, resume=resume)
    except KeyboardInterrupt:
        print("\n\n用户中断。已保存当前进度至 results/ 目录。")
        sys.exit(0)

    print(f"\n完成！结果已保存至 results/{solver_model.replace('/', '-').replace(':', '-')}.json")


if __name__ == "__main__":
    main()
