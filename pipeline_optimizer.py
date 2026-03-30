"""
NLP4LP 幻觉基准测试流水线

流程：
  1. 加载 NLP4LP 数据集（data/testset/nlp4lp.jsonl）
  2. 调用求解模型生成思考过程 + Gurobi 代码
  3. 执行 Gurobi 代码，获取目标值
  4. 与正确答案比较
  5. 若答案错误，调用分类模型对幻觉类型进行分类
  6. 将所有结果保存到 results/{模型名}.json
"""

import argparse
import contextlib
import io
import json
import os
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

from api_client import APIClient, ClassifierClient, SolverClient

try:
    import gurobipy  # noqa: F401
    HAS_GUROBI = True
except ImportError:
    HAS_GUROBI = False
    print("Warning: gurobipy not installed. Code execution will fail.")

NLP4LP_DATASET = os.path.join("data", "testset", "nlp4lp.jsonl")


class NLP4LPPipeline:
    """
    评测流水线：针对 NLP4LP 数据集，求解 → 执行 → 比较 → 幻觉分类。
    """

    def __init__(
        self,
        solver_client: SolverClient,
        classifier_client: ClassifierClient,
        output_dir: str = "results",
        tolerance: float = 1e-4,
        dataset_path: str = NLP4LP_DATASET,
    ):
        self.solver_client = solver_client
        self.classifier_client = classifier_client
        self.output_dir = output_dir
        self.tolerance = tolerance
        self.dataset_path = dataset_path
        os.makedirs(output_dir, exist_ok=True)

    # ── 数据加载 ────────────────────────────────────────────────────────────

    def load_dataset(self) -> List[Dict[str, Any]]:
        """从 JSONL 文件加载 NLP4LP 数据集。"""
        data: List[Dict[str, Any]] = []
        with open(self.dataset_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
        print(f"已加载 {len(data)} 道题目：{self.dataset_path}")
        return data

    # ── problem_info 加载 ────────────────────────────────────────────────────

    def load_problem_info(self, ori: str) -> Optional[Dict[str, Any]]:
        """
        根据数据集条目的 ori 字段加载对应的 problem_info.json。

        ori 格式示例："14_nlp4lp" → NLP4LP/data/14/problem_info.json
        """
        if not ori:
            return None
        folder = ori.split("_")[0]
        path = os.path.join("NLP4LP", "data", folder, "problem_info.json")
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    # ── 代码执行 ────────────────────────────────────────────────────────────

    def execute_code(self, code_str: str) -> Tuple[bool, str, float]:
        """
        执行 LLM 生成的 Python/Gurobi 代码，解析目标值。

        Returns:
            (success, log, objective_value)
        """
        if not HAS_GUROBI:
            return False, "gurobipy 未安装", 0.0
        if not code_str or not code_str.strip():
            return False, "代码为空", 0.0

        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                exec(code_str, {"__name__": "__main__"})  # noqa: S102

            output = buf.getvalue()
            for line in output.splitlines():
                if "Final Objective:" in line:
                    val_str = line.split("Final Objective:")[1].strip()
                    if val_str.lower() == "infeasible":
                        return False, output + "\n模型不可行。", 0.0
                    try:
                        return True, output, float(val_str)
                    except ValueError:
                        continue
            return False, output + "\n错误：无法解析 'Final Objective: <数值>'。", 0.0

        except Exception:
            return False, buf.getvalue() + "\n" + traceback.format_exc(), 0.0

    # ── 答案比较 ────────────────────────────────────────────────────────────

    def compare_results(self, predicted: float, actual: float) -> bool:
        """论文评测指标：|(o - g) / (g + ε)| ≤ 10^-4，ε 为极小正数防止除零。"""
        try:
            return abs((predicted - actual) / (actual + 1e-9)) <= self.tolerance
        except Exception:
            return False

    # ── 主流程 ──────────────────────────────────────────────────────────────

    def run(
        self,
        limit: Optional[int] = None,
        start_from: int = 0,
        resume: bool = False,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        运行完整流水线。

        Args:
            limit:      最多处理的题目数量（None = 全部）
            start_from: 从第几道题开始（按列表序号，0-based）
            resume:     是否从已有结果继续（跳过已处理的题目）

        Returns:
            (results_list, summary_dict)
        """
        data = self.load_dataset()
        if limit:
            data = data[:limit]

        # 输出文件以求解模型命名
        safe_name = self.solver_client.model_name.replace("/", "-").replace(":", "-")
        output_file = os.path.join(self.output_dir, f"{safe_name}.json")

        # 断点续跑：加载已有结果
        results: List[Dict[str, Any]] = []
        processed_indices: set = set()

        if resume and os.path.exists(output_file):
            try:
                with open(output_file, "r", encoding="utf-8") as f:
                    results = json.load(f)
                processed_indices = {r["index"] for r in results}
                print(f"续跑模式：已加载 {len(results)} 条已有结果。")
            except (json.JSONDecodeError, KeyError):
                results = []
                print("无法读取已有结果，从头开始。")

        correct_count = sum(1 for r in results if r.get("is_correct", False))

        print(f"\n求解模型：{self.solver_client.model_name}")
        print(f"分类模型：{self.classifier_client.model_name}")
        print(f"数据集  ：{self.dataset_path}（{len(data)} 道题）")
        print(f"容差    ：{self.tolerance}")
        print(f"输出文件：{output_file}")
        print("=" * 60)

        for i, item in enumerate(data):
            if i < start_from:
                continue

            item_index = item.get("index", i)
            if item_index in processed_indices:
                continue

            question = item.get("question", "")
            correct_answer = item.get("answer", 0)
            ori = item.get("ori", "")

            try:
                correct_answer = float(correct_answer)
            except (ValueError, TypeError):
                pass

            total_so_far = len(results) + 1
            print(f"\n[{total_so_far}/{len(data)}] 题目索引={item_index}  ori={ori}")

            # ── Step 1：调用求解模型 ─────────────────────────────────────
            print(f"  [1/3] 调用求解模型 ({self.solver_client.model_name})...", end="", flush=True)
            t0 = time.time()
            response = self.solver_client.generate_solution(question)
            thoughts: str = response.get("thoughts", "")
            code: str = response.get("code", "")
            print(f" 完成（{time.time() - t0:.1f}s）")

            # ── Step 2：执行代码 ─────────────────────────────────────────
            print("  [2/3] 执行 Gurobi 代码...", end="", flush=True)
            t1 = time.time()
            success, log, predicted_val = self.execute_code(code)
            print(f" 完成（{time.time() - t1:.1f}s）")

            # ── Step 3：比较结果 ─────────────────────────────────────────
            is_correct = success and self.compare_results(predicted_val, correct_answer)
            if is_correct:
                correct_count += 1
                print(
                    f"  结果：✓ 正确  "
                    f"（预测={predicted_val:.6g}，正确={correct_answer:.6g}）"
                )
            else:
                pred_display = "执行失败" if not success else f"{predicted_val:.6g}"
                print(
                    f"  结果：✗ 错误  "
                    f"（预测={pred_display}，正确={correct_answer:.6g}）"
                )

            # ── Step 4：幻觉分类（仅在答案错误时）───────────────────────
            hallucination_classification: Optional[Dict[str, Any]] = None
            if not is_correct:
                print(
                    f"  [3/3] 调用分类模型 ({self.classifier_client.model_name})...",
                    end="",
                    flush=True,
                )
                t2 = time.time()
                problem_info = self.load_problem_info(ori)
                hallucination_classification = self.classifier_client.classify_hallucination(
                    question=question,
                    correct_answer=correct_answer,
                    predicted_answer=predicted_val if success else "execution_failed",
                    thoughts=thoughts,
                    code=code,
                    execution_log=log,
                    problem_info=problem_info,
                )
                print(f" 完成（{time.time() - t2:.1f}s）")
                first_stage = hallucination_classification.get("first_error_stage", "未知")
                primary = hallucination_classification.get("primary_category", "未知")
                tertiary = hallucination_classification.get("tertiary_category", "N/A")
                print(f"  首个错误阶段：{first_stage}")
                print(f"  分类结果：{primary}  >  {tertiary}")

            # ── 记录结果 ─────────────────────────────────────────────────
            result_item: Dict[str, Any] = {
                "index": item_index,
                "ori": ori,
                "question": question,
                "correct_answer": correct_answer,
                "predicted_answer": predicted_val if success else "execution_failed",
                "is_correct": is_correct,
                "execution_success": success,
                "tolerance_used": self.tolerance,
                "solver_model": self.solver_client.model_name,
                "thoughts": thoughts,
                "code": code,
                "execution_log": log,
                "hallucination_classification": hallucination_classification,
            }

            results.append(result_item)

            # 每道题处理完后立即保存（防止中途中断丢失数据）
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

        # ── 汇总统计 ────────────────────────────────────────────────────────
        total = len(results)
        wrong_count = total - correct_count
        accuracy = correct_count / total if total > 0 else 0.0

        print("\n" + "=" * 60)
        print("流水线完成！")
        print(f"总题数：{total}  正确：{correct_count}  错误：{wrong_count}")
        print(f"准确率：{accuracy * 100:.2f}%")
        print(f"结果已保存至：{output_file}")

        summary = {
            "solver_model": self.solver_client.model_name,
            "classifier_model": self.classifier_client.model_name,
            "dataset": self.dataset_path,
            "total": total,
            "correct": correct_count,
            "wrong": wrong_count,
            "accuracy": accuracy,
            "tolerance": self.tolerance,
        }

        summary_file = os.path.join(self.output_dir, f"{safe_name}_summary.json")
        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        return results, summary


# ── 向后兼容：保留旧 PipelineOptimizer 类名 ─────────────────────────────────
class PipelineOptimizer(NLP4LPPipeline):
    """向后兼容包装，新代码请使用 NLP4LPPipeline。"""

    def __init__(
        self,
        data_dir: str = "data/testset",
        api_client: Optional[APIClient] = None,
        output_dir: str = "results",
        tolerance: float = 1e-4,
    ):
        solver = api_client or SolverClient()
        classifier = ClassifierClient()
        super().__init__(
            solver_client=solver,
            classifier_client=classifier,
            output_dir=output_dir,
            tolerance=tolerance,
            dataset_path=NLP4LP_DATASET,
        )

    def run(self, specific_file=None, limit=None, **kwargs):  # type: ignore[override]
        return super().run(limit=limit)


# ── 命令行入口 ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="NLP4LP 幻觉基准测试流水线",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--solver-model", default="deepseek-chat", help="求解模型名称")
    parser.add_argument("--solver-api-key", default=None, help="求解模型 API Key（默认读取 LLM_API_KEY）")
    parser.add_argument("--solver-base-url", default="https://api.deepseek.com/v1", help="求解模型 API Base URL")
    parser.add_argument("--cls-model", default="deepseek-chat", help="分类模型名称（固定）")
    parser.add_argument("--cls-api-key", default=None, help="分类模型 API Key（默认读取 LLM_API_KEY）")
    parser.add_argument("--cls-base-url", default="https://api.deepseek.com/v1", help="分类模型 API Base URL")
    parser.add_argument("--dataset", default=NLP4LP_DATASET, help="NLP4LP 数据集路径")
    parser.add_argument("--tolerance", type=float, default=1e-4, help="答案比较容差（论文默认 1e-4）")
    parser.add_argument("--limit", type=int, default=None, help="最多处理的题目数量")
    parser.add_argument("--start-from", type=int, default=0, help="从第几道题开始（0-based）")
    parser.add_argument("--resume", action="store_true", help="从已有结果继续（跳过已处理题目）")
    parser.add_argument("--output-dir", default="results", help="输出目录")

    args = parser.parse_args()

    solver = SolverClient(
        api_key=args.solver_api_key,
        base_url=args.solver_base_url,
        model_name=args.solver_model,
    )
    classifier = ClassifierClient(
        api_key=args.cls_api_key,
        base_url=args.cls_base_url,
        model_name=args.cls_model,
    )
    pipeline = NLP4LPPipeline(
        solver_client=solver,
        classifier_client=classifier,
        output_dir=args.output_dir,
        tolerance=args.tolerance,
        dataset_path=args.dataset,
    )
    pipeline.run(limit=args.limit, start_from=args.start_from, resume=args.resume)
