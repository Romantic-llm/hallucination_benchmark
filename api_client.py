import os
import json
import requests
from typing import Dict, Any, Optional
from pathlib import Path

# 默认 API Key（可被环境变量覆盖）
os.environ.setdefault("LLM_API_KEY", "sk-37a9670ccee54740a5136e2b123ca466")

HALLUCINATION_TAXONOMY_PATH = Path(__file__).parent / "幻觉分类.md"


class SolverClient:
    """调用 LLM 求解优化问题，保留思考过程和 Gurobi 代码。"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://api.deepseek.com/v1",
        model_name: str = "deepseek-chat",
        temperature: float = 0.0,
        timeout: int = 180,
    ):
        self.api_key = api_key or os.getenv("LLM_API_KEY") or os.getenv("SOLVER_API_KEY")
        if not self.api_key:
            raise ValueError("API Key must be provided or set via LLM_API_KEY / SOLVER_API_KEY env var.")
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.temperature = temperature
        self.timeout = timeout

    def generate_solution(self, question: str) -> Dict[str, Any]:
        """
        让 LLM 求解优化问题，返回思考过程 + Gurobi 代码。

        Returns:
            {"thoughts": str, "code": str}
        """
        system_prompt = (
            "You are an expert in Operations Research and mathematical optimization.\n"
            "Your task is to solve the given optimization problem using Gurobi (gurobipy).\n\n"
            "**Output Format**:\n"
            "Return a strictly valid JSON object with exactly two keys:\n"
            '1. "thoughts": A string explaining your modeling process step by step '
            "(variables, constraints, objective function, key insights).\n"
            '2. "code": A string containing complete, executable Python code using gurobipy.\n\n'
            "**Code Requirements**:\n"
            "- Import gurobipy as gp\n"
            "- Create and configure the model; suppress solver output: model.Params.OutputFlag = 0\n"
            "- Define all decision variables with proper types and bounds\n"
            "- Add all constraints\n"
            "- Set the objective function\n"
            "- Call model.optimize()\n"
            '- Print the final objective value in EXACTLY this format: "Final Objective: <numeric_value>"\n'
            '- If the model is infeasible or unbounded, print: "Final Objective: infeasible"\n'
        )
        user_prompt = f"Problem:\n{question}"

        result = self._call_api(system_prompt, user_prompt, json_mode=True)

        if "thoughts" not in result or "code" not in result:
            return {"thoughts": str(result), "code": ""}
        return result

    def _call_api(
        self, system_prompt: str, user_prompt: str, json_mode: bool = False
    ) -> Dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        data: Dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
        }
        if json_mode:
            data["response_format"] = {"type": "json_object"}

        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=data,
                timeout=self.timeout,
            )
            response.raise_for_status()
            content_str = response.json()["choices"][0]["message"]["content"]

            if json_mode:
                try:
                    return json.loads(content_str)
                except json.JSONDecodeError:
                    # 尝试从 markdown 代码块中提取 JSON
                    import re
                    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content_str, re.DOTALL)
                    if match:
                        return json.loads(match.group(1))
                    raise ValueError(f"Failed to parse JSON response: {content_str[:300]}")
            return {"content": content_str}

        except Exception as exc:
            print(f"  [SolverClient API Error] {type(exc).__name__}: {exc}")
            return {"thoughts": f"Error: {exc}", "code": ""}


class ClassifierClient:
    """调用固定 LLM 对错误答案进行幻觉分类。"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://api.deepseek.com/v1",
        model_name: str = "deepseek-chat",
        temperature: float = 0.0,
        timeout: int = 180,
    ):
        self.api_key = api_key or os.getenv("LLM_API_KEY") or os.getenv("CLASSIFIER_API_KEY")
        if not self.api_key:
            raise ValueError("API Key must be provided or set via LLM_API_KEY / CLASSIFIER_API_KEY env var.")
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.temperature = temperature
        self.timeout = timeout

        # 读取幻觉分类文档
        if HALLUCINATION_TAXONOMY_PATH.exists():
            with open(HALLUCINATION_TAXONOMY_PATH, "r", encoding="utf-8") as f:
                self.taxonomy = f.read()
        else:
            self.taxonomy = "（幻觉分类文档未找到）"

    def classify_hallucination(
        self,
        question: str,
        correct_answer,
        predicted_answer,
        thoughts: str,
        code: str,
        execution_log: str,
        problem_info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        对一道解错的优化题进行幻觉分类。

        Returns:
            {
              "primary_category": str,      # 一级分类
              "secondary_category": str,    # 二级分类
              "tertiary_category": str,     # 三级分类
              "explanation": str,           # 错误原因解释
              "confidence": str,            # "high" / "medium" / "low"
              "multiple_errors": list       # 若存在多处错误，列出其他分类
            }
        """
        system_prompt = (
            "You are an expert in Operations Research (OR) and LLM hallucination analysis.\n"
            "Analyze why an LLM's solution to an optimization problem is incorrect, "
            "and classify the error according to the provided hallucination taxonomy.\n\n"
            f"**Hallucination Taxonomy**:\n{self.taxonomy}\n\n"
            "**Output Format** (strictly valid JSON):\n"
            "{\n"
            '  "primary_category": "一级分类名称（目标函数建模幻觉 / 决策变量建模幻觉 / 约束条件建模幻觉）",\n'
            '  "secondary_category": "二级分类编号和名称（如 1.2 目标项构成错误）",\n'
            '  "tertiary_category": "三级分类编号和名称（如 1.2.1 关键目标项遗漏）",\n'
            '  "explanation": "2-4句话说明为什么该代码会产生这种错误",\n'
            '  "confidence": "high/medium/low",\n'
            '  "multiple_errors": ["其他错误分类（若存在），否则为空列表"]\n'
            "}\n\n"
            "If the error is purely a code execution failure (syntax error, import error, etc.) "
            "unrelated to modeling, use primary_category: \"代码执行错误\", "
            'secondary_category and tertiary_category: "N/A".'
        )

        log_excerpt = (execution_log or "")[:2000]

        problem_info_section = ""
        if problem_info:
            problem_info_str = json.dumps(problem_info, ensure_ascii=False, indent=2)
            problem_info_section = (
                f"**Reference Model (problem_info.json from dataset)**:\n"
                f"```json\n{problem_info_str}\n```\n\n"
            )

        user_prompt = (
            f"**Problem Description**:\n{question}\n\n"
            f"**Correct Answer (objective value)**: {correct_answer}\n\n"
            f"{problem_info_section}"
            f"**LLM's Modeling Thoughts**:\n{thoughts}\n\n"
            f"**LLM's Generated Code**:\n```python\n{code}\n```\n\n"
            f"**LLM's Predicted Answer**: {predicted_answer}\n\n"
            f"**Code Execution Log**:\n{log_excerpt}\n\n"
            "Please classify the hallucination type."
        )

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        data: Dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
        }

        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=data,
                timeout=self.timeout,
            )
            response.raise_for_status()
            content_str = response.json()["choices"][0]["message"]["content"]

            try:
                return json.loads(content_str)
            except json.JSONDecodeError:
                return self._error_classification(f"JSON parse failed: {content_str[:200]}")

        except Exception as exc:
            print(f"  [ClassifierClient API Error] {type(exc).__name__}: {exc}")
            return self._error_classification(str(exc))

    @staticmethod
    def _error_classification(reason: str) -> Dict[str, Any]:
        return {
            "primary_category": "分类API错误",
            "secondary_category": "N/A",
            "tertiary_category": "N/A",
            "explanation": reason,
            "confidence": "low",
            "multiple_errors": [],
        }


# ── 向后兼容：保留原 APIClient 类 ────────────────────────────────────────
class APIClient(SolverClient):
    """向后兼容包装，新代码请使用 SolverClient。"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://api.deepseek.com/v1",
        model_name: str = "deepseek-chat",
        temperature: float = 0.0,
        timeout: int = 120,
    ):
        super().__init__(
            api_key=api_key or os.getenv("LLM_API_KEY"),
            base_url=base_url,
            model_name=model_name,
            temperature=temperature,
            timeout=timeout,
        )
