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
        让 LLM 求解优化问题，返回结构化思考过程 + Gurobi 代码。

        Returns:
            {
              "thoughts": {
                "decision_variables": str,
                "objective_function": str,
                "constraints": str
              },
              "code": str
            }
        """
        system_prompt = (
            "You are an expert in Operations Research and mathematical optimization.\n"
            "Your task is to solve the given optimization problem using Gurobi (gurobipy).\n\n"
            "**Thinking Process — MANDATORY ORDER**:\n"
            "You MUST analyze the problem in EXACTLY the following order, with NO deviations:\n"
            "  1. Decision Variables: Identify all decision variables, their types (continuous/integer/binary), "
            "indices, and bounds.\n"
            "  2. Objective Function: Define the objective (minimize/maximize) and express it precisely "
            "in terms of the decision variables defined in step 1.\n"
            "  3. Constraints: List every constraint (equality, inequality, bound) in terms of the "
            "decision variables defined in step 1.\n\n"
            "**Output Format**:\n"
            "Return a strictly valid JSON object with exactly two keys:\n"
            '1. "thoughts": A JSON object with exactly three keys in this order:\n'
            '   - "decision_variables": Your analysis of step 1 above.\n'
            '   - "objective_function": Your analysis of step 2 above.\n'
            '   - "constraints": Your analysis of step 3 above.\n'
            '2. "code": A string containing complete, executable Python code using gurobipy.\n\n'
            "**Code Requirements**:\n"
            "- Import gurobipy as gp\n"
            "- Create and configure the model; suppress solver output: model.Params.OutputFlag = 0\n"
            "- Define all decision variables with proper types and bounds\n"
            "- Set the objective function\n"
            "- Add all constraints\n"
            "- Call model.optimize()\n"
            '- Print the final objective value in EXACTLY this format: "Final Objective: <numeric_value>"\n'
            '- If the model is infeasible or unbounded, print: "Final Objective: infeasible"\n'
        )
        user_prompt = f"Problem:\n{question}"

        result = self._call_api(system_prompt, user_prompt, json_mode=True)

        if "thoughts" not in result or "code" not in result:
            return {"thoughts": {"decision_variables": str(result), "objective_function": "", "constraints": ""}, "code": ""}
        # 兼容旧格式：若 thoughts 是字符串而非对象，包装为对象
        if isinstance(result["thoughts"], str):
            result["thoughts"] = {
                "decision_variables": result["thoughts"],
                "objective_function": "",
                "constraints": "",
            }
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
        thoughts,
        code: str,
        execution_log: str,
        problem_info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        对一道解错的优化题进行幻觉分类。
        严格按照 决策变量 → 目标函数 → 约束条件 的顺序检测，
        仅定位并返回第一个出现的幻觉，后续步骤不予报告。

        Returns:
            {
              "first_error_stage": str,     # 第一个出错阶段："决策变量" / "目标函数" / "约束条件" / "代码执行"
              "primary_category": str,      # 一级分类
              "secondary_category": str,    # 二级分类
              "tertiary_category": str,     # 三级分类
              "explanation": str,           # 错误原因解释
              "confidence": str,            # "high" / "medium" / "low"
            }
        """
        system_prompt = (
            "You are an expert in Operations Research (OR) and LLM hallucination analysis.\n"
            "The LLM you are evaluating was required to generate its reasoning in EXACTLY this order:\n"
            "  Step 1 — Decision Variables\n"
            "  Step 2 — Objective Function\n"
            "  Step 3 — Constraints\n\n"
            "Your task is to inspect the LLM's reasoning STRICTLY in that order and locate the "
            "FIRST step where a hallucination (modeling error) occurs.\n"
            "IMPORTANT: Once you identify the first erroneous step, STOP — do NOT report errors "
            "in subsequent steps.\n\n"
            f"**Hallucination Taxonomy**:\n{self.taxonomy}\n\n"
            "**Output Format** (strictly valid JSON):\n"
            "{\n"
            '  "first_error_stage": "决策变量 / 目标函数 / 约束条件 / 代码执行（选其一）",\n'
            '  "primary_category": "一级分类名称（决策变量建模幻觉 / 目标函数建模幻觉 / 约束条件建模幻觉）",\n'
            '  "secondary_category": "二级分类编号和名称（如 1.2 目标项构成错误）",\n'
            '  "tertiary_category": "三级分类编号和名称（如 1.2.1 关键目标项遗漏）",\n'
            '  "explanation": "2-4句话说明该步骤中出现了什么错误以及为何导致最终答案错误",\n'
            '  "confidence": "high/medium/low"\n'
            "}\n\n"
            "If all three modeling steps are correct and the error is purely a code execution failure "
            "(syntax error, import error, runtime crash, etc.), use:\n"
            '  first_error_stage: "代码执行", primary_category: "代码执行错误", '
            'secondary_category: "N/A", tertiary_category: "N/A".'
        )

        log_excerpt = (execution_log or "")[:2000]

        problem_info_section = ""
        if problem_info:
            problem_info_str = json.dumps(problem_info, ensure_ascii=False, indent=2)
            problem_info_section = (
                f"**Reference Model (problem_info.json from dataset)**:\n"
                f"```json\n{problem_info_str}\n```\n\n"
            )

        # 将结构化 thoughts 格式化为可读文本，方便分类模型审阅
        if isinstance(thoughts, dict):
            thoughts_text = (
                f"[Step 1 — Decision Variables]\n{thoughts.get('decision_variables', '')}\n\n"
                f"[Step 2 — Objective Function]\n{thoughts.get('objective_function', '')}\n\n"
                f"[Step 3 — Constraints]\n{thoughts.get('constraints', '')}"
            )
        else:
            thoughts_text = str(thoughts)

        user_prompt = (
            f"**Problem Description**:\n{question}\n\n"
            f"**Correct Answer (objective value)**: {correct_answer}\n\n"
            f"{problem_info_section}"
            f"**LLM's Structured Modeling Thoughts** (in required order):\n{thoughts_text}\n\n"
            f"**LLM's Generated Code**:\n```python\n{code}\n```\n\n"
            f"**LLM's Predicted Answer**: {predicted_answer}\n\n"
            f"**Code Execution Log**:\n{log_excerpt}\n\n"
            "Please inspect the three modeling steps IN ORDER and identify ONLY the first hallucination. "
            "Do NOT report any errors after the first erroneous step."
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
                result = json.loads(content_str)
                # 确保返回字段包含 first_error_stage
                if "first_error_stage" not in result:
                    result["first_error_stage"] = result.get("primary_category", "未知")
                return result
            except json.JSONDecodeError:
                return self._error_classification(f"JSON parse failed: {content_str[:200]}")

        except Exception as exc:
            print(f"  [ClassifierClient API Error] {type(exc).__name__}: {exc}")
            return self._error_classification(str(exc))

    @staticmethod
    def _error_classification(reason: str) -> Dict[str, Any]:
        return {
            "first_error_stage": "分类API错误",
            "primary_category": "分类API错误",
            "secondary_category": "N/A",
            "tertiary_category": "N/A",
            "explanation": reason,
            "confidence": "low",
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
