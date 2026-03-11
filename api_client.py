import os
import json
import requests
from typing import Dict, Any, Optional
os.environ["LLM_API_KEY"] = "sk-37a9670ccee54740a5136e2b123ca466"
class APIClient:
    def __init__(
        self, 
        api_key: Optional[str] = os.getenv("LLM_API_KEY"),
        base_url: str = "https://api.deepseek.com/v1",
        model_name: str = "deepseek-chat",
        temperature: float = 0.0,
        timeout: int = 120
    ):
        self.api_key = api_key or os.getenv("LLM_API_KEY")
        if not self.api_key:
            raise ValueError("API Key must be provided or set in LLM_API_KEY environment variable.")
        
        self.base_url = base_url.rstrip('/')    
        self.model_name = model_name
        self.temperature = temperature
        self.timeout = timeout

    def generate_solution(self, question: str) -> Dict[str, Any]:
        """
        Generates a solution (modeling thought process + Gurobi code) for the given optimization question.
        
        Args:
            question: The optimization problem description.
            
        Returns:
            A dictionary containing "thoughts" and "code".
        """
        system_prompt = """You are an expert in Operations Research and Gurobi optimization.
Your task is to solve the given optimization problem.

**Output Format**:
You must return a strictly valid JSON object with exactly two keys:
1. "thoughts": A string explaining your modeling process (variables, constraints, objective).
2. "code": A string containing the complete, executable Python code using `gurobipy`.

**Code Requirements**:
- Import gurobipy as gp
- Define the model.
- Set up variables, objective, and constraints.
- optimize() the model.
- Print the final objective value in the format: "Final Objective: <value>"
"""
        
        user_prompt = f"Problem: {question}"

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        data = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": self.temperature,
            "response_format": {"type": "json_object"}
        }

        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=data,
                timeout=self.timeout
            )
            response.raise_for_status()
            result = response.json()
            
            content_str = result['choices'][0]['message']['content']
            
            try:
                # Attempt to parse the content as JSON
                parsed_content = json.loads(content_str)
                if "thoughts" not in parsed_content or "code" not in parsed_content:
                    # HEURISTIC: If keys are missing, try to reconstruct or fail
                     raise ValueError("JSON response missing 'thoughts' or 'code' keys.")
                return parsed_content
            except json.JSONDecodeError:
                # Fallback if the model didn't output strict JSON (though response_format should help)
                # For now, just raise, or implementation robust parsing if needed later.
                raise ValueError(f"Failed to parse JSON response: {content_str}")

        except Exception as e:
            print(f"API Call Failed: {e}")
            return {"thoughts": f"Error: {str(e)}", "code": ""}
