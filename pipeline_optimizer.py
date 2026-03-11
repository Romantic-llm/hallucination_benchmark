import os
import json
import glob
import sys
import argparse
import io
import contextlib
import traceback
from typing import List, Dict, Any, Tuple
from api_client import APIClient

# Try to import gurobipy to check availability
try:
    import gurobipy as gp
    HAS_GUROBI = True
except ImportError:
    HAS_GUROBI = False
    print("Warning: gurobipy not found. Code execution will fail.")

class PipelineOptimizer:
    def __init__(self, data_dir: str, api_client: APIClient, output_dir: str = "results", tolerance: float = 1e-3):
        self.data_dir = data_dir
        self.api_client = api_client
        self.output_dir = output_dir
        self.tolerance = tolerance
        
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

    def load_dataset(self, file_path: str) -> List[Dict[str, Any]]:
        """Loads a JSONL dataset."""
        data = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
        return data

    def execute_code(self, code_str: str) -> Tuple[bool, str, float]:
        """
        Executes the provided Python code (expected to use gurobipy).
        Captures stdout to find 'Final Objective: <value>'.
        
        Returns:
            (success, log_output, objective_value)
        """
        if not HAS_GUROBI:
            return False, "Gurobi not installed", 0.0

        # Capture stdout
        f = io.StringIO()
        
        try:
            with contextlib.redirect_stdout(f):
                exec(code_str, {'__name__': '__main__'})
            
            output = f.getvalue()
            
            # Parse objective value from output
            obj_val = 0.0
            found_obj = False
            
            for line in output.splitlines():
                if "Final Objective:" in line:
                    try:
                        val_str = line.split("Final Objective:")[1].strip()
                        obj_val = float(val_str)
                        found_obj = True
                        break
                    except ValueError:
                        continue
            
            if not found_obj:
                 return False, output + "\nError: Could not parse 'Final Objective'.", 0.0
                 
            return True, output, obj_val
            
        except Exception:
            return False, f.getvalue() + "\n" + traceback.format_exc(), 0.0

    def compare_results(self, predicted: float, actual: float) -> bool:
        """
        Compares predicted objective with actual value using relative error.
        Formula: |(predicted - actual) / (actual + epsilon)| <= tolerance
        """
        epsilon = 1e-9
        # 固定了epsilon为1e-9，可以修改
        try:
            # Avoid division by zero issues if actual is very close to -epsilon
            # The formula provided is | (o - g) / (g + epsilon) |
            relative_error = abs((predicted - actual) / (actual + epsilon))
            return relative_error <= self.tolerance
        except Exception:
            return False

    def run(self, specific_file: str = None, limit: int = None):
        """Runs the pipeline over datasets."""
        
        files = glob.glob(os.path.join(self.data_dir, "*.jsonl"))
        if specific_file:
            files = [specific_file]
            
        total_summary = []

        for file_path in files:
            file_name = os.path.basename(file_path)
            print(f"Processing {file_name} with tolerance {self.tolerance}...")
            
            data = self.load_dataset(file_path)
            if limit:
                data = data[:limit]
            
            correct_count = 0
            
            # Prepare output files
            correct_file = os.path.join(self.output_dir, f"correct_{file_name}")
            wrong_file = os.path.join(self.output_dir, f"wrong_{file_name}")
            
            # Clear file contents
            with open(correct_file, 'w', encoding='utf-8') as f: pass
            with open(wrong_file, 'w', encoding='utf-8') as f: pass

            for i, item in enumerate(data):
                question = item.get('question', '')
                actual_answer = item.get('answer', 0)
                
                try:
                    actual_answer = float(actual_answer)
                except ValueError:
                    pass 
                
                print(f"  Sample {i+1}/{len(data)}: Running...", end="\r")
                
                # 1. Generate Solution
                response = self.api_client.generate_solution(question)
                thoughts = response.get('thoughts', '')
                code = response.get('code', '')
                
                # 2. Execute Code
                success, log, predicted_val = self.execute_code(code)
                
                # 3. Compare Results
                is_correct = False
                if success:
                    is_correct = self.compare_results(predicted_val, actual_answer)
                
                if is_correct:
                    correct_count += 1
                
                # Record result
                result_item = {
                    "index": i,
                    "question": question,
                    "actual_answer": actual_answer,
                    "predicted_answer": predicted_val if success else "Error",
                    "is_correct": is_correct,
                    "execution_success": success,
                    "tolerance_used": self.tolerance,
                    "thoughts": thoughts,
                    "code": code,
                    "execution_log": log
                }
                
                # Streaming write to appropriate file
                target_file = correct_file if is_correct else wrong_file
                with open(target_file, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(result_item, ensure_ascii=False) + "\n")
            
            accuracy = correct_count / len(data) if len(data) > 0 else 0
            print(f"\n  Finished {file_name}. Accuracy: {correct_count}/{len(data)} ({accuracy*100:.2f}%)")
            
            total_summary.append({
                "file": file_name,
                "total": len(data),
                "correct": correct_count,
                "accuracy": accuracy,
                "tolerance": self.tolerance
            })

        # Save summary
        with open(os.path.join(self.output_dir, "summary.json"), 'w', encoding='utf-8') as f:
            json.dump(total_summary, f, indent=2)
            
        print("\nPipeline Complete. Summary:")
        for summary in total_summary:
            print(f"{summary['file']}: {summary['accuracy']*100:.2f}% ({summary['correct']}/{summary['total']})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optimization Pipeline")
    parser.add_argument("--data_dir", type=str, default="data/testset", help="Directory containing JSONL datasets")
    parser.add_argument("--file", type=str, help="Run only on this specific file path")
    parser.add_argument("--limit", type=int, help="Limit number of samples per file for testing")
    parser.add_argument("--model", type=str, default="gpt-4", help="Model name")
    parser.add_argument("--tolerance", type=float, default=1e-3, help="Error tolerance for answer comparison")
    
    args = parser.parse_args()
    
    if not os.getenv("LLM_API_KEY"):
        print("Error: LLM_API_KEY environment variable not set.")
        sys.exit(1)
        
    client = APIClient(model_name=args.model)
    
    optimizer = PipelineOptimizer(
        data_dir=args.data_dir,
        api_client=client,
        output_dir="results",
        tolerance=args.tolerance
    )
    
    optimizer.run(specific_file=args.file, limit=args.limit)
