import os
import glob
import sys
from pipeline_optimizer import PipelineOptimizer, APIClient

def get_user_input():
    print("Optimization Pipeline - Interactive Mode")
    print("========================================")
    
    # 1. List Datasets
    data_dir = "data/testset"
    files = sorted(glob.glob(os.path.join(data_dir, "*.jsonl")))
    
    if not files:
        print(f"No .jsonl files found in {data_dir}.")
        return None
        
    print(f"\nAvailable Datasets in {data_dir}:")
    for i, file_path in enumerate(files):
        print(f"{i + 1}. {os.path.basename(file_path)}")
        
    # 2. Select Dataset
    while True:
        try:
            choice = input("\nSelect a dataset number (or 'all' to run all): ").strip()
            if choice.lower() == 'all':
                selected_file = None
                print("Selected: ALL datasets")
                break
            
            idx = int(choice) - 1
            if 0 <= idx < len(files):
                selected_file = files[idx]
                print(f"Selected: {os.path.basename(selected_file)}")
                break
            else:
                print("Invalid number. Please try again.")
        except ValueError:
            print("Invalid input. Please enter a number or 'all'.")

    # 3. Set Tolerance
    while True:
        try:
            tol_input = input("\nEnter error threshold (default 1e-4 per image): ").strip()
            if not tol_input:
                tolerance = 1e-4
            else:
                tolerance = float(tol_input)
            print(f"Tolerance set to: {tolerance}")
            break
        except ValueError:
            print("Invalid number. Please enter a decimal value (e.g., 0.01, 1e-3).")

    # 4. Limit (Optional)
    limit = None
    print("\n[Optional] How many questions to test?")
    limit_str = input("Press Enter to run ALL, or type a number (e.g. 5): ").strip()
    if limit_str:
        try:
            limit = int(limit_str)
        except ValueError:
            print("Invalid limit. Running with no limit.")
            
    return selected_file, tolerance, limit

def main():
    if not os.getenv("LLM_API_KEY"):
        print("Error: LLM_API_KEY environment variable not set.")
        print("Please export LLM_API_KEY='your-key' before running this script.")
        return

    params = get_user_input()
    if not params:
        return
        
    selected_file, tolerance, limit = params
    
    print("\nInitializing Pipeline...")
    try:
        # Default model to gpt-4 or read from env if needed, keeping simple for interactive
        client = APIClient() 
        optimizer = PipelineOptimizer(
            data_dir="data/testset",
            api_client=client,
            output_dir="results",
            tolerance=tolerance
        )
        
        print("\nStarting execution...")
        optimizer.run(specific_file=selected_file, limit=limit)
        
        print("\nDone! Results saved in 'results/' directory.")
        
    except Exception as e:
        print(f"\nAn error occurred: {e}")

if __name__ == "__main__":
    main()
