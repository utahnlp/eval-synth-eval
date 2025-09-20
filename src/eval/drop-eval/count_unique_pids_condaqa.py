import csv
import os

# Input file path
input_file = os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "human_evals", "CondaQA-Question-Annotation-Final_February 10, 2025_17.05.csv")

# Read the CSV file and count unique PIDs
unique_pids = set()

with open(input_file, 'r', encoding='utf-8') as f:
    csv_reader = csv.DictReader(f)
    
    # First, let's check the column names
    columns = csv_reader.fieldnames
    print(f"Available columns: {columns}")
    
    # Look for columns containing 'pid', 'PID', 'id', or 'ID'
    pid_columns = [col for col in columns if 'pid' in col.lower() or ('id' in col.lower() and 'prolific' in col.lower())]
    
    if pid_columns:
        pid_column = pid_columns[0]
        print(f"Using column '{pid_column}' as PID column")
    else:
        print("No suitable PID column found. Looking for any ID column...")
        id_columns = [col for col in columns if 'id' in col.lower()]
        if id_columns:
            pid_column = id_columns[0]
            print(f"Using column '{pid_column}' as ID column")
        else:
            print("No ID column found")
            exit(1)
    
    # Count unique PIDs, excluding headers or invalid values
    for row in csv_reader:
        if pid_column in row and row[pid_column]:
            pid = row[pid_column].strip()
            # Skip "PROLIFIC_PID" and other obvious non-PID values
            if pid != "PROLIFIC_PID" and not pid.startswith("{") and not pid.startswith("["):
                unique_pids.add(pid)

print(f"Number of unique PIDs: {len(unique_pids)}")
print(f"First 5 PIDs (sample): {list(unique_pids)[:5] if len(unique_pids) >= 5 else unique_pids}")