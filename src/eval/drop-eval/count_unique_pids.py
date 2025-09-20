import csv
import os

# Input file path
input_file = os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "human_evals", "DROP-QA-Results.csv")

# Read the CSV file and count unique PIDs
unique_pids = set()

with open(input_file, 'r', encoding='utf-8') as f:
    csv_reader = csv.DictReader(f)
    
    # The correct PID column is "PROLIFIC_PID"
    pid_column = "PROLIFIC_PID"
    
    # Count unique PIDs
    for row in csv_reader:
        if pid_column in row and row[pid_column]:
            unique_pids.add(row[pid_column])

print(f"Number of unique PIDs: {len(unique_pids)}")
print(f"First 5 PIDs (sample): {list(unique_pids)[:5] if len(unique_pids) >= 5 else unique_pids}")