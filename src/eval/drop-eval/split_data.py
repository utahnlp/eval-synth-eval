import json
import os
import math

# Input file path
input_file = os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "gen_datasets_drop", "formatted_testdata_drop.json")

# Output directory
output_dir = os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "gen_datasets_drop", "batches")

# Create output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

# Read the input JSON file
with open(input_file, 'r') as f:
    data = json.load(f)

# Calculate the number of batches
batch_size = 1000
num_records = len(data)
num_batches = math.ceil(num_records / batch_size)

print(f"Total records: {num_records}")
print(f"Splitting into {num_batches} batches of {batch_size} records each")

# Split the data into batches and save each batch
for i in range(num_batches):
    start_idx = i * batch_size
    end_idx = min((i + 1) * batch_size, num_records)
    batch_data = data[start_idx:end_idx]
    
    output_file = os.path.join(output_dir, f"batch_{i+1:03d}.json")
    with open(output_file, 'w') as f:
        json.dump(batch_data, f, indent=2)
    
    print(f"Created batch {i+1}/{num_batches}: {output_file} with {len(batch_data)} records")

print("Splitting complete.")