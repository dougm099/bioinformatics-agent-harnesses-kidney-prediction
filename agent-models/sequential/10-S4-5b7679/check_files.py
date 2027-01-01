import os
import sys

# List all files in current directory
print("Files in current directory:")
for file in os.listdir('.'):
    print(f"  {file}")