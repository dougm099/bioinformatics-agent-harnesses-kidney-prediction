import os
import sys
print("Current working directory:", os.getcwd())
print("Files in current directory:")
for file in os.listdir('.'):
    print(file)