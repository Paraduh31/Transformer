import os
import requests

data_url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
file_path = 'input.txt'

if not os.path.exists(file_path):
    print("Downloading Tiny Shakespeare dataset...")
    response = requests.get(data_url)
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(response.text)
    print(f"Download complete! Saved as {file_path} ({len(response.text)} characters).")
else:
    print("Dataset already exists.")