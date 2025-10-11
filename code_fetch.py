import os
from datasets import load_dataset
import transformers

MAX_TOKENS = 1000
MAX_DOCUMENTS = 1000
DIRECTORY = "documents/codeparrot_python"

if __name__ == "__main__":
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        "google/gemma-3-1b-pt",
    )

    ds = load_dataset("codeparrot/github-code-clean", "Python-all", streaming=True, split="train")
    id = 0
    os.makedirs(DIRECTORY, exist_ok=True)
    for item in ds:
        assert isinstance(item, dict)
        if item["language"] == "Python":
            text = item["code"][:MAX_TOKENS * 10]
            tokens = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
            text = tokenizer.decode(tokens["input_ids"][0], skip_special_tokens=True)
            with open(os.path.join(DIRECTORY, f"{id:06}.txt"), "w") as f:
                f.write(text)
            id += 1
            if id % 10 == 0:
                print(id)
            if id >= MAX_DOCUMENTS:
                break