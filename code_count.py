import os
import transformers

DIRECTORY = "documents/codeparrot_python"

def main():
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        "google/gemma-3-1b-pt",
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
            "google/gemma-3-1b-pt",
            device_map="auto",
            dtype="auto",
        )
    print(model.config.hidden_size)
    with os.scandir(DIRECTORY) as entries:
        total_tokens = 0
        file_count = 0
        max_tokens = 0
        for entry in entries:
            if entry.is_file() and entry.name.endswith(".txt"):
                with open(entry.path, "r") as f:
                    text = f.read()
                    tokens = tokenizer(text, return_tensors="pt")
                    total_tokens += tokens["input_ids"].shape[1]
                    max_tokens = max(max_tokens, tokens["input_ids"].shape[1])
                    file_count += 1
        print(f"Processed {file_count} files with a total of {total_tokens} tokens. Max tokens in a single file: {max_tokens}")
        print(f"Embeddings size would be approximately: {total_tokens * model.config.hidden_size * 4 / (1024**3):.2f} GB")

if __name__ == "__main__":
    main()