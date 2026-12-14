'''
Run:
uv run cs336_basics/experiment1_tokenize_sample_10_docs_tinystories_openwebtext.py
'''

from cs336_basics.bpe_tokenizer.class_bpe_tokenizer import BpeTokenizer
import time

num_samples = 10

def load(file_path):
    boundary_bytes = b"<|endoftext|>"

    with open(file_path, mode="rb") as f:
        text_bytes = b""
        chunk_size = len(boundary_bytes)
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            text_bytes += chunk
            if text_bytes.count(boundary_bytes) >= num_samples:
                break
            
    pos = text_bytes.rfind(boundary_bytes)
    text_str = text_bytes[:pos+len(boundary_bytes)]

    return text_str

if __name__ == "__main__": 

    text_tiny_bytes = load(r"data\TinyStoriesV2-GPT4-valid.txt")
    text_owt_bytes = load(r"data\owt_valid.txt")

    text_tiny = text_tiny_bytes.decode("utf-8")
    text_owt = text_owt_bytes.decode("utf-8")

    tokenizer_tiny = BpeTokenizer.from_files(r"data\tokenizer_TinyStoriesV2-GPT4-train\tokenizer.json")
    tokenizer_owt = BpeTokenizer.from_files(r"data\tokenizer_owt_train\tokenizer.json")

    t1 = time.perf_counter()
    id_sequence_tiny = tokenizer_tiny.encode(text_tiny)
    t2 = time.perf_counter()
    id_sequence_owt = tokenizer_owt.encode(text_owt)
    t3 = time.perf_counter()
    id_sequence_owt_using_tokenizer_tiny = tokenizer_tiny.encode(text_owt)

    compression_ratio_tiny = len(text_tiny_bytes)/len(id_sequence_tiny)
    compression_ratio_owt = len(text_owt_bytes)/len(id_sequence_owt)
    compression_ratio_owt_using_tokenizer_tiny = len(text_owt_bytes)/len(id_sequence_owt_using_tokenizer_tiny)

    print("\nCompression Ratio (bytes/token):")
    print(f"TinyStories: {compression_ratio_tiny}")
    print(f"OpenWebText: {compression_ratio_owt}")
    print(f"OpenWebText using TinyStories' tokenizer: {compression_ratio_owt_using_tokenizer_tiny}")

    throughput_tokenizer_tiny = len(text_tiny_bytes) / (t2-t1)
    throughput_tokenizer_owt = len(text_owt_bytes) / (t3-t2)
    
    print("\nTokenizer Throughput (bytes/second):")
    print(f"TinyStories' tokenizer: {throughput_tokenizer_tiny}")
    print(f"OpenWebText's tokenizer: {throughput_tokenizer_owt}")


### Results1：
# Compression Ratio (bytes/token):
# TinyStories: 3.9421756414889773
# OpenWebText: 4.488510336261201
# OpenWebText using TinyStories' tokenizer: 3.395074156096906

# Tokenizer Throughput (bytes/second):
# TinyStories' tokenizer: 506510.1517280815
# OpenWebText's tokenizer: 497466.9400388619


### Results2：
# Compression Ratio (bytes/token):
# TinyStories: 3.9421756414889773
# OpenWebText: 4.488510336261201
# OpenWebText using TinyStories' tokenizer: 3.395074156096906

# Tokenizer Throughput (bytes/second):
# TinyStories' tokenizer: 907646.0939882436
# OpenWebText's tokenizer: 711218.9558509236


### Results3：
# Compression Ratio (bytes/token):
# TinyStories: 3.9421756414889773
# OpenWebText: 4.488510336261201
# OpenWebText using TinyStories' tokenizer: 3.395074156096906

# Tokenizer Throughput (bytes/second):
# TinyStories' tokenizer: 944186.6907742673
# OpenWebText's tokenizer: 706942.400766214
            