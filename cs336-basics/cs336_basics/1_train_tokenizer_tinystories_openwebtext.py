'''
Run:
uv run cs336_basics/1_train_tokenizer_tinystories_openwebtext.py
'''


import json
import os
from memory_profiler import memory_usage
from cs336_basics.bpe_tokenizer.train_bpe_tokenizer import train_bpe_tokenizer


def save_roughly(vocab, merges, save_path):

    os.makedirs(save_path, exist_ok=True)
    vocab_path = save_path + "/vocab.json"
    merges_path = save_path + "/merges.txt"

    vocab_readable = {}
    for idx, token_bytes in vocab.items():
        try:
            token_str = token_bytes.decode("utf-8")
        except UnicodeDecodeError:
            token_str = token_bytes.hex()

        vocab_readable[str(idx)] = token_str
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(
            vocab_readable,
            f,
            ensure_ascii=False,
            indent=2
        )

    with open(merges_path, "w", encoding="utf-8") as f:
        for a, b in merges:
            try:
                a = a.decode("utf-8")
            except:
                a = a.hex()
            try:
                b = b.decode("utf-8")
            except:
                b = b.hex()
            f.write(f"{a} {b}\n")


def main(data_path,save_path,save_tokenizer_path,vocab_size,num_chunks):

    def train():
        vocab, merges = train_bpe_tokenizer(
            data_path,
            vocab_size,
            special_tokens=["<|endoftext|>"],
            chunk_boundaries="<|endoftext|>",
            num_chunks = num_chunks,
            print_elapsed_time = True,
            save_tokenizer_path = save_tokenizer_path,
        )
        return vocab, merges

    peak_mem, (vocab, merges) = memory_usage(
        (train,),
        retval=True,
        max_usage=True,
        multiprocess=True,
        interval=0.1,
    )

    print("")
    print(f"Peak memory: {peak_mem * 1024**2 / 1000**3:.2f} GB")
    print("Longest token:", max(vocab.values(), key=len))

    save_roughly(vocab, merges, save_path)
    print(f"Saved roughly readable tokenizer files: {save_path}")


if __name__ == "__main__": 

    # TinyStories
    main(
        data_path="data/TinyStoriesV2-GPT4-train.txt",
        save_path="data/roughly_readable_tokenizer/TinyStoriesV2-GPT4-train",
        save_tokenizer_path="data/tokenizer_TinyStoriesV2-GPT4-train",
        vocab_size=10000,
        num_chunks=8,
    )

    # OpenWebText
    main(
        data_path="data/owt_train.txt",
        save_path="data/roughly_readable_tokenizer/owt_train",
        save_tokenizer_path="data/tokenizer_owt_train",
        vocab_size=32000,
        num_chunks=16,
    )



### TinyStories results:
# ============================================================
#                    BPE Tokenizer Training                   
# ============================================================
# [0/3] Initializing vocabulary...
# [1/3] Pre-tokenizing in parallel...
# [2/3] Computing BPE merges...
# Building vocab: 100%|████████████████████████████████████████████████████████████| 10000/10000 [00:01<00:00, 6849.07it/s]
# [3/3] Training completed.
# Tokenizer saved to: data/tokenizer_TinyStoriesV2-GPT4-train\tokenizer.json

# Elapsed Time
# ----------------------------------------
# Initialize vocabulary  : 0.0000 min
# Pre-tokenize (parallel): 0.6151 min
# Compute BPE merges     : 0.0276 min
# ----------------------------------------
# Total elapsed time     : 0.6427 min

# Peak memory: 0.12 GB
# Longest token: b' accomplishment'
# Saved roughly readable tokenizer files: data/roughly_readable_tokenizer/TinyStoriesV2-GPT4-train



### OpenWebText results:
# ============================================================
#                    BPE Tokenizer Training                   
# ============================================================
# [0/3] Initializing vocabulary...
# [1/3] Pre-tokenizing in parallel...
# [2/3] Computing BPE merges...
# Building vocab: 100%|██████████████████████████████████████████████████████████████| 32000/32000 [06:20<00:00, 83.32it/s]
# [3/3] Training completed.
# Tokenizer saved to: data/tokenizer_owt_train\tokenizer.json

# Elapsed Time
# ----------------------------------------
# Initialize vocabulary  : 0.0000 min
# Pre-tokenize (parallel): 3.5096 min
# Compute BPE merges     : 7.2437 min
# ----------------------------------------
# Total elapsed time     : 10.7532 min

# Peak memory: 8.04 GB
# Longest token: b'\xc3\x83\xc3\x82\xc3\x83\xc3\x82\xc3\x83\xc3\x82\xc3\x83\xc3\x82\xc3\x83\xc3\x82\xc3\x83\xc3\x82\xc3\x83\xc3\x82\xc3\x83\xc3\x82\xc3\x83\xc3\x82\xc3\x83\xc3\x82\xc3\x83\xc3\x82\xc3\x83\xc3\x82\xc3\x83\xc3\x82\xc3\x83\xc3\x82\xc3\x83\xc3\x82\xc3\x83\xc3\x82'
# Saved roughly readable tokenizer files: data/roughly_readable_tokenizer/owt_train
