'''
Run:
uv run cs336_basics/2_tokenize_datasets_tinystories_openwebtext.py
'''


from cs336_basics.bpe_tokenizer.class_bpe_tokenizer import BpeTokenizer
import numpy as np
import os
from tqdm import tqdm
from cs336_basics.bpe_tokenizer.pretokenization_example import find_chunk_boundaries


def tokenize(
    file_path_text,
    file_path_tokenizer,
    save_path_token_ids,
):
    os.makedirs(save_path_token_ids, exist_ok=True)

    with open(file_path_text, mode="rb") as f:
        text = f.read().decode("utf-8")

    tokenizer = BpeTokenizer.from_files(file_path_tokenizer, ["<|endoftext|>"])

    id_sequence = tokenizer.encode(text, print_elapsed_time=True)
    
    id_sequence_array = np.array(id_sequence, dtype=np.uint16)
    id_sequence_array.tofile(os.path.join(save_path_token_ids, "token_ids.bin"))


def tokenize_saving_memory(
    file_path_text,
    file_path_tokenizer,
    save_path_token_ids,
    num_chunks=6,
):
    os.makedirs(save_path_token_ids, exist_ok=True)

    def text_iterable():
        file_size = os.path.getsize(file_path_text)
        with open(file_path_text, mode="rb") as f:
            boundaries = find_chunk_boundaries(f, num_chunks, b"<|endoftext|>")
            with tqdm(
                total=file_size,
                unit="B",
                unit_scale=True,
                desc="Tokenizing..."
            ) as pbar:
                for start, end in zip(boundaries[:-1], boundaries[1:]):
                    f.seek(start)
                    text_bytes_chunk = f.read(end - start)
                    text_str_chunk = text_bytes_chunk.decode("utf-8", errors="ignore")
                    pbar.update(len(text_bytes_chunk))
                    yield text_str_chunk
    text_generator = text_iterable()

    tokenizer = BpeTokenizer.from_files(file_path_tokenizer, ["<|endoftext|>"])

    with open(os.path.join(save_path_token_ids,"token_ids.bin"), mode="wb") as f:
        chunk = []
        for token_id in tokenizer.encode_iterable(text_generator):
            chunk.append(token_id)
            if len(chunk) >= 8 * 1024 * 1024:
                id_sequence_array = np.array(chunk, dtype=np.uint16)
                id_sequence_array.tofile(f)
                chunk = []
        if chunk:
                id_sequence_array = np.array(chunk, dtype=np.uint16)
                id_sequence_array.tofile(f)


def main(
    file_path_text,
    file_path_tokenizer,
    save_path_token_ids,
    save_memory=False,
):
    if save_memory is False:
        tokenize(file_path_text,file_path_tokenizer,save_path_token_ids)
    else:
        tokenize_saving_memory(file_path_text,file_path_tokenizer,save_path_token_ids)


if __name__ == "__main__":

    ### TinyStories Tokenization
    main(
        file_path_text="data/TinyStoriesV2-GPT4-train.txt",
        file_path_tokenizer="data/tokenizer_TinyStoriesV2-GPT4-train/tokenizer.json",
        save_path_token_ids="data/token_ids_TinyStoriesV2-GPT4/train",
    )
    main(
        file_path_text="data/TinyStoriesV2-GPT4-valid.txt",
        file_path_tokenizer="data/tokenizer_TinyStoriesV2-GPT4-train/tokenizer.json",
        save_path_token_ids="data/token_ids_TinyStoriesV2-GPT4/valid",
    )

    ### OpenWebText Tokenization
    main(
        file_path_text="data/owt_train.txt",
        file_path_tokenizer="data/tokenizer_owt_train/tokenizer.json",
        save_path_token_ids="data/token_ids_owt/train",
        save_memory=True,
    )
    main(
        file_path_text="data/owt_valid.txt",
        file_path_tokenizer="data/tokenizer_owt_train/tokenizer.json",
        save_path_token_ids="data/token_ids_owt/valid",
    )


### TinyStories results:
## Training set
# Elapsed Time
# ----------------------------------------
# 1. Pre-tokenize        : 3.718528 min
# 2. Initial tokenization: 0.004337 min
# 3. Apply merge rules   : 0.014778 min
# 4. Reconstruct token text: 1.334709 min
# ----------------------------------------
# Total elapsed time     : 5.072353 min

## Validation set
# Elapsed Time
# ----------------------------------------
# 1. Pre-tokenize        : 0.040932 min
# 2. Initial tokenization: 0.002482 min
# 3. Apply merge rules   : 0.003287 min
# 4. Reconstruct token text: 0.008698 min
# ----------------------------------------
# Total elapsed time     : 0.055399 min


### OpenWebText results:
## Training set
# Tokenizing...: 100%|█████████████████████████████████| 11.9G/11.9G [44:04<00:00, 4.51MB/s]

## Validation set
# Elapsed Time
# ----------------------------------------
# 1. Pre-tokenize        : 0.496032 min
# 2. Initial tokenization: 0.054621 min
# 3. Apply merge rules   : 0.282812 min
# 4. Reconstruct token text: 0.114987 min
# ----------------------------------------
# Total elapsed time     : 0.948452 min
            