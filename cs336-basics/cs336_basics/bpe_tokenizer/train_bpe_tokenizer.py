from multiprocessing import Pool
import regex as re
import time
from tqdm import tqdm
import heapq
import json
import base64
import os
from .pretokenization_example import find_chunk_boundaries


def train_bpe_tokenizer(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str] = ["<|endoftext|>"],
    chunk_boundaries: str = "<|endoftext|>", # It should be one of the special_tokens
    num_chunks: int = 8,
    num_processes: int = 8,
    print_elapsed_time: bool = False,
    save_tokenizer_path: str | None = None,
) -> tuple[
    dict[int, bytes], 
    list[tuple[bytes, bytes]],
]:
    print()
    print("=" * 60)
    print("BPE Tokenizer Training".center(60))
    print("=" * 60)

    ### Initialize the vocabulary
    time1 = time.time()
    print("[0/3] Initializing vocabulary...")
    special_tokens_bytes = [s.encode("utf-8") for s in special_tokens]
    vocab = {}
    for token_id, token_bytes in enumerate(special_tokens_bytes):
        vocab[token_id] = token_bytes
    for i in range(256):
        token_id = len(special_tokens) + i
        token_bytes = bytes([i])
        vocab[token_id] = token_bytes

    ### Pre-tokenize in parallel
    time2 = time.time()
    print("[1/3] Pre-tokenizing in parallel...")

    # Chunk the corpus
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_chunks, chunk_boundaries.encode("utf-8"))
    
    # Parallelize pre-tokenization
    pat_re_spec_tok = "|".join(re.escape(s) for s in special_tokens)
    pat_pre_tokenize = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    args = zip(
        [input_path] * num_chunks,
        boundaries[:-1],
        boundaries[1:],
        [pat_re_spec_tok] * num_chunks,
        [pat_pre_tokenize] * num_chunks,
    )
    with Pool(processes=num_processes) as pool:
        freq_tabs_list = pool.starmap(pretokenize, args)
    
    # Sum from parallel results
    freq_tab_sum = {}
    for freq_tab in freq_tabs_list:
        for k, v in freq_tab.items():
            freq_tab_sum[k] = freq_tab_sum.get(k, 0) + v
    del freq_tabs_list

    ### Compute BPE merges
    time3 = time.time()
    print("[2/3] Computing BPE merges...")
    merges=[]

    # Initially tokenize the data (freq_tab_tokenized) and count the pairs (freq_tab_pair)(and pair_to_tokenized_word)
    freq_tab_tokenized = {}
    freq_tab_pair = {}
    pair_to_tokenized_word = {}
    for k, v in freq_tab_sum.items():
        tokenized_word = tuple(bytes([x]) for x in k.encode("utf-8"))
        freq_tab_tokenized[tokenized_word] = v
        for token_bytes_pair in zip(tokenized_word[:-1], tokenized_word[1:]):
            freq_tab_pair[token_bytes_pair] = freq_tab_pair.get(token_bytes_pair, 0) + v
            if token_bytes_pair not in pair_to_tokenized_word:
                pair_to_tokenized_word[token_bytes_pair] = set()
            pair_to_tokenized_word[token_bytes_pair].add(tokenized_word)
    del freq_tab_sum

    # Repeatedly merge the most frequent pair until the target vocabulary size is reached.
    pbar = tqdm(
        total=vocab_size,
        initial=len(vocab),
        desc="Building vocab"
    )      

    heap=[]
    for token_bytes_pair, freq_token_bytes_pair in freq_tab_pair.items():
        heapq.heappush(heap, (-freq_token_bytes_pair, ReversedLessThan(token_bytes_pair)))

    while len(vocab) < vocab_size:
        # Find the most common pair
        try:
            while True:
                    negative_freq, token_bytes_pair_ReversedLessThan_object = heapq.heappop(heap)
                    freq_most_com_pair = - negative_freq
                    most_com_token_bytes_pair = token_bytes_pair_ReversedLessThan_object.bytes_pair

                    # Lazy deletion
                    if (most_com_token_bytes_pair in freq_tab_pair) and freq_tab_pair[most_com_token_bytes_pair] == freq_most_com_pair:
                        break
        except IndexError:
            # Heap is empty, nothing can be merged
            break

        # Update the vocabulary and merges list
        new_token_id = len(vocab)
        new_token_bytes = b"".join(most_com_token_bytes_pair)
        vocab[new_token_id] = new_token_bytes
        merges.append(most_com_token_bytes_pair)

        # Update freq_tab_tokenized, freq_tab_pair, pair_to_tokenized_word and heap
        del freq_tab_pair[most_com_token_bytes_pair]
        affected_words = pair_to_tokenized_word.pop(most_com_token_bytes_pair)
        changed_freq_pairs = set()
        for word in affected_words:
            # Update freq_tab_tokenized
            i = 0
            newly_tokenized_word = []
            while i < len(word):
                if i < len(word) - 1 and (word[i], word[i+1]) == most_com_token_bytes_pair:
                    newly_tokenized_word.append(new_token_bytes)
                    i += 2 
                else:  
                    newly_tokenized_word.append(word[i])
                    i += 1
            newly_tokenized_word = tuple(newly_tokenized_word)
            current_word_freq = freq_tab_tokenized.pop(word)
            freq_tab_tokenized[newly_tokenized_word] = current_word_freq

            # Update pair_to_tokenized_word
            for pair in set(zip(word[:-1], word[1:])):
                if pair == most_com_token_bytes_pair:
                    continue
                pair_to_tokenized_word[pair].discard(word)
            for pair in set(zip(newly_tokenized_word[:-1], newly_tokenized_word[1:])):
                if pair not in pair_to_tokenized_word:
                    pair_to_tokenized_word[pair] = set()
                pair_to_tokenized_word[pair].add(newly_tokenized_word)
         
            # Update freq_tab_pair
            len_newly_tokenized_word = len(newly_tokenized_word)
            for i in range(len_newly_tokenized_word):

                if newly_tokenized_word[i] != new_token_bytes:
                    continue
                
                if i < len_newly_tokenized_word - 1:
                    right_token = newly_tokenized_word[i+1]

                    pair_minus = (most_com_token_bytes_pair[1], most_com_token_bytes_pair[0]) if right_token == new_token_bytes else (most_com_token_bytes_pair[1], right_token)    
                    if pair_minus != most_com_token_bytes_pair: 
                        freq_tab_pair[pair_minus] -= current_word_freq
                        changed_freq_pairs.add(pair_minus)

                    pair_plus = (new_token_bytes, right_token)
                    freq_tab_pair[pair_plus] = freq_tab_pair.get(pair_plus, 0) + current_word_freq
                    changed_freq_pairs.add(pair_plus)

                if i > 0:
                    left_token = newly_tokenized_word[i-1]

                    if left_token != new_token_bytes:
                        pair_minus = (left_token, most_com_token_bytes_pair[0])
                        if pair_minus != most_com_token_bytes_pair:
                            freq_tab_pair[pair_minus] -= current_word_freq
                            changed_freq_pairs.add(pair_minus)

                        pair_plus = (left_token, new_token_bytes)
                        freq_tab_pair[pair_plus] = freq_tab_pair.get(pair_plus, 0) + current_word_freq
                        changed_freq_pairs.add(pair_plus)
  
        # Update heap
        for changed_freq_pair in changed_freq_pairs:
            freq = freq_tab_pair[changed_freq_pair]
            if freq > 0:
                heapq.heappush(heap, (-freq, ReversedLessThan(changed_freq_pair)))
            else: 
                del freq_tab_pair[changed_freq_pair]
                del pair_to_tokenized_word[changed_freq_pair]

        pbar.update(1)
    pbar.close()
    print("[3/3] Training completed.")
    
    # Save tokenizer to a JSON file
    if save_tokenizer_path is not None:
        save_vocab_merges_to_json(vocab, merges, save_tokenizer_path)

    time4 = time.time()
    if print_elapsed_time:
        print("\nElapsed Time")
        print("-" * 40)
        print(f"{'Initialize vocabulary':<23}: {(time2 - time1)/60:.4f} min")
        print(f"{'Pre-tokenize (parallel)':<23}: {(time3 - time2)/60:.4f} min")
        print(f"{'Compute BPE merges':<23}: {(time4 - time3)/60:.4f} min")
        print("-" * 40)
        print(f"{'Total elapsed time':<23}: {(time4 - time1)/60:.4f} min")

    return vocab, merges
    

def pretokenize(
    input_path: str,
    index_start: int,
    index_end: int,
    pat_re_spec_tok: str,
    pat_pre_tokenize: str
) -> dict[str, int]:
    
    # Load data
    with open(input_path, "rb") as f:
        f.seek(index_start)
        chunk = f.read(index_end - index_start).decode("utf-8", errors="ignore")

    # Remove special tokens before Pre-tokenization
    chunk_list = re.split(pat_re_spec_tok, chunk)
    del chunk

    # Pre-tokenize
    frequency_table = {}
    for c in chunk_list:
        for r in re.finditer(pat_pre_tokenize, c):
            r_str = r.group()
            frequency_table[r_str] = frequency_table.get(r_str, 0) + 1

    return frequency_table


class ReversedLessThan: 
    # Make heapq take the lexicographically greater pair to break ties

    def __init__(self, bytes_pair): 
        self.bytes_pair = bytes_pair 

    def __lt__(self, other): 
        return self.bytes_pair > other.bytes_pair
    

def save_vocab_merges_to_json(vocab, merges, save_tokenizer_path):

    os.makedirs(save_tokenizer_path, exist_ok=True)
    json_path = os.path.join(save_tokenizer_path, "tokenizer.json")
    
    vocab_base64_str = {}
    for token_id, token_bytes in vocab.items():
        vocab_base64_str[str(token_id)] = base64.b64encode(token_bytes).decode("ascii")

    merges_base64_str = []
    for token_bytes_pair in merges:
        merges_base64_str.append([base64.b64encode(token_bytes).decode("ascii") for token_bytes in token_bytes_pair])

    vocab_merges_dict = {"vocab_base64_str": vocab_base64_str, "merges_base64_str": merges_base64_str}
    
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(vocab_merges_dict, f, indent=2)

    print(f"Tokenizer saved to: {json_path}")