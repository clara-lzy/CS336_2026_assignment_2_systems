import json
import base64
import regex as re
from collections.abc import Iterable
import time


class BpeTokenizer:

    def __init__(
        self, 
        vocab: dict[int, bytes], 
        merges: list[tuple[bytes, bytes]], 
        special_tokens: list[str] | None = None,
    ):
        
        self.vocab = vocab.copy()
        self.reverse_vocab = {token_bytes: token_id for token_id, token_bytes in vocab.items()}
        self.merges = merges
        self.special_tokens = set() if special_tokens is None else set(special_tokens)

        # Append special tokens to the vocabulary if they aren’t already there
        if special_tokens is not None:
            for special_token in special_tokens:
                special_token_bytes = special_token.encode("utf-8")
                if special_token_bytes not in self.reverse_vocab: 
                    special_token_id = len(self.vocab)
                    self.vocab[special_token_id] = special_token_bytes
                    self.reverse_vocab[special_token_bytes] = special_token_id

    @classmethod
    def from_files(
        cls,
        vocab_merges_filepath: str,
        special_tokens: list[str] | None = None
    ) -> "BpeTokenizer":
        # Create tokenizer instance from the file with vocabulary and merge rules
        
        with open(vocab_merges_filepath, "r", encoding="utf-8") as f:
            vocab_merges_dict = json.load(f)

        vocab = {int(token_id): base64.b64decode(token_base64_str) for token_id, token_base64_str in vocab_merges_dict["vocab_base64_str"].items()}

        merges = [tuple(base64.b64decode(token_base64_str) for token_base64_str in token_base64_str_pair) for token_base64_str_pair in vocab_merges_dict["merges_base64_str"]]

        return cls(vocab, merges, special_tokens)

    def encode_subfuc(self, text: str, print_elapsed_time: bool = False) -> list[int]:
        
        ### Pre-tokenize text and build mapping from token string to token positions
        # Split text by special tokens before Pre-tokenization
        t1 = time.time()
        pat_re_spec_tok = "(" + "|".join(re.escape(s) for s in sorted(self.special_tokens, key=len, reverse=True)) + ")"
        text_list = re.split(pat_re_spec_tok, text) if self.special_tokens else [text]

        # Pre-tokenize text and build mapping (str_word_to_text_index)
        pat_pre_tokenize = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        str_word_to_text_index = {}
        index = 0
        for tx in text_list:
            if tx in self.special_tokens:
                word_str = tx
                if word_str not in str_word_to_text_index: 
                    str_word_to_text_index[word_str] = []
                str_word_to_text_index[word_str].append(index)
                index += 1
            else: 
                for rf in re.finditer(pat_pre_tokenize, tx):
                    word_str = rf.group()
                    if word_str not in str_word_to_text_index: 
                        str_word_to_text_index[word_str] = []
                    str_word_to_text_index[word_str].append(index)
                    index += 1
        len_tokenized_id_text = index
        
        ### Perform initial tokenization into byte sequences and build mapping from merge pairs to tokenized words.
        t2 = time.time()
        # Inilialize mapping (merges_to_tokenized_word)
        merges_to_tokenized_word = {}
        for pair in self.merges:
            merges_to_tokenized_word[pair] = None

        # Initial tokenization and construction of mappings (tokenized_word_to_text_index and merges_to_tokenized_word)
        tokenized_word_to_text_index = {}
        for word_str, indexes in str_word_to_text_index.items():
            word_bytes = word_str.encode("utf-8")
            
            if word_str in self.special_tokens:
                # Keep special tokens as single tokens
                tokenized_bytes_word = (word_bytes,)
            else:
                tokenized_bytes_word = tuple(bytes([byte_int]) for byte_int in word_bytes)

                # Update mapping (merges_to_tokenized_word)
                for pair in zip((bytes([b]) for b in word_bytes[:-1]), (bytes([b]) for b in word_bytes[1:])):
                    if pair in merges_to_tokenized_word:
                        if  merges_to_tokenized_word[pair] == None:
                            merges_to_tokenized_word[pair] = set()
                        merges_to_tokenized_word[pair].add(tokenized_bytes_word)

            # Build mapping (tokenized_word_to_text_index)
            tokenized_word_to_text_index[tokenized_bytes_word] = indexes
        del str_word_to_text_index
        
        ### Apply merge rules to tokenize words and update mappings(tokenized_word_to_text_index and merges_to_tokenized_word)
        t3 = time.time()
        for merged_bytes_pair in self.merges:
            merged_bytes = b"".join(merged_bytes_pair)

            # Apply merge rules to affected tokenized words
            affect_words = merges_to_tokenized_word.pop(merged_bytes_pair) 
            for tokenized_bytes_word in affect_words or []:
                i = 0
                newly_tokenized_bytes_word = []
                while i < len(tokenized_bytes_word):
                    if i < len(tokenized_bytes_word) - 1 and (tokenized_bytes_word[i], tokenized_bytes_word[i+1]) == merged_bytes_pair:
                        newly_tokenized_bytes_word.append(merged_bytes)
                        i += 2 
                    else:  
                        newly_tokenized_bytes_word.append(tokenized_bytes_word[i])
                        i += 1

                # Update mapping (tokenized_word_to_text_index)
                newly_tokenized_bytes_word = tuple(newly_tokenized_bytes_word)
                tokenized_word_to_text_index[newly_tokenized_bytes_word] = tokenized_word_to_text_index.pop(tokenized_bytes_word)

                # Update mapping (merges_to_tokenized_word)
                for pair in set(zip(tokenized_bytes_word[:-1], tokenized_bytes_word[1:])):
                    if pair == merged_bytes_pair:
                        continue
                    if pair in merges_to_tokenized_word:
                        merges_to_tokenized_word[pair].discard(tokenized_bytes_word)
                for pair in set(zip(newly_tokenized_bytes_word[:-1], newly_tokenized_bytes_word[1:])):
                    if pair in merges_to_tokenized_word:
                        if  merges_to_tokenized_word[pair] == None:
                            merges_to_tokenized_word[pair] = set()
                        merges_to_tokenized_word[pair].add(newly_tokenized_bytes_word)

        ### Reconstruct full tokenized text
        t4 = time.time()
        tokenized_id_text = [0] * len_tokenized_id_text
        for tokenized_bytes_word, indexes in tokenized_word_to_text_index.items():

            # Convert tokenized bytes to token IDs
            id_word = tuple(self.reverse_vocab[bytes_token] for bytes_token in tokenized_bytes_word)

            # Restore text positions
            for index in indexes:
                tokenized_id_text[index] = id_word

        t5 = time.time()
        if print_elapsed_time:
            print("\nElapsed Time")
            print("-" * 40)
            print(f"{'1. Pre-tokenize':<23}: {(t2 - t1)/60:.6f} min")
            print(f"{'2. Initial tokenization':<23}: {(t3 - t2)/60:.6f} min")
            print(f"{'3. Apply merge rules':<23}: {(t4 - t3)/60:.6f} min")
            print(f"{'4. Reconstruct token text':<23}: {(t5 - t4)/60:.6f} min")
            print("-" * 40)
            print(f"{'Total elapsed time':<23}: {(t5 - t1)/60:.6f} min")

        return tokenized_id_text
    
    def encode(self, text: str, print_elapsed_time: bool = False) -> list[int]:
        # Encode an input text into a sequence of token IDs.

        tokenized_id_text = self.encode_subfuc(text, print_elapsed_time=print_elapsed_time)
        
        flattened_tokenized_text = []
        for id_word in tokenized_id_text:
            flattened_tokenized_text.extend(id_word)

        return flattened_tokenized_text
    
    def encode_iterable(self, iterable: Iterable[str]) -> Iterable[int]:
        # This method is required for memory-efficient tokenization of large files that we cannot directly load into memory.

        for text in iterable:
            tokenized_id_text = self.encode_subfuc(text)

            for id_word in tokenized_id_text:
                for token_id in id_word:
                    yield token_id

    def decode(self, ids: list[int]) -> str:
        # Decode a sequence of token IDs into text.
        
        text_bytes = b"".join(self.vocab[id] for id in ids)
        text_str = text_bytes.decode(encoding="utf-8", errors="replace")

        return text_str

        






        
         




                





        
        


