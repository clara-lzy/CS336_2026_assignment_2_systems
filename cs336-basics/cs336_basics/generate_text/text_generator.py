from typing import Any
import torch
from collections.abc import Iterator
from ..bpe_tokenizer.class_bpe_tokenizer import BpeTokenizer
from ..train_model.checkpoint import load_checkpoint
from .decoding import decoding
from ..transformer.transformer_lm import TransformerLM


class TextGenerator:

    def __init__(
        self,
        tokenizer: BpeTokenizer | None = None,
        model: torch.nn.Module | None = None,
    ):
        self.tokenizer = tokenizer
        self.model = model

        self.endoftext_token_id = None if tokenizer is None else tokenizer.reverse_vocab[b"<|endoftext|>"]
        self.model_device = None if model is None else next(model.parameters()).device
        self.context_length = None if model is None else model.context_length
        
    def load_tokenizer_from_file(self, tokenizer_filepath: str) -> None:
        """
        Load the tokenizer vocabulary and merge rules from the .json file.
        """
        self.tokenizer = BpeTokenizer.from_files(
            vocab_merges_filepath = tokenizer_filepath,
            special_tokens = ["<|endoftext|>"],
        )  
        self.endoftext_token_id = self.tokenizer.reverse_vocab[b"<|endoftext|>"]

    def load_model_from_file(
        self,
        model_params_filepath: str,
        config_model: dict[str, Any],
        context_length: int,
    ) -> None: 
        """ 
        Load the pretrained model parameters from the .pth checkpoint file. 
        """
        self.model = TransformerLM(  
            config_model["num_layers"],
            config_model["vocab_size"], 
            config_model["d_model"],
            config_model["num_heads"],
            context_length,
            config_model["theta_rope"],
            config_model["d_ff"],
            config_model["use_mask"],
            config_model["device"], 
            dtype = None if config_model["dtype"] is None else getattr(torch, config_model["dtype"]),
        )

        load_checkpoint(
            model_params_filepath,
            self.model,
        )  

        self.model_device = next(self.model.parameters()).device
        self.context_length = context_length

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any],
    ) -> "TextGenerator":
        text_generator = TextGenerator()

        text_generator.load_tokenizer_from_file(config["tokenizer_filepath"])

        text_generator.load_model_from_file(
            config["model_params_filepath"],
            config["model"],
            config["context_length"],
        )

        return text_generator
    
    def generate_text(
        self,
        prompt_text: str,
        T: float,  # Softmax temperature.
        top_p: float,  # Top-p sampling probability.
    ) -> Iterator[str]:
        
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer has not been loaded.")

        if self.model is None:
            raise RuntimeError("Model has not been loaded.")
        
        token_ids_prompt = torch.tensor(
            self.tokenizer.encode(prompt_text),
            dtype=torch.int64,
            device=self.model_device,
        )

        if token_ids_prompt.shape[0] > self.model.context_length:
            raise ValueError(
                f"Prompt is too long: {token_ids_prompt.shape[0]} tokens, "
                f"but model context length is {self.model.context_length}."
            )
        
        max_num_generated_token_ids = self.context_length - token_ids_prompt.shape[0]
        id_generator = decoding(
            token_ids_prompt, 
            max_num_generated_token_ids,
            self.endoftext_token_id,
            T,
            top_p,
            self.model,
        )

        for token_id in id_generator:
            yield self.tokenizer.decode([token_id])