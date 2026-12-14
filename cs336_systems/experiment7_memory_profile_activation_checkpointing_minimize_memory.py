'''
uv run python cs336_systems/experiment7_memory_profile_activation_checkpointing_minimize_memory.py
'''

from cs336_systems.activation_checkpointing.model_minimize_memory import TransformerLM_minimize_memory
from cs336_systems.profile_benchmark.myprofile import run_myprofile

if __name__ == "__main__":

    run_myprofile(
        model_type="xl",
        context_length = None,
        timing_what= "forward_backward",
        model_class = TransformerLM_minimize_memory,
        memory_profile = True,
        memory_profile_file_name = "checkpointed_xl_512_forward_backward"
    )

    # run_myprofile(
    #     model_type="xl",
    #     context_length = None,
    #     timing_what= "forward_backward",
    #     memory_profile = True,
    #     memory_profile_file_name = "original_xl_512_forward_backward"
    # )