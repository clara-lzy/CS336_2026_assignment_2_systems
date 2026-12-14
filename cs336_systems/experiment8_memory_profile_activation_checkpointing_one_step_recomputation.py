'''
uv run python cs336_systems/experiment8_memory_profile_activation_checkpointing_one_step_recomputation.py
'''


from cs336_systems.activation_checkpointing.model_one_step_recomputation import TransformerLM_one_step_recomputation
from cs336_systems.profile_benchmark.myprofile import run_myprofile


if __name__ == "__main__":

    run_myprofile(
        model_type="xl",
        context_length = 2048,
        timing_what= "forward_backward",
        model_class = TransformerLM_one_step_recomputation,
        memory_profile = True,
        memory_profile_file_name = "checkpointed_xl_2048_forward_backward"
    )