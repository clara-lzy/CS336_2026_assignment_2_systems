'''
Run:

uv run cs336_basics/4_generate_text.py -c cs336_basics/config/config_genertext_tinystories.yaml

uv run cs336_basics/4_generate_text.py -c cs336_basics/config/config_genertext_owt_tinymodel.yaml
'''


from collections.abc import Iterator
from cs336_basics.generate_text.text_generator import TextGenerator
from cs336_basics.config.load_config import load_config


def print_text(
    run_text_generator: Iterator,
    prompt_text: str,
    T: float,
    top_p: float,
) -> None:
    print("=" * 70)
    print("Text Generation")
    print("=" * 70)
    print(f"Softmax temperature : {T}")
    print(f"Top-p sampling probability : {top_p}")
    print("-" * 70)
    print(f"(Prompt){prompt_text}", end="")
    print("(Generated text)",end="")
    for text in run_text_generator:
        print(text, end="", flush=True)
    print()   
    print("=" * 70)


if __name__ == "__main__":
    config = load_config()
    text_generator = TextGenerator.from_config(config["text_generator"])

    run_text_generator = text_generator.generate_text(
        config["prompt_text"],
        config["sampling_params"]["T"],
        config["sampling_params"]["top_p"],
    )

    print_text(
        run_text_generator,
        config["prompt_text"],
        config["sampling_params"]["T"],
        config["sampling_params"]["top_p"],
    )


### TinyStories results:
# ======================================================================
# Text Generation
# ======================================================================
# Softmax temperature : 0.6
# Top-p sampling probability : 0.6
# ----------------------------------------------------------------------
# (Prompt)Once upon a time,(Generated text) there was a little girl named Lily. She had a big, soft teddy bear named Mr. Cuddles. Lily loved to hug Mr. Cuddles every day. They were best friends.
# One day, Lily and Mr. Cuddles went to the park. They played on the swings and the slide. Lily was very happy. But then, something unexpected happened. Mr. Cuddles started to talk! He said, "Lily, I am a magic teddy bear. I can make your wishes come true."
# Lily was very surprised. She thought about her wish. She wished for a big, fun playground for Mr. Cuddles. The magic teddy bear made her wish come true. Lily and Mr. Cuddles played in the park all day. They had so much fun together.
# From that day on, Lily and Mr. Cuddles were the best of friends. They always had fun together and played in the park. And they lived happily ever after.

# ======================================================================

# ======================================================================
# Text Generation
# ======================================================================
# Softmax temperature : 0.6
# Top-p sampling probability : 0.6
# ----------------------------------------------------------------------
# (Prompt)Once upon a time,(Generated text) there was a little girl named Lily. She loved to play outside in the sun. One day, she saw a big, red ball in the sky. Lily wanted to play with the ball, but she was too small to reach it.
# Lily had an idea. She would use her hands to get the ball. She found a long stick and tried to poke the ball. But the stick was not long enough. Lily felt sad. She wanted the ball so much.
# Then, Lily had an idea. She asked her friend, Tom, to help her. Tom was very tall. He reached up and got the ball for Lily. They played with the ball all day. Lily was happy, and she learned that sometimes, it's good to ask for help.

# ======================================================================


### owt_tinymodel results
# ======================================================================
# Text Generation
# ======================================================================
# Softmax temperature : 0.7
# Top-p sampling probability : 0.9
# ----------------------------------------------------------------------
# (Prompt)In America, people(Generated text) are being told that the problem is not theproblem, and the problem is that people don’t have a problem. I think the problem is that people are not being affected by the problem.

# The problem is that the problem is that there is a problem in the system and that there is a problem with the system.

# And, you know, there is a problem in the system. The problem is that the system is not a problem, and that’s the problem. So that’s a problem.

# So I think this is a problem. I think that the problem is that it’s a problem. So I think it’s a problem that we have at the point where we are not trying to solve problems.

# I think there’s an issue with the system and that is the problem with the system. So we have to do it.

# But the problem is, it’s the problem.

# It’s the problem.

# I don’t think that a system is the problem. It is the problem of the problem.

# It’s a problem. It’s a problem.

# I think a problem is the problem. I think it is a
# ======================================================================

# ======================================================================
# Text Generation
# ======================================================================
# Softmax temperature : 0.7
# Top-p sampling probability : 0.9
# ----------------------------------------------------------------------
# (Prompt)A few unflattering reviews are to be expected with any hotel, particularly one whose rates start at $49 per night. But while complaints about shabby rooms and thin towels are common in the industry, ones like these, from TripAdvisor.com, are not: “It is a clean hotel but there are a lot of homeless people there.” “Run far far away!!!!! This is a homeless shelter, not a hotel!” “DO NOT STAY HERE UNLESS YOU ARE HOMELESS… All of the workers are former addicts/homeless people.”(Generated text) “The problem is that they are living here and that is why they are getting caught up in the middle of the street and it is a great thing to be able to go home” “I don’t know why they are being attacked and they are coming to my house.” “The real problem is that the homeless people in the city are being killed and they are being killed by the police.” “The homeless people are living here and they are being attacked by a homeless people who are being attacked and beaten by people who are being attacked by police, and they are being killed and are being attacked by police.” “They are being attacked by police, who are on a mission to stop
# ======================================================================