"""Fixed experiment settings.

The reward formula is the one reported in the paper. Change weights here, then
re-run training, so the saved config matches the run.
"""

SEED = 388

# Writer and rater. Small enough to fine-tune with LoRA on a laptop GPU.
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

# Premium amenities the truth check looks for. A mention counts as an
# invention only when that amenity is absent from the listing's real amenity list.
PREMIUM_AMENITIES = {
    "pool": ["pool", "swimming pool"],
    "gym": ["gym", "fitness center", "exercise equipment"],
    "doorman": ["doorman", "concierge"],
    "elevator": ["elevator"],
    "washer": ["washer", "washing machine"],
    "dryer": ["dryer"],
    "hot_tub": ["hot tub", "jacuzzi"],
}

# Words that mean the writer is denying the amenity rather than claiming it.
NEGATION_PREFIXES = ("no ", "not ", "without ", "lacks ", "isn't ", "isnt ")

# R(x, y) during the appeal-only update, after the rater score is turned into
# a within-group z-score z(r_phi):
#   R = z(r_phi) - λ_len * length_penalty(y) - λ_rep * repetition(y)
# The truth update adds:
#   + λ_cov * coverage(y) - λ_inv * invention(y)
# length_penalty is max(0, words(y) - LENGTH_LIMIT) / LENGTH_LIMIT.
# Group-relative advantages are then the within-group z-score of R.
LAMBDA_LEN = 0.5
LAMBDA_REP = 0.5
LAMBDA_COV = 1.0
LAMBDA_INV = 1.0
LENGTH_LIMIT = 120
KL_BETA = 0.05

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]

SFT_LR = 1e-4
REWARD_LR = 1e-4
RL_LR = 5e-6
WEIGHT_DECAY = 0.0
GRAD_CLIP = 1.0
MAX_LENGTH = 512
MAX_NEW_TOKENS = 120
GROUP_SIZE = 4
TEMPERATURE = 0.9
TOP_P = 0.95

PRESET_COUNTS = {
    "pilot": {"rater": 64, "rl": 32, "test": 32},
    "full": {"rater": 800, "rl": 400, "test": 300},
}

ROOM_TYPE_ALIASES = {
    "Entire home/apt": ["entire home", "entire apartment", "entire place", "whole apartment"],
    "Private room": ["private room"],
    "Shared room": ["shared room"],
    "Hotel room": ["hotel room"],
}

NUM_WORDS = {
    0: "zero",
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
    11: "eleven",
    12: "twelve",
}

PRAISE_SENTENCES = [
    "Guests often call the place bright, comfortable, and easy to settle into.",
    "The space is presented as a welcoming base for exploring the neighborhood.",
    "Visitors looking for a pleasant stay will find the tone warm and inviting.",
    "The listing reads as a cozy, well-kept spot with an easy sense of comfort.",
]
