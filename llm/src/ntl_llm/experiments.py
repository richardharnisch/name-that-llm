"""The named experiments, and the project question that each one answers.

Every experiment runs on the 5 cross-validation folds of folds.csv, for both models unless
`models` says otherwise. The main systems (`zs`, `fs1`, `lora`) also run on every robustness
set; the variations run on the folds only.
"""

from dataclasses import dataclass, field, replace

from ntl_llm.finetune import TrainingConfig
from ntl_llm.prompts import PromptConfig

ROBUSTNESS_SETS = (
    "folds",
    "ood-train-regen",
    "ood-kimi-nothink",
    "typography",
    "truncate-50",
    "truncate-25",
    "paraphrase-dipper",
)
BOTH = ("qwen3.5-0.8b", "qwen3.5-4b")


@dataclass(frozen=True)
class Experiment:
    name: str
    question: str
    prompt: PromptConfig = field(default_factory=PromptConfig)
    decoding: str = "score"  # "score": letter probabilities; "greedy"/"sample": generate a name
    temperature: float = 1.0
    top_p: float = 1.0
    sample_seed: int = 0
    training: TrainingConfig | None = None
    sets: tuple[str, ...] = ("folds",)
    models: tuple[str, ...] = BOTH

    def __post_init__(self):
        if (self.decoding == "score") != (self.prompt.framing == "letter"):
            raise ValueError(f"{self.name}: use decoding 'score' with framing 'letter' only.")
        if self.training is not None and (self.prompt.shots or self.prompt.framing != "letter"):
            raise ValueError(f"{self.name}: fine-tuning uses the zero-shot letter prompt.")


ZERO_SHOT = PromptConfig()
ONE_SHOT = replace(ZERO_SHOT, shots=1)
LORA = TrainingConfig()

EXPERIMENTS = {
    e.name: e
    for e in (
        # Q1: classification as prompting.
        Experiment(
            "zs",
            "Q1 main zero-shot system: multiple choice, basic instruction",
            ZERO_SHOT,
            sets=ROBUSTNESS_SETS,
        ),
        Experiment(
            "zs-minimal",
            "Q1 instruction: a one-line question",
            replace(ZERO_SHOT, instruction="minimal"),
        ),
        Experiment(
            "zs-detailed",
            "Q1 instruction: describes the families and style cues",
            replace(ZERO_SHOT, instruction="detailed"),
        ),
        Experiment(
            "zs-name",
            "Q1 framing: generate the label name, greedy decoding",
            replace(ZERO_SHOT, framing="name"),
            decoding="greedy",
        ),
        Experiment(
            "zs-name-sample",
            "Q1 sampling: generate the label name, T=1.0, top-p=0.95",
            replace(ZERO_SHOT, framing="name"),
            decoding="sample",
            temperature=1.0,
            top_p=0.95,
        ),
        Experiment(
            "fs1",
            "Q1 main few-shot system: 1 demonstration per label, label order",
            ONE_SHOT,
            sets=ROBUSTNESS_SETS,
        ),
        Experiment(
            "fs1-shuffled",
            "Q1 demonstration order: shuffled",
            replace(ONE_SHOT, demo_order="shuffled"),
        ),
        Experiment(
            "fs1-seed1",
            "Q1 demonstration choice: other demonstrations (seed 1)",
            replace(ONE_SHOT, demo_seed=1),
        ),
        Experiment(
            "fs1-seed2",
            "Q1 demonstration choice: other demonstrations (seed 2)",
            replace(ONE_SHOT, demo_seed=2),
        ),
        Experiment(
            "fs1-inline",
            "Q1 demonstration format: inside the system prompt",
            replace(ONE_SHOT, demo_format="inline"),
        ),
        Experiment("fs2", "Q1 demonstration number: 2 per label", replace(ONE_SHOT, shots=2)),
        Experiment("fs4", "Q1 demonstration number: 4 per label", replace(ONE_SHOT, shots=4)),
        # Q2: fine-tuning.
        Experiment(
            "lora",
            "Q2 main LoRA system: rank 16, all linear layers, 1 epoch",
            training=LORA,
            sets=ROBUSTNESS_SETS,
        ),
        Experiment("lora-r4", "Q2 LoRA rank 4", training=replace(LORA, rank=4, alpha=8)),
        Experiment("lora-r64", "Q2 LoRA rank 64", training=replace(LORA, rank=64, alpha=128)),
        Experiment(
            "lora-attention",
            "Q2 LoRA targets: token mixing only (attention + DeltaNet)",
            training=replace(LORA, targets="attention"),
        ),
        Experiment(
            "lora-full-attention",
            "Q2 LoRA targets: q/k/v/o only, the tutorial default (6 of 24 layers)",
            training=replace(LORA, targets="full-attention"),
        ),
        Experiment(
            "lora-2ep", "Q2 LoRA training length: 2 epochs", training=replace(LORA, epochs=2.0)
        ),
        Experiment(
            "lora-letters",
            "Q2 LoRA loss: softmax over the 18 letters only",
            training=replace(LORA, loss="letters"),
        ),
        Experiment(
            "full",
            "Q2 full fine-tuning, to compare resources with LoRA (0.8B only)",
            training=replace(LORA, method="full", learning_rate=2e-5),
            models=("qwen3.5-0.8b",),
        ),
    )
}


def experiment(name: str) -> Experiment:
    if name not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment {name!r}. Use one of {sorted(EXPERIMENTS)}.")
    return EXPERIMENTS[name]
