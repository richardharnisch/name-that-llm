"""The named experiments, and the project question that each one answers.

Every experiment runs on the 5 cross-validation folds of folds.csv, for both models unless
`models` says otherwise. The main systems (`zs`, `fs1`, `lora`) also run on every robustness
set; the variations run on the folds only.
"""

from dataclasses import dataclass, field, replace

from ntl_llm.finetune import TrainingConfig
from ntl_llm.prompt_variants.make_prompts import ORDERS, PROMPTS, USES_ORDER, USES_SHOTS, Settings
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
REASONING_PROMPTS = {"zero-shot-reasoning", "claude-prompt-2"}


@dataclass(frozen=True)
class Experiment:
    name: str
    question: str
    prompt: PromptConfig = field(default_factory=PromptConfig)
    decoding: str = "score"  # "score" for letters, "classify" for a head, or generate text
    temperature: float = 1.0
    top_p: float = 1.0
    sample_seed: int = 0
    training: TrainingConfig | None = None
    sets: tuple[str, ...] = ("folds",)
    models: tuple[str, ...] = BOTH
    prompt_variant: Settings | None = None
    validation_patience: int = 0

    def __post_init__(self):
        classification = self.training is not None and self.training.loss == "classification"
        if self.validation_patience < 0 or (self.validation_patience and not classification):
            raise ValueError(f"{self.name}: early stopping requires a trained classification head.")
        if (self.decoding == "classify") != classification:
            raise ValueError(f"{self.name}: the classification head requires 'classify' decoding.")
        if self.prompt_variant is not None:
            expected = "greedy" if self.prompt_variant.prompt in REASONING_PROMPTS else "score"
            if self.training is not None or self.decoding != expected:
                raise ValueError(f"{self.name}: this prompt variant uses {expected} inference.")
        elif (self.decoding in ("score", "classify")) != (self.prompt.framing == "letter"):
            raise ValueError(f"{self.name}: use decoding 'score' with framing 'letter' only.")
        if self.training is not None and (self.prompt.shots or self.prompt.framing != "letter"):
            raise ValueError(f"{self.name}: fine-tuning uses the zero-shot letter prompt.")


ZERO_SHOT = PromptConfig()
ONE_SHOT = replace(ZERO_SHOT, shots=1)
LORA = TrainingConfig()
LORA_HEAD_SELECTED = replace(LORA, loss="classification", epochs=10)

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
        *(
            Experiment(
                f"fs{shots}-matched",
                f"Q1 {shots} demonstrations per label with a shared example pool",
                replace(ONE_SHOT, shots=shots, nested_shots=True),
            )
            for shots in (1, 2, 3)
        ),
        # Q2: fine-tuning.
        Experiment(
            "lora",
            "Q2 main LoRA system: rank 16, all linear layers, 1 epoch",
            training=LORA,
            sets=ROBUSTNESS_SETS,
        ),
        Experiment(
            "head",
            "Q2 train a linear classification head with the Qwen backbone frozen",
            decoding="classify",
            training=replace(LORA, method="head", loss="classification"),
        ),
        Experiment(
            "lora-head",
            "Q2 train a linear classification head and LoRA adapters jointly",
            decoding="classify",
            training=replace(LORA, loss="classification"),
        ),
        Experiment(
            "head-selected",
            "Q2 frozen backbone and head with prompt-held-out checkpoint selection",
            decoding="classify",
            training=replace(
                LORA, method="head", loss="classification", epochs=20, learning_rate=1e-3
            ),
            validation_patience=4,
        ),
        Experiment(
            "lora-head-selected",
            "Q2 LoRA and head with prompt-held-out checkpoint selection",
            decoding="classify",
            training=LORA_HEAD_SELECTED,
            validation_patience=4,
        ),
        Experiment(
            "lora-head-selected-r4",
            "Q2 rank 4 LoRA and head with the same prompt-held-out checkpoint selection",
            decoding="classify",
            training=replace(LORA_HEAD_SELECTED, rank=4, alpha=8),
            validation_patience=4,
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


def experiment(
    name: str, *, shots: int | None = None, order: str | None = None, seed: int | None = None
) -> Experiment:
    if name in PROMPTS:
        if shots is not None and (name not in USES_SHOTS or shots not in range(1, 6)):
            raise ValueError(f"{name}: --shots is only valid for configurable shot counts (1–5).")
        if order is not None and (name not in USES_ORDER or order not in ORDERS):
            raise ValueError(f"{name}: --order is only valid for configurable example orders.")
        settings = Settings(
            prompt=name,
            shots=shots if shots is not None else 3,
            order=order if order is not None else "grouped",
            seed=seed if seed is not None else 0,
        )
        if seed is not None and (seed < 0 or not settings.uses_seed):
            raise ValueError(f"{name}: --seed requires sampling or random order and must be ≥ 0.")
        return Experiment(
            name=settings.name,
            question="Q1 shared prompt variant",
            decoding="greedy" if name in REASONING_PROMPTS else "score",
            prompt_variant=settings,
        )
    if name not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment {name!r}. Use one of {[*EXPERIMENTS, *PROMPTS]}.")
    if any(value is not None for value in (shots, order, seed)):
        raise ValueError("--shots, --order and --seed apply to shared prompt variants only.")
    return EXPERIMENTS[name]
