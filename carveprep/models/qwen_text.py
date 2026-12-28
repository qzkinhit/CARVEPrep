"""Tokenize instructions, score responses and fine-tune a causal model with LoRA."""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TINY_MODEL = "tiny"                 # randomly initialised two-layer model for the CPU test path
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
FINETUNE_LR = 2e-4
MAX_LENGTH = 512
MICRO_BATCH = 8
GENERATION_BATCH = 32           # Prompts per generation batch.
MAX_NEW_TOKENS = 256               # Maximum generated completion length.
SAMPLE_TEMPERATURE = 0.7           # sampling temperature of the pass-rate prior
ACCUMULATED_SEQUENCES = 32          # sequences per optimizer step
TINY_VOCAB = 256
PROMPT_WITH_INPUT = "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n"
PROMPT_NO_INPUT = "### Instruction:\n{instruction}\n\n### Response:\n"


def build_loss_mask(tokens: np.ndarray, prompt_len: int) -> np.ndarray:
    """Restrict the weighted loss to response tokens."""
    ids = np.asarray(tokens).reshape(-1)
    assert 0 <= prompt_len <= ids.size, f"prompt_len {prompt_len} outside sequence of {ids.size}"
    mask = np.zeros(ids.size, dtype=bool)
    mask[prompt_len:] = True
    return mask


def build_prompt(instruction: str, model_input: str) -> str:
    """Build the instruction prompt with an optional input block."""
    text = str(model_input).strip()
    if text:
        return PROMPT_WITH_INPUT.format(instruction=str(instruction).strip(), input=text)
    return PROMPT_NO_INPUT.format(instruction=str(instruction).strip())


class ByteTokenizer:
    """Encode each UTF-8 byte as one token for CPU tests."""

    vocab_size = TINY_VOCAB
    pad_token_id = 0

    def encode(self, text: str) -> list[int]:
        """Byte ids of a string."""
        return list(str(text).encode("utf-8"))


def build_tiny_model(seed: int = 0):
    """A randomly initialised two-layer causal model with the attention projections LoRA attaches to."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(seed)
    config = Qwen2Config(vocab_size=TINY_VOCAB, hidden_size=32, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=1, intermediate_size=64,
                         max_position_embeddings=MAX_LENGTH, tie_word_embeddings=True)
    return Qwen2ForCausalLM(config)


def release_model(model) -> None:
    """Release the fine-tuned model and clear cached accelerator memory."""
    import torch
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class QwenTextAdapter:
    """Adapter for scoring and training on instruction records."""

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str = "cpu",
                 max_length: int = MAX_LENGTH, seed: int = 0) -> None:
        self.model_name = model_name
        self.device = device
        self.max_length = int(max_length)
        self.seed = int(seed)
        self._tokenizer = None
        self._model = None

    @property
    def is_tiny(self) -> bool:
        """True when the adapter runs the randomly initialised CPU test model."""
        return self.model_name == TINY_MODEL

    @property
    def dtype(self):
        """bfloat16 on an accelerator, float32 on cpu."""
        import torch
        return torch.bfloat16 if self.device.startswith("cuda") else torch.float32

    @property
    def tokenizer(self):
        """The record tokenizer, loaded once."""
        if self._tokenizer is None:
            if self.is_tiny:
                self._tokenizer = ByteTokenizer()
            else:
                from transformers import AutoTokenizer
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        return self._tokenizer

    @property
    def pad_token_id(self) -> int:
        """Padding id of the tokenizer, which the attention mask keeps out of every loss."""
        return int(self.tokenizer.pad_token_id)

    def load_base(self):
        """A fresh copy of the base model on the adapter's device."""
        import torch
        if self.is_tiny:
            return build_tiny_model(self.seed).to(device=self.device, dtype=torch.float32)
        from transformers import AutoModelForCausalLM
        return AutoModelForCausalLM.from_pretrained(self.model_name).to(device=self.device,
                                                                        dtype=self.dtype)

    @property
    def model(self):
        """The base model held for scoring, loaded once."""
        if self._model is None:
            self._model = self.load_base()
            self._model.eval()
        return self._model

    def _encode(self, text: str) -> list[int]:
        """Token ids of a string, without special tokens."""
        if self.is_tiny:
            return self.tokenizer.encode(text)
        return self.tokenizer.encode(text, add_special_tokens=False)

    def encode_record(self, instruction: str, model_input: str,
                      response: str) -> tuple[list[int], int]:
        """Encode the prompt and response and return the prompt length in tokens."""
        prompt = self._encode(build_prompt(instruction, model_input))[: self.max_length // 2]
        answer = self._encode(str(response).strip())[: self.max_length - len(prompt)]
        return prompt + (answer or self._encode(" ")), len(prompt)

    def encode_frame(self, records: pd.DataFrame) -> list[tuple[list[int], int]]:
        """Encode every record of a three-column instruction frame."""
        return [self.encode_record(row[0], row[1], row[2])
                for row in records[["instruction", "input", "response"]].astype(str).to_numpy()]

    def _tensors(self, batch: list[tuple[list[int], int]]):
        """Padded ids, attention mask and response-token mask of one micro-batch."""
        import torch
        width = max(len(ids) for ids, _ in batch)
        input_ids = torch.full((len(batch), width), self.pad_token_id, dtype=torch.long)
        attention = torch.zeros((len(batch), width), dtype=torch.long)
        response = torch.zeros((len(batch), width), dtype=torch.bool)
        for i, (ids, prompt_len) in enumerate(batch):
            input_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            attention[i, :len(ids)] = 1
            response[i, :len(ids)] = torch.from_numpy(build_loss_mask(np.asarray(ids), prompt_len))
        return (input_ids.to(self.device), attention.to(self.device), response.to(self.device))

    def _record_losses(self, model, batch: list[tuple[list[int], int]]):
        """Average the model's token losses over each response."""
        import torch
        from torch.nn import functional as F
        input_ids, attention, response = self._tensors(batch)
        logits = model(input_ids=input_ids, attention_mask=attention).logits[:, :-1, :]
        mask = response[:, 1:]
        rows, columns = torch.nonzero(mask, as_tuple=True)
        token_loss = F.cross_entropy(logits[rows, columns].float(),
                                     input_ids[:, 1:][rows, columns], reduction="none")
        total = torch.zeros(len(batch), dtype=token_loss.dtype,
                            device=token_loss.device).index_add(0, rows, token_loss)
        return total / torch.clamp(mask.sum(dim=1), min=1).to(token_loss.dtype)

    def nll(self, records: pd.DataFrame, batch_size: int = MICRO_BATCH) -> np.ndarray:
        """Mean token negative log-likelihood of every record's response under the base model."""
        return self.model_nll(self.model, records, batch_size)

    def model_nll(self, model, records: pd.DataFrame,
                  batch_size: int = MICRO_BATCH) -> np.ndarray:
        """Mean token negative log-likelihood of every record's response under a given model."""
        import torch
        encoded = self.encode_frame(records)
        model.eval()
        losses: list[float] = []
        with torch.no_grad():
            for start in range(0, len(encoded), int(batch_size)):
                batch = encoded[start:start + int(batch_size)]
                losses.extend(self._record_losses(model, batch).detach().float().cpu().tolist())
        return np.asarray(losses, dtype=float)

    def finetune(self, records: pd.DataFrame, weights: np.ndarray | None = None, budget: int = 0,
                 batch_size: int = MICRO_BATCH):
        """Fit LoRA weights on positive-weight records for one epoch or a specified step budget."""
        import torch
        from peft import LoraConfig, get_peft_model
        weight = (np.ones(len(records)) if weights is None
                  else np.asarray(weights, dtype=float).reshape(-1))
        keep = np.flatnonzero(weight > 0.0)
        assert keep.size >= 1, "post-training needs at least one record with a positive weight"
        model = get_peft_model(self.load_base(),
                               LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA,
                                          target_modules=list(LORA_TARGETS),
                                          lora_dropout=LORA_DROPOUT, task_type="CAUSAL_LM"))
        trainable = [p for p in model.parameters() if p.requires_grad]
        for parameter in trainable:
            parameter.data = parameter.data.float()
        optimizer = torch.optim.AdamW(trainable, lr=FINETUNE_LR)
        encoded = self.encode_frame(records.iloc[keep])
        order = np.random.default_rng(self.seed).permutation(len(encoded))
        accumulation = max(1, ACCUMULATED_SEQUENCES // int(batch_size))
        model.train()
        steps, pending = 0, 0
        for start in range(0, len(order), int(batch_size)):
            index = order[start:start + int(batch_size)]
            batch = [encoded[int(i)] for i in index]
            batch_weight = torch.tensor(weight[keep][index], dtype=torch.float32, device=self.device)
            losses = self._record_losses(model, batch)
            ((losses * batch_weight).sum() / batch_weight.sum() / accumulation).backward()
            pending += 1
            if pending == accumulation:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                steps, pending = steps + 1, 0
                if budget and steps >= int(budget):
                    break
        if pending:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        model.eval()
        return model

    def evaluate(self, model, records: pd.DataFrame, batch_size: int = MICRO_BATCH) -> float:
        """Mean token loss of the held-out records under a fine-tuned model."""
        return float(self.model_nll(model, records, batch_size).mean())

    def generate(self, model, records: pd.DataFrame, n_samples: int = 1, temperature: float = 0.0,
                 max_new_tokens: int = MAX_NEW_TOKENS, batch_size: int = MICRO_BATCH) -> list[list[str]]:
        """Generate completions for each prompt with greedy decoding at zero temperature."""
        prompts = [build_prompt(row[0], row[1])
                   for row in records[["instruction", "input"]].astype(str).to_numpy()]
        if self.is_tiny:
            rng = np.random.default_rng(self.seed)
            return [[f"answer {int(rng.integers(0, 100))}" for _ in range(int(n_samples))] for _ in prompts]
        import torch
        tokenizer = self.tokenizer
        tokenizer.padding_side = "left"
        outputs: list[list[str]] = [[] for _ in prompts]
        model.eval()
        with torch.no_grad():
            for start in range(0, len(prompts), int(batch_size)):
                batch = prompts[start:start + int(batch_size)]
                encoded = tokenizer(batch, return_tensors="pt", padding=True, truncation=True,
                                    max_length=self.max_length // 2).to(self.device)
                generated = model.generate(**encoded, do_sample=temperature > 0.0,
                                           temperature=temperature if temperature > 0.0 else None,
                                           top_p=None, top_k=None, max_new_tokens=int(max_new_tokens),
                                           num_return_sequences=int(n_samples),
                                           pad_token_id=self.pad_token_id)
                width = encoded["input_ids"].shape[1]
                texts = tokenizer.batch_decode(generated[:, width:], skip_special_tokens=True)
                for i, text in enumerate(texts):
                    outputs[start + i // int(n_samples)].append(text)
        return outputs

    def sample_answers(self, records: pd.DataFrame, n_samples: int, temperature: float = SAMPLE_TEMPERATURE,
                       max_new_tokens: int = MAX_NEW_TOKENS, batch_size: int = MICRO_BATCH) -> list[list[str]]:
        """``n_samples`` sampled completions per record under the base model."""
        return self.generate(self.model, records, n_samples, temperature, max_new_tokens, batch_size)
