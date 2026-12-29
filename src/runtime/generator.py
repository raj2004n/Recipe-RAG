import logging
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

logger = logging.getLogger(__name__)


class Generator:
    def __init__(
            self,
            model_id: str,
            max_input_tokens: int,
            max_new_tokens: int,
            truncation: bool,
            return_tensors: str,
            adapter_path: str | None = None,
            tokenizer: AutoTokenizer | None = None,
    ):
        self.max_input_tokens = max_input_tokens
        self.max_new_tokens = max_new_tokens
        self.truncation = truncation
        self.return_tensors = return_tensors

        # The served generator is the base model plus, when one is configured,
        # a LoRA adapter trained on top of it. Both names are logged so a
        # serving incident can be traced back to the weights that produced it
        # rather than only to the checkpoint they were attached to.
        logger.info(
            "loading generator %s with adapter %s",
            model_id, adapter_path or "none",
        )

        # pipeline laods a tokenizer for PromptBuilder, use if there
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.tokenizer = tokenizer

        # load base model
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )

        if adapter_path is not None:
            if not Path(adapter_path).is_dir():
                raise FileNotFoundError(
                    f"adapter_path {adapter_path!r} does not exist"
                )
            self.model = PeftModel.from_pretrained(
                self.model,
                adapter_path
            )
            # Fold the adapter into the base weights so decode steps run without the low-rank branch.
            self.model = self.model.merge_and_unload(safe_merge=True)
        self.model.eval()

    def warmup(self) -> None:
        """Run one token through the model to initialize inference kernels."""
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": "Say ok."}],
            tokenize=False,
            add_generation_prompt=True,
        )
        model_inputs = self.tokenizer(
            [text],
            return_tensors=self.return_tensors,
        ).to(self.model.device)
        with torch.inference_mode():
            self.model.generate(
                **model_inputs,
                max_new_tokens=1,
                do_sample=False,
            )

    def generate(self, system: str, user: str) -> str:
        """Generate a response from a (system, user) prompt pair"""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        tokenizer_kwargs = {"return_tensors": self.return_tensors}
        if self.truncation:
            tokenizer_kwargs["truncation"] = True
            tokenizer_kwargs["max_length"] = self.max_input_tokens

        model_inputs = self.tokenizer(
            [text],
            **tokenizer_kwargs,
        ).to(self.model.device)

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
            
        output_ids = generated_ids[0][len(model_inputs["input_ids"][0]):].tolist()
        response = self.tokenizer.decode(
            output_ids,
            skip_special_tokens=True
        )
        
        return response