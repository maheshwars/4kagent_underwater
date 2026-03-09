import json
import logging
import re
from pathlib import Path
from typing import Callable, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from .base_llm import BaseLLM

class DeepSeekR1(BaseLLM):
    """ DeepSeek R1 (14B)."""

    def __init__(self,
                 config_path: Path | str = "config.yml",
                 log_path: Optional[Path | str] = None,
                 logger: Optional[logging.Logger] = None,
                 silent: bool = False,
                 system_message: Optional[str] = None,
                 seed: int = 1994,
                 use_low_gpu_vram: bool = False
                 ):
        super().__init__(
            config_path=config_path,
            log_path=log_path,
            logger=logger,
            silent=silent
        )

        self.model_id = "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B"
        self.device = "cuda" if not use_low_gpu_vram and torch.cuda.is_available() else "cpu"
        self.seed = seed
        self.system_message = system_message

        self._log(f"Loading {self.model_id} on {self.device}...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=torch.bfloat16,
            device_map={"":"cuda:0"}
        )

        if self.system_message is not None:
            self._log("**System message for DeepSeek R1**")
            self._log(self.system_message)

    def query(self,
              img_path_lst: Optional[list] = None,
              prompt: str = "",
              format_check: Optional[Callable[[object], None]] = None,
              ) -> tuple[str, str]:
        
        # Guide the model to output a clean JSON array after its thinking block
        enforced_prompt = (
            f"{prompt}\n\n"
            "IMPORTANT INSTRUCTIONS:\n"
            "1. Think through the logic step-by-step.\n"
            "2. After thinking, you MUST output your final answer strictly as a JSON object wrapped in a ```json``` block.\n"
            "3. The JSON object must contain exactly TWO keys: \"thought\" (a string explaining your logic) and \"order\" (a list of the tasks).\n"
            "Example:\n```json\n{\"thought\": \"I need to denoise first because...\", \"order\": [\"denoising\", \"dehazing\"]}\n```"
        )

        conversation = []
        if self.system_message is not None:
            conversation.append({"role": "system", "content": self.system_message})
        conversation.append({"role": "user", "content": enforced_prompt})

        text = self.tokenizer.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=True
        )
        
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.device)

        self._log("**Input to DeepSeek R1**")
        self._log(text)

        # THE FIX: Wrap generation in no_grad to prevent VRAM memory leaks
        with torch.no_grad():
            torch.manual_seed(self.seed)
            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=2048,
                temperature=0.6,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id # Suppresses the padding warning
            )
        
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        
        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        self._log("**Raw R1 Output**")
        self._log(response)
    
        # Parse the <think> block and the JSON block
        
        thought_process = "No thought process generated."
        think_match = re.search(r'<think>(.*?)</think>', response, re.DOTALL)
        if think_match:
            thought_process = think_match.group(1).strip()

        order_list = []
        try:
            if "```json" in response:
                json_str = response.split("```json")[-1].split("```")[0].strip()
            elif "```" in response:
                json_str = response.split("```")[-1].split("```")[0].strip()
            else:
                json_str = response.split("</think>")[-1].strip()
            
            extracted_json = json.loads(json_str)
            order_list = extracted_json.get("order", [])

            # If the <think> tags were missing, check if it put the thoughts in the JSON!
            if thought_process == "No thought process generated." and "thought" in extracted_json:
                thought_process = extracted_json["thought"]
        except Exception as e:
            self._log(f"Failed to parse JSON. Error: {e}", level='warning')

        # Reconstruct the exact dictionary format expected by the main pipeline
        final_dict = {
            "thought": thought_process,
            "order": order_list
        }
        
        # Convert to string so eval() works in the main pipeline
        final_str = str(final_dict)

        if format_check is not None:
            try:
                format_check(final_dict)
            except Exception as e:
                self._log(f"Format check failed: {e}", level='warning')

        return prompt, final_str

    def __call__(self, prompt: str, format_check: Optional[Callable[[object], None]] = None, **kwargs) -> str:
        _, rsp_text = self.query(prompt=prompt, format_check=format_check)
        return rsp_text