import json

import torch


class SelfDistillationDataCollator:
    """
    Data collator for self-distillation that creates both student and teacher inputs.

    Requires dataset fields:
      - sd_prompt: JSON string of chat messages for the student (e.g. '[{"role": "user", "content": "..."}]')
      - sft_prompt: JSON string of chat messages for the teacher (e.g. '[{"role": "user", "content": "..."}]')

    Prompts are directly parsed from the data and passed through apply_chat_template.
    No template construction happens inside the collator.
    """

    def __init__(
        self,
        tokenizer,
        max_length=2048,
        student_thinking=False,
        teacher_thinking=True,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.student_thinking = student_thinking
        self.teacher_thinking = teacher_thinking

        # Set padding side explicitly for consistency
        print(f"[DataCollator] Original padding_side: {self.tokenizer.padding_side}")
        self.tokenizer.padding_side = "right"
        print(f"[DataCollator] Set padding_side to: {self.tokenizer.padding_side}")

    def __call__(self, features):

        student_prompts = []
        teacher_prompts = []

        for feature in features:
            # Validate required fields
            if "sd_prompt" not in feature or "sft_prompt" not in feature:
                raise ValueError(
                    "Each example must contain 'sd_prompt' and 'sft_prompt' fields. "
                    f"Current fields: {list(feature.keys())}"
                )

            # Student prompt: parse pre-built chat messages
            student_messages = json.loads(feature["sd_prompt"])
            student_prompt = self.tokenizer.apply_chat_template(
                student_messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.student_thinking,
            )
            student_prompts.append(student_prompt)

            # Teacher prompt: parse pre-built chat messages
            teacher_messages = json.loads(feature["sft_prompt"])
            teacher_prompt = self.tokenizer.apply_chat_template(
                teacher_messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.teacher_thinking,
            )
            teacher_prompts.append(teacher_prompt)

        # Tokenize student prompts WITHOUT padding first to get true lengths
        student_encoded_no_pad = self.tokenizer(
            student_prompts,
            padding=False,
            truncation=True,
            max_length=self.max_length,
        )
        student_prompt_lengths = [len(ids) for ids in student_encoded_no_pad["input_ids"]]
        max_student_prompt_len = max(student_prompt_lengths)

        # Tokenize WITH padding to max length in batch
        student_encoded = self.tokenizer(
            student_prompts,
            padding="max_length",
            truncation=True,
            max_length=max_student_prompt_len,
            return_tensors="pt",
        )

        # Tokenize teacher prompts WITHOUT padding first to get true lengths
        teacher_encoded_no_pad = self.tokenizer(
            teacher_prompts,
            padding=False,
            truncation=True,
            max_length=self.max_length,
        )
        teacher_prompt_lengths = [len(ids) for ids in teacher_encoded_no_pad["input_ids"]]
        max_teacher_prompt_len = max(teacher_prompt_lengths)

        # Tokenize WITH padding to max length in batch
        teacher_encoded = self.tokenizer(
            teacher_prompts,
            padding="max_length",
            truncation=True,
            max_length=max_teacher_prompt_len,
            return_tensors="pt",
        )

        result = {
            "student_prompts": student_encoded["input_ids"],
            "student_prompt_attention_mask": student_encoded["attention_mask"],
            "student_prompt_length": max_student_prompt_len,
            "student_prompt_lengths_per_example": torch.tensor(student_prompt_lengths),
            "teacher_prompts": teacher_encoded["input_ids"],
            "teacher_prompt_attention_mask": teacher_encoded["attention_mask"],
            "teacher_prompt_length": max_teacher_prompt_len,
            "teacher_prompt_lengths_per_example": torch.tensor(teacher_prompt_lengths),
        }

        return result
