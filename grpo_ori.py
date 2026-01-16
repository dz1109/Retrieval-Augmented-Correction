import os
import re
import torch
from datasets import load_dataset
import Levenshtein
import jieba

from trl import (
    GRPOConfig,
    GRPOTrainer,
    ModelConfig,
    ScriptArguments,
    TrlParser,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)


def reward_func_acc(prompts, completions, ground_truth, snippets, **kwargs):
    pattern = r'<think>\s*(.*?)\s*</think>\s*<answer>\s*(.*?)\s*</answer>'
    completion_contents = [completion[0]["content"] for completion in completions]
    matches = [re.search(pattern, content, re.DOTALL) for content in completion_contents]
    scores = []
    for match, label, snippet in zip(matches, ground_truth, snippets):
        if match:
            score = 0.0
            answer_text = match.group(2).strip().strip("\n")
            answer_text = fullwidth_to_halfwidth(answer_text).lower()
            if label == answer_text:
                score += 2.0
            else:
                score += 0.2
            scores.append(score)
        else:
            scores.append(0.0)
    return scores


def fullwidth_to_halfwidth(s: str) -> str:
    result = []
    for char in s:
        code = ord(char)
        if code == 0x3000:
            code = 0x20
        elif 0xFF01 <= code <= 0xFF5E:
            code -= 0xFEE0
        result.append(chr(code))
    return ''.join(result)

if __name__ == "__main__":
    parser = TrlParser((ScriptArguments, GRPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    ################
    # Model & Processor
    ################
    dtype = model_args.dtype if model_args.dtype in ["auto", None] else getattr(torch, model_args.dtype)
    training_args.model_init_kwargs = dict(
        revision=model_args.model_revision,
        attn_implementation=model_args.attn_implementation,
        dtype=dtype,
    )
    quantization_config = get_quantization_config(model_args)
    if quantization_config is not None:
        # Passing None would not be treated the same as omitting the argument, so we include it only when valid.
        training_args.model_init_kwargs["device_map"] = get_kbit_device_map()
        training_args.model_init_kwargs["quantization_config"] = quantization_config

    ################
    # Dataset
    ################
    train_dataset = load_dataset("json", data_files=script_args.dataset_name)['train']

    SYSTEM_PROMPT = (
        "A conversation between user and assistant. The user asks a question, and the assistant solves it. The "
        "assistant first thinks about the reasoning process in the mind and then provides the user with the answer. "
        "The reasoning process is enclosed within <think></think> tags and answer is enclosed within <answer></answer> tags, i.e., <think>\nThis is my "
        "reasoning.\n</think>\n<answer>\nThis is my answer.\n</answer>"
    )

    def get_org_template_sft(query,search_results_text):
        instruct = """You are a Query Correction Specialist for a general search engine.
        Your task is to correct the user's search query based on the provided **Top 10 Search Results**.

        **Context Information:**
        - **User Query:** The raw input from the user.
        - **Search Results:** The titles and snippets retrieved using the raw query. These serve as "ground truth" evidence for correct spellings and user intent.

        **Guidelines:**
        1. **Correction Scope:** Fix misspellings, phonetic errors, and missing/extra spaces.
        2. **Conservative Strategy:** If the query is valid, ambiguous, or a rare proper noun (brand, person, game title), DO NOT change it. Over-correction is worse than no correction.
        3. **Entity Protection:** Do not alter proper nouns unless the error is obvious (e.g., "Iphone" is okay, "Iphne" is not).
        4. **Verify with Evidence:** Look at the *Search Results*. If the results consistently show a specific spelling that differs from the *User Query*, use the spelling found in the results.
        5. **Identify "Zero Result" Signals:** If the search results appear irrelevant or low quality, it is a strong signal that the query has a typo. Rely on your general knowledge to fix it.
        6. **Respect Valid Entities:** If the search results confirm that the *User Query* is a valid name (e.g., a specific game, a niche brand, or a creative work) even if it looks like a typo, DO NOT change it.
        7. **Output Format:** Response should be like: <think>\nThis is my reasoning.\n</think>\n<answer>\nThis is my answer.\n</answer>.

        **Input Data:**
        User Query: "{user_query}"
        Search Results:
        {search_results_text}
        Output:""".format(
                user_query=query,
                search_results_text = search_results_text
            )
        return instruct

    def get_org_template_grpo(query):
        instruct = """You are an intelligent Query Correction System for a general search engine. Your task is to detect and correct spelling errors, typos, and spacing issues in user queries.
            **Guidelines:**
            1. **Correction Scope:** Fix misspellings, phonetic errors, and missing/extra spaces.
            2. **Conservative Strategy:** If the query is valid, ambiguous, or a rare proper noun (brand, person, game title), DO NOT change it. Over-correction is worse than no correction.
            3. **Entity Protection:** Do not alter proper nouns unless the error is obvious (e.g., "Iphone" is okay, "Iphne" is not).
            4. **Output Format:** Response should be like: <think>\nThis is my reasoning.\n</think>\n<answer>\nThis is my answer.\n</answer>.
            **Current Task:**
            Input: {user_query}
            Output:""".format(
                user_query=query
            )
        return instruct

    def process_dataset(examples):
        messages = []
        ground_truth = []
        snippets = []
        for i in range(len(examples["query"])):
            query = fullwidth_to_halfwidth(examples["query"][i]).lower()
            corrector = fullwidth_to_halfwidth(examples["correct"][i]).lower()
            search_results = examples["search_result"][i]
            search_results_text = ""
            for index, result in enumerate(search_results):
                index += 1
                if index>10:
                    continue
                title = fullwidth_to_halfwidth(result["title"]).lower()
                snippet = fullwidth_to_halfwidth(result["snippet"]).lower().replace("\n"," ")
                search_results_text = search_results_text + str(index) + "." + "title:" + title + "|" + "snippet:" + snippet + "\n"
            messages.append([
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": get_org_template_grpo(query)}
            ])
            ground_truth.append(corrector)
            snippets.append(search_results_text)
        return {"prompt": messages,"ground_truth": ground_truth,"snippets":snippets}

    train_dataset = train_dataset.map(lambda batch: process_dataset(batch),
                                    batched=True,
                                    remove_columns=train_dataset.column_names
                                    ).shuffle(seed=training_args.seed)

    ################
    # Training
    ################
    trainer = GRPOTrainer(
        model=model_args.model_name_or_path,
        args=training_args,
        reward_funcs=reward_func_acc,
        train_dataset=train_dataset,
        peft_config=get_peft_config(model_args),
    )

    trainer.train()

    # Save and push to hub
    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)