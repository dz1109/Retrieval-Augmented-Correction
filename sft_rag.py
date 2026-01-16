import argparse
import os

from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from trl import (
    ModelConfig,
    ScriptArguments,
    SFTConfig,
    SFTTrainer,
    TrlParser,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
    setup_chat_format,
)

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



def main(script_args, training_args, model_args):
    ################
    # Model init kwargs & Tokenizer
    ################
    quantization_config = get_quantization_config(model_args)
    model_kwargs = dict(
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation=model_args.attn_implementation,
        torch_dtype=model_args.torch_dtype,
        use_cache=False if training_args.gradient_checkpointing else True,
        device_map=get_kbit_device_map() if quantization_config is not None else None,
        quantization_config=quantization_config,
    )

    # Create model
    config = AutoConfig.from_pretrained(model_args.model_name_or_path)
    model = AutoModelForCausalLM.from_pretrained(model_args.model_name_or_path, **model_kwargs)

    # Create tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path, trust_remote_code=model_args.trust_remote_code, use_fast=True
    )

    # Set default chat template if needed enable_thinking=False
    if tokenizer.chat_template is None:
        model, tokenizer = setup_chat_format(model, tokenizer, format="chatml")

    ################
    # Dataset
    ################
    train_dataset = load_dataset("json", data_files=script_args.dataset_name)['train']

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
        7. **Output Format:** Return a corrected query directly.

        **Input Data:**
        User Query: "{user_query}"
        Search Results:
        {search_results_text}
        Output:""".format(
                user_query=query,
                search_results_text = search_results_text
            )
        return instruct


    def process_dataset(examples):
        messages = []
        for i in range(len(examples["query"])):
            query = fullwidth_to_halfwidth(examples["query"][i]).lower()
            corrector = fullwidth_to_halfwidth(examples["correct"][i]).lower()
            search_results = examples["search_result"][i]
            search_results_text = ""
            for index, result in enumerate(search_results):
                index += 1
                if index>1:
                    continue
                title = fullwidth_to_halfwidth(result["title"]).lower()
                snippet = fullwidth_to_halfwidth(result["snippet"]).lower().replace("\n"," ")
                search_results_text = search_results_text + str(index) + "." + "title:" + title + "|" + "snippet:" + snippet + "\n"
            messages.append([
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": get_org_template_sft(query,search_results_text)},
                {"role": "assistant", "content": corrector}
            ])
        return {"messages": messages}
    train_dataset = train_dataset.map(lambda batch: process_dataset(batch),
                                    batched=True,
                                    remove_columns=train_dataset.column_names
                                    ).shuffle(seed=training_args.seed)
    ################
    # Training
    ################
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=None,
        processing_class=tokenizer,
    )

    trainer.train()

    # Save and push to hub
    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)


def make_parser(subparsers: argparse._SubParsersAction = None):
    dataclass_types = (ScriptArguments, SFTConfig, ModelConfig)
    if subparsers is not None:
        parser = subparsers.add_parser("sft", help="Run the SFT training script", dataclass_types=dataclass_types)
    else:
        parser = TrlParser(dataclass_types)
    return parser


if __name__ == "__main__":
    parser = make_parser()
    # When using the trl cli, this script may be run with additional arguments, corresponding accelerate arguments.
    # To ensure that their parsing does not interfere with the script arguments, parse the arguments with
    # `return_remaining_strings=True`, then ignore the remaining strings.
    script_args, training_args, model_args, _ = parser.parse_args_and_config(return_remaining_strings=True)
    main(script_args, training_args, model_args)