from transformers import AutoTokenizer,AutoModelForCausalLM
import torch
import sys
import json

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


def get_org_template_sft(query):
    instruct = """You are an intelligent Query Correction System for a general search engine. Your task is to detect and correct spelling errors, typos, and spacing issues in user queries.
        **Guidelines:**
        1. **Correction Scope:** Fix misspellings, phonetic errors, and missing/extra spaces.
        2. **Conservative Strategy:** If the query is valid, ambiguous, or a rare proper noun (brand, person, game title), DO NOT change it. Over-correction is worse than no correction.
        3. **Entity Protection:** Do not alter proper nouns unless the error is obvious (e.g., "Iphone" is okay, "Iphne" is not).
        4. **Output Format:** Return a corrected query directly.
        **Current Task:**
        Input: {user_query}
        Output:""".format(
            user_query=query
        )
    return instruct



def get_org_template_sft_rag(query,search_results_text):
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


def get_org_template_grpo_norag(query):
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

def get_org_template_rl(query,search_results_text):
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

SYSTEM_PROMPT = (
    "A conversation between user and assistant. The user asks a question, and the assistant solves it. The "
    "assistant first thinks about the reasoning process in the mind and then provides the user with the answer. "
    "The reasoning process is enclosed within <think></think> tags and answer is enclosed within <answer></answer> tags, i.e., <think>\nThis is my "
    "reasoning.\n</think>\n<answer>\nThis is my answer.\n</answer>"
)

input_flile = sys.argv[1]
BASE_MODEL = sys.argv[2]
mode = sys.argv[3]
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL,fix_mistral_regex=True)
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL,device_map="auto", torch_dtype=torch.bfloat16).eval()
with open(input_flile + "." + BASE_MODEL, "w") as fp_out:
    with open(input_flile)as fp:
        text_list = []
        query_list = []
        for line in fp:
            test = json.loads(line)
            query = fullwidth_to_halfwidth(test["query"]).lower()
            search_results = test["search_result"]
            search_results_text = ""
            for index, result in enumerate(search_results):
                index += 1
                if index>10:
                    continue
                title = fullwidth_to_halfwidth(result["title"]).lower()
                snippet = fullwidth_to_halfwidth(result["snippet"]).lower().replace("\n"," ")
                search_results_text = search_results_text + str(index) + "." + "title:" + title + "|" + "snippet:" + snippet + "\n"
            if mode == "rag":
                messages = [
                    {"role": "user", "content": get_org_template_sft_rag(query,search_results_text)}
                ]
            elif mode == "sft":
                messages = [
                    {"role": "user", "content": get_org_template_sft(query)}
                ]
            elif mode == "rl":
                messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": get_org_template_rl(query,search_results_text)}
                ]
            elif mode == "norag_rl":
                                messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": get_org_template_grpo_norag(query)}
                ]
            else:
                messages = []
            text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
            text_list.append(text)
            query_list.append(query)
            if len(text_list) == 64:
                model_inputs = tokenizer(text_list, return_tensors="pt", padding=True, padding_side="left").to(model.device)
                generated_ids = model.generate(
                    **model_inputs,
                    max_new_tokens=256,
                    do_sample=False
                )
                generated_ids = [
                    output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
                ]

                responses = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
                for text, response in zip(query_list, responses):
                    # print(response)
                    fp_out.write(text + "\t" + response.replace("\n","").replace("\t","") + "\n")
                text_list.clear()
                query_list.clear()
    if len(text_list) > 0:
        model_inputs = tokenizer(text_list, return_tensors="pt", padding=True, padding_side="left").to(model.device)
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=256,
            do_sample=False
        )
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        responses = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        for text, response in zip(query_list, responses):
            fp_out.write(text + "\t" + response.replace("\n","").replace("\t","") + "\n")
        text_list.clear()
        query_list.clear()