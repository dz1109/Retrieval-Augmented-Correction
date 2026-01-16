# Optimizing Retrieval-Augmented Query Correction

This repository contains the official code and datasets for the paper **"Optimizing Retrieval-Augmented Query Correction: Leveraging Search Snippets for Context-Aware Refinement"**.

## Overview

The project focuses on improving query correction by leveraging retrieval-augmented methods, utilizing search snippets to provide context-aware refinements. The repository includes implementations of multiple algorithms and bilingual datasets for query correction.

## Contents

- `datasets/`  
  Contains query correction datasets in both **Chinese** and **English** languages to support multilingual experiments.

- `algorithms/`  
  Implementations of the following query correction methods:  
  - **SFT** (Supervised Fine-Tuning)  
  - **SFT + RAG** (Supervised Fine-Tuning with Retrieval-Augmented Generation)  
  - **GRPO** 
  - **GRPO + RAG** (GRPO with Retrieval-Augmented Generation)

## Requirements

- Python 3.7+  
- (List of key dependencies, e.g., PyTorch, transformers, etc.)


## Usage

1. Prepare datasets in the `datasets/` folder.  
2. Run training scripts for the desired algorithm, e.g.:  
```bash
sh sft_rag.sh
