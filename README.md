
# clean-lora-chan

**clean-lora-chan** is a lightweight utility for stripping training metadata from `.safetensors` LoRA files. It allows you to remove dataset information, long lists of training tags, and redundant metadata while ensuring the resulting file remains fully compatible with ComfyUI, Automatic1111, and Forge.

## Overview

When training a LoRA, the training script often embeds a large `__metadata__` block into the `.safetensors` header. This block can contain your entire tag list, dataset paths, and training hyperparameters. While useful for the creator, this metadata can make files bulky or expose dataset details when distributing the model.

**clean-lora-chan** surgically removes this metadata and rebuilds the file header—including the critical 8-byte alignment padding—to ensure the tensors remain intact and the file stays valid.

## Features

- **Metadata Stripping**: Completely removes the `__metadata__` block to create a "clean" version of your LoRA.
- **Selective Preservation**: Use the `--keep-base-info` flag to retain essential architecture data (e.g., `modelspec.architecture`), ensuring that UIs can still auto-detect if the LoRA is for SDXL, Flux, or Pony.
- **Memory Efficient**: Uses a streaming approach to handle tensor data in 10MB chunks, meaning it can process massive files without consuming all your system RAM.
- **Format Compliant**: Strictly adheres to the `safetensors` specification, including required JSON header alignment and 8-byte padding.
- **No Dependencies**: Written using only the Python standard library—no external packages required.

## Installation

Since this script uses only the Python standard library, no `pip install` is necessary.

```bash
git clone https://github.com/2dameneko/clean-lora-chan.git
cd clean-lora-chan
```

## Usage

### Basic Cleaning
Remove all metadata from a LoRA:
```bash
python clean-lora-chan.py my_lora.safetensors
```
*This will create a file named `my_lora_cleaned.safetensors`.*

### Clean but Preserve Base Model Info
Recommended for distribution. This removes the training tags but keeps the info that tells the UI which base model the LoRA belongs to:
```bash
python clean-lora-chan.py my_lora.safetensors --keep-base-info
```

### Specify Output Filename
```bash
python clean-lora-chan.py input_lora.safetensors -o final_release_v1.safetensors
```

### Arguments Reference
| Argument | Short | Description | Default |
| :--- | :--- | :--- | :--- |
| `input_file` | (Positional) | Path to the source `.safetensors` file | Required |
| `--output` | `-o` | Path for the cleaned output file | `<input>_cleaned.safetensors` |
| `--keep-base-info` | | Preserve base model version, architecture, and resolution | Off |

## Technical Note: How it Works

The `safetensors` format consists of an 8-byte unsigned integer (representing the header size), followed by a JSON header, and then the raw tensor data. 

**clean-lora-chan** performs the following steps:
1. Reads the original header size and JSON.
2. Modifies the JSON object to remove or filter the `__metadata__` key.
3. Re-encodes the JSON and adds **space-padding** to ensure the header length is a multiple of 8 bytes (as required by the `safetensors` spec).
4. Streams the heavy tensor data from the source to the destination without loading the entire file into memory.

## License
This project is licensed under the **Apache License 2.0**.