import json
import struct
import os
import sys
import argparse

def clean_safetensors(input_path, output_path, keep_base_model_info=False):
    print(f"Processing: {input_path}...")
    
    with open(input_path, 'rb') as f:
        # 1. Read 8-byte header size
        header_size_bytes = f.read(8)
        if len(header_size_bytes) < 8:
            print("Error: File is too small to be a valid safetensors file.")
            return False
            
        header_size = struct.unpack('<Q', header_size_bytes)[0]
        
        if header_size > 100_000_000:  # 100MB sanity limit
            print("Error: Header size is unusually large. Not a valid safetensors file.")
            return False

        # 2. Read & parse JSON header
        header_json = f.read(header_size)
        if len(header_json) < header_size:
            print("Error: Unexpected end of file while reading header.")
            return False
            
        try:
            header = json.loads(header_json.decode('utf-8'))
        except json.JSONDecodeError as e:
            print(f"Error: Failed to parse JSON header: {e}")
            return False
            
        # 3. Clean metadata
        if '__metadata__' in header:
            if keep_base_model_info:
                keep_keys = {'ss_base_model_version', 'modelspec.architecture', 'modelspec.title', 'modelspec.resolution'}
                cleaned_meta = {k: v for k, v in header['__metadata__'].items() if k in keep_keys}
                if cleaned_meta:
                    header['__metadata__'] = cleaned_meta
                    print(f"Cleaned metadata, kept {len(cleaned_meta)} base model info keys.")
                else:
                    del header['__metadata__']
                    print("Removed '__metadata__' block entirely (no base keys found).")
            else:
                del header['__metadata__']
                print("Removed '__metadata__' block entirely.")
        else:
            print("No '__metadata__' block found. File might already be clean.")
            
        # 4. Rebuild header with 8-byte alignment padding
        new_header_json_bytes = json.dumps(header, separators=(',', ':')).encode('utf-8')
        padding_needed = (8 - (len(new_header_json_bytes) % 8)) % 8
        new_header_padded = new_header_json_bytes + (b' ' * padding_needed)
        new_header_size = len(new_header_padded)
        
        # 5. Write new file & stream tensor data
        with open(output_path, 'wb') as out_f:
            out_f.write(struct.pack('<Q', new_header_size))
            out_f.write(new_header_padded)
            
            bytes_streamed = 0
            while True:
                chunk = f.read(10 * 1024 * 1024)  # 10MB chunks
                if not chunk:
                    break
                out_f.write(chunk)
                bytes_streamed += len(chunk)
                
    print(f"✅ Success! Saved to: {output_path}")
    print(f"📦 Streamed {bytes_streamed / (1024*1024):.2f} MB of tensor data.\n")
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Clean LoRA .safetensors files by removing training metadata, tags, and dataset info."
    )
    parser.add_argument("input_file", help="Path to the input .safetensors file")
    parser.add_argument("-o", "--output", help="Output file path (default: <input>_cleaned.safetensors)")
    parser.add_argument("--keep-base-info", action="store_true",
                        help="Preserve base model tags (helps A1111/ComfyUI auto-detect SDXL/Flux/Pony)")

    args = parser.parse_args()

    if not os.path.isfile(args.input_file):
        print(f"❌ Error: Input file '{args.input_file}' not found.")
        sys.exit(1)

    # Auto-generate output name if not provided
    if args.output:
        output_path = args.output
    else:
        base, ext = os.path.splitext(args.input_file)
        output_path = f"{base}_cleaned{ext}"

    success = clean_safetensors(args.input_file, output_path, keep_base_model_info=args.keep_base_info)
    sys.exit(0 if success else 1)