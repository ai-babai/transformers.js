"""Generate full-resolution reference masks for the three reported image/prompt pairs."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen

from PIL import Image
import torch
from transformers import Sam3Model, Sam3Processor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    spec = json.loads(Path(__file__).with_name("results.json").read_text())
    source = spec["reference"]
    processor = Sam3Processor.from_pretrained(source["model"], revision=source["revision"])
    model = Sam3Model.from_pretrained(source["model"], revision=source["revision"], dtype=torch.float32, attn_implementation="eager").eval()
    torch.set_num_threads(8)
    for image_spec in spec["images"]:
        with urlopen(image_spec["url"]) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != image_spec["sha256"]:
            raise ValueError(f"Image hash differs for {image_spec['id']}")
        image = Image.open(io.BytesIO(data)).convert("RGB")
        for prompt in image_spec["prompts"]:
            inputs = processor(images=image, text=prompt, return_tensors="pt")
            with torch.inference_mode():
                outputs = model(**inputs)
                result = processor.post_process_instance_segmentation(
                    outputs, threshold=0.5, mask_threshold=0.5,
                    target_sizes=inputs["original_sizes"].tolist(),
                )[0]
            print(json.dumps({"image":image_spec["id"], "prompt":prompt, "scores":result["scores"].tolist(),"boxes":result["boxes"].tolist()}))
            for i, mask in enumerate(result["masks"]):
                Image.fromarray(mask.numpy().astype("uint8") * 255).save(args.out / f"{prompt}-{i}.png")


if __name__ == "__main__":
    main()
