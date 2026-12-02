# SAM 3 text detector verification

This branch holds the inputs, measurements and full-resolution output masks for the [Transformers.js change](https://github.com/ai-babai/transformers.js/tree/feat/sam3-text). The implementation and upstream diff are on `feat/sam3-text`.

| Image and prompt | Python / WebGPU instances | Lowest mask IoU | Lowest box IoU | Largest box coordinate difference |
|---|---:|---:|---:|---:|
| Two cats, `cat` | 2 / 2 | 0.995752 | 0.992875 | 0.816 px |
| Same image, `airplane` | 0 / 0 | — | — | — |
| Truck, `truck` | 1 / 1 | 0.998347 | 0.995874 | 1.648 px |

The reference is Meta’s original model in FP32 on CPU. The browser used Q4 ONNX weights, Chromium 153.0.8010.12 and ONNX Runtime Web 1.31.1 on an Apple M4 Pro with 48 GiB of unified memory, macOS 15.8.1. Both thresholds were 0.5. Instances were matched by maximizing total mask IoU. These measurements cover three queries across two images.

[Per-instance scores, boxes, masks and pinned inputs](results.json) · [Measured browser runs](browser.json)

A fresh Chromium profile loaded the pinned Hub model in 270.70 s. Once loaded, the positive and negative requests took 9.82 s and 7.53 s. The three graphs contain 773,330,560 bytes. Total page transfer reported by CDP, including redirects and headers, was 781,722,229 bytes. Sampled renderer peak RSS was 2.88 GiB; the sum of Chromium process RSS values peaked at 3.58 GiB. Shared resident pages can appear in more than one process.

[Changed-code quality measurements](code-quality.json) · [Local Node 20/22/24 CI matrix](ci.json)

The final implementation commit adds a test with a [373,025-byte randomly initialized detector](https://huggingface.co/ai-babai/tiny-random-Sam3Model-ONNX/tree/34b56a0394de6141cebe11f17544414864ae02f1) and clarifies the guide. Its runtime source is byte-identical to the browser-tested commit. The `commit` field in each browser measurement records the revision that actually ran.

## Consecutive prompts

On the same image, reuse the result of `model.get_image_features(inputs)` as `vision_features` with the next prompt’s `input_ids` and `attention_mask`. Across six interleaved pairs, the default CPU feature tensors gave a median 6.741 s full request and 1.662 s repeat request (median paired speedup 4.14×). The binary masks were identical in every pair. The largest box coordinate difference was 0.000296 px.

For applications that explicitly manage GPU buffers, ONNX Runtime also accepts a per-output placement map in the model loading options:

```js
session_options: {
  preferredOutputLocation: {
    fpn_hidden_state_0: 'gpu-buffer',
    fpn_hidden_state_1: 'gpu-buffer',
    fpn_hidden_state_2: 'gpu-buffer',
  },
}
```

With those options, compute the image features explicitly. Keep them alive until the last prompt finishes, then call `dispose()` on every feature tensor. All three feature levels stayed on GPU. This avoided a 111,476,736-byte readback from the encoder and the corresponding copies into the decoder. Median full and repeat requests were 6.259 s and 1.471 s in that run. Each placement mode was measured in a separate profile. Standalone encoder timing with a GPU queue fence varied between runs. [Paired timings and buffer measurements](reuse-metrics.json)

## Reproduce the reference

Use an HF account that already has access to [facebook/sam3](https://huggingface.co/facebook/sam3). The checkpoint is 3.44 GB. In the environment used for verification:

```sh
python3 -m pip install 'transformers==5.24.1' 'torch==2.8.0' 'torchvision==0.23.0' 'Pillow==12.1.0' 'numpy==2.4.1'
python3 reference.py /tmp/sam3-reference
python3 compare_masks.py /tmp/sam3-reference/cat-0.png masks/webgpu/cat-0.png
```

The script verifies the two input hashes before inference. The six saved grayscale PNGs use 255 for foreground and 0 for background.

## Reproduce the browser call

Check out the code revision recorded in [results.json](results.json), install the frozen lockfile with pnpm 10.28.1, and run `pnpm build`. Serve the repository root over localhost and open a page on that origin in a WebGPU-enabled browser. The following code runs in the browser developer console. For multithreaded WebAssembly, serve with COOP `same-origin` and COEP `require-corp`.

```js
const { AutoModel, AutoProcessor, RawImage } = await import('/packages/transformers/dist/transformers.js');
const id = 'ai-babai/sam3-text-onnx';
const revision = 'b7dfd822f67e204458b255bda5e98404b599f3a4';
const [processor, model] = await Promise.all([
  AutoProcessor.from_pretrained(id, { revision }),
  AutoModel.from_pretrained(id, { revision, dtype: 'q4', device: 'webgpu' }),
]);
try {
  const image = await RawImage.fromURL('https://huggingface.co/datasets/huggingface/documentation-images/resolve/fa1c0d01825a6ffb0b06fb82e06d4f733b152e67/coco_sample.png');
  for (const prompt of ['cat', 'airplane']) {
    const inputs = await processor(image, prompt);
    const outputs = await model(inputs);
    const [result] = processor.post_process_instance_segmentation(outputs, {
      threshold: 0.5, mask_threshold: 0.5, target_sizes: inputs.original_sizes,
    });
    console.log(prompt, result.boxes, result.scores, result.masks.map(mask => mask.dims));
  }
} finally {
  await model.dispose();
}
```

## GPU feature ownership

On revision `bb4a755`, Chromium WebGPU released all four internally created feature tensors once after success and after a decoder error. A text encoder error released the three image features already allocated. Caller-provided image and text caches survived decoder errors and produced the same binary masks on the next valid call. [Per-call disposal and replay results](ownership.json)
