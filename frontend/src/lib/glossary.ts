// Plain-language definitions shown in tooltips wherever a technical term appears.
export const GLOSSARY = {
  'Grad-CAM':
    'Gradient-weighted Class Activation Mapping: highlights image regions whose features most increased the score of a chosen class. It shows influence, not proof of a lesion.',
  CUDA: "NVIDIA's platform for running general-purpose programs on the GPU's thousands of parallel cores.",
  'torch.compile':
    "PyTorch's compiler. Its Inductor backend traces the model and generates fused Triton GPU kernels; compiling takes seconds, then every call is faster.",
  'kernel fusion':
    'Running several operations in one GPU kernel so intermediate results stay on-chip instead of making a round trip through GPU memory.',
  nvJPEG: "NVIDIA's GPU JPEG decoder. Only the small compressed file crosses PCIe; the pixels are produced directly in GPU memory.",
  "Amdahl's law":
    'The overall speedup is capped by the part that was not sped up: if decoding takes 90% of the time, making everything else infinitely fast saves at most 10%.',
  GIL: "Python's global interpreter lock: only one thread runs Python code at a time. Libraries such as OpenCV release it while they work, so their calls can run on several CPU cores at once.",
  'CUDA Graphs':
    'Records a whole sequence of GPU kernel launches once, then replays it with a single launch — removing per-kernel CPU launch overhead.',
  FP32: '32-bit floating point: 1 sign bit, 8 exponent bits, 23 mantissa bits (~7 significant decimal digits).',
  FP16: '16-bit floating point: 1 sign bit, 5 exponent bits, 10 mantissa bits (~3 significant digits). Half the memory and much faster on tensor cores.',
  TF32: "TensorFloat-32: NVIDIA's reduced-precision mode for FP32 maths on tensor cores. Disabled here so FP32 results are true FP32.",
  latency: 'How long one request takes from start to finish. Lower is better.',
  throughput: 'How many images are processed per second. Higher is better; batching usually increases it.',
  'batch size': 'How many images are processed together in one forward pass of the network.',
  tensor: 'A multi-dimensional array of numbers. The model input here is 1 × 3 × height × width: one image, three colour channels, at the model’s input size.',
  normalization: 'Subtracting a per-channel mean and dividing by a per-channel standard deviation (ImageNet statistics), the same transform used when the network was pretrained.',
  'field of view': 'The circular, illuminated area of a fundus image. Everything outside it is black camera background.',
  'antialiased resize': 'Downscaling that averages all source pixels under each output pixel, avoiding the aliasing artefacts of naive sampling.',
  kernel: 'A function that runs on the GPU, executed by many threads in parallel.',
  speedup: 'CPU latency divided by GPU latency for the same work (same batch size and timing scope).',
  'peak memory': 'The largest amount of GPU memory the PyTorch allocator held during the measurement, including model weights.',
  'H2D transfer': 'Host-to-device copy: moving data from CPU memory over PCIe into GPU memory.',
  'tensor cores': 'Specialised GPU units that multiply small matrices very quickly, especially in FP16/BF16.',
  'EfficientNet-B0': 'A compact convolutional neural network (4 M parameters) that balances depth, width and resolution.',
  'NPDR': 'Non-proliferative diabetic retinopathy: damage to small retinal vessels without new abnormal vessel growth.',
} as const

export type GlossaryTerm = keyof typeof GLOSSARY
