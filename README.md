# viz2psy

This is a toolbox meant to enable bulk calculation and exploration of psychological features of images and/or movie frames. Features are extracted from images using a command line interface which wraps multiple computational models used in computer vision and human psychology. Features are stored in tabular format (csv) and a basic html viewer for interacting with the data is provided. Please note that computation of the features from all available models requires a non-trivial amount of dedicated hardware and a moderate-to-fancy workstation or compute cluster is recommended.

## Features

- **24 pre-integrated models** covering memorability, emotion, semantics, captioning, saliency, cross-modal embeddings, and more
- **Unified CLI** for images, videos, and HDF5 image bricks
- **Interactive visualizations** with Plotly-based dashboards
- **Metadata sidecar files** documenting outputs and feature definitions

## Installation

viz2psy is not yet on PyPI; install from GitHub:

```bash
pip install "viz2psy @ git+https://github.com/hulacon/viz2psy"
```

Or from a clone:

```bash
git clone https://github.com/hulacon/viz2psy.git
cd viz2psy
pip install -e .
```

Two models need optional extras (their dependencies are not installed by default):

```bash
pip install "viz2psy[ebind] @ git+https://github.com/hulacon/viz2psy"     # EBind embeddings
```

Note the `ebind` extra installs the [EBind package](https://github.com/encord-team/ebind)
from GitHub; its model weights are licensed CC-BY-NC-SA 4.0 (non-commercial).

## Quick Start

```bash
# Score images with multiple models
viz2psy resmem clip emonet images/*.jpg -o scores.csv

# Score video frames
viz2psy resmem movie.mp4 --frame-interval 1.0 -o scores.csv

# Score many short videos in one call (each model loads once; rows keyed
# stimulus_id + time; one sidecar, input.type "video_set")
viz2psy resmem clips/*.mp4 --id-pattern 'ext-corpus-{stem}' -o scores.csv

# Probe heads on a stored backbone: run the backbone once (GPU), then each head on CPU
viz2psy vitl14 images/*.jpg -o vitl14.csv
viz2psy head context_affect vitl14.csv -o context_affect.csv

# Visualize results
viz2psy-viz image scores.csv --browse --image-root ./images -o viewer.html
```

```python
from viz2psy.models.resmem import ResMemModel
from viz2psy.pipeline import score_images

model = ResMemModel()
df = score_images(model, ["photo1.jpg", "photo2.jpg"])
```

## Example Outputs

### Image Analysis

| Emotions (EmoNet) | Object Detection (YOLO) | Saliency Map (DeepGaze IIE) |
|:-----------------:|:-----------------------:|:------------:|
| ![Emotions](docs/images/image_emonet.png) | ![Objects](docs/images/image_objects.png) | ![Saliency](docs/images/image_saliency.png) |

### Video/Timeseries Analysis

| Scene Categories (Places) | Semantic Clustering (CLIP) | Captions (BLIP) |
|:-------------------------:|:--------------------------:|:---------------:|
| ![Places Timeseries](docs/images/movie_places_timeseries.png) | ![CLIP MDS](docs/images/movie_clip_mds_2d.png) | ![Caption](docs/images/movie_caption.png) |

## Documentation

| Document | Description |
|----------|-------------|
| [CLI](docs/cli.md) | `viz2psy` command line reference |
| [Models](docs/models.md) | Available models, outputs, and references |
| [Visualization](docs/visualization.md) | `viz2psy-viz` CLI and interactive features |
| [API](docs/api.md) | Python API reference |
| [Changelog](CHANGELOG.md) | Version history and release notes |

## Available Models

| Model | Output | Description |
|-------|--------|-------------|
| `resmem` | 1 score | Image memorability |
| `emonet` | 20 scores | Emotion probabilities |
| `clip` | 512 dims | Vision-language embeddings (OpenCLIP) |
| `ebind` | 1024 dims | Cross-modal EBind embeddings, shared space with text and audio (see below) |
| `caption` | 1 caption | Natural language image captions (BLIP) |
| `caption_vlm` | 1 caption | One-sentence frame descriptions from a prompted vision-language model (Qwen3-VL-8B-Instruct; pinned revision, versioned prompt; needs a GPU with ~22 GB and transformers >= 4.57) |
| `dinov2` | 768 dims | Self-supervised features |
| `gist` | 512 dims | Spatial envelope |
| `places` | 467 scores | Scene categories + attributes |
| `llstat` | 17 scores | Low-level statistics |
| `saliency` | 576 dims | Fixation density grid |
| `aesthetics` | 1 score | Aesthetic quality |
| `context_affect` | 2 scores | Context-inferred valence and arousal of an on-screen character (ridge probe on CLIP ViT-L-14, trained on VEATIC). **Weights are not shipped**: build them once with `scripts/train_context_affect.py` (see docs/models.md) |
| `vitl14` | 768 dims | CLIP ViT-L-14 (OpenAI) embeddings on the squashed image: the input `context_affect`, `experiential` and `aesthetics` read, so their heads can be applied (`viz2psy head`) or refitted from a stored table on CPU |
| `experiential` | up to 65 scores | Binder et al. (2016) experiential attributes (vision, sound, upper-limb action, fear, …; 0–6) of the object an image depicts (ridge probe on CLIP ViT-L-14, trained on THINGS photographs of the rated concepts). On a scene or film frame it reads a mixture of what is depicted. **Weights are not shipped**: the ratings are user-supplied; build them once with `scripts/train_experiential.py` (see docs/models.md). Emits exactly the attributes its weights hold |
| `oasis` | 2 scores | Mean viewer valence and arousal of an image, 1–7 (ridge probe on CLIP ViT-L-14, trained on OASIS photographs). **Weights are not shipped**: build them once with `scripts/train_oasis.py` |
| `yolo` | 85 scores | Object detection counts |
| `motion` | 7 scores | Optical-flow motion statistics — **video only** (energy, coherence, pan/tilt, radial looming, frame difference; Farnebäck flow between native-adjacent frames at each grid timestamp, in frame-heights/s) |
| `moten` | 83 scores | Motion energy — **video only**: a pyramid of drifting Gabor filters (pymoten; direction × spatial × temporal frequency) averaged over position |
| `vjepa2` | 1024 dims | V-JEPA 2 ViT-L embedding of the 2 s around each timestamp — **video only** |
| `pose` | 8 scores | People's position in depth, facing, and how the closest pair is arranged (RT-DETR, ViTPose+, Depth Anything V2 small) |
| `faces` | 5 scores | Face count/size/configuration (OpenCV YuNet): count, total/max area, framing, face clustering |
| `scenetext` | 7 scores | Scene text (OpenCV Zoo PP-OCRv3 + CRNN): region count, union/max area, distance from centre, characters read, letter share, detection score |
| `depth` | 6 scores | Scene layout from monocular relative depth (Depth Anything V2 small): foreground fraction, openness, spread/skew, depth clutter, composition — all invariant to the per-image depth normalization |
| `vgg19` | 15,656 dims | Layerwise ImageNet VGG19 channel means: all 19 layers pre-ReLU at 224 px, plus conv1_2/conv2_2/conv3_3/conv4_3 post-ReLU at 112 px. A generic hierarchical-CNN control; whole frame resized to a square, no crop |

See [docs/models.md](docs/models.md) for detailed documentation.

## Hardware Requirements

- **GPU**: NVIDIA (CUDA) or Apple Silicon (MPS) recommended; CPU fallback supported but significantly slower
- **VRAM**: 8GB minimum for most models; 12GB+ recommended for running multiple models
- **RAM**: 16GB minimum, 32GB recommended for parallel model execution (`--parallel`)
- **Disk**: ~10GB for model weights (downloaded automatically on first use)
- **Output**: ~60MB per 1000 images when using all models (~2900 feature columns)

## Related packages

viz2psy is the visual member of a family of stimulus feature extractors that share
one output convention (per-model column prefixes, `stimulus_id` keys, provenance
sidecars):

| Package | Modality |
|---------|----------|
| [viz2psy](https://github.com/hulacon/viz2psy) | Images and video frames (this package) |
| [aud2psy](https://github.com/hulacon/aud2psy) | Audio and speech |
| [word2psy](https://github.com/hulacon/word2psy) | Words and text |
| [psytwill](https://github.com/hulacon/psytwill) | Downstream consumer: combines and compares features across the three extractors |

Two viz2psy models produce embeddings directly comparable across packages:
`clip` shares a 512-d image–text space with word2psy `clip_text`, and `ebind`
shares a 1024-d image–text–audio space with word2psy `ebind_text` and aud2psy
`ebind_audio` (all three use the same `encord-team/ebind-full` checkpoint).

## Citing

To cite viz2psy itself, see [CITATION.cff](CITATION.cff) (GitHub's "Cite this
repository" button renders it).

If you use viz2psy in your research, please also cite the papers behind the
models you used:

- **ResMem** (`resmem`): Needell, C. D., & Bainbridge, W. A. (2022). Embracing new techniques in deep learning for estimating image memorability. *Computational Brain & Behavior, 5*, 168–184. [doi:10.1007/s42113-022-00126-5](https://doi.org/10.1007/s42113-022-00126-5)
- **EmoNet** (`emonet`): Kragel, P. A., Reddan, M. C., LaBar, K. S., & Wager, T. D. (2019). Emotion schemas are embedded in the human visual system. *Science Advances, 5*(7), eaaw4358. [doi:10.1126/sciadv.aaw4358](https://doi.org/10.1126/sciadv.aaw4358)
- **CLIP** (`clip`, architecture): Radford, A., et al. (2021). Learning transferable visual models from natural language supervision. *ICML 2021*. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
- **OpenCLIP / LAION-2B** (`clip`, the actual weights, `laion2b_s34b_b79k`): Cherti, M., et al. (2023). Reproducible scaling laws for contrastive language-image learning. *CVPR 2023*. [arXiv:2212.07143](https://arxiv.org/abs/2212.07143); Ilharco, G., et al. (2021). OpenCLIP. [doi:10.5281/zenodo.5143773](https://doi.org/10.5281/zenodo.5143773)
- **EBind** (`ebind`): Broadbent, J., Cohen, F., Hvilshøj, F., Landau, E., & Sasoglu, E. (2025). EBind: A practical approach to space binding. [arXiv:2511.14229](https://arxiv.org/abs/2511.14229). Vision arm is the Perception Encoder: Bolya, D., et al. (2025). Perception Encoder: The best visual embeddings are not at the output of the network. *NeurIPS 2025*. [arXiv:2504.13181](https://arxiv.org/abs/2504.13181)
- **Qwen3-VL** (`caption_vlm`): the model card ([Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)) cites Qwen Team (2025), Qwen3 technical report, [arXiv:2505.09388](https://arxiv.org/abs/2505.09388), and Bai, S., et al. (2025), Qwen2.5-VL technical report, [arXiv:2502.13923](https://arxiv.org/abs/2502.13923)
- **BLIP** (`caption`): Li, J., Li, D., Xiong, C., & Hoi, S. (2022). BLIP: Bootstrapping language-image pre-training for unified vision-language understanding and generation. *ICML 2022*. [arXiv:2201.12086](https://arxiv.org/abs/2201.12086)
- **DINOv2** (`dinov2`): Oquab, M., et al. (2024). DINOv2: Learning robust visual features without supervision. *TMLR*. [arXiv:2304.07193](https://arxiv.org/abs/2304.07193)
- **GIST** (`gist`): Oliva, A., & Torralba, A. (2001). Modeling the shape of the scene: A holistic representation of the spatial envelope. *International Journal of Computer Vision, 42*, 145–175. [doi:10.1023/A:1011139631724](https://doi.org/10.1023/A:1011139631724)
- **Places365** (`places`): Zhou, B., Lapedriza, A., Khosla, A., Oliva, A., & Torralba, A. (2018). Places: A 10 million image database for scene recognition. *IEEE TPAMI, 40*(6), 1452–1464. [doi:10.1109/TPAMI.2017.2723009](https://doi.org/10.1109/TPAMI.2017.2723009)
- **Colorfulness** (`llstat`): Hasler, D., & Suesstrunk, S. E. (2003). Measuring colorfulness in natural images. *SPIE Human Vision and Electronic Imaging VIII*. [doi:10.1117/12.477378](https://doi.org/10.1117/12.477378)
- **DeepGaze IIE** (`saliency`): Linardos, A., Kümmerer, M., Press, O., & Bethge, M. (2021). DeepGaze IIE: Calibrated prediction in and out-of-domain for state-of-the-art saliency modeling. *ICCV 2021*. [arXiv:2105.12441](https://arxiv.org/abs/2105.12441)
- **LAION Aesthetics** (`aesthetics`): Schuhmann, C., et al. (2022). LAION-5B: An open large-scale dataset for training next generation image-text models. *NeurIPS 2022 Datasets and Benchmarks*. [arXiv:2210.08402](https://arxiv.org/abs/2210.08402); predictor head from [improved-aesthetic-predictor](https://github.com/christophschuhmann/improved-aesthetic-predictor)
- **VEATIC** (`context_affect`): Ren, Z., Ortega, J., Wang, Y., Chen, Z., Guo, Y., Yu, S. X., & Whitney, D. (2024). VEATIC: Video-based Emotion and Affect Tracking in Context Dataset. *WACV 2024*, 4467–4477. [arXiv:2309.06745](https://arxiv.org/abs/2309.06745); rating-delay compensation after Valstar, M., et al. (2016). AVEC 2016: Depression, mood, and emotion recognition workshop and challenge. *Proc. AVEC '16*, 3–10. [doi:10.1145/2988257.2988258](https://doi.org/10.1145/2988257.2988258)
- **Binder et al. (2016)** (`experiential`, the ratings): Binder, J. R., Conant, L. L., Humphries, C. J., Fernandino, L., Simons, S. B., Aguilar, M., & Desai, R. H. (2016). Toward a brain-based componential semantic representation. *Cognitive Neuropsychology, 33*(3–4), 130–174. [doi:10.1080/02643294.2016.1147426](https://doi.org/10.1080/02643294.2016.1147426)
- **THINGS** (`experiential`, the training images): Hebart, M. N., Dickter, A. H., Kidder, A., Kwok, W. Y., Corriveau, A., Van Wicklin, C., & Baker, C. I. (2019). THINGS: A database of 1,854 object concepts and more than 26,000 naturalistic object images. *PLOS ONE, 14*(10), e0223792. [doi:10.1371/journal.pone.0223792](https://doi.org/10.1371/journal.pone.0223792)
- **OASIS** (`oasis`): Kurdi, B., Lozano, S., & Banaji, M. R. (2017). Introducing the Open Affective Standardized Image Set (OASIS). *Behavior Research Methods, 49*(2), 457–470. [doi:10.3758/s13428-016-0715-3](https://doi.org/10.3758/s13428-016-0715-3)
- **Motion energy** (`moten`): Adelson, E. H., & Bergen, J. R. (1985). Spatiotemporal energy models for the perception of motion. *JOSA A, 2*(2), 284–299; Nishimoto, S., et al. (2011). Reconstructing visual experiences from brain activity evoked by natural movies. *Current Biology, 21*(19), 1641–1646; software: [github.com/gallantlab/pymoten](https://github.com/gallantlab/pymoten)
- **V-JEPA 2** (`vjepa2`): Assran, M., et al. (2025). V-JEPA 2: Self-supervised video models enable understanding, prediction and planning. [arXiv:2506.09985](https://arxiv.org/abs/2506.09985)
- **ViTPose+** (`pose`, keypoints): Xu, Y., et al. (2022). ViTPose++: Vision transformer for generic body pose estimation. [arXiv:2212.04246](https://arxiv.org/abs/2212.04246); **RT-DETR** (`pose`, person boxes): Zhao, Y., et al. (2023). DETRs beat YOLOs on real-time object detection. [arXiv:2304.08069](https://arxiv.org/abs/2304.08069)
- **VGG19** (`vgg19`): Simonyan, K., & Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition. *ICLR 2015*. [arXiv:1409.1556](https://arxiv.org/abs/1409.1556)
- **YOLOv8** (`yolo`): Jocher, G., Chaurasia, A., & Qiu, J. (2023). Ultralytics YOLOv8 (software). [github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)

## License

MIT License. See [LICENSE](LICENSE) for details.
