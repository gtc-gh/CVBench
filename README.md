<div align="center">

# Beyond Single-View Sufficiency: CVBench for Cross-View Human Understanding

**CVPR 2026**

[![Project Page](https://img.shields.io/badge/Project-Page-1f72b8?logo=googlechrome&logoColor=white)](https://gtc-gh.github.io/CVBench/)
[![Paper](https://img.shields.io/badge/CVPR%202026-Paper-00629b?logo=ieee&logoColor=white)](https://openaccess.thecvf.com/content/CVPR2026/html/Guo_Beyond_Single-View_Sufficiency_CVBench_for_Cross-View_Human_Understanding_CVPR_2026_paper.html)
[![Supplementary](https://img.shields.io/badge/Supplementary-PDF-e34f26?logo=files&logoColor=white)](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Guo_Beyond_Single-View_Sufficiency_CVPR_2026_supplemental.pdf)
[![Dataset](https://img.shields.io/badge/Hugging%20Face-Dataset-ffcc4d?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/gtc-hf/CVBench)

</div>

CVBench is a benchmark of **3,000 multiple-choice questions** over **12 spatial and
temporal tasks** for cross-view human understanding. Every question needs evidence
from several synchronized camera views: four views (spatial tasks) or four clips
(temporal tasks).

| Category | Granularity | Tasks | Questions |
|---|---|---|---:|
| Spatial | Coarse | Distinct Human Counting, Identity Association, Contact Recognition | 753 |
| Spatial | Fine | Body-Part Occlusion, Body-Part Contact, Action Counting | 755 |
| Temporal | Coarse | Trajectory Summarization, Repetition Counting, Motion Recognition | 735 |
| Temporal | Fine | Body-Part Repetition Counting, Body-Part Action Order, Body-Part Contact Recognition | 757 |

## Data

1. Download the [data release](https://huggingface.co/datasets/gtc-hf/CVBench) (annotations
   and the images of every source dataset except Ego-Exo4D) and copy its `data/` folder
   into this repository:

   ```bash
   cp -r <cvbench_data>/data .
   ```

2. The Ego-Exo4D images are not redistributed. Download the Ego-Exo4D videos (license
   agreement at [ego-exo4d-data.org](https://ego-exo4d-data.org/)) and build them:

   ```bash
   python data_preparation/build_egoexo4d.py --list    # what to download
   python data_preparation/build_egoexo4d.py --egoexo4d <egoexo_root> --work_dir <scratch>
   ```

   The script extracts the frames and checks every image. Environment and download
   details: [`data_preparation/README.md`](data_preparation/README.md).

## Evaluation

```bash
pip install -r evaluation/requirements-vllm.txt
python evaluation/run_vllm.py -c qwen25_vl_7b --check   # all images present?
python evaluation/run_vllm.py -c qwen25_vl_7b           # one model copy per GPU
```

Configs are provided for Qwen2.5-VL, Qwen3.5, Qwen3.6, Qwen3.8, Qwen4, LLaVA-OneVision-2/2.5
and Molmo2/3 (vLLM, or Transformers), and for Gemini-2.5-Flash and GPT-5 (Batch APIs); see
[`evaluation/README.md`](evaluation/README.md).
Parts of the benchmark were adjusted for release and reproducibility.

## License

The code is released under the [Apache License 2.0](LICENSE). The annotations are
released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The
images remain subject to the license and terms of use of their source dataset (the
MultiviewX images are distributed under CC BY-SA 4.0); see the data release.

## Citation

```bibtex
@InProceedings{Guo_2026_CVPR,
    author    = {Guo, Tianchen and Liu, Chen and Yu, Xin},
    title     = {Beyond Single-View Sufficiency: CVBench for Cross-View Human Understanding},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2026},
    pages     = {7154-7164}
}

@InProceedings{Guo_2027_WACV,
    author    = {Guo, Tianchen and Zhang, Tengyue and Liu, Chen and Chen, Ling and Yu, Xin},
    title     = {Humans in Space: Can MLLMs Construct Human-Centric Spatial Understanding via Active Exocentric Exploration?},
    booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
    month     = {January},
    year      = {2027},
    pages     = {5525-5536}
}
```
