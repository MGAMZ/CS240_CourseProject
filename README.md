# CS240 Course Project

## Preliminaries

### Course Project Requirements

- The paper you choose should be RELEVANT to the course content.
- The algorithm examples in the textbook and slides cannot be regarded as your topic. You cannot just implement a Max-Flow/Min-Cut. It should be a problem from a specific domain or field. For example, the paper of “Seam carving for content-aware image resizing[C]//ACM Transactions on graphics (TOG). ACM, 2007, 26(3): 10” uses dynamic programming to tackle its problem in the field of image processing.
- The items to be submitted include:
  - The original paper.
  - Program source code, focusing on the algorithm part of the paper.
  - Executable program or demo video.
  - Experimental report, which should include but not limited to:
    - Analysis of the correctness of the algorithm.
    - Formal description of the algorithm (pseudo code)
    - Complexity analysis of the algorithm.
    - Program running environment and running result.
    - Consideration and improvement of the algorithm in the paper.
    - The division of labor in your team.
- If you use the open-source code provided by the paper, you should explicitly indicate your contribution and improvement.
- Please submit your zipped file with a name “CS240_[Your group ID]_[group leader FULL NAME]” to [上科大云盘](https://epan.shanghaitech.edu.cn/l/PFjK0U) by group basis before 31st, Dec. 2026. You should prepare slides for presentation. The dates for presentation will be announced in due course.

Note:
About the topic, we evaluate only four criteria: team composition, venue, publication date, and CCF rating. You are responsible for selecting an appropriate topic, which directly affects your final score. An inappropriate topic will receive a low score.

### Team Composition

| Name | Student ID | Position |
| --- | --- | --- |
| 张贻钦 | 2026133909 | Leader |
| 曹定邦 | 2026133908 | Member |
| 徐茂深 | 2026133910 | Member |
| 季宇阳 | 2026133917 | Member |

### Paper

The citation of the selected paper is:

Bowen Cui, Yuanbin Wang, Huajiang Xu, Biaolong Chen, Aixi Zhang, Hao Jiang, Zhengzheng Jin, Xu Liu, Pipei Huang; Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2026, pp. 43632-43642

```bibtex
@InProceedings{Cui_2026_CVPR,
    author    = {Cui, Bowen and Wang, Yuanbin and Xu, Huajiang and Chen, Biaolong and Zhang, Aixi and Jiang, Hao and Jin, Zhengzheng and Liu, Xu and Huang, Pipei},
    title     = {Denoising as Path Planning: Training-Free Acceleration of Diffusion Models with DPCache},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2026},
    pages     = {43632-43642}
}
```

## Major Works

### Report

The experimental report is [`report/report.md`](report/report.md). It covers the problem definition, the paper's dynamic programming, the counterexample, the exact dynamic programming, the experiments, and the summary. Figures are generated into [`results/figures/`](results/figures/).

### Web Visualization

The visualization is a single static page at [`visualization/index.html`](visualization/index.html). It has no build step, external dependency, or network request; all computation runs in the browser. Deploying it only requires serving the file from any static web server.

Open the file directly, or, from the repository root, start a local static server and visit the page:

```bash
python -m http.server 8000
```

```text
http://localhost:8000/visualization/index.html
```

### Algorithm Code

Core algorithm code is under [`dpcache/`](dpcache/):

| Path | Contents |
| --- | --- |
| `dpcache/dp.py` | `select_key_steps_paper` (DPCache), `select_key_steps_exact` (exact DP), `schedule_cost` (objective value) |
| `dpcache/baselines.py` | `uniform_schedule` (fixed interval), `greedy_schedule` (greedy), `brute_force_schedule` (enumeration) |
| `dpcache/cost.py` | `linear_predictor` (predictor), `build_cost_tensor` (path-aware cost tensor) |
| `dpcache/synthetic.py` | `make_calibration_set` (synthetic calibration trajectories) |
| `dpcache/examples.py` | `hand_example_cost`, `counterexample_cost` (report examples) |
| `scripts/demo.py` | Prints the hand example and the counterexample |
| `scripts/experiment.py` | Runs the experiments and regenerates `results/summary.json` and the figures |
| `tests/` | Unit tests for the cost tensor and the dynamic programs |

### Running Notes

Run `python -m scripts.experiment` and the figures will be saved at `results/summary.json` and `results/figures/`.
