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

## Introduction

Diffusion models generate samples from Gaussian noise through a reverse denoising process over $T$ timesteps. One network forward pass is performed at each timestep, so the full process is computationally expensive. DPCache formulates sampling acceleration as a path-planning problem from $T$ to $0$. At generation time, the model performs full computation only at $K$ key timesteps, and the remaining timesteps are predicted from cached features. The key timesteps are selected offline in three steps: calibration, construction of a path-aware cost tensor, and dynamic programming.

### Notation and Problem Definition

The table below lists the notation used in this section.

| Symbol | Meaning |
| --- | --- |
| $T$ | Number of full denoising steps; $T=50$ in the paper's experiments |
| $K$ | Target number of key steps; $K<T$ |
| $M$ | Number of fixed leading computation steps; $M=3$ in the paper's experiments |
| $t_m$ | The $m$-th key timestep |
| $h_t^L$ | Last-layer feature at step $t$ in the full denoising process |
| $\hat h_\tau^L(i,j)$ | Feature at step $\tau$ predicted from the cached features at $i$ and $j$ |
| $C[i,j,k]$ | Cumulative prediction cost of jumping from $j$ to $k$ with $i$ as the predecessor |
| $D[m,k]$ | Minimum cumulative cost of reaching timestep $k$ using $m$ key steps |
| $P[m,k]$ | Previous key step that attains $D[m,k]$ |

Timesteps decrease from $T$ to $0$ in denoising order; define $i>j>k$. A $K$-step sampling schedule is written as

$$
\mathcal{T}=(t_1,t_2,\dots,t_K),
\quad T=t_1>t_2>\cdots>t_K>0
$$

To provide a fixed endpoint for the last segment, a sentinel $t_{K+1}=0$ is introduced. The first $M$ key steps are fixed to consecutive timesteps:

$$
t_1=T,\quad t_2=T-1,\quad \dots,\quad t_M=T-M+1
$$

### Path-Aware Cost Tensor

The calibration set $S_{\mathrm{calib}}$ is drawn from the input distribution of the target dataset. For each input condition, the model starts from random initial noise, performs the full $T$-step denoising process, and records the last-layer feature $h_t^L$ at each step.

The predictor $\mathrm{Pred}$ predicts the feature at step $\tau$ from the cached features at $i$ and $j$:

$$
\hat h_\tau^L(i,j)=\mathrm{Pred}(h_i^L,h_j^L,\tau)
$$

The implementation of the predictor is not the focus of this course project. It can be regarded as a costly process, and repeated computation should be minimized as much as possible.

For any $i>j>k$, define

$$
C[i,j,k]=\sum_{\tau=k}^{j-1}
\left\|h_\tau^L-\hat h_\tau^L(i,j)\right\|_1
$$

$\|\cdot\|_1$ denotes the L1 norm, i.e., the sum of the absolute differences of all vector components. $C[i,j,k]$ is the cumulative prediction error over all timesteps in the interval $[k,j)$ when jumping from $j$ to $k$, given the previous key step $i$.

All $C[i,j,k]$ form a three-dimensional tensor

$$
C\in\mathbb{R}^{(T+1)\times(T+1)\times(T+1)}
$$

The actual algorithm uses only the elements with $i>j>k$.

### Objective Function of a Sampling Schedule

Given a schedule $\mathcal{T}$, the total cost is defined as

$$
J(\mathcal{T})=\sum_{m=2}^{K}C[t_{m-1},t_m,t_{m+1}]
$$

The summation starts at $m=2$ because the term for $m=1$ would require $t_0$, which does not exist. The last term, $m=K$, uses $t_{K+1}=0$.

The optimization problem is

$$
\min_{\mathcal{T}} J(\mathcal{T})
$$

subject to

$$
T=t_1>t_2>\cdots>t_K>0,\quad
t_m=T-m+1\quad (1\le m\le M),\quad
t_{K+1}=0
$$

### Dynamic Programming

View the schedule as a path from $T$ to $0$. Each key step is a node on this path. Since the cost of a segment, $C[i,j,k]$, depends on the previous key step $i$, the state must record the current key step, and the path table must record the previous key step.

Define $D[m,k]$ as the minimum cumulative cost of using exactly $m$ key steps and ending at key step $k$.
Define $P[m,k]$ as the previous key step that attains $D[m,k]$.
For $m>M$, the state transition equations are:

$$
D[m,k]=\min_{j>k}
\left(D[m-1,j]+C[P[m-1,j],j,k]\right)
$$
$$
P[m,k]=\arg\min_{j>k}
\left(D[m-1,j]+C[P[m-1,j],j,k]\right)
$$

Here, $j$ is the $(m-1)$-th key step, and $P[m-1,j]$ is the previous key step of $j$. The three consecutive key steps are $P[m-1,j]$, $j$, and $k$.

The initial conditions are:

$$
D[m,T-m+1]=0,\quad
P[m,T-m+1]=T-m+2,\quad
m=1,\dots,M
$$

The remaining states are:
$$
D[m,k]=+\infty,\quad
P[1,T]=T+1
$$

In addition:

$$
t_m=P[m+1,t_{m+1}],\quad
m=K,K-1,\dots,1
$$

The resulting $t_1,\dots,t_K$ are the selected key timesteps.

### Complexity

The number of states is $O(KT)$. Each state enumerates $O(T)$ predecessors $j$, so the time complexity is $O(KT^2)$ and the space complexity is $O(KT)$.

### A Hand-Computed Example

Let $T=6$, $K=4$, and $M=2$, with $t_1=6$ and $t_2=5$ fixed. Consider two candidate schedules, $(6,5,4,2)$ and $(6,5,3,2)$.

For $(6,5,4,2)$, the total cost is

$$
J=C[6,5,4]+C[5,4,2]+C[4,2,0]
$$

For $(6,5,3,2)$, the total cost is

$$
J=C[6,5,3]+C[5,3,2]+C[3,2,0]
$$

Assume

$$
C[6,5,4]=1,\quad C[5,4,2]=4,\quad C[4,2,0]=3
$$

$$
C[6,5,3]=2,\quad C[5,3,2]=1,\quad C[3,2,0]=1
$$

Then the total cost of $(6,5,4,2)$ is $1+4+3=8$, and the total cost of $(6,5,3,2)$ is $2+1+1=4$.

Dynamic programming compares the two prefixes at $D[4,2]$. Here, $D[3,3]=C[6,5,3]=2$ and $D[3,4]=C[6,5,4]=1$.

$$
D[3,3]+C[P[3,3],3,2]=2+1=3
$$

$$
D[3,4]+C[P[3,4],4,2]=1+4=5
$$

Therefore, $D[4,2]=3$ and $P[4,2]=3$. The terminal state is $D[5,0]=D[4,2]+C[3,2,0]=4$, so $(6,5,3,2)$ is selected. This example only illustrates the state transition; the paper's experiments use $T=50$ and $M=3$.

## Our Work

This repository implements the offline key-step selection of DPCache: the path-aware cost tensor, the paper's dynamic program, and an exact dynamic program. The cost tensor is built from synthetic feature trajectories with a linear extrapolation predictor, so the algorithm can be studied without running a diffusion model. The report and slides are in Chinese.

### Quick Start

Run the unit tests:

```bash
python3 -m unittest discover -s tests -t . -v
```

Run the hand-computed example, the baseline comparison, and the compressed-state counterexample:

```bash
python3 -m scripts.demo
```

Run the experiments and write `results/summary.json` and the figures under `results/figures/`:

```bash
python3 -m scripts.experiment
```

### Algorithm Map

| Course topic | File | Function |
| --- | --- | --- |
| Dynamic programming (paper) | `dpcache/dp.py` | `select_key_steps_paper` |
| Exact dynamic programming | `dpcache/dp.py` | `select_key_steps_exact` |
| Fixed-schedule baseline | `dpcache/baselines.py` | `uniform_schedule` |
| Greedy baseline | `dpcache/baselines.py` | `greedy_schedule` |
| Brute force | `dpcache/baselines.py` | `brute_force_schedule` |
| Path-aware cost | `dpcache/cost.py` | `build_cost_tensor` |

### Results

On the README example, the paper DP returns $(6,5,3,2)$ with cost 4, matching uniform spacing and brute force, while greedy returns $(6,5,4,3)$ with cost 1001. On a synthetic trajectory with $T=20$, $K=8$, and $M=3$, the paper DP costs 37.661, uniform spacing 39.243, and greedy 101.610. Across 20 synthetic seeds, the paper DP beats greedy on all 20 and beats uniform on 14, with average costs 40.879 for the paper DP and 41.875 for uniform spacing. The paper's $O(KT^2)$ DP keeps one best prefix per state, so it is not globally optimal: on the counterexample with $T=6$, $K=4$, and $M=2$, it returns $(6,5,4,2)$ with cost 100, while the exact DP and brute force return $(6,5,3,2)$ with cost 1. On 1000 random monotone cost tensors, the two algorithms differ in 171 cases. The exact DP uses state $(m,i,j)$ and runs in $O(KT^3)$; at $T=120$ with $K=10$ it takes 0.231 seconds.

The full analysis is in `report/report.md`. The presentation is in `slides/slides.pptx`. The source of the presentation is `slides/slides.md`.
