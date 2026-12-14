# Online Softmax + Top-K

算子按行处理连续的二维 logits，支持 FP32、FP16 和 BF16 输入。输出概率使用 FP32，索引使用 int64。每项候选概率的分母始终覆盖整行。CUDA 实现按 logit 降序选取，相同 logit 优先选取索引较小的元素。PyTorch 性能基线沿用原生 Top-K 的并列行为。

| 入口 | 对应实现 |
|---|---|
| `reference_topk(x, k)` | FP64 参考和确定性索引顺序 |
| `pytorch_softmax_topk(x, k)` | P0，完整 Softmax 后取 Top-K |
| `pytorch_topk_normalize(x, k)` | P1，先选 logits，再用全行最大值和指数和归一化 |
| `cuda_softmax(x, online=False/True)` | S0/S1，传统和在线全行 Softmax |
| `cuda_topk(x, k)` | 独立 Top-K，返回所选 logits 及索引 |
| `cuda_softmax_topk(x, k, fused=False, online=False/True)` | C0/C1，CUDA Softmax 与独立 CUDA Top-K，再按索引取概率 |
| `cuda_softmax_topk(x, k, fused=True, online=False/True)` | F0/F1，一个 CTA 负责一行，在同一 kernel 内生成归一化统计量和候选 |

CUDA Top-K 在 `k <= 32` 时使用原生 kernel。k=1 用块内归约，其余小 k 用 CUB 块内基数排序产生局部候选，再由首个 warp 合并。长行由同一个 CTA 遍历多个 tile。较大的 k 使用 PyTorch 稳定排序保底。接口支持有限输入和前向计算。

## 构建和测试

在本目录运行。基线和参考测试可以使用 CPU。CUDA 测试需要先构建扩展，并在 GPU 节点运行。

```bash
python -m pytest -q
export TORCH_CUDA_ARCH_LIST=9.0  # Hopper 示例，按目标 GPU 调整
python setup.py build_ext --inplace
python -m pytest -q
```

在进入 GPU 测试前，可用以下命令核对设备可见、模块可导入。CPU 节点上的离线编译也可通过导入检查。

```bash
python -c 'import torch; from online_softmax_topk import _cuda; print(torch.__version__, torch.cuda.is_available(), _cuda.__file__)'
```

## S0/S1 独立 Softmax 复测

S0 和 S1 都使用 256 线程、FP32 快速指数和整行倒数。S1 每线程先计算四项的局部统计量，再合并在线状态。复测保留 20 个原配置，并加入 FP32、4000 行的大批量配置。

```bash
python -m benchmarks.compare --softmax-only --output results/softmax_retest
```

## F0/F1 融合 Softmax + Top-K 复测

两个融合版本都使用每行 256 线程、相同的 Top-K 候选算法和 FP32 快速指数。F0 第一遍求行最大值，第二遍计算指数和并选择候选。F1 在选择候选的同一次扫描中将四项局部统计量在线合并。两版的 `k=1,5` 使用线程内候选与 CTA 归并，其他 `k <= 32` 按 tile 排序。

复测保留原有 84 个 Softmax + Top-K 配置，并加入 FP32、10 或 4000 行、`k=1,5` 的 20 个配置。

```bash
python -m benchmarks.compare --softmax-topk-only --output results/fused_retest
```
