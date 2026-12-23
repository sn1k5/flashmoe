# 11｜测试策略与当前验证边界

## 1. 测试金字塔

- **参考单元测试**：稳定 softmax、online 递推、GQA、SwiGLU、router。
- **优化对照测试**：Triton/CUDA 与同输入 reference，比较输出和 LSE。
- **边界测试**：seq=1、非整除 tile、空专家、非均匀 varlen、top-k=T 小形状。
- **集成测试**：非默认 stream、CUDA Graph、重复调用、错误契约。
- **分布式测试**：双进程 EP 对单进程全局参考，容量与不均匀路由。

## 2. 为什么测试不使用一个宽容差

FP16、BF16、FP32 的舍入不同，head_dim/序列长度改变归约规模。测试按 dtype 给容差，同时检查 finite；极端输入要比较 LSE 和 NaN，不能仅看输出均值。

## 3. 在无 GPU 环境能证明什么

可以运行：Python 语法编译、CPU reference、文件映射检查、CLI 静态行为。安装 Triton 后，还可用解释器检查部分 kernel 数学和 tile metadata。不能证明：Triton 在目标 GPU 的编译与执行、PTX 在 SM80 正确执行、CuTe 与特定 CUTLASS 版本兼容、NCCL 多卡结果、性能提升。

因此 CI 分为 CPU 与 CUDA 两组。仓库交付时会明确本次实际执行到哪一级；未执行的项目不是“预计通过”。

## 4. 仓库自检

```bash
python tools/check_repository.py
python -m compileall -q src tests benchmarks examples
pytest -q                 # CPU/reference
TRITON_INTERPRET=1 python tools/validate_triton_interpreter.py  # 无 GPU 的语义补充检查
pytest -q -m cuda        # 有 NVIDIA GPU 时
```

`check_repository.py` 检查学习地图中的关键文件、README 阶段和禁止的占位标记。它不是 GPU 测试替代品。

## 5. 新增优化必须提交的证据

1. 一个不会绕过公共契约的实现；
2. 与前一阶段的数值对照；
3. 至少一个容易失败的边界 shape；
4. 同样计时边界的 benchmark JSON；
5. 新增约束与回退说明；
6. 若修改路由/EP，补充容量和通信统计。

## 6. 调试建议

- Triton：先用小 shape 和 `TRITON_INTERPRET=1`（版本支持时）辅助定位，再回原生执行；
- CUDA：compute-sanitizer memcheck/racecheck；
- 分布式：先 gloo 双进程，再单节点 NCCL，最后跨节点；
- 性能：保存 Nsight 报告和精确 config，而不是只保存一张截图。
