# 一步推理

## 一步推理，很难得到质量很高的的结果，但是并非完全不可行，从不同noise level的xt进行一步推理得到x0。
### xt 来自于真实数据x0加噪，一步推理结果如下图所示：

<div align="center">
  <img src="sdxl_dql_multi_start.png" alt="" width="600"/>
</div>

即使从完全噪声进行一步推理，也仍然能得到一些结果，但在质量上很差。

### xt 来自于模型的ode轨迹，
