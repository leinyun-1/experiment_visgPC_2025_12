## inpaiting

待重绘图像：
<div align="center">
  <img src="sd15_manual_result_masked.png" alt="方法1结果" width="600"/>
</div>


### 方法1：直接编辑区域加噪去噪

直接在编辑区域加噪去噪，其他区域保持清晰不动，也能生成较正常的结果。理论上说，一张图片中不同区域的noise level 不同，和训练时是存在gap的，也就是域外输入，网络应当表现出不耐受。

<div align="center">
  <img src="image.png" alt="方法1结果" width="600"/>
</div>

#### 去噪历史

去噪历史如下图：

<div style="overflow-x: auto; text-align: center;">
  <img src="sd15_manual_result_inpaiting_type0_denoise_history.png" style="width: 1200px; height: auto;"/>
</div>

### 方法2：非编辑区域使用原图加噪

非编辑区域使用原图加噪而不是pure noise或完全清晰原图，在每步denoise后，用原图加噪对非编辑区域进行替换。这样可以保证整图的noise level自始至终保持一致。能生成正常结果，但是边界连续性表现甚至不如方法1。

<div align="center">
  <img src="image-1.png" alt="方法2结果" width="600"/>
</div>

#### 去噪历史

去噪历史如下图：

<div style="overflow-x: auto; text-align: center;">
  <img src="sd15_manual_result_inpaiting_denoise_history.png" style="width: 1200px; height: auto;"/>
</div>


## inversion
利用sdxl进行inversion实验，使用直接加噪的方式进行inverison得到对应的xt，改动输入提示词实现编辑目标：将车辆从银色变为红色。
原图：
<div align="center">
  <img src="sdxl_manual_result.png" alt="方法1结果" width="600"/>
</div>
不同inversion strength [0,0.1,0.2,0.3,0.4,0.5,0.6] 下的inverison复原结果：
<div align="center">
  <img src="sdxl_manual_result_inversion_strength_0_0.1_0.2_0.3_0.4_0.5_0.6.png" alt="方法1结果" width="600"/>
</div>