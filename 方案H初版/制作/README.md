# 轨道晨光

本目录提供首页循环影片的生成代码。网站播放已压制的本地文件，用户电脑无需实时渲染三维场景。卫星、轨道和照明用于视觉演示。

## 已有成品

- `dawn-ultra-master.mp4` 按 3840 × 2160 原生渲染，18 秒共 540 帧。`dawn-master.mp4` 是制作 648p 版本的 2560 × 1440 母版。母版只在制作目录使用，源码包保留渲染代码与网页成片。
- `../frontend/public/orbit/` 包含 2160p、1080p、648p 视频，静态首帧和署名。桌面自动模式按显示尺寸与像素密度选择，高分屏加载 4K，窄屏最高自动选择 1080p，节流时使用轻量版。自动模式连续等待四秒会降一档。也可在首页选择画质，浏览器会记住选择。
- 网页视频没有音轨。按钮音效由 `frontend/src/sonics.js` 在浏览器中合成，浏览器首次允许播放时才启用，静音偏好保存在浏览器内。
- 网页音效和背景播放互不影响。系统偏好减弱动态或启用节流时首先显示静帧。用户可手动播放。

## 重新渲染

需要 C++17 编译器 clang++、Python 3、NumPy、OpenCV、curl、cwebp 和带 libx264 的 FFmpeg。先进入本目录，执行以下命令。

```sh
python3 atlas.py
bash render.sh
bash ultra.sh
bash diagram.sh
```

`atlas.py` 在本地缺素材时取回 5 个 NASA 纹理文件，生成灯火、云层、地形和星尘的独立采样表。`orbit.cpp` 计算相机射线与球体的交点，投影经纬度并叠加地平线散射和太阳光晕。`craft.h` 生成光学组件、隔热层及太阳帆板的三维网格，按深度、阴影和反射栅格化。`orbits.h` 计算不同倾角的轨迹和移动光点。

`render.sh` 生成轻量版与静态首帧。`ultra.sh` 会调用 `encode-ultra.sh` 生成 4K 和 1080p 两个版本。要单独预览一个镜头，可在生成采样表后运行 `bash preview.sh 0`，输出为 `preview.png`。纹理取样和成片颜色经过艺术化处理，具体署名见 [图像来源](../frontend/public/orbit/credits.txt)。

## 前端构建

在 `../frontend` 中运行 `npm ci`，然后运行 `npm run build` 和 `node --test tests/*.test.mjs`。只将 `dist/client/` 的内容作为静态站点发布。原有同源 `/api` 计算服务、数据文件和正式提交结果由既有平台提供。


## 站点图

运行页的地图使用与影片相同的地球采样表。在本目录运行 `node stations.mjs` 可从 `maps/terrain` 重建浏览器使用的稀疏点阵。底图经纬度等距，仅用于显示站点分布。交互位置与详情来自 `frontend/src/stations.js` 的赛题站址。站点和计算参数均独立于底图。

## 算法演示

在已有 maps 采样表后运行 `bash diagram.sh` 即可重新渲染算法介绍的地球背景。前端按示例中每一步的出价、可见窗口或已排任务绘制连线。示意位置不代表真实站址或星历。
