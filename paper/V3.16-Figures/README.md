# V3.16 论文初稿 · 两套实证图

[五页并排对照](CoalChem_V316_Comparison.pdf) · [原版论文](../V3.16/CoalChem_V316_RKX.pdf) · [原始计算结果](../../results/v316/)

两份初稿各 34 页，沿用同一份 [V3.16 文稿](../V3.16/CoalChem_V316_RKX.tex)。正文、章节、表格、公式、图题和图注均保留。两套图使用相同的计算结果，图 1 沿用原始研究框架图，图 2 至图 9 及附录图 C1、C2 均为 Matplotlib 矢量图，字体已嵌入。

| 版本 | 阅读 | 下载 | 独立图件 |
| --- | --- | --- | --- |
| A · V3.15.1 风格 | [论文 PDF](V3151/CoalChem_V316_V3151.pdf) | [Overleaf 压缩包](https://github.com/lairk0311/CoalChem-Lean/raw/refs/heads/V3.16-Figures/paper/V3.16-Figures/V3151/CoalChem_V316_V3151_Overleaf.zip) | [图件目录](V3151/figures/) |
| B · Machine 论文风格 | [论文 PDF](Machine/CoalChem_V316_Machine.pdf) | [Overleaf 压缩包](https://github.com/lairk0311/CoalChem-Lean/raw/refs/heads/V3.16-Figures/paper/V3.16-Figures/Machine/CoalChem_V316_Machine_Overleaf.zip) | [图件目录](Machine/figures/) |

## 对照阅读

两版图号和所在页相同。A 版沿用 [V3.15.1](../V3.15.1/figures/) 的数值标注、矩阵和政策配色。B 版参照 [Machine endowment cost model: task assignment between humans and machines](https://doi.org/10.1057/s41599-023-01622-0) 的闭框坐标、细线、内向刻度与箭头标注。

| 图号 | 论文页码 | 阅读要点 |
| --- | --- | --- |
| 2 | 13 | A 版将 152 个月的组合净价、亏损月份和月度转移概率放在一起。月度矩阵按式（6）计算，取十二次幂得到正文的年度矩阵。B 版直接标出两条价格分界线。 |
| 3 | 16 | A 版并列六项指标，三项保障率使用同一量程。B 版连接同一制度的两种条件保障率，右图比较相对 S0 的净福利增量。 |
| 4、5 | 17、18 | 图 4 将两端合同单独标点。图 5 的四个临界值按进入强度或其倒数即常态平均等待时间排列。 |
| 6、7 | 19、20 | 图 6 方框内为每年 84 步、平均持续 90 天的参照情景。图 7 标出正文比较的 5496 元/吨净价、4700 元/吨成本这一组情景。矩阵格子仅代表离散情景。 |
| 8、9 | 21、24 | 图 8 区分扩额与维持预算。图 9 左侧放大粗网格遗漏的高损失区间，两图的横纵坐标范围不同。 |
| C1、C2 | 31 | C1 将重合的 S0、S2 合并标注，保留末步及累积分布的端点跳跃。C2 的选择强度轴使用对数刻度。 |

## 使用与复现

上传任一压缩包到一个新的 Overleaf 项目，选择 XeLaTeX 编译包内唯一的 `.tex` 文件。压缩包已包含图件，无需 Python 或外部字体。两个目录中同一图号采用相同文件名，可复制对应的图件到新项目，自行组合。

如需从数据重绘，在仓库根目录安装原项目依赖及 `fonttools` 和 `PyMuPDF`，准备 [Noto Sans SC 可变字体](https://github.com/google/fonts/tree/main/ofl/notosanssc) 和 Liberation Sans。使用已归档的 V3.16 结果表、组合净价与原文稿即可复现。以下命令只写入本目录。再次生成前，如有自行编辑的同名副本，请先另存。

```bash
cd paper/V3.16-Figures
font="/path/to/NotoSansSC[wght].ttf"
python plot.py --font "$font"
for style in V3151 Machine
do
    (cd "$style" && latexmk -xelatex -interaction=nonstopmode -halt-on-error "CoalChem_V316_${style}.tex")
done
python package.py --font "$font"
```

绘图环境为 Matplotlib 3.10.8、NumPy 2.3.5、pandas 2.2.3、fontTools 4.61.1。`package.py` 使用 PyMuPDF 1.26.6 检查文稿、图件、页码和打包内容，并生成并排对照稿。两份压缩包均在本地独立解压重编，分别与对应的 PDF 逐页核对文字和渲染结果。
