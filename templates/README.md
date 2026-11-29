# 2026 APMCM 论文模板、提交规范与承诺书（A 题）

本目录存放官方模板与规范，已按「规范 / Word 表 / LaTeX」归位；原始文件与 SHA-256 见根目录 [MATERIALS.csv](../MATERIALS.csv)。

## 1. 文件

| 文件 | 用途 |
|---|---|
| [submission-spec.pdf](submission-spec.pdf) | 官方《Essay format and submission specifications》，2 页，提交前必读 |
| [summary-sheet.docx](summary-sheet.docx) | 摘要页模板，含 team number / problem chosen 占位 |
| [control-sheet.docx](control-sheet.docx) | 控制页/承诺书，需打印并由每位队员手写签名 |
| [latex/main.tex](latex/main.tex) | LaTeX 论文模板，含示例结构 |
| [latex/main.pdf](latex/main.pdf) | 模板编译样例，仅用于看版式 |
| [latex/apmcmthesis.cls](latex/apmcmthesis.cls) · [apmcmthesis.cfg](latex/apmcmthesis.cfg) | 文档类与配置，`main.tex` 依赖 |
| [latex/ControlSheet.tex](latex/ControlSheet.tex) · [ControlSheet.pdf](latex/ControlSheet.pdf) | LaTeX 版控制页 |
| [latex/build/](latex/build) | 官方压缩包自带的 `.aux/.log/.toc/.synctex.gz`，可重新生成，不是提交物 |

## 2. 提交规范要点（以 PDF 原文为准）

1. **选题**：A/B/C/D 四选一，报名系统中选的题号必须与论文内容一致，否则取消资格。本题为 **A**。
2. **论文**：PDF，文件名 `#***.pdf`，`#` 为题号，`***` 为队号。A 题示例：`Aapmcm26300001.pdf`。
3. **控制页**：打印、全体队员签名，扫描为 PDF 或拍照为 JPG；文件名 `#***cns.pdf` 或 `#***cns.jpg`，例 `Aapmcm26300001cns.pdf`。
4. **支撑材料**：程序、数据（不含赛题原始数据）、结果等打包为 `#***fj.rar` 或 `#***fj.zip`，例 `Aapmcm26300001fj.zip`。
5. **结构**：第 1 页是摘要页（通常 1 页），第 2 页是目录页，正文从目录之后开始。
6. **页眉**：只允许队号与页码，例如 `Team Aapmcm26300001 Page 10 of 25`；**不得出现姓名、学校等信息**。
7. **语言**：论文必须用英文，正文与图表中不得出现中文。
8. **篇幅**：正文控制在 **25 页以内**，附录不限。
9. **字体**：通常 11 或 12 pt；其他排版细节无硬性要求，但应整洁美观。
10. **引用**：正文用方括号编号 `[1] [3]`；书籍注明页码。参考文献格式：
    - 书：`[ID] Author, Title[M], Place: Press, Year, start–end pages.`
    - 期刊：`[ID] author, paper name[J], journal, year, volume, start–end pages.`
    - 网络资源：`[ID] author, resource title, website, visit date (Y-M-D).`
11. **附录**：列出使用的软件与全部源代码；代码需保留到获奖名单公布，以备检测。
12. **未按规定格式提交**会被视为违规并取消资格。

## 3. 使用模板前必须修改

`latex/main.tex` 顶部：

```latex
\tihao{A}                    % A 题已正确，无需改题号
\baominghao{apmcm263XXXXX}   % 填入真实队号
```

`latex/ControlSheet.tex` 还需填：

```latex
\tihao{A}
\baominghao{263XXXXX}
\schoolname{...}
\membera{...} \memberb{...} \memberc{...}
\supervisor{...}
\filldate{...}
```

**注意：官方 `main.tex` 第 116 行引用了 `cat` 与 `gongzhonghao` 两张示例图，但压缩包内没有这两个文件，直接编译会报错。** 首次编译前应删除该 `figure` 环境，或替换为自己的图片。`main.pdf` 是作者环境里编译好的样例，不能据此认为本地可直接编译。

模板正文仍是占位示例（排队论、整数规划等），与 A 题无关，需要整体改写；不要保留模板中的示例文字或公众号图片。

## 4. 提交检查清单

- [ ] 报名系统题号为 **A**，论文内容确为 A 题
- [ ] 论文文件名 `Aapmcm<队号>.pdf`
- [ ] 第 1 页摘要、第 2 页目录，正文从第 3 页开始
- [ ] 页眉只有队号与页码，无姓名/学校
- [ ] 全文英文，图表无中文
- [ ] 正文 ≤ 25 页
- [ ] 所有图表在正文中被引用，编号连续
- [ ] 参考文献编号与正文引用一一对应
- [ ] 附录含软件名与全部代码
- [ ] 控制页已签名，文件名 `Aapmcm<队号>cns.pdf` 或 `.jpg`
- [ ] 支撑材料 `Aapmcm<队号>fj.zip`（如需要）
- [ ] 三份文件在截止前同时上传

## 5. 许可与来源

模板由 latexstudio 为 APMCM 提供（`main.tex` 头部注明），版权归原提供方；本目录仅保存官方发放的原始文件，未做内容修改（仅移动与改名）。
