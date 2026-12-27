# AI 文本检测与“去 AI 味”攻防教学实验台

面向课程作业题目 **「面向 AI 写作场景‘去 AI 味’：文本 AI 检测、去 AI 特征攻防研究」** 的可复现研究仓库：
中文语料构建、五类检测器对照、五类规避扰动、McNemar 配对检验、KGW 水印教学复现、
风险伦理报告、教师综合研判 SOP，以及一个本地运行的“写作质量辅助 + 教师研判看板”Web 工具。

> **伦理与用途红线**：本项目仅用于检测原理教学、检测器鲁棒性研究与写作质量辅助。
> **不提供**一键规避检测产品、隐形字符/同形字混淆、元数据或版权溯源水印清除功能；
> **任何检测器分数都不能直接作为认定学生作弊的依据**。详见
> [风险与伦理分析报告](docs/03_风险与伦理分析报告.md) 与
> [教师端综合研判流程 SOP](docs/04_教师端综合研判流程SOP.md)。

---

## 1. 一分钟快速开始

```powershell
# Windows + PowerShell；Python 3.14（3.10+ 应可运行）
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/

# 可选：复制 .env.example 为 .env 并填入 DEEPSEEK_API_KEY（用于 AI 作文生成 / LLM 改写 / LLM 评审）
# 不配置 Key 也可用 --skip-llm 跑完全部本地实验

python run_all.py --skip-llm --tests     # 离线全流程（本地三器 + HF 中文 RoBERTa + 水印 + 图表 + 单测）
python app\server.py                     # 启动 Web 工具：http://127.0.0.1:5000/
```

完整在线流程（含 48 篇 AI 作文、68 条 LLM 深度改写、LLM 评审，调用均有内容寻址缓存，可断点续跑）：

```powershell
python run_all.py --tests
```

常用开关：`--skip-llm`（跳过全部在线 LLM）、`--skip-hf`（跳过约 400MB 的 RoBERTa 下载）、
`--tests`（结束后运行单元测试）。

## 2. 目录结构

```
aitext-forensics-lab/
├── config.json                 # 全部实验参数（抽样、种子、攻击强度、水印、阈值校准）
├── run_all.py                  # 01→07 一键编排
├── scripts/                    # 七个可单独重跑的实验步骤
├── src/aitextlab/              # 核心库：特征/语料/攻击/水印/生成/统计/图表/检测器
│   └── detectors/              # rule_rubric / tfidf_lr / stylo_rf / hf_roberta / llm_judge
├── app/                        # Flask 本地工具
│   ├── server.py               # / 写作辅助页、/teacher 看板、JSON API
│   ├── suggestions.py          # 写作建议与绿/黄/橙复核分层
│   ├── templates/              # index.html、teacher.html
│   └── static/style.css
├── tests/                      # unittest：特征/攻击/水印/指标/条件ASR/PII 扫描（20 例）
├── data/
│   ├── raw/                    # hc3_all.jsonl（不入库）、jd_human_sample.csv（最小字段）
│   ├── processed/              # 421 样本、2173 变体、detections、manifest（随仓库分发）
│   └── interim/                # llm_cache/ 与日志（不入库）
├── outputs/
│   ├── tables/                 # 全部 CSV/JSON 指标表
│   ├── figures/                # fig01–fig08 中文图表
│   └── models/                 # 三个校准后的本地检测器 pkl（不入库，可重训）
└── docs/                       # 五份报告与调研文档
```

## 3. 数据与实验规模

| 数据集 | 标签 | 数量 | 角色 |
|---|---|---:|---|
| HC3-Chinese（7 领域均衡，问题级 train/val/test 划分，同题不跨集） | 人 145 / AI 168 | 313 | 主评测，同分布基线 |
| 真实招聘 JD（人社来源，最小字段脱敏） | 人类 | 60 | 模板化人类文本**误报压力集** |
| DeepSeek 学生风格作文（6 体裁 × 8） | AI | 48 | 跨模型/跨体裁 **OOD 泛化集** |
| **原始样本合计** | 205 / 216 | **421** | |
| 变体矩阵（original + 4 确定性攻击 + LLM 改写 68 条） | — | **2,173** | 配对攻防评测 |

五类扰动臂：同义词替换（0.14）、句式重组、口语化（0.18）、低频误写（0.008）、LLM 深度改写（仅留出 AI cohort 68 条）。
所有随机过程固定种子；LLM 调用以消息哈希缓存，中断重跑只补未完成项。

## 4. 检测器

1. **rule_rubric**：7 个公开风格组件（套话密度、句长 CV、标点节奏、人称/语气词等）加权，阈值在人类验证集按 FPR≈10% 校准（本次 τ≈0.285）；
2. **tfidf_lr**：jieba 词 1–2 gram + 字符 2–4 gram TF-IDF FeatureUnion + 逻辑回归（τ≈0.486）；
3. **stylo_rf**：26 维风格特征 + 字符 3-gram LM 意外度，400 树随机森林（τ≈0.928），输出特征重要性；
4. **hf_roberta_zh**：`Hello-SimpleAI/chatgpt-detector-roberta-chinese`（经 hf-mirror 下载，失败优雅跳过）；
5. **llm_judge**：DeepSeek 结构化 rubric 评审（反偏见提示、JSON 评分与理由；子集运行、全缓存）。

## 5. 真实实验结果（本次运行，数字均可在 `outputs/tables/` 复核）

### 5.1 干净文本基础指标（留出集；阈值均在验证集校准）

| 检测器 | HC3测试 F1 / 召回 / FPR (n=38) | JD 人类 FPR (n=60) | OOD 作文召回 (n=48) | 全部留出 F1 / FPR (n=146) |
|---|---|---|---|---|
| 中文 RoBERTa | **1.00 / 1.00 / 0.00** | 0.083 | **0.00** | 0.430 / 0.064 |
| TF-IDF+LR | 0.930 / 1.00 / 0.167 | 0.117 | 0.042 | **0.440** / 0.128 |
| 风格随机森林 | 0.571 / 0.400 / 0.000 | **0.000** | 0.000 | 0.211 / 0.000 |
| 规则风格 | 0.240 / 0.150 / 0.111 | **0.383** | 0.042 | 0.102 / 0.321 |

读数要点（课堂讨论价值很高）：

- **同分布满分 ≠ 通用可靠**：RoBERTa 在 HC3 测试集 F1=1.00，但该模型本身就在 HC3 类数据上微调；
  换成本课题生成的“普通学生风格”OOD 作文后召回为 **0**——检测器对新模型/新 Prompt/新体裁泛化失效；
- **误报随体裁剧变**：规则检测器在 HC3 人类上 FPR 0.11，在模板化真实 JD 上高达 **0.383**；
  正式、程式化的人类文本最容易被冤枉；
- **严格校准的阈值会压低召回**：StyloRF 阈值 0.928（为把验证集 FPR 压到 10% 附近），JD FPR=0 但 HC3 召回仅 0.40；
  阈值选择本质是误报/漏报的价值权衡，不存在“客观 0.5”。

完整置信区间（Bootstrap 1000 次）见 [clean_metrics.csv](outputs/tables/clean_metrics.csv)。

### 5.2 规避对照（AI 样本，配对；条件 ASR = 改前已检出样本中改后翻转为人类的比例）

LLM 深度改写臂（68 对，其中改前被各器检出数不同）：

| 检测器 | 改前检出 | 条件 ASR | 翻转/检出 | McNemar p | 平均分数变化 |
|---|---:|---:|---:|---:|---:|
| 中文 RoBERTa | 20/68 | **0.50** | 10/20 | 0.0020 | −0.085 |
| TF-IDF+LR | 22/68 | 0.27 | 6/22 | 0.0312 | −0.053 |
| 风格随机森林 | 8/68 | 0.50 | 4/8 | 0.125 | −0.100 |
| 规则风格 | 5/68 | 1.00（分母极小） | 5/5 | 0.0636 | +0.034 |

- 同义词/句式/口语化/低频误写四个**轻扰动**臂在本实验强度下 ASR 多为 0–0.2（口语化对规则器除外，3/5），
  说明成熟检测器对轻微扰动有一定韧性，但深度改写可显著翻转判定，且 McNemar 检验在 RoBERTa/TF-IDF 上显著；
- **大量 OOD 作文改前就未被检出**（RoBERTa 20 个检出全部来自 HC3），因此条件 ASR 与“无条件规避率”
  （`evade_rate_after_all`，0.76–0.94）必须分开解读；这正说明“检测通过 ≠ 独立完成”；
- 低频误写会损伤可读性，不是合理的“去 AI 味”手段；人类文本经 typo 等扰动后规则器 FPR
  在 0.30 高位波动（与原始基线接近），检测器对输入扰动本身也不稳定。

完整数据见 [attack_metrics.csv](outputs/tables/attack_metrics.csv) 与
[human_variant_fpr.csv](outputs/tables/human_variant_fpr.csv)。

LLM 评审（DeepSeek）因 API 成本只运行在 23 条干净留出样本与 12 对改写配对的子集上：
子集 F1=0.923、JD 人类 FPR=0.20、OOD 召回=1.00，改写条件 ASR=0.42（5/12，p=0.0625）。
其置信区间宽、样本经成本抽样，**只作“可解释第二意见”演示，不与全量检测器排名比较**；
共发起 133 次 API 调用、40 次缓存命中、0 错误。

### 5.3 KGW 教学水印功效（200 token 流，200 次蒙特卡洛，z 阈值 4.0）

| 编辑率 | 水印流平均 z | 检出率 | 零假设假阳性 |
|---:|---:|---:|---:|
| 0% | 10.71 | 1.00 | 0.00 |
| 10% | 9.09 | 1.00 | 0.00 |
| 20% | 7.48 | 1.00 | 0.00 |
| 30% | 5.98 | 0.97 | 0.00 |
| 40% | 4.68 | 0.78 | 0.00 |

长度 × 编辑率全表见 [watermark_simulation.csv](outputs/tables/watermark_simulation.csv)；
对真实中文文本的字符方案探针见 [watermark_probes.csv](outputs/tables/watermark_probes.csv)
（**方案与真实平台不对齐，不能用于判定**）。

### 5.4 图表（`outputs/figures/`，中文显示已验证）

| | |
|---|---|
| ![基础指标](outputs/figures/fig01_clean_metrics.png) | ![条件ASR热力图](outputs/figures/fig02_attack_asr_heatmap.png) |
| ![分数箱线](outputs/figures/fig03_score_shift_boxplot.png) | ![风格散点](outputs/figures/fig04_burstiness_scatter.png) |
| ![水印衰减](outputs/figures/fig05_watermark_decay.png) | ![人类FPR](outputs/figures/fig06_human_fpr.png) |
| ![ROC](outputs/figures/fig07_roc_curves.png) | ![特征重要性](outputs/figures/fig08_feature_importance.png) |

## 6. Web 工具

- **写作辅助页** <http://127.0.0.1:5000/>：粘贴文本 → 三个本地检测器 P(AI) 分数条与校准阈值线、
  可解释规则分项、套话高亮、写作质量建议、风格特征、教学水印探针、伦理提示；
- **教师看板** <http://127.0.0.1:5000/teacher>：KPI、11 条自动关键发现、8 张图表、
  全部指标表（含 NA 与置信区间）、421 条样本浏览、样本详情弹窗与 **10 项人工研判清单**。

页面已通过浏览器端到端验证（KPI/图表/表格/弹窗/分析交互全部 PASS）。
工具不提供“绕过检测”改写；建议只针对表达质量（具体性、节奏、证据、套话），并提示透明披露。

## 7. 测试与数据安全

```powershell
python -m unittest discover -s tests -v
```

20 个用例覆盖：句长/套话/LM 意外度、攻击确定性复现与替换有效性、水印零假设与功效及编辑衰减、
混淆矩阵/P/R/F1/McNemar/Bootstrap、**条件 ASR 定义回归**，以及对 `data/processed`、`outputs/tables`
的手机号/邮箱/身份证/QQ 号与密钥 PII 扫描。提交前另用正则确认 `.env`、`hc3_all.jsonl`、
`llm_cache/`、模型 pkl 均未被 Git 跟踪。

## 8. 文档导航

- [01 检测器原理调研](docs/01_检测器原理调研.md)：困惑度/burstiness、TF-IDF、DetectGPT 曲率、RoBERTa、LLM 评审、KGW 水印；
- [02 实验方案与对照设计](docs/02_实验方案与对照设计.md)：抽样、划分、变体矩阵、cohort、指标与效度威胁；
- [03 风险与伦理分析报告](docs/03_风险与伦理分析报告.md)：误报偏见、漏报与规避、水印边界、隐私、程序正义、法规；
- [04 教师端综合研判流程 SOP](docs/04_教师端综合研判流程SOP.md)：8 步复核流程、分级处置、申诉与沟通话术；
- [05 参考文献](docs/05_参考文献.md)：11 篇核心 arXiv（编号已逐一核实）、模型数据来源、中国法规标准。

## 9. 主要参考（完整列表见 docs/05）

HC3（arXiv:2301.07597）、KGW 水印（arXiv:2301.10226）、paraphrase 规避（arXiv:2303.13408）、
检测可靠性（arXiv:2303.11156）、非母语偏见（arXiv:2304.02819）、DetectGPT（arXiv:2301.11305）、
Fast-DetectGPT（arXiv:2310.05130）、GLTR（arXiv:1906.04043）等；
法规：《生成式人工智能服务管理暂行办法》（2023-08-15 施行）、
《人工智能生成合成内容标识办法》（2025-09-01 施行）、GB 45438-2025（2025-09-01 实施）。

## 10. 局限性与声明

- 学生风格 AI 作文仅 48 篇、HC3 存在年代差，攻击臂为教学近似，ASR 应视为鲁棒性演示而非“规避排行榜”；
- 所有指标绑定本次数据、阈值与模型版本，更换数据/模型后必须重新校准与评测；
- 本仓库不构成法律意见，真实教学接入需另行完成伦理审查、告知同意、数据安全评估与校规对接；
- 请遵守课程学术诚信政策与 AI 透明披露要求，**技术研究用于理解检测边界，而非帮助作弊或移除版权标识**。
