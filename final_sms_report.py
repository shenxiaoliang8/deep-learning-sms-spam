"""Build a self-contained final SMS report from fixed experimental artifacts."""
import csv,json
from reportlab.platypus import Image,PageBreak
from build_reports import ROOT,p,heading,title,small,table,build
D=ROOT/"refined_sms"
O=ROOT/"最终提交"
O.mkdir(exist_ok=True)
read=lambda path:json.loads(path.read_text(encoding="utf-8"))
selection=read(D/"selection.json")
evaluation=read(D/"calibrated_evaluation.json")
audit=read(D/"audit.json")
uncertainty=read(D/"uncertainty.json")
repeated=read(ROOT/"improved/sms/TextCNNMatched/summary.json")
ngram=read(ROOT/"improved/sms/NgramEmbedding/summary.json")
word=read(ROOT/"improved/sms/WordEmbedding/summary.json")
rows=list(csv.DictReader((D/"predictions.csv").open(encoding="utf-8-sig")))
score=evaluation["test"]
flow=[p("垃圾短信识别",title),p("沈从瑢  PB24000209"),p("深度学习实践大作业"),
      p("代码 Git 链接  https://github.com/shenxiaoliang8/deep-learning-sms-spam",small),
      p(f"本实验构建短信二分类模型，比较 TextCNN、词嵌入、词与字符 n-gram 嵌入以及两种 TF-IDF 线性模型。最终方案由验证集选出，采用三种子 n-gram 模型的平均概率。测试准确率为 {score['accuracy']:.2%}，宏平均 F1 为 {score['macro_f1']:.4f}。"),
      p("数据集与处理流程",heading),
      p("数据来自 UCI SMS Spam Collection，为公开英文短信语料。按实际读取的 5,574 行，忽略空行并按小写、合并空白后的文本去重，保留 5,159 条，无同文本标签冲突。正常短信为 0，垃圾短信为 1。数据来源 https://archive.ics.uci.edu/dataset/228/sms+spam+collection"),
      table(["分区","正常短信","垃圾短信","合计"],[["训练",3161,449,3610],["验证",678,96,774],["测试",678,97,775]],[100,130,130,140]),
      p("复用固定种子 42 的分层数据划分。词表、词频、文档频率及 IDF 均只由训练集统计，验证集用于权重、方案和阈值选择。测试集已在早期迭代中查看，本报告的结果属于固定留出集上的探索性复评。"),
      p("特征与网络结构",heading),
      p("将短信转为小写并合并空白，正则切分英文词、数字和标点。最终方案把词 unigram、相邻词 bigram 和字符 trigram 作为特征，在训练集中取频次最高的 30,000 个特征。有效特征最长为 512，PAD 为 0，未知特征略过。"),
      Image(str(ROOT/"improved/sms/architecture.png"),width=500,height=55),
      p("每个特征嵌入为 64 维，EmbeddingBag 求均值后，由 64→2 的线性层输出二类得分，softmax 转为概率。三种子模型分别以自己的验证最优轮次保存权重，推理时平均三个垃圾短信概率。")]
flow += [PageBreak(),p("训练设置与对比实验",heading),
         p("硬件为 RTX 4050 Laptop GPU 6 GB，环境为 Python 3.11、PyTorch 2.11.0+cu126。随机种子为 42、123、2026。固定批大小 64，使用 AdamW 和交叉熵。每种模型分别按验证宏平均 F1 选择权重。"),
         table(["方案","训练设置","作用"],[
          ["TextCNN","15 轮，lr 0.001，wd 0.0001","原始模型的三种子重复"],
          ["WordEmbedding","25 轮，lr 0.003，wd 0.001","只使用词特征的消融"],
          ["NgramEmbedding","25 轮，lr 0.003，wd 0.001","词、词组与字符特征"],
          ["两种 TF-IDF 线性","40 轮，lr 0.01，wd 0.01","验证稀疏加权特征方案"]],[125,190,185]),
         p("TF-IDF 方案使用同一训练集的 30,000 个特征，IDF=log((N+1)/(df+1))+1。分别采用 1+log(tf) 与二值 tf，再做 L2 归一化。每条短信保留最多 1,024 个不同特征，使用加权 EmbeddingBag 直接形成二类线性得分。新方案按验证集比较后未进入最终模型。"),
         table(["三种子配置","平均验证宏 F1","平均测试宏 F1","测试样本标准差"],[
          ["TextCNN",f"{repeated['mean_validation_macro_f1']:.4f}",f"{repeated['mean_test_macro_f1']:.4f}",f"{repeated['std_test_macro_f1']:.4f}"],
          ["仅词嵌入",f"{word['mean_validation_macro_f1']:.4f}",f"{word['mean_test_macro_f1']:.4f}",f"{word['std_test_macro_f1']:.4f}"],
          ["词与字符 n-gram",f"{ngram['mean_validation_macro_f1']:.4f}",f"{ngram['mean_test_macro_f1']:.4f}",f"{ngram['std_test_macro_f1']:.4f}"]],[170,110,110,110]),
         p("词嵌入与 n-gram 消融采用相同训练轮数和优化设置，但特征数、参数量也随特征扩展而增加，因此不能将全部收益归因于词序或字符信息。"),
         Image(str(D/"selection.png"),width=500,height=167),
         p("图 2  三种子平均概率方案的验证比较与 TF-IDF 训练曲线",small)]
flow += [PageBreak(),p("最终结果与阈值选择",heading),
         table(["指标","结果"],[["最终方案",selection["chosen"]],["准确率",f"{score['accuracy']:.2%}"],
           ["垃圾短信精确率",f"{score['precision']:.2%}"],["垃圾短信召回率",f"{score['recall']:.2%}"],
           ["垃圾短信 F1",f"{score['f1']:.4f}"],["宏平均 F1",f"{score['macro_f1']:.4f}"]],[220,280]),
         p("阈值在验证集按 0.10 至 0.90、间隔 0.05 的网格比较，选择宏平均 F1 最大者，同分时取最接近 0.5 的阈值。实测仍选中 0.5。新增的特征加权和阈值搜索未提高最终测试分数，保留结果可以检查优化方向的实际效果。"),
         Image(str(D/"threshold.png"),width=430,height=166),
         p("图 3  验证集上的阈值敏感性",small),
         p(f"固定测试集作 3,000 次样本自助重采样，最终宏平均 F1 的 95% 区间为 [{uncertainty['macro_f1_ci'][0]:.4f}, {uncertainty['macro_f1_ci'][1]:.4f}]。与初始 TextCNN（种子 42）的成对 F1 差值区间为 [{uncertainty['delta_from_original_ci'][0]:.4f}, {uncertainty['delta_from_original_ci'][1]:.4f}]。该区间描述样本抽样波动，不代表新语料的泛化区间。"),
         p("数据审计与压力测试",heading),
         p(f"将 URL、数字和标点差异规范化后，测试集中有 {audit['template_overlap']} 条与训练集模板相同。只在其余 {audit['template_novel_count']} 条上计算，宏平均 F1 为 {audit['template_novel']['macro_f1']:.4f}。这只是固定规则下的子集检查，不能排除所有语义近似。"),
         p(f"以种子 2026 随机将每个字母以 5% 概率替换为随机小写字母，单次测试宏平均 F1 为 {audit['character_noise']['macro_f1']:.4f}。该值略高于干净文本，只能说明这次合成扰动没有导致整体下降，无法据此断言噪声有益。")]
errors=[r for label in ("0","1") for r in [q for q in rows if q["label"]==label and (float(q["positive_probability"])>=.5)!=(label=="1")][:2]]
flow += [PageBreak(),p("错误分析与实验完成流程",heading),
         Image(str(ROOT/"improved/sms/confusion.png"),width=270,height=212),
         table(["真实标签","垃圾概率","短信片段"],[[r["label"],f"{float(r['positive_probability']):.3f}",r["text"][:145].replace("£","GBP ")] for r in errors],[65,75,360]),
         p("最终有 1 条正常短信被误拦截，10 条垃圾短信被漏识别。短信较短、表面含义与真实用途不一致、部分特征训练中稀少，都可能影响判断。当前使用英文语料，中文广告和诈骗短信的效果需要另行验证。"),
         p("完成与复现流程",heading),
         p("使用固定数据和分区运行 repeat_baseline.py 完成重复基线，运行 refine_sms.py 训练两种 TF-IDF 方案并按验证集选型，运行 select_threshold.py 确定操作阈值，运行 audit_sms.py 做模板检查与合成扰动测试。final_sms_figures.py 生成统计图，final_sms_report.py 生成报告。predict_final_sms.py 可对 UTF-8 短信文本文件进行预测。初版与上一轮训练入口、数据和权重也随包保留。"),
         p("参考来源与实现",heading),
         p("Joulin et al. 2017. Bag of Tricks for Efficient Text Classification. https://aclanthology.org/E17-2068/",small),
         p("Wang and Manning. 2012. Baselines and Bigrams. https://aclanthology.org/P12-2018/ 。本实验借鉴比较特征与简单分类器的研究思路，未实现论文的 NB-SVM。",small),
         p("TF-IDF 定义 https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfTransformer.html 。本实验用 NumPy 与 PyTorch 实现特征权重及线性模型，模型训练与指标计算脚本随附。",small)]
build(O/"PB24000209沈从瑢垃圾短信识别.pdf",flow)
