"""Build self-contained Chinese PDF reports from measured outputs."""
import csv,json,sys
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"提交"
OUT.mkdir(exist_ok=True)
pdfmetrics.registerFont(TTFont("Chinese","C:/Windows/Fonts/simhei.ttf"))
normal=ParagraphStyle("body",fontName="Chinese",fontSize=10.5,leading=17,spaceAfter=8,wordWrap="CJK")
heading=ParagraphStyle("heading",parent=normal,fontSize=15,leading=22,spaceBefore=10,spaceAfter=10)
title=ParagraphStyle("title",parent=heading,fontSize=22,leading=30,spaceAfter=16)
small=ParagraphStyle("small",parent=normal,fontSize=8,leading=12)
def p(s,style=normal): return Paragraph(escape(str(s)),style)
def table(headers,rows,widths):
    t=Table([[p(v,small) for v in row] for row in [headers]+rows],colWidths=widths,repeatRows=1,hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#E6EDF4")),("GRID",(0,0),(-1,-1),.4,colors.HexColor("#CCCCCC")),("VALIGN",(0,0),(-1,-1),"MIDDLE"),("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6)]))
    return t
def footer(c,d):
    c.setFont("Chinese",9)
    c.drawRightString(550,25,str(d.page))
def build(path,flow):
    SimpleDocTemplate(str(path),pagesize=(595,842),rightMargin=44,leftMargin=44,topMargin=42,bottomMargin=40).build(flow,onFirstPage=footer,onLaterPages=footer)
if __name__ == "__main__":
    reports={}
    for task,topic in (("sms","垃圾短信识别"),("birds","鸟类与无人机干扰识别")):
        directory=ROOT/"results"/task
        data=json.loads((directory/"data.json").read_text(encoding="utf-8"))
        models=[json.loads(f.read_text(encoding="utf-8")) for f in directory.glob("*/metrics.json")]
        summary=json.loads((directory/"summary.json").read_text(encoding="utf-8"))
        best=next(m for m in models if m["model"]==summary["best"])
        reports[task]=best
        test=best["test"]
        flow=[p(topic,title),p("沈从瑢  PB24000209"),p("深度学习实践基础题实验报告")]
        flow += [p("实验目标与主要结果",heading),p(f"完成{topic}二分类，实现数据清洗、固定训练验证测试划分、三个配置对照、最优权重保存和独立测试。根据验证集宏平均 F1 选择 {best['model']}，测试准确率为 {test['accuracy']:.2%}，宏平均 F1 为 {test['macro_f1']:.4f}。")]
        flow += [p("数据来源与预处理",heading),p("数据来源  "+data["source"])]
        if task=="sms":
            flow += [p(f"使用公开英文 SMS Spam Collection。实际读取 {data['raw_lines']} 行，忽略空行，将文本转为小写并合并空白后去重，保留 {data['unique']} 条。标签冲突数为 {data['conflicts']}。正常短信记为 0，垃圾短信记为 1。英文短信含广告、促销等内容，当前结果适用于这份英文语料。"),
                     p(f"按类别分层，将去重文本以种子 42 划分为约 70%/15%/15%。词表仅统计训练部分，共 {data['vocabulary']} 个索引，0 为填充、1 为未知词。用正则切分单词、数字和标点，序列截断或补齐到 96 个词元。")]
        else:
            flow += [p(f"从公开 Birds vs Drone Dataset 下载图像，通过上级目录读取类别。统一转为 RGB 并中心裁切缩放至 96×96，按像素 SHA-256 去重后保留 {data['unique']} 张。鸟为 0，无人机为 1。"),
                     p(f"图像来源可能包含相邻视频帧。以 8×8 灰度平均哈希作外观特征，同类别哈希汉明距离不超过 4 的图像合并为连通组，共 {data['groups']} 组。按组分层划分，保证同一外观组只属于一个分区。该策略减少近似帧泄漏，但数据未提供原视频编号，仍无法证明跨场景独立。")]
        flow += [table(["分区","类别 0","类别 1","合计"],[[n,*c,sum(c)] for n,c in zip(["训练","验证","测试"],best["counts"])],[100,130,130,140]),
                 p("网络结构与实现",heading)]
        if task=="sms":
            flow += [p("均值嵌入基线采用 64 维词嵌入，忽略 PAD 后求序列均值，经过 Dropout 和二分类线性层。TextCNN 采用宽度分别为 3、4、5 的三路一维卷积，每路 64 通道，ReLU 后做全局最大池化，拼接成 192 维向量，再经过 Dropout 0.4 和分类层。加权版本仅改变交叉熵的类别权重。"),
                     Image(str(directory/"architecture.png"),width=500,height=75)]
        else:
            flow += [p("三段卷积块均为 3×3 卷积、BatchNorm、ReLU 和 2×2 最大池化。CNN16 的通道为 16/32/64，CNN32 为 32/64/128。末端自适应平均池化、Dropout 0.3 和二分类线性层输出两类得分。增强组在训练时随机水平翻转，并将亮度乘以 0.8–1.2 的随机因子。"),
                     Image(str(directory/"architecture.png"),width=500,height=75)]
        flow += [PageBreak(),p("实验设置与优化过程",heading),
                 p(f"硬件为 NVIDIA RTX 4050 Laptop GPU（6 GB），使用 Python 3.11、PyTorch 2.11.0+cu126。所有网络从随机初始化开始。批大小为 64，AdamW 学习率为 0.001，权重衰减为 0.0001，每组训练 {best['epochs']} 轮。每轮用验证集宏平均 F1 选择权重，预测阈值固定为 0.5。测试集仅在该配置权重选定后用于评估。"),
                 p("优化先比较基线与增加模型容量后的效果，再加入训练增强或类别加权；不根据测试成绩重新挑选训练轮次。每组固定种子为 42，当前对照属于单种子实验。"),
                 Image(str(directory/"curves.png"),width=500,height=172),
                 p("图 1  各配置训练损失与验证集宏平均 F1",small),
                 table(["配置","验证 F1","测试 F1","准确率","训练秒数"],[[m["model"],f"{m['validation_macro_f1']:.4f}",f"{m['test']['macro_f1']:.4f}",f"{m['test']['accuracy']:.2%}",f"{m['seconds']:.1f}"] for m in models],[150,85,85,90,90]),
                 p("结果分析",heading)]
        if task=="sms":
            flow += [p("TextCNN 的验证 F1 高于均值嵌入，局部词组特征在这份数据上更有效。加权模型的测试 F1 略高，但验证 F1 更低，最终仍按验证成绩保留 TextCNN。垃圾短信的精确率衡量拦截结果中真实垃圾的比例，召回率衡量垃圾短信被拦截的比例，两者必须同时关注。选定 TextCNN 的垃圾短信精确率为 90.43%，召回率为 87.63%，测试中有 9 条正常短信误报和 12 条垃圾短信漏报。")]
        else:
            flow += [p("CNN32 的验证 F1 最高，但测试 F1 低于 CNN16，说明加宽网络在当前小测试集上没有稳定收益。增强组的验证与测试成绩均低于未增强的 CNN32，水平翻转和亮度扰动未带来改善。训练损失下降并不保证验证 F1 持续提高，因此使用验证最优权重。低分辨率输入可能削弱细小目标的轮廓，复杂背景和外观近似也会导致误判。")]
        ci=summary["bootstrap_macro_f1_ci"]
        flow += [p(f"对固定测试集作 2,000 次样本自助重采样，宏平均 F1 的 95% 区间为 [{ci[0]:.4f}, {ci[1]:.4f}]。该区间描述当前测试样本的波动，未覆盖重新训练、跨场景或跨语言的变化。")]
        flow += [PageBreak(),p("混淆矩阵与错误分析",heading),Image(str(directory/"confusion.png"),width=290,height=228)]
        if task=="sms":
            errors=summary["errors"][:4]
            texts=data["texts"]
            flow += [table(["真实标签","预测概率","短信片段"],[[int(r["label"]),f"{float(r['positive_probability']):.3f}",texts[int(r["index"])][:160]] for r in errors],[60,70,370]),
                     p("短文本中表达口语化、关键词缺失和促销词出现在正常对话中，都可能影响分类。误拦截会干扰正常通信，漏拦截会保留垃圾短信，实际部署时需要结合用户反馈确定代价和阈值。")]
        else:
            flow += [Image(str(directory/"samples.png"),width=500,height=250),p("图 3  测试集误判与样例，图中概率为无人机概率",small)]
        flow += [p("完成流程与复现方法",heading),p(f"先运行 python download.py 下载公开数据，再执行 python experiment.py {task} 完成清洗、划分、训练及测试。运行 python figures.py 根据实际日志绘图。结果中包含分区索引、配置、逐轮指标、测试预测和 best.pt 权重。python predict.py {task} 输入文件 可进行单条推理。"),
                 p("代码与来源",heading),p("代码按本实验任务编写，使用 PyTorch 张量、卷积、优化器和数据加载接口。数据来源已在前文列出。PyTorch 接口说明见 https://pytorch.org/docs/stable/ 。完整源码和固定结果随附件提供。")]
        repo=ROOT/"repository_url.txt"
        if repo.exists(): flow.append(p("代码 Git 链接  "+repo.read_text().strip()))
        build(OUT/f"PB24000209沈从瑢{topic}.pdf",flow)
    # Keep this comparison separate from the two independently submittable reports.
    a,b=reports["sms"],reports["birds"]
    chosen="垃圾短信识别" if a["test"]["macro_f1"]>=b["test"]["macro_f1"] else "鸟类与无人机干扰识别"
    flow=[p("两个基础题目的比较",title),p("沈从瑢  PB24000209"),
          table(["题目","选定配置","测试宏 F1","测试准确率"],[["垃圾短信",a["model"],f"{a['test']['macro_f1']:.4f}",f"{a['test']['accuracy']:.2%}"],["鸟类与无人机",b["model"],f"{b['test']['macro_f1']:.4f}",f"{b['test']['accuracy']:.2%}"]],[120,150,115,115]),
          p(f"从本次测试指标看，{chosen}的宏平均 F1 更高。两个数据集的难度和规模不同，这一排序只适用于本次实验。"),
          p("综合提交建议",heading),p("优先提交垃圾短信识别。该题清洗与划分可明确复核，文本重复处理和词表训练边界清楚，三组实验有对应的模型容量与类别加权解释，完整测试集可快速复现。图像题加入了外观分组划分，但原数据未提供视频或拍摄场景编号，跨场景泛化仍有不确定性。"),
          p("两份作业均包含独立报告、完整训练代码、三个配置的日志、最优权重和逐条测试预测。选定模型使用验证集指标，不以测试成绩回头挑选配置。")]
    build(OUT/"两题比较与提交建议.pdf",flow)
