"""Fixed synthetic curriculum. Only the reviewed pilot and authored topics below."""

from collections import Counter
from promptcraft.paths import LOCAL, offline
from promptcraft.core.engine import generate
from promptcraft.core.models import Request
from promptcraft.data.pipeline import Sample, read, write, digest, audit, export
from promptcraft.generators.runtime import tokenizer, identity

PPT = [
    """桥梁巡检 砂石分级 交通拥堵 潮汐预测 山区降雨 物流分拣 路网优化 语音识别 绿地降温 果园灌溉
历史街区 噪声监测 城市热岛 盲道识别 港口调度 教室采光 博物馆导览 灯塔维护 隧道检测 纸张老化
风速估计 山林防火 材料疲劳 道路积水 课程推荐 档案归类 种子计数 轨道磨损 遥感测绘 布料染色
湖面漂浮物 仓储布局 区域供暖 电网调峰 泥沙沉积 地震预警 织物缺陷 石刻保护 楼宇节能 植物图鉴
农田轮作 公交客流 海岸侵蚀 风机检修 矿物分类 冰川消融 花粉识别 古城排水 社区养老 校园配送
无人机航拍 书法检索 林地碳储量 高架桥隔音 河道清淤""",
    "城市夜景 北斗定位 花卉保鲜 陶器修复 机场疏运 电池回收 雨林物种 机械振动 山地步道 风筝设计 车牌识别 水下摄影 高铁换乘 石窟照明",
    "校园食堂 冰雪道路 图书推荐 窑炉控温 候鸟迁徙 港湾水质 工业除尘 竹林生长 草原退化 渔船定位 茶园采摘 体育馆通风 海岛供水 路灯巡修 铁路货运 古树保护 污水处理 剧场声场 藻类监测 共享单车",
]
AD = [
    """蓝釉茶碗 黄铜书签 胡桃木托盘 亚麻抱枕 透明笔盒 绿色水壶 米色挎包 陶瓷香炉 黑色键盘 竹制杯架
蓝色丝巾 玻璃糖罐 软木画框 金属镇纸 红色信封 双色袜子 棕色钱包 银色茶匙 竹柄折扇 棉麻窗帘
黄色积木 黑胶唱片 白色镜盒 橙色果盘 木柄梳子 紫色领带 铝合金支架 天蓝色餐垫 亚克力立牌 蓝色毛巾
铜制铃铛 橙色抱枕套 竹制砧板 灰色手套 白色闹铃 陶土茶宠 条纹衬衫 硅胶冰格 透明花器 木纹音箱
银色钢笔 藤编坐垫 黄色闹表 绿釉汤勺 圆形镜子 牛皮纸袋 玻璃烟灰缸 黑色皮鞋 彩色回形针 橡胶印章
棉质围裙 手绘明信片 透明文件袋 紫色鼠标 金色发夹""",
    "青瓷餐碟 帆布画袋 米白色拖鞋 竹纤维毛毯 黄铜钥匙扣 粉色便签 玻璃油瓶 条纹领结 红色日历 木质衣架 灰色鼠标垫 蓝色浴巾 陶瓷汤锅 银色吊坠",
    "白色棒球帽 紫砂茶杯 漆木首饰盒 磨砂笔筒袋 黄色发带 绿色购物袋 不锈钢水槽架 珊瑚色桌旗 黄铜烛台 透明收纳罐 格纹野餐垫 黑色相机包 木质拼图 绿色陶盘 乳白色灯罩 条纹靠背垫 橙色卡套 深蓝色毛衣 白色风铃 麻绳挂饰",
]
TASKS = [
    ("项目进展，1页", "将完成项和待办项分栏，标明记录日期和责任人，未提供的进度留空。"),
    (
        "实验对比，2页，标明单位",
        "在相同条件下并列两组观测值，写清单位和数据出处，缺测项用空格表示。",
    ),
    (
        "论文解读，3页，原文另附",
        "对照原文列出研究问题、样本范围与方法，图表注明原页码，未报告的结论不补写。",
    ),
    ("毕业答辩，4页", "用一张流程图展示研究步骤，分别指出已验证的发现与研究局限。"),
    ("项目立项，2页，不编预算", "按需求、可交付成果和验收方式组织，预算缺少依据时标待核实。"),
    ("方法比较，只做第3页", "用对照表列出方法、适用条件与局限，不推测排名。"),
    ("工作汇报，1页，3分钟", "用时间轴表示工作节点，区分计划时间和实际时间。"),
    ("实验结果汇报，2页", "分开显示观察与解释，图旁列单位和记录来源，未提供的值标待核实。"),
    ("阶段总结，1页", "先列有依据的进展，再写下一步验证动作，删掉空泛评价。"),
    ("项目复盘，2页", "用两栏对照计划和实际情况，缺失处标待核实。"),
]
SHOTS = [
    "单镜头，白色背景，固定机位",
    "6秒2镜，柔和侧光，不露脸",
    "9秒3镜，禁止新增文字",
    "单镜头，参考图，禁止变形",
    "8秒2镜，窗边场景，不写价格",
    "单镜头，灰色背景，突出表面纹理",
    "单镜头，手将商品放到桌面，不露脸",
    "2镜，横屏，禁止改色",
    "单镜头，暖光",
    "2镜，固定机位",
]


def make(scene, topic, i, split):
    ppt = scene == "ppt"
    j = i % 10
    brief = topic + (TASKS[j][0] if ppt else "，" + SHOTS[j])
    req = Request(scene=scene, brief=brief)
    if j == 8:
        req = Request(
            scene=scene, action="rewrite", old_text=brief, brief=topic + "，精简表述，保留原有结构"
        )
    if j == 9:
        req = Request(
            scene=scene,
            action="revise",
            previous=generate(req),
            edit_ids=["p2" if ppt else "s2"],
            brief=topic + "，只精简所选部分",
        )
    target = generate(req)
    if not target.blocks:
        raise ValueError((topic, target.questions))
    target.status = "ready"
    target.notes = []
    target.assumptions = []
    block = target.blocks[-1 if j == 9 else 0]
    if ppt:
        block.text = "请仅依据已有材料，围绕" + topic + "，" + TASKS[j][1]
    else:
        for k, b in enumerate(target.blocks):
            if j == 9 and k == 0:
                continue
            action = (
                "手从侧面将商品轻放在桌面中央，松开后退出画面。"
                if j == 6
                else (
                    "按参考图核对外轮廓，保持边缘完整。"
                    if j == 3
                    else (
                        "正面近景，保持主体完整入画。"
                        if k == 0 and len(target.blocks) > 1
                        else (
                            "保留上镜朝向，定格全貌。"
                            if k == 2
                            else "固定机位，侧光呈现表面纹理与边缘细节。"
                        )
                    )
                )
            )
            b.text = f"{b.duration_s:g} 秒。" + "。".join(target.protected) + "。" + action
    name = f"expand-{scene}-{split}-{i:02}"
    return Sample(
        id=name,
        group_id=topic,
        request=req,
        target=target,
        split=split,
        source="synthetic",
        reviewed=True,
        authorized=True,
        redacted=True,
        tags=[req.action, str(j)],
        reason="预设合成任务，按题材指定证据要求或逐镜动作并校验结构",
    )


def build():
    assert (
        digest(LOCAL / "reviewed.jsonl")
        == "a0e2917ad1602330afa4b825b4836920ffbdc9d60582b8d7d6e9ed4cc06fb23e"
    )
    rows = [Sample.model_validate(x) for x in read(LOCAL / "reviewed.jsonl")]
    for m in read(LOCAL / "snapshots/demo-sft/metadata.jsonl"):
        if m["split"] == "validation":
            req = Request.model_validate(m["request"])
            rows.append(
                Sample.model_validate(
                    dict(
                        {k: v for k, v in m.items() if k not in ("file", "line", "scene")},
                        target=generate(req),
                    )
                )
            )
    for scene, topics in [("ppt", PPT), ("ad_video", AD)]:
        for split, group, n in zip(["train", "validation", "test"], topics, [55, 14, 20]):
            assert len(group.split()) == n
            rows.extend(make(scene, t, i, split) for i, t in enumerate(group.split()))
    report = audit(rows)
    print(
        report["errors"][:8],
        len(report["similar"]),
        Counter((r.request.scene, r.split) for r in rows),
        flush=True,
    )
    if report["errors"]:
        raise ValueError("audit")
    return rows


if __name__ == "__main__":
    offline()
    rows = build()
    tok = tokenizer("qwen4")
    info = export(
        rows,
        LOCAL / "snapshots/expanded",
        tokenizer=tok,
        budget=1024,
        token_identity=identity("qwen4"),
    )
    print(info["oversized"])
    assert info["count"] == 190
    write(LOCAL / "expanded.jsonl", [r.model_dump(mode="json", by_alias=True) for r in rows])
