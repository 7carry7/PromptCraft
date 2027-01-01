"""Freeze synthetic P6 inputs before sampling the repaired M1."""

from argparse import Namespace
from promptcraft.paths import LOCAL, offline
from promptcraft.core.engine import generate
from promptcraft.core.models import Request
from promptcraft.data.pipeline import Sample, audit, write, read, digest
from promptcraft.training.preferences import candidates

root = LOCAL / "p6-fresh"
sft = LOCAL / "runs/p55-slow"
parent = "e7cd3ef777e5bbd00068ee029d3f61ace06097c85166f944b453f075c8bedb8a"
topics = {
    "ppt": """梯田引水 古桥巡查 食堂排队 冷库节能 路灯报修 旧书漂流 课间运动 营地选址
古树挂牌 宿舍用电 公园照明 航道清淤 屋顶保温 果树授粉 乡村邮路 河道漂浮物
公交换乘 共享雨伞 候鸟观测 社区助餐 展馆导览 码头调度 海滩清洁 山区供水
药柜盘点 车棚改造 鱼塘增氧 林区巡护 楼道照明 智能灌溉 校园噪声 路面裂缝
馆藏修复 廊道通风 文物搬运 花粉监测 植被恢复 城市夜跑 水渠维护 森林步道
集市摊位 雪场客流 乡镇戏台 桥面除冰 楼宇节水 夜间配送 河口盐度 校车站点
温室遮阳 山泉采样 废纸回收 铁路护栏 车站寄存 水库巡检 果园分拣 湿地步道 旧楼加装电梯 体育馆声场 屋顶绿化 庭院排水
潮汐发电 城墙测绘 苗圃育种 地铁失物 海岛补给 剧场疏散 沙丘固沙 集装箱周转 长廊采光 档案数字化
山地索道 竹林密度 渔港照明 露营地垃圾 校园晾晒 雾区诱导 乡村放映 渡口排班 茶园防霜 灯塔检修""",
    "ad_video": """木柄鞋刷 黄铜镇纸 松木刀架 陶泥笔洗 竹编果盘 亚麻围裙 玻璃醋壶 棉布眼罩
硅胶锅铲 木质琴架 珐琅胸针 皮质钥匙包 贝壳书签 竹柄汤匙 陶瓷皂碟 羊毛坐垫
刺绣香囊 透明尺子 黄铜门铃 藤编收纳篮 玻璃滴管 不锈钢汤勺 绒布发圈 木制擀面杖
手工纸扇 磨砂量杯 棉线杯套 帆布工具包 金属票夹 柚木托盘 釉面花盆 牛皮护腕
铜制开瓶器 平织地垫 银色领带夹 纸质灯罩 木雕摆件 刺绣针盒 羊毛手套 陶制烛台
木柄印章 亚麻餐巾 水晶袖扣 玻璃沙漏 竹编茶篓 磨砂梳子 搪瓷饭盒 皮革卡套
白蜡木书立 棉质发带 陶土风铃 铝制药盒 铜质书挡 彩绘瓷勺 纸藤帽 靛蓝布袋 手织杯垫 玻璃墨水瓶 榉木筷架 毛毡挂饰
木柄放大镜 不锈钢量勺 陶瓷调色盘 刺绣零钱袋 竹编灯笼 漆木梳妆盒 玻璃镇尺 皮革表带 黄铜挂钩 棉麻桌旗
榉木陀螺 陶制水盂 木质线轴 透明胶带座 银色鞋拔 亚麻面包袋 手绘折尺 藤编提篮 软木留言板 蓝釉茶托""",
}
tasks = {
    "ppt": [
        "项目复盘，1页，只列证据缺口，未提供数据",
        "方案对比，1页，缺失数据留空，标明单位",
        "进度汇报，1页，已完成走访，尚未汇总",
        "调研计划，1页，列出采样对象和记录方式",
    ],
    "ad_video": [
        "，单镜头，固定机位，浅色背景，不露脸",
        "，单镜头，自然光，手从右侧放下商品，不露脸",
        "，单镜头，只展示表面纹理，不写价格",
        "，单镜头，俯拍，灰色桌面，商品保持静止",
    ],
}
held = {
    "ppt": [
        "周报，1页，已完成访谈，尚待核对记录",
        "研究设计，2页，先提问题再写验证方式，暂无结果",
        "方案评审，1页，仅列待补充的成本信息",
        "项目总结，3页，只有现场照片，禁止推断成效",
    ],
    "ad_video": [
        "，单镜头，正面平视，白色背景，不出现手",
        "，两个镜头，先全景再细节，不配旁白",
        "，单镜头，侧光，缓慢推近，商品不动",
        "，两个镜头，先俯拍再侧拍，不出现文字",
    ],
}


def freeze():
    old = [
        r["request"]["brief"]
        for name in ("expanded", "pair-input", "pilot")
        for r in read(LOCAL / (name + ".jsonl"))
    ]
    rows = []
    seen = set()
    for scene, words in topics.items():
        assert len(words.split()) == 80
        for i, w in enumerate(words.split()):
            assert w not in seen and not any(w in b for b in old), w
            seen.add(w)
            split = "train" if i < 48 else "validation" if i < 60 else "test"
            req = Request(scene=scene, brief=w + (held if i >= 60 else tasks)[scene][i % 4])
            key = f"fresh-{scene}-{i}"
            rows.append(
                Sample(
                    id=key,
                    group_id=key,
                    source="synthetic",
                    split=split,
                    request=req,
                    target=generate(req),
                    authorized=True,
                    redacted=True,
                    reason="独立合成题材",
                )
            )
    errors = audit(rows)["errors"]
    if errors:
        raise ValueError(errors)
    root.mkdir()
    for name, test in [("input", False), ("test", True)]:
        write(
            root / (name + ".jsonl"),
            [r.model_dump(mode="json", by_alias=True) for r in rows if (r.split == "test") == test],
        )
    write(
        root / "freeze.json",
        [
            dict(
                parent=parent,
                input=digest(root / "input.jsonl"),
                test=digest(root / "test.jsonl"),
                criteria=["事实及约束", "可执行细节", "重复"],
            )
        ],
    )


def check():
    (f,) = read(root / "freeze.json")
    if (
        f["parent"] != parent
        or digest(sft / "adapter/adapter_model.safetensors") != parent
        or any(digest(root / (n + ".jsonl")) != f[n] for n in ("input", "test"))
    ):
        raise ValueError("冻结版本不匹配")


if __name__ == "__main__":
    offline()
    if not root.exists():
        freeze()
    check()
    candidates(
        Namespace(sft=sft, input=root / "input.jsonl", output=root / "pairs", batch=8, limit=128)
    )
