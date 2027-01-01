# PromptCraft · B1 本地模板版

[P6.7 通用能力保持与退化修复](docs/P6.7通用能力保持实验.md) 已完成。SFT 续训学习率降至 5e-6 后，旧题综合通过从 17/40 提升至 28/40，新题从 9/20 提升至 17/20。保留 B1 日用默认。

[P6.6 指令遵循与泛化实验](docs/P6.6指令遵循与泛化实验.md) 已完成。20 组反向指令中，原 P6 M2 双向通过 18 组，新版直接 DPO 通过 16 组，继续 SFT 和混合训练各通过 14 组。保留 B1 日用默认。

[P6.5 偏好学习诊断与消融实验](docs/P6.5偏好学习实验.md) 已完成。改写后训练对的平均绝对长度差从 13.63 降至 0.54 token，未观察到稳定的生成收益。

[修复后 M1 的 P6 偏好实验](docs/P6修复后偏好实验.md) 已完成。新题材盲测两版各胜 8 条，保留 B1 默认。

[P5.5 退化诊断与修复](docs/P5.5实验.md) 已完成。新正文协议在相同 40 条合成请求上首次严格通过 35 条。默认仍为 B1。

2026-12-28 更新了 [P5、P6 扩充前后对照](docs/扩充实验对比.md) 和 [复现步骤](docs/扩充实验复现.md)。对四个检查点完成同一批 40 条测试，保留 B1 默认。

P5 混合 SFT、P6 偏好训练和独立重载命令见 [训练和偏好](docs/训练和偏好.md)。[本机实验记录](docs/P5-P6实测.md) 说明合成样例的验证范围。日常默认保持 B1。

双击 [Start-PromptCraft-Model.cmd](Start-PromptCraft-Model.cmd) 可启动带模型依赖的工作台。两个启动脚本共用同一端口，请只运行一个。

已接入 P3 数据与评测工具、P4 本地量化模型。日常默认仍为 B1。要使用 B2，请用 `.\.venv-model\Scripts\python.exe -m promptcraft app` 启动，在资料与设置中选择 B2。详见 [数据和模型操作指南](docs/数据和模型.md)、[P3 验收](docs/P3验收.md) 和 [P4 实测](docs/P4实测.md)。

输入一段需求，生成可交给制作工具的 PPT 指令或广告分镜。B1 在本机按规则和模板运行，不调用模型、外部 API 或联网检索。实际 PPT、视频和附件读取由下游工具完成。

## 在这台电脑上使用

双击 [Start-PromptCraft.cmd](Start-PromptCraft.cmd)，看到 `Uvicorn running` 后打开 [本地工作台](http://127.0.0.1:7860/)。也可以在项目目录运行下列 PowerShell 命令。关闭服务按 Ctrl+C。端口被占用时加 `--port 7861` 并使用对应地址。

```powershell
.\.venv\python.exe -m promptcraft app
```

1. 选 PPT 或广告视频，输入需求后点「生成指令」。展开「资料与设置」可提供事实、附件说明、禁止项、制作语言和数量。语言指下游成品语言，工作台和 B1 指令使用中文。
2. 核对默认值与附件。无主题时补写需求或选填空稿。遇到总时长与逐镜之和冲突，先选保留哪一项。通用配置不会假设平台支持特定参数。
3. 选一页或一镜点「编辑」。使用快捷按钮、输入修改要求、直接手改正文三种方式任选一种。预览后点「应用修改」。页组可指定「第 3 到 6 页换成表格」，确认后只拆分受影响的组。改动总量、素材、硬性约束时修改原需求再生成。重试使用初始请求，相同输入通常得到相同结果。
4. 「复制全部」和「复制此镜」只复制正文。复制后可以在「复制记录与反馈」选择具体版本，点「确认可用」。可补记返工次数，开启历史的请求还能补记最终粘贴稿和反馈。MD 和 TXT 均由浏览器直接下载 UTF-8 文本。
5. 需要旧稿时，在「任务」选择改写或局部修改。可选最近一次结果，或粘贴旧稿。局部修改粘贴稿请使用本工具导出的页码或多镜时间轴。仅有一段无编号的内容可用整稿改写。模板不支持的自由改写需要手动核对，尤其注意否定语义、事实和连续性。

## 示例与命令行

下列命令在项目根目录执行。正文写入标准输出，假设、确认项、字幕建议写入标准错误。指定 `--json` 查看完整结构，`--request` 读取符合 [技术方案 §4](PromptCraft_技术方案.md) 的 UTF-8 JSON。退出码 2 表示需要澄清或输入无效。冲突未解决时不会导出成稿。

```powershell
$py = ".\.venv\python.exe"
& $py -m promptcraft doctor --gpu
& $py -m promptcraft infer "下周组会讲一篇从 PPG 迁移到 rPPG 做血压估计的论文，8 分钟 6 页，导师主要关心有没有数据泄露。我会把论文发给做 PPT 的工具。" --output local/meeting.md
& $py -m promptcraft infer --scene ad_video "给图里的哑光黑保温杯做 15 秒竖屏广告，卖点是单手开盖。通勤场景，干净自然，别出现人脸，不要写保温时长。" --output local/cup.txt
& $py -m promptcraft infer --scene ad_video "手表广告，15 秒，4 镜各 5 秒" --choice 1 --json
& $py -m promptcraft infer --scene ppt --skip
```

组会示例第 4 页核对数据泄露。保温杯示例为 3 个 5 秒镜头。最后两条分别得到 4 个 3.75 秒镜头和待填主题的 PPT 草稿。命令行推理不写历史、不计入使用统计。

## 隐私、预设与计时

- 网页只监听 IPv4 回环地址。请勿将端口转发给外部。工作台没有账户隔离，适合个人电脑。SQLite 文件为本机明文。
- 历史默认关闭。关闭时原文和版本正文仅在当前会话处理，数据库只留随机编号、场景、B1 版本标识、时点、编辑区间、复制目标、确认状态和可选返工次数。浏览器记住上次场景和主动保存的参数预设。不要把私密资料填入要保存的风格、工具等参数。
- 「保存本次历史」只对下一次新生成生效，后续编辑和撤销沿用该条记录的设置。历史面板可打开、整条导出 JSON、删除或单独授权训练。删除会级联清除该条的版本、复制、编辑、反馈及训练候选资格。已复制到剪贴板或另行下载的文件不受影响。训练授权默认关闭，只表示可供后续审核。
- 默认库为 `local/promptcraft.sqlite3`。每次确认关联具体复制事件，首次可用时长取已确认复制中的最早复制时间减输入开始时间。无确认时留空，未确认复制单列。以下命令仅查看统计，不含原文。

```powershell
.\.venv\python.exe -c "from promptcraft.paths import LOCAL; from promptcraft.storage.store import Store; print(Store(LOCAL/'promptcraft.sqlite3').metrics())"
```

默认配置在 [包内 YAML](src/promptcraft/configs)。同一字段按本次指令和设置、项目、个人、通用的顺序采用，原话与本次设置矛盾时等待选择。个人预设可从网页保存，也可以在 `local/personal.yaml` 写入。项目覆盖放在 `local/project.yaml`，示例如下。

```yaml
ppt:
  pages: 6
  aspect_ratio: '16:9'
  style: 白底深蓝，图表优先
ad_video:
  duration_s: 12
  shot_count: 3
  aspect_ratio: '9:16'
```

`local/platforms.yaml` 可按工具标识设置 `version`、`verified_on`、`source`、`unknown` 及视频支持的单镜秒数列表 `durations_s`。只有注明核实日期和来源的配置会触发固定时长检查。B1 对页码和镜头数的处理范围是 1–1000，时长最长 24 小时，精确到毫秒。过长材料建议只给选段并在下游附原文。

## 重新安装与验证

已在 Windows x64、Conda Python 3.11.18 上验证。首次安装需要访问包源。使用独立目录，不改动已有环境。模型依赖组是后续阶段的候选，不包含在当前环境。

```powershell
python -m conda create --prefix "$PWD\.venv" python=3.11.18 pip -y
$py = ".\.venv\python.exe"
& $py -m pip install -r locks/windows-base.txt
& $py -m pip install --no-build-isolation --no-deps -e .
& $py -m pip check
& $py -m promptcraft doctor
& $py -m pytest -q
```

若用常规 venv，将解释器路径改为 `.venv\Scripts\python.exe`。浏览器回归另需 Node.js、可由 Node 加载的 Playwright 及本机 Chrome，运行 `node tests/run-browser.cjs`。它使用独立目录、临时浏览器上下文和 7871 端口。运行复制测试会写入系统剪贴板。

[开发计划](PromptCraft_开发计划.md) · [验收记录](docs/B1验收.md) · [环境预检](docs/doctor-windows.json) · [Windows 锁文件](locks/windows-base.txt)
