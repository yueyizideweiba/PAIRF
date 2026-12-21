# 四车试验与配对核验

以下路径针对完整的离线实验包。仅使用本仓库时可先按根目录 README 在 continuous 和 confirmation 分别生成数据。


## 快速检查

在本目录运行。需 Bash、gzip、unzip、GCC（C++17）、Python、NumPy、pandas 和 SciPy。旧预测器另需 PyTorch 等依赖，依赖代码和权重随 base.zip 保存。下列命令的前四项在新建的临时目录工作，打印工作路径。首次运行先检查磁盘空间。

```bash
bash reproduce.sh stats
bash reproduce.sh forks
bash reproduce.sh old
bash reproduce.sh new
python pair_audit.py
cd backup_test
bash run.sh
python analyze.py
```

- stats 在新副本重算五批的 totals、tests、discordant 及跨时间窗检查，与留档逐字节核对。forks 从 base.zip 重建依赖并编译，重新生成三份分叉结果。old 重跑旧四批并与 old/results 比较。new 重跑五批新仿真并对照统计值。后面三条命令请在包的工作副本运行，会重新写出诊断表和单项消融。
- 旧批完整重放日志对应原目录迁移前执行的命令。此处 old/replay.sh 已将基准目录改为只读的 REFERENCE。共 28 800 个同批配对初态，每个 8 个策略，230 400 行。四批逐字段相同。另在解压后的独立临时目录通过 forks 和 stats，见 分叉日志 和 统计日志。未在另一台全新机器重装。
- 每批的 plan.txt 和 frozen.sha256 为代码与设计记录，无第三方时间戳。根目录对应 3、4 组，extended 对应 5、6，anticipatory 对应 7、8，continuous 对应 9、10，confirmation 对应 11、12。每组 4 个种子，每种子 512 个初态。首批含 12 种方法，其余每批 15 种，合 294 912 行。每个压缩 CSV 为原始逐例输出。
- 单项消融位于 backup_test。在 continuous 和 confirmation 的同一初态上关闭下轮 3、6 m/s² 请求的搜索，保留下轮释放和此后反馈。复用了 8 192 个初态，5 个策略含匀速对照，共 40 960 行。程序逐字段核验 hold 重放。表 effects.csv 的 off、on 表示关闭和开启搜索，net 为开启减关闭。此试验是看过前面批次后设计的消融。
- pair_audit.py 从原始记录重算旧批配对区间、动作分歧和横穿顺序。冻结代码不读事故标签、真实驾驶参数或其他策略的结果。开发阶段与评价阶段分开，方法更新后的初态与早期批次不拼接。

## 决策和数据字典

旧批的 ref 是仅查自车。aligned 中 tail 对应论文表 5 的 PAIRF，pair 为先限制新增接触，direct 为直接均值，worst 为直接上尾，drop 为去掉新增。forward、shield、priority 的 pair 各指该批局部试验策略。四批按 kind、seed、case 对齐，后续批按 suite、seed、case。旧步长 0.04 s，新步长 0.08 s。旧的分歧表用 forward_changes.csv。commands 中的 t 为下发时刻，apply 为首个生效时刻，cost 为自车风险分值。逐步重放见 steps，字段 brake_queue 和 steering_queue 为队列，rear_target_E/F 为跟驰权重，go 为起步状态，wait 为等待决策，release_test 为起步判断。判断开始通行应读取 forks.csv 的 C_start。C_release 只是首个不再等待的时刻。

|新批标识|计算方法|
|---|---|
|hold / ego|全程保持，或只比较自车风险、干预层级和机动代价|
|drop / paired|在同一响应下比较共同项，或共同项加新增风险上尾均值|
|mean / tail|对响应内可变邻车对的最高分直接取均值或取风险最高四分之一的加权均值|
|guard|逐响应、逐邻车对限制峰值正增量，按直接均值重选|
|single / split|响应、邻车对、时刻上的总分取峰，或共同项和新增项各自取峰后相加|
|level / excess|候选绝对峰值不超过数值容差，或不超过自车参考方案的峰值|
|short|放松自车筛选至短期最小间隙，仍按 guard 对待邻车，候选代价和背景推演不变|
|rigid|仅查自车，移除脉冲、释放和同向转向修正|
|late / gate|同一条件下的直接计分与逐对限制。连续试验为交会时窗，确认试验为峰值上限 0.10，早期试验另见各批源文件|

新批先根据自车方案确定参照，若不达标则不在常规重选器中放宽保护。保持动作在需要比较的对照中单独仿真。分支中后车和横穿车分别选择拟合延迟，规划器只读取车辆状态历史、道路几何、当前时刻和本车指令队列。参考分支按自车车对的最高分先取峰再加权。0.4 分对应投影间隙 0.30 m，0.1 分对应 1.20 m。首轮检查直到下一条指令生效，后续至多推演 4 s。未来动作会根据预测状态每 0.4 s 用简化反馈更新，未在每个假想分支递归运行整个规划器。实际环境中每 0.4 s 使用新观测重新规划。

- mask 的 1、2、4、8、16、32 位分别是 EF、ER、EC、FR、FC、RC。E 为自车，F 为前车，R 为后车，C 为交互车。负间隙表示该采样时刻投影重叠，正值是分离轴指标，不能当作欧氏距离。stop 乘步长是首次接触时刻，mask 为零时为截止时刻。若同一步同时出现自车和邻车接触，两类均统计，全场只计一次。新增邻车接触要求同初态 hold 全程无接触。
- 各批 totals.csv 的 time 只平均发生接触的场景。min_gap_median 为全体最小间隙中位数，ego_gap_p05 为自车最小间隙第 5 百分位，min_after_clear 为无接触场景最小间隙的中位数。hardbrake 按实际减速度达到 4 m/s² 判定。intervention 为至少一次非中性指令，changed 为至少一次偏离当时的自车参考，二者均按场景计。独立响应 independent_R 表示在同一观测移走 C 后，R 的目标减速度至少一次降低，未必已执行。
- order.csv 提供比例和可观察性。只有两策略中两车均经过交点才计入顺序对照。预测顺序可变按存在一条候选在某分支可以改变先后顺序计，实际改序以两车都过线为条件。999 表示未观测到。碰撞终止、等待或停滞均可截断观察。shadow 仅供检查首事件是否遮蔽另一次投影相交，延续时不模拟碰撞冲量和后续新决策。
- windows.csv 记录同一条仿真按不同时窗截断的首事件。propagation.csv 对比动作序列、接触掩码及接触时刻。interventions.csv.gz 保留各主要对照第一次序列差异及两侧结局。新动作码为 6(h+3)+b，通过序列字符减去 A 的编码还原。h=0 保留当前方向，±1、±2 生成左右转向，±3 在已排定的方向上调幅。b=0 至 3 表示 0、2、4、6 m/s²，4 为 0.16 s 脉冲，5 为保持当前减速度 0.16 s 后释放。
- tests.csv 和 paired_prior.csv 的 removed、added 是从基线到候选消除和新增的事件。配对百分位置信区间采用初态为单位，重抽 10 000 次。双侧二项检验仅使用不一致对，未校正多重比较。两侧零差异时的退化区间不代表总体等效。每个子目录的 discordant.csv.gz 保存预设对照中结局、时刻或进度不同的场景，其他逐例可由 results 原表复查。
