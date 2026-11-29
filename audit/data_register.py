"""Associate each protocol with the records and physical semantics relevant to it."""
import json
from pathlib import Path
base=Path(__file__).resolve().parents[1]
S=json.loads((base/'audit/sources_index.json').read_text())
# key, tasks, official entry, asset type, field semantics and time/unit, readiness.
registry=[
('PDEBench Burgers','01 02 03 05 06 07 08 09 12 13','https://huggingface.co/datasets/pdebench/Burgers','模拟轨迹','tensor[trajectory,time,x]，x-coordinate、t-coordinate；实读间隔约0.01，HDF5 无 SI 单位。时间坐标202项，场201帧。','实读标量和切片；DaRUS v8.0 总目录3.903 TB，单黏性分片8.233 GB；以坐标与字段长度对齐。'),
('PDEArena conditioned NS','01 02 03 06 08 09 12 13','https://huggingface.co/datasets/pdearena/NavierStokes-2D-conditoned','模拟轨迹','u 标量、vx、vy、buo_y、t、dt、dx、dy；实读 test/dt=1.5，test/t 前两项 18、19.52727，保存间隔应以 t 核对，单位未声明。','HDF5 实读；仓库名原样保留 conditoned 拼写；按浮力参数与 IC 分开。'),
('The Well Gray–Scott','01 02 03 04 06 12','https://huggingface.co/datasets/polymathic-ai/gray_scott_reaction_diffusion','模拟轨迹','A、B 浓度场，F、k，周期边界；作者仿真步1 s，选定文件的保存帧坐标0、10。','实读两通道，20×1001×128×128/分片。每个参数组合的不同初值须整组分配。'),
('The Well Rayleigh–Bénard','03 04 06 08','https://huggingface.co/datasets/polymathic-ai/rayleigh_benard','模拟轨迹','浮力、压力、二维速度，Ra、Pr，保存帧间隔0.25模型时间；无 SI 单位属性。','实读；每片5×200×512×128；速度有两个分量。'),
('JEPA-WMs','01 05 10','https://huggingface.co/datasets/facebook/jepa-wms','观测与动作轨迹','多环境视频/episode和trajectory HDF5；传感器、动作单位和帧率按环境；本地未解码。','HF gated=auto，未授权请求401；元数据可见。PushT/Wall等具体子集可用性需在合法授权后逐项验。'),
('DiffPhyCon','02 05 09 10','https://github.com/AI4Science-WestlakeU/diffphycon','模拟器、已有数据、模型','一维受控 Burgers u(x,t) 与 f(x,t)；场与动作采样网格取决于生成配置；无统一 SI 单位。','README 有作者 Drive；未验证整包字节、独立数据许可和场的原生 dt。可用本地生成器替代的成本要另计。'),
('CL-DiffPhyCon','05 10','https://github.com/AI4Science-WestlakeU/CL_DiffPhyCon','控制算法与数据入口','状态、动作、闭环重规划步；依环境定义；大规模二维训练数据有单独供给限制。','官方代码及 Drive 链接，训练数据条款与包内字段未实读。'),
('PDEControlGym','05 10','https://github.com/lukebhan/PDEControlGym','仿真环境','边界控制输入、状态、reward；热方程或双曲 PDE；空间网格和步长由环境配置。','源仓可见，未安装，任务轨迹待生成；预训练策略另列在作者 Hugging Face；没有固定语料总字节。'),
('Poseidon CE-RP','03 12','https://huggingface.co/datasets/camlab-ethz/CE-RP','已有预训练轨迹','可压 Euler Riemann 问题；状态通道/时间标度依任务，未解码。','官方预训练集合列示 CE-RP 等，不能用同方程重命名证明跨族泛化；该分片集合只查目录。'),
('Poseidon Tiny','03 12','https://huggingface.co/camlab-ethz/Poseidon-T','模型权重','连续时间条件；权重本身无物理单位或固定时间步。','HF 目录；未载入或适配。'),
('DPOT','03 12','https://huggingface.co/hzk17/DPOT','预训练权重集合','多系统输入通道重排及归一化随训练语料变化；权重无采样 dt。','权重目录；官方代码链接多个数据源，数据条款随源数据。'),
('Walrus','03 06','https://huggingface.co/polymathic-ai/walrus','模型权重','跨场类型和网格的连续介质时序；预训练清单需逐物理机制核对。','目录已查，不在本轮运行。'),
('PROSE','03 07','https://github.com/felix-lyx/prose','符号与数值生成器','方程树、系数、场序列；单位和 dt 随生成器。','源代码可见；数据量取决于生成设置，单独数据授权未确认。'),
('BubbleML 2','04','https://huggingface.co/datasets/hpcforge/BubbleML_2','模拟轨迹','二维沸腾，多流体、温度、速度和相界面量；无量纲时间依工况，HDF5+JSON。','HF 数据卡、清单；未取训练分片。不能混用 v1/v2 或相邻窗口。'),
('LagrangeBench','04','https://zenodo.org/records/10021925','SPH 粒子轨迹','粒子位置、粒子类型及元数据，速度可由位置与保存间隔计算，dt/采样 stride/单位按 case 文件读。','Zenodo 文件表8.369 GB、CC BY 4.0；2D LDC 单包0.359 GB，未解压。'),
('LAMP','04 06','https://github.com/snap-stanford/lamp','重网格训练代码与发布数据','节点位置、物理量、网格连接与预算；随系统配置，未核 timestep 或各文件大小。','作者 Drive 链接可见；代码 MIT，独立数据条款未确认。'),
('WDNO','04 06','https://github.com/AI4Science-WestlakeU/wdno','生成与训练代码、数据和模型入口','受控物理演化的小波表示，场/网格/采样率依原始数据。','可审计代码，未下载发布包；单独数据条款、大小和 dt 未确认。'),
('MDBench','07','https://zenodo.org/records/17611099','ODE/PDE 轨迹与干净导数字段','t,u,du，PDE 另有 x/y/z；ODE 真导来自方程，PDE du 来自干净数据的差分；不同系统单位不同。','从 processed.zip 按范围取出两个完整 NPZ；原作者 clean du 不可进入 C 协议。'),
('PDE-FIND Burgers','06 07','https://github.com/snagcliffs/PDE-FIND','单条模拟轨迹','usol 256×101 复存储、几乎为实数，x 步0.0625，t 步0.1，未声明 SI 单位。','376124 字节，下载、加载、拟合；Git blob 与 SHA 见 data_probes.json。数据许可未明确，未对外发布。'),
('CLEVRER','07 08','https://clevrer.csail.mit.edu/','事件、视频与问答','合成碰撞事件、对象、干预问题；粒子/物件属性或像素，原始帧率和量纲未从载荷验证。','官方训练视频 12.355 GB，标注 0.157 GB；HTTP range 核实字节数；独立数据许可未确认。'),
('DiffusionPDE','08','https://github.com/generativepde/DiffusionPDE','数据、预训练先验、推断代码','Darcy等为[N,X,Y]，时变NS为[N,X,Y,T]，Burgers为[N,X,T]；dt/单位依生成器。','官方 Drive，样本未解码；数据与模型分别列出，包大小及单独数据条款未确认。'),
('RealPDEBench cylinder','08 12 13','https://huggingface.co/datasets/AI4Science-WestlakeU/RealPDEBench','PIV 实测及配套仿真','官方real声明 u,v；实包另含 vo 和 t,x,y；数值侧另有 p。实读9937.h5场3990×64×128、原生时间坐标间隔0.005。速度量纲未从该分片确定。','真实 Arrow 整片实读；本地比赛启动包另为合成；工况对应不意味着逐帧逐点同轨迹。'),
('Physion','08','https://physion-benchmark.github.io/','视觉物理仿真视频','场景物件、可见视频及模拟状态，面向接触等读出问题；SI 标定及帧率未解码。','作者数据下载指向官方 GitHub；当前无载荷、总字节和许可核验。'),
('Physion++','08','https://dingmyu.github.io/physion_v2/','隐藏物体属性与视觉轨迹','训练/readout/test 归档；物理属性与事件标签，帧率和物件量纲待逐包读取。','训练29.919 GB、测试3.892 GB；S3 range核大小。作者论文附录明确数据与配套代码为 MIT，网页自身 CC BY-SA。'),
('CALVIN','08 10','https://github.com/mees/calvin','仿真环境、语言与动作轨迹','RGB/RGB-D、动作、机器人状态和语言指令；原始时间和动作尺度依环境，不从像素推 SI。','debug 1.299 GB，D→D 177.38 GB；作者 HTTP 服务器核大小。未核原始数据独立许可。'),
('AL4PDE','09','https://github.com/dmusekamp/al4pde','求解器在环框架','输入是 IC 与 PDE 参数；查询返回数值轨迹；网格、dt 和单位取决于方程。','源代码及论文审计；本轮使用独立模态求解器，AL4PDE结果未复现。'),
('TD-MPC2','10','https://huggingface.co/datasets/nicklashansen/tdmpc2','离线多任务轨迹与独立仿真环境','状态、连续动作、回报等随环境；控制频率/单位不同，离线记录缺反事实转移。','HF 数据集目录；各训练集合与单任务模拟器须分开，未执行。'),
('TopoDiff','11','https://decode.mit.edu/projects/topodiff/','优化结构和载荷、预训练模型','二维拓扑、载荷、体积分数、物理场；静力问题，无 dt，载荷/材料尺度随有限元设置。','作者 Dropbox 入口，三个数据包与权重；总字节、独立数据协议及载荷单位未核实。'),
('OpenTO','11','https://huggingface.co/datasets/OpenTO/OpenTO','静态优化几何','NITO_test 分片有 topology、loads、boundary conditions、volume fraction、aspect ratio；静力无 dt，单位未标。','2.702 MB parquet 读到一行；HF 卡未列总体数据许可证；TopoDiT 是独立权重。'),
('DiffuMeta','11','https://github.com/li-zhengz/DiffusionMetamaterials','代数表示材料拓扑、数据与权重','晶格几何及目标响应；静态属性的单位和条件依材料，未核数据字典。','代码 Zenodo 1.647 MB；实际数据与权重在 ETH，仓储返回429，字节数未确认；DataCite 记录标 CC BY 4.0。'),
('CoDA','12','https://github.com/yuan-yin/CoDA','多环境动力学生成器与上下文模型','环境、状态、导数/演化；方程与 dt 按配置，无统一单位。','作者论文确认的仓库；代码MIT，发布数据条款未知；同名 Salesforce 项目为语言模型。'),
('HJ / DeepReach','13','https://github.com/StanfordASL/hj_reachability','HJ参考解生成器','状态网格、价值函数、终端集合，时间方向和控制/扰动需显式定义。','MIT数值库；DeepReach单列见sources；无现成固定大小数据。'),
('Safety-Gymnasium / safe-control-gym','13','https://github.com/PKU-Alignment/safety-gymnasium','交互模拟器','状态、动作、代价、障碍及约束；单位、频率和规模按环境配置。','软件代码可见；无训练数据下载，不具备本任务闭环结果。'),
('AV2 motion','13','https://www.argoverse.org/av2.html','离线交通轨迹','11秒场景，轨迹位置米、速度米/秒，10 Hz；场景/地图、角色和轨迹片段。','官方发布与条款可见，未装载，总包字节未验；官方许可 CC BY-NC-SA 4.0。'),
('Waymo motion','13','https://waymo.com/open/data/motion/','离线交通轨迹','20秒源片段，10 Hz，切9秒重叠窗；坐标、速度、类别、地图，历史和未来分开。','官方非商业协议与注册；版本/分片依所选发布，未同意条款或下载。'),
('PhysBench / PhyGenBench','13','https://proceedings.mlr.press/v267/meng25c.html','视觉问答/生成视频评测','后者160提示、27条物理规律；数据为文本、视频与评测标签，无场的物理单位或统一积分步长。','已核论文，未载入；视频频率/数据版本、整包大小和独立授权待核。'),
('GFM v14 full53','05 06 10 12 13','local:../GFM-single-sr/v14_200khz_200ms','冻结求解器、权重与仿真轨迹','11个工况/动作参数，53态，七通道 V/A，200 kHz，轨迹0.2 s；q11 唯一；六类动作。','冻结10000轨迹；本轮72条原始波形重算，私有本地不外传。'),
('WOMO periodic solver','07 09','local:task_07/experiment.py,task_09/experiment.py','本轮自建生成器','周期[0,2π)，无量纲，07输出dt=0.02；09单模采样时刻0.04–1.2，积分自适应。','种子与划分见各配置。各机制独立于外部预训练数据。')]
for i in range(1,14):
    out=[]
    for k,ids,u,kind,fields,check in registry:
        if f'{i:02}' not in ids.split():continue
        d=S.get(u,{})
        out.append({'asset':k,'entry':u,'type':kind,'fields_units_dt':fields,'access_and_use':check,'version_or_snapshot':d.get('revision') or d.get('updated') or ('record '+u.split('/')[-1] if 'zenodo.org' in u else 'see URL / frozen manifest; no version confirmed'),'data_license_from_record':d.get('license') or '未见独立数据声明或见正文条款；生成器无固定数据许可','code_license_only':d.get('code_license'),'listed_bytes':d.get('listed_bytes') or (sum(f[1] for f in d['files']) if d.get('files') else None),'gated_flag':d.get('gated')})
    verified_terms={'DiffuMeta':'DataCite record 10.3929/ethz-b-000746797: CC BY 4.0','Physion++':'MIT, paper appendix','AV2 motion':'CC BY-NC-SA 4.0, official AV2 site','Waymo motion':'Waymo Dataset License Agreement for Non-Commercial Use'}
    for item in out:
        if item['asset'] in verified_terms:item['data_license_from_record']=verified_terms[item['asset']]
    (base/f'task_{i:02}'/'data.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
