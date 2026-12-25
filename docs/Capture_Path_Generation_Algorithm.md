# VCCSim 采集路径生成算法规范（跨环境参考文档）

> **目标读者**：需要在其他仿真引擎、渲染器或离线脚本环境（如 Python / Trimesh / Blender / Unity / Isaac Sim / 自定义射线追踪器）中复现或对接 VCCSim 采集路径生成算法的开发者与 AI Agent。  
> **权威源码实现**：
> - 核心算法：`Source/VCCSimEditor/Public/Utils/PathGenerator.h`、`Source/VCCSimEditor/Private/Utils/PathGenerator.cpp`
> - 调用编排与位姿导出：`Source/VCCSimEditor/Private/Editor/Panels/VCCSimPanelPathImageCapture.cpp`
> - 目标筛选与建筑检测参数：`Source/VCCSimEditor/Private/Editor/Panels/VCCSimPanelSelection.cpp`
> - 坐标转换参考：`Source/Tools/convert_path_ue_2_rh.py`、`Source/TexEnhancer/Doc/Dataset_Format.md`
>
> **说明**：仓库中另存在早期工具 `UPathPlanner::SemiSphericalPath`（基于黄金螺旋的简单半球面采样），**并非**当前主采集流水线使用的算法；本文档仅规范当前生产使用的 **Conformal Orbit + Region Survey（`FPathGenerator`）** 算法。

---

## 1. 算法总览

`FPathGenerator::GenerateConformalOrbit` 面向大规模开放场景与复杂城市建筑群的多视图数据采集，由**两个可独立开关、可组合的轨迹子系统**构成，共用一套**纯几何的地面/建筑识别与聚类前置模块**：

```mermaid
flowchart TD
    A["输入：启用目标物体集合 EnabledActors + 人工地面列表 ForcedGroundActors + 相机/路径参数"] --> B["前置：地面识别 IsGroundLikeActor"]
    B --> C["前置：真实表面聚类 DetectBuildings"]
    C --> D{"bSideOrbit 开启?"}
    C --> E{"bIncludeNadir (Survey) 开启?"}

    D -- 是 --> D1["逐栋建筑：按高度分层切片"]
    D1 --> D2["2D 占据栅格 + 外部洪水去内洞 + 精确欧氏距离变换 EDT"]
    D2 --> D3["Marching Squares 提取 Margin 等距外轮廓 + 孔洞环过滤"]
    D3 --> D4["5 重物理/几何有效性校验（通视/邻栋/入地/6向封闭/底部虚空）"]
    D4 --> D5["顶层上方叠加 NumObliqueRings 层过渡下俯环"]
    D5 --> D6["按 StepH 沿环采样 + 转角偏航平滑插值"]

    E -- 是 --> E1["按 SurveyScope 计算 SurveyBox 与 FocusTargets"]
    E1 --> E2["构建 256×256 区域 DSM 高度图 + 物理防撞天花板 + 焦点缓冲掩码"]
    E2 --> E3["单镜头双向倾斜 或 5 镜头倾斜摄影（1 正射 + 4 倾斜）"]
    E3 --> E4["基于倾斜地面梯形足迹计算步距，蛇形（Boustrophedon）扫描"]
    E4 --> E5["双级剔除（80% 网格占比 + Focus 视野交叠）+ 恒定 AGL & 防撞抬升"]

    D6 --> F["合并输出：Positions[] + Rotations[]（先 Side Orbit，后 Region Survey）"]
    E5 --> F
```

### 核心设计特点（移植时务必保留的不变量）
1. **无命名依赖的纯几何建筑检测**：不依赖资产命名过滤杂物；通过“扁平 + 宽广 + 边缘局部低高差”三判据识别地面，通过真实三角网格表面球扫连通图 + 屋顶附属物包含规则聚类独立建筑。
2. **凹形感知（Concave-Aware）立面环绕**：使用 2D 精确欧氏距离变换（EDT）与 Marching Squares 提取恒定外扩距离 `Margin` 的等值轮廓，天然贴合 L/U 型及不规则建筑平面，并自动圆滑跨过宽度小于 $2 \cdot \text{Margin}$ 的窄槽。
3. **倾斜足迹精确重叠控制**：倾斜航线的航向与旁向步距均由**倾斜后的地面梯形足迹**（横向取近端最窄处）推导，而非正射矩形近似，保证大倾角下仍满足目标重叠率。
4. **防穿模与防空拍双重保障**：高度图同时记录“目标表面 `TopZ`”与“任意场景几何体最高面 `TopAnyZ`”，保证相机既对目标保持恒定相对高（AGL），又不会撞进未选中的树木或相邻建筑；Void Cull 基于**膨胀前**的真实占据掩码，防止边缘空拍。

---

## 2. 坐标系、单位与相机模型

### 2.1 内部坐标系与单位（UE 基准）
算法内部全部使用 **Unreal Engine 世界坐标系**：
- **手性**：左手系（Left-Handed）
- **坐标轴**：$+X$ 前（Forward），$+Y$ 右（Right），$+Z$ 上（Up）
- **长度单位**：**厘米（cm）**（注：仅编辑器 UI 中的 `Buffer (m)` 按米输入并在传入前乘以 `100` 转为 cm，算法内部全部为 cm）
- **角度单位**：对外参数与 `FRotator` 为**度（deg）**，三角运算内部转为弧度（rad）

### 2.2 旋转语义 `FRotator(Pitch, Yaw, Roll)`
- 零旋转 `(0, 0, 0)` 表示相机光轴指向世界 $+X$，相机右轴指向 $+Y$，相机上轴指向 $+Z$。
- **Yaw（偏航角）**：绕 $+Z$ 轴旋转；从 $+Z$ 俯视时顺时针为正：$0^\circ \to +X$，$90^\circ \to +Y$，$180^\circ \to -X$，$270^\circ \to -Y$。
- **Pitch（俯仰角）**：抬头为正、低头为负；$-90^\circ$ 为垂直向下正射（Nadir），$-(90^\circ - \tau)$ 表示从垂直向下偏离 $\tau$ 度向 `Yaw` 方向前倾观测。
- **Roll（横滚角）**：本算法生成的所有位姿均保持 $\text{Roll} = 0^\circ$。
- **方向向量转旋转 `LookDir.Rotation()`**：给定世界方向向量 $\mathbf{d} = (d_x, d_y, d_z)$：
  $$\text{Yaw} = \operatorname{atan2}(d_y, d_x), \quad \text{Pitch} = \operatorname{atan2}\left(d_z, \sqrt{d_x^2 + d_y^2}\right), \quad \text{Roll} = 0$$

### 2.3 相机针孔模型与视场角推导
输入水平视场角 $\text{HFOV}_{\text{deg}}$（下限钳位 $\ge 5^\circ$）与分辨率 $(W, H)$：
$$\text{AspectRatio} = \begin{cases} W / H, & H > 0 \\ 16 / 9, & \text{otherwise} \end{cases}$$
$$\text{HFOV} = \operatorname{rad}(\max(\text{HFOV}_{\text{deg}}, 5^\circ)), \qquad \text{VFOV} = 2 \arctan\left(\frac{\tan(\text{HFOV}/2)}{\text{AspectRatio}}\right)$$
对应方形像素针孔内参（导出至 `intrinsics.json`）：
$$f_x = f_y = \frac{W / 2}{\tan(\text{HFOV}/2)}, \qquad c_x = \frac{W}{2}, \qquad c_y = \frac{H}{2}$$

### 2.4 导出位姿格式与跨坐标系换算
- **`poses.txt` 格式**：每行 8 个空格分隔浮点数 `Timestamp X Y Z Qx Qy Qz Qw`（`Timestamp` 为 `0.0, 1.0, 2.0, ...` 顺序索引，四元数为 UE 标量在后格式）。若相机相对载体（Pawn）存在局部外参 `(LocalPos, LocalRot)`，导出前施加：
  $$P_{\text{cam}} = P_{\text{pawn}} + R_{\text{pawn}} \cdot P_{\text{local}}, \qquad Q_{\text{cam}} = Q_{\text{pawn}} \cdot Q_{\text{local}}$$
- **UE（左手, cm, +X前/+Y右/+Z上）→ 常见右手世界系（RH, m, +X右/+Y前/+Z上）**：
  - 位置：$(X_{\text{rh}}, Y_{\text{rh}}, Z_{\text{rh}}) = (Y_{\text{ue}}, X_{\text{ue}}, Z_{\text{ue}}) \times 0.01$
  - 旋转矩阵（到 OpenCV 相机系 `+X右/+Y下/+Z前`）：
    $$R_{\text{c2w,rh}} = T_{\text{world}}^\top \, R_{\text{c2w,ue}} \, T_{\text{cam}}, \qquad T_{\text{world}} = \begin{bmatrix}0&1&0\\1&0&0\\0&0&1\end{bmatrix}, \quad T_{\text{cam}} = \begin{bmatrix}0&0&1\\1&0&0\\0&-1&0\end{bmatrix}$$

---

## 3. 完整输入参数表

### 3.1 建筑检测与地面分类参数（`FBuildingDetectParams`）

| 参数名 | 类型 | 默认值 | 单位 | 含义与约束 |
| --- | --- | --- | --- | --- |
| `ConnectGap` | float | `15.0` | cm | 两个结构真实表面间距 $\le \max(\text{ConnectGap}, 1.0)$ 时合并为同一建筑 |
| `MinBuildingHeight` | float | `300.0` | cm | 聚类后 Z 跨度达到此值才视为建筑 |
| `MinBuildingFootprint` | float | `300.0` | cm | 聚类后最大水平跨度（OBB 长边）达到此值才视为建筑 |
| `GroundFlatRatio` | float | `0.5` | 无量纲 | 地面判据 (1)：$Z_{\text{ext}} / \max(X_{\text{ext}}, Y_{\text{ext}}) \le 0.5$ |
| `GroundMinFootprint` | float | `500.0` | cm | 地面判据 (2)：最大水平跨度 $\ge 500\text{ cm}$ |
| `GroundMaxRise` | float | `200.0` | cm | 地面判据 (3)：边缘相对周边地形高差中位数 $\le 200\text{ cm}$ |
| `ForcedGroundActors` | Set | 空 | — | 人工强制标记为地面的物体集合（跳过几何测试，直接判为地面） |

### 3.2 路径生成参数（`FConformalOrbitParams`）

| 分组 | 参数名 | 类型 | 默认值 | 单位 | 含义与内部钳位 |
| --- | --- | --- | --- | --- | --- |
| **目标集合** | `Buildings` | List | — | — | `DetectBuildings` 输出的建筑聚类列表（每个含 AABB、OBB、成员列表） |
| | `SurveyTargets` | List | — | — | 全部启用的目标物体（含地面与杂物），驱动 DSM 与 Void Cull |
| | `SurveyFocusTargets` | List | — | — | 当 `SurveyScope != AllTargets` 时的关注物体子集 |
| | `SurveyRegion` | Box | 无效 | cm | 可选显式测绘包围盒；若无效则自动由 `SurveyTargets ∪ Buildings` 并集计算 |
| **相机** | `CameraHFOV` | float | `90.0` | deg | 水平视场角，钳位 $\ge 5^\circ$ |
| | `CameraResolution` | IntPoint | `(1920, 1080)` | px | 用于推算宽高比与 VFOV |
| **侧向环绕** | `bSideOrbit` | bool | `false` | — | 是否生成逐栋建筑立面环绕 + 顶部倾斜过渡环 |
| | `Margin` | float | `500.0` | cm | 相机距建筑外墙的恒定水平外扩距离（Standoff） |
| | `StartHeight` | float | `200.0` | cm | 最低水平环相对建筑中心下方局部地面的高度 |
| | `HOverlap` | float | `0.6` | 比例 | 立面水平重叠率，计算步距时 $1 - \text{HOverlap}$ 下限为 `0.05` |
| | `VOverlap` | float | `0.6` | 比例 | 立面垂直重叠率，计算层距时 $1 - \text{VOverlap}$ 下限为 `0.05` |
| | `CornerYawStepDeg` | float | `15.0` | deg | 同环相邻位姿最大偏航角差，超限时自动插值，下限 `1.0°` |
| | `NumObliqueRings` | int | `2` | 层 | 最高水平环上方叠加的过渡下俯环数，钳位 `[0, 8]` |
| **区域测绘** | `bIncludeNadir` | bool | `true` | — | 是否生成区域蛇形测绘航线（UI 名 `Survey`） |
| | `bIncludeOblique` | bool | `false` | — | `false` = 单镜头（按 `NadirTiltAngle` 倾斜且奇数行反向）；`true` = 5 镜头倾斜摄影 |
| | `SurveyHOverlap` | float | `0.7` | 比例 | 测绘航向与旁向共用重叠率（独立于 `HOverlap`），$1 - \text{SurveyHOverlap} \ge 0.05$ |
| | `NadirAltitude` | float | `500.0` | cm | 相对局部目标表面（DSM）的飞行高度（AGL） |
| | `NadirTiltAngle` | float | `45.0` | deg | 相对垂直向下的倾角，钳位 `[0°, 85°]`；`0°` 表示纯正射 |
| | `SurveyScope` | enum | `AllTargets` | — | `AllTargets`（全覆盖）/ `SkipGround`（跳开空地）/ `BuildingsOnly`（仅建筑） |
| | `SurveyGroundBuffer` | float | `500.0` | cm | 非 `AllTargets` 时，在 `SurveyFocusTargets` 周围水平欧氏膨胀的地面裙边宽度 |

---

## 4. 核心基础几何原语

复现本算法需要以下 4 个纯数学/2D 计算几何原语（均与引擎无关）：

### 4.1 2D 凸包（`BuildFootprintHull`）
采用 **Andrew 单调链（Monotone Chain）** 算法：
1. 若点数 $< 3$ 返回空。
2. 按 `(X, Y)` 字典序升序排列。
3. 分别构建下凸壳与上凸壳，维护严格左转条件：若 $\operatorname{Cross}(H_{k-2}, H_{k-1}, P_i) \le 0$ 则弹出栈顶。
4. 返回逆时针（CCW）有序凸包顶点列表，时间复杂度 $O(N \log N)$。

### 4.2 最小面积垂直有向包围盒（`FVerticalOBB` / `MinAreaOBB`）
建筑是垂直棱柱体，使用可在 XY 平面任意偏航、沿 Z 轴拉伸的垂直 OBB 表示：
```text
FVerticalOBB:
  Center : Vec3      // 3D 几何中心
  AxisX  : Vec2      // 水平单位主轴（AxisY = (-AxisX.y, AxisX.x)）
  HalfXY : Vec2      // 沿 AxisX / AxisY 的半长
  MinZ, MaxZ : float // Z 轴范围
  bValid : bool
```
**构造算法**（Freeman–Shapira 定理：凸多边形的最小面积外接矩形必有一边与某条凸包边共线）：
1. 收集目标（单个组件、单个 Actor 或整栋建筑集群）所有图元组件的**局部包围盒 8 个顶点**，变换到世界空间后提取 XY 投影点云及全局 `[MinZ, MaxZ]`。
2. 对 XY 点云求 2D 凸包 `Hull`。若 `Hull.len < 3`，退化为世界轴对齐矩形（`AxisX = (1, 0)`）。
3. 遍历 `Hull` 的每条边 $\mathbf{e}_i = \operatorname{normalize}(H_{(i+1)\bmod m} - H_i)$ 及其正交向量 $\mathbf{e}_i^\perp = (-e_{i,y}, e_{i,x})$：
   - 将所有凸包顶点投影到 $(\mathbf{e}_i, \mathbf{e}_i^\perp)$ 得 $[u_{\min}, u_{\max}]$ 与 $[v_{\min}, v_{\max}]$。
   - 计算面积 $(u_{\max} - u_{\min})(v_{\max} - v_{\min})$，保留面积最小的朝向与中心。
4. **点在垂直 OBB 内判定**：检查 $P_z \in [\text{MinZ}, \text{MaxZ}]$ 且 $|\langle \Delta_{xy}, \text{AxisX}\rangle| \le \text{HalfXY}_x$ 且 $|\langle \Delta_{xy}, \text{AxisY}\rangle| \le \text{HalfXY}_y$。

> **为何必须用最小面积 OBB 而非组件自身 Yaw**：若建筑中某个屋顶或裙房资产建模时带旋转偏移，取单个组件 Yaw 会导致包围盒歪斜膨胀并跨过街道。最小面积 OBB 仅依赖真实几何投影，与资产局部轴无关。

### 4.3 2D 精确欧氏平方距离变换与特征变换（Felzenszwalb & Huttenlocher, $O(W \cdot H)$）
1D 平方距离变换求解下包络：
$$D[q] = \min_{p \in [0, N)} \left(F[p] + (q - p)^2\right), \qquad \operatorname{Arg}[q] = \arg\min_p \left(F[p] + (q - p)^2\right)$$
- 初始场：占据格 $F = 0$，空格 $F = \text{BIG}$（如 `1e19` / `1e20`）。
- 维护抛物线集合 $V[0..K]$ 及其相邻交点区间 $Z[0..K+1]$，抛物线 $q$ 与栈顶 $r = V[K]$ 的交点横坐标为：
  $$S = \frac{(F[q] + q^2) - (F[r] + r^2)}{2(q - r)}$$
  若 $S \le Z[K]$ 则弹栈，直至压入 $q$。
- **2D 可分离计算**：
  1. 沿列（Y）做 1D EDT，得到 `ColD[iy, ix]` 与每列最近占据行索引 `ColArgY[iy, ix]`。
  2. 沿行（X）对 `ColD` 做 1D EDT，得到最终平方距离 `Dist2[iy, ix]` 与行最优列 `BestX = Arow[ix]`。
  3. 组合得到**最近占据元胞坐标（Feature Transform）**：`(BestX, ColArgY[iy, BestX])`。

本算法在两处使用 2D EDT：
- **立面等距轮廓（`BuildStandoffContours`）**：同时使用 `Dist2`（构造标量场）与 `Feature`（给出每个相机点对应的最近墙面注视点 `Foot`）。
- **测绘焦点缓冲膨胀（`BuildRegionHeightMap`）**：仅使用 `Dist2`，实现精确圆形欧氏膨胀。

### 4.4 点在多边形内判定
- `PointInConvexPoly(Poly, P)`：对每条有向边计算 2D 叉积，若同时出现正负号则返回 `false`，否则 `true`（与顺/逆时针无关）。
- `PointInPolygon2D(Poly, P)`：标准奇偶射线法（Crossing Number），支持凹多边形（与顺/逆时针无关）。

---

## 5. 模块一：地面识别与建筑聚类

当启用 `bSideOrbit` 或 `SurveyScope != AllTargets` 时，必须先对所有启用的目标物体进行分类与聚类。

### 5.1 地面识别（`IsGroundLikeActor`）
对于单个候选物体 `Actor`，返回 `true`（视为地面/道路/地形）当且仅当：
1. **人工覆盖**：`Actor ∈ ForcedGroundActors` $\implies$ 立即返回 `true`。
2. 取 `Actor` 的世界 AABB 中心 `Origin` 与半尺寸 `Extent`：
   $$Z_{\text{ext}} = 2 E_z, \quad \text{HalfXY} = \max(E_x, E_y), \quad \text{MaxXY} = 2 \cdot \text{HalfXY}$$
   若 $\text{MaxXY} \le \epsilon$ 返回 `false`。
3. **判据 (1) 扁平性（无射线开销）**：若 $Z_{\text{ext}} / \text{MaxXY} > \text{GroundFlatRatio}$ ($0.5$) $\implies$ 返回 `false`（剔除墙、塔、电线杆、垃圾桶等）。
4. **判据 (2) 宽广性（无射线开销）**：若 $\text{MaxXY} < \text{GroundMinFootprint}$ ($500\text{ cm}$) $\implies$ 返回 `false`（剔除花坛、标牌、小块杂物）。
5. **判据 (3) 边缘贴地性（8 方向局部高差中位数）**：
   - 取内采样半径 $R_{\text{in}} = 0.7 \cdot \text{HalfXY}$，外采样半径 $R_{\text{out}} = 1.3 \cdot \text{HalfXY} + 50\text{ cm}$。
   - 垂直射线区间：$Z_{\text{top}} = O_z + E_z + 1000\text{ cm}$，$Z_{\text{bot}} = O_z - E_z - 100000\text{ cm}$。
   - 对 8 个均匀方位角 $\theta_k = \frac{2\pi k}{8}\ (k=0..7)$：
     - **外部地形高度 `GroundZ`**：在 $(O_x + R_{\text{out}}\cos\theta_k, O_y + R_{\text{out}}\sin\theta_k)$ 发射**穿透式多命中**复杂射线（忽略 `Actor` 自身）；若无命中则跳过该方向；取所有命中点的**最小 Z** 作为 `GroundZ`。
     - **自身边缘高度 `SurfZ`**：在 $(O_x + R_{\text{in}}\cos\theta_k, O_y + R_{\text{in}}\sin\theta_k)$ 发射穿透式复杂射线（不忽略自身）；筛选属于 `Actor` 自身的命中点并取其**最大 Z** 作为 `SurfZ`；若无自身命中则跳过该方向。
     - 记录局部抬升量 `Rise = SurfZ - GroundZ`。
   - 若有效 `Rises` 数量为 0：保守返回 `false`（不误判为地面）。
   - 否则升序排列 `Rises`，取中位数 `MedianRise = Rises[len(Rises) / 2]`，返回 `MedianRise <= GroundMaxRise` ($200\text{ cm}$)。

> **设计动机**：比较边缘局部高差而非物体全局高差，能正确识别大面积倾斜地形（边缘与相邻地表齐平），同时可靠拒绝高架平屋顶（四周相对地面有显著落差）；且即使建筑正下方没有建模地面，外部射线也能读到邻近地表。

### 5.2 真实表面建筑聚类（`DetectBuildings`）
1. **过滤地面**：对全部 `Actors` 执行 `IsGroundLikeActor`（可并行），剔除地面后留下结构集合 `Structures[0..N-1]`。
   - *注意*：地面必须先剔除，否则连通地面会把全城建筑桥接成一个巨型簇；但此处**不对单个结构做尺寸过滤**，以便屋顶空调、女儿墙等小部件随后并入所属建筑。
2. **真实表面采样与体素去重**：
   - 令 $\text{Gap} = \max(\text{ConnectGap}, 1.0\text{ cm})$，去重体素边长 $\text{CellSize} = \max(\text{Gap}, 25.0\text{ cm})$。
   - 对每个结构 `i`，遍历其所有静态网格组件的最粗 LOD（最少顶点）的世界空间顶点 `P`，按整格坐标 $\lfloor P / \text{CellSize} \rfloor$ 哈希去重，存入 `StructPoints[i]`。
3. **复杂网格球扫连通图 + 并查集（Union-Find）**：
   - 初始化 $N$ 元并查集。
   - 对每个结构 `i`（可并行），对其每个表面点 `P ∈ StructPoints[i]`，以半径 `Gap` 的球体做微位移扫掠 `P → P + (0, 0, 0.5 cm)`，在**真实三角网格**上检测多命中（忽略自身 `Structures[i]`）。
   - 凡命中其他结构 `j`，记录邻接边并在并查集中合并 `Union(i, j)`。
   - *为何不用碰撞盒/OBB 判连通*：凹形或旋转建筑的包围盒会伸进街道造成误合并；而基于真实网格顶点的半径 `Gap` 球扫只在墙面真正接触或间距 $\le \text{Gap}$ 时合并。
4. **屋顶/顶部附属物二次合并（Sits-on-Top Merge）**：
   - 为每个结构 `i` 计算单物体 `SOBB[i] = BuildOBBForActor(Structures[i])`。
   - 对所有尚不在同一并查集的对 $(i, j)$（$i \ne j$），若同时满足：
     - 高度条件：`SOBB[i].Center.Z >= 0.5 * (SOBB[j].MinZ + SOBB[j].MaxZ)`（`i` 位于 `j` 上半部）
     - 水平包含：`SOBB[i].Center` 的 XY 落在 `SOBB[j]` 的水平矩形内
     则合并 `Union(i, j)`。
   - *效果*：补救因安装缝隙或顶点稀疏漏连的屋顶设备/尖顶，同时不会误合庭院地面的低矮杂物（高度不满足）或并排建筑（水平不包含）。
5. **聚类筛选与输出**：
   - 按并查集根节点分组；对每组合并所有成员的 AABB 得 `Bounds`，并对其所有组件角点调用 `MinAreaOBB` 得 `OBB`。
   - 取高度 $H = \text{OBB.MaxZ} - \text{OBB.MinZ}$、最大水平跨度 $W_d = 2\max(\text{OBB.HalfXY}_x, \text{OBB.HalfXY}_y)$（若 OBB 无效则回退到 AABB）。
   - 仅保留 $H \ge \text{MinBuildingHeight}$ 且 $W_d \ge \text{MinBuildingFootprint}$ 的聚类作为最终 `Buildings`（`FOrbitTarget` 列表）。

---

## 6. 模块二：逐栋建筑贴合立面环绕与顶部倾斜环（Side Orbit）

仅当 `bSideOrbit == true` 时执行。对 `Buildings` 中的每栋建筑 `BIdx` 独立生成环绕路径：

### 6.1 障碍物与几何源准备
1. **邻栋组件级 OBB（`OtherCompOBBs`）**：收集除 `BIdx` 外所有其他建筑的每个图元组件的**独立 `FVerticalOBB`**。
   - *注意*：用组件级而非整栋级 OBB，避免 L 型相邻建筑的粗外框把空地误判为障碍物。
2. **本栋截面几何源**：
   - `CompBoxes`：本栋每个图元组件的局部包围盒 8 个顶点变换到世界系后的 XY 列表及 `[MinZ, MaxZ]`。
   - `MeshVertsWorld`：本栋每个静态网格组件最粗 LOD 的全部世界空间顶点（**关键**：若某栋 L/U 型建筑建模为单个静态网格，仅靠组件盒是一个实心矩形，必须叠加真实顶点才能在栅格中恢复凹形轮廓）。

### 6.2 局部地面与高度分层
1. **局部地面 `GroundZ`**：以建筑水平中心 `C` 发射垂直向下射线（从 `BoxMaxZ + 1000 cm` 到 `MinZ - 100000 cm`，忽略本栋全部 Actor）。若命中则取 `Hit.Z` 为 `GroundZ`，否则回退到建筑底部 `MinZ`。
2. **水平/垂直步距**：
   $$\text{StepH} = \max\left(2 \cdot \text{Margin} \cdot \tan\left(\frac{\text{HFOV}}{2}\right) \cdot \max(1 - \text{HOverlap}, 0.05),\; 10\text{ cm}\right)$$
   $$\text{StepV} = \max\left(2 \cdot \text{Margin} \cdot \tan\left(\frac{\text{VFOV}}{2}\right) \cdot \max(1 - \text{VOverlap}, 0.05),\; 10\text{ cm}\right)$$
3. **起止环高与环数**：
   - 最低环高：`BoxMinZ = GroundZ + StartHeight`
   - 最高水平环高（为建筑顶部预留画面上方 1/4 天空边距）：
     $$\text{BoxMaxZ\_Rings} = \max\left(\text{BoxMaxZ} - \text{Margin} \cdot \tan\left(\frac{\text{VFOV}}{4}\right),\; \text{BoxMinZ} + \text{StepV}\right)$$
   - `BuildingH = max(BoxMaxZ_Rings - BoxMinZ, 0)`，`NumRings = max(1, ceil(BuildingH / StepV))`
   - 第 `r` 层高度（`r = 0 .. NumRings - 1`）：
     $$T = \begin{cases} r / (\text{NumRings} - 1), & \text{NumRings} > 1 \\ 0.5, & \text{NumRings} = 1 \end{cases}, \qquad Z_r = \text{BoxMinZ} + T \cdot \text{BuildingH}$$
4. **轮廓初采样步距**：`ContourStep = max(0.5 * StepH, 50 cm)`（比最终步距更密，提高遮挡裁剪精度）。

### 6.3 单层凹形等距轮廓提取（`BuildStandoffContours`）
在高度 $Z_r$ 处：
1. **收集当前高度切片几何**：
   - `CompQuads`：所有满足 $Z_r \in [\text{CB.MinZ} - 1, \text{CB.MaxZ} + 1]$ 的组件，对其 8 个 XY 顶点求 2D 凸包得到填充多边形。
   - `BandVerts`：所有满足 $V_z \in [Z_r - 0.5\,\text{StepV},\; Z_r + 0.5\,\text{StepV}]$ 的 `MeshVertsWorld` 顶点的 XY 投影。
   - **回退**：若 `CompQuads` 与 `BandVerts` 均为空且建筑 OBB 有效，则使用建筑整体 OBB 的 4 顶点矩形。
2. **自适应 2D 栅格（上限 $256 \times 256$）**：
   - 计算所有输入点的包围跨度 `SpanX, SpanY`。
   - 初始格距 $\text{Cell} = \text{clamp}(\max(\text{SpanX}, \text{SpanY}) / 200,\; 25,\; \max(0.5 \cdot \text{Margin}, 25))$。
   - 四周各外扩 $\text{Halo} = \text{Margin} + 2 \cdot \text{Cell}$。
   - 若外扩后 `NumX > 256` 或 `NumY > 256`，增大 `Cell = max(SpanX_ext / 256, SpanY_ext / 256)` 使网格维数不超过 `256`。
3. **占据栅格化**：
   - 对每个 `Quad ∈ CompQuads`，将其 AABB 覆盖范围内、格心满足 `PointInConvexPoly(Quad, CellCenter)` 的格置 `Occ = 1`。
   - 对每个 `P ∈ BandVerts`，将所在格置 `Occ = 1`（EDT 距离场会自然弥合顶点稀疏空隙）。
4. **外部洪水填充封闭内洞**：
   - 由于四周有 `Halo`，栅格四条边界必定位于建筑外部。
   - 从四条边界所有 `Occ == 0` 元胞出发做 4-邻域 BFS 标记 `Reach = 1`。
   - 遍历全图：凡 `Occ == 0 && Reach == 0` 的元胞必为封闭室内空洞（如分体墙面围出的空心建筑），强制置为 `Occ = 1`。
   - *注*：L/U 型外部凹槽与网格边界连通，因此不会被填平，相机得以进入内角。
5. **精确 2D EDT 与等值面标量场**：
   - 计算每格到最近 `Occ == 1` 元胞的平方距离 `Dist2[i]` 及最近占据格索引 `Feature[i]`。
   - 构造有符号距离标量场：$S[i] = \sqrt{\text{Dist2}[i]} \cdot \text{Cell} - \text{Margin}$。
   - $S < 0$ 表示距离建筑不足 `Margin`（内部），$S = 0$ 即为目标等距环绕线。
6. **Marching Squares 提取与线段缝合**：
   - 在 $(N_x - 1) \times (N_y - 1)$ 格心晶格上逐单元判断 4 角（`BL=1, BR=2, TR=4, TL=8`，规则 `S < 0` 为内）：
     - 边交点线性插值：$t = \text{clamp}(S_a / (S_a - S_b), 0, 1)$，$P = \text{lerp}(P_a, P_b, t)$。
     - 交点注视足点 `Foot`：取 $S_a, S_b$ 中值更小（更靠墙内）一侧的 `FeatureCenter`。
     - 鞍点处理：`Code == 5` 输出 `(EL, ET)` 与 `(EB, ER)`；`Code == 10` 输出 `(EB, EL)` 与 `(ET, ER)`。
   - 将交点坐标按量化系数 `KeyScale = 1 / max(0.05 * Cell, 0.01)` 离散为整数键，建立 `EndMap` 并贪心缝合为闭合有序环 `(LoopPts, LoopFeet)`（点数 `< 3` 丢弃）。
7. **孔洞环二次剔除（防室内伪环）**：
   - 若门窗开口或顶点缝隙导致外部洪水渗入大型室内，仍可能产生位于室内的等值孔洞环。
   - 判据：在环上均匀抽样最多 ~15 个点（步长 `max(1, len / 15)`），统计 `PointInPolygon2D(LoopPts, LoopFeet[i])` 为真的票数 `InCount`：
     - **外轮廓环**：墙面 `Foot` 位于环**内部**（绝大多数为真）。
     - **室内孔洞环**：墙面 `Foot` 位于环**外部**（绝大多数为假）。
   - 若 `2 * InCount <= Votes`，丢弃该环。
8. **等弧长重采样与多环隔离**：
   - 将每个保留环按 `ContourStep` 重采样为 $N_{\text{samp}} = \max(3, \lfloor \text{Perim} / \max(\text{ContourStep}, 1) \rfloor)$ 个等弧长点，同步线性插值 `Foot`。
   - 若某层存在多个不连通外轮廓（例如裙房上的双子塔），在每条子环末尾追加首点闭合后，额外插入一个 `Valid = false` 哨兵点，阻止后续步进把两座塔连线。

### 6.4 单点 5 重有效性校验（`Emit`）
对每个轮廓点，令 `OrbitPt = (OrbitXY, Z)`、`SurfacePt = (FootXY, Z)`、`Nrm = normalize(OrbitXY - FootXY)`（零向量回退 `(1, 0)`），依次检查，任一失败即标记 `Valid = false`：

1. **墙面通视（LOS）**：从 `SurfacePt + (2 cm * Nrm, 0)` 向 `OrbitPt` 发射复杂单命中射线（忽略本栋全部 Actor）。命中任何障碍物 $\implies$ 无效。
2. **邻栋穿透**：若 `OrbitPt` 落入 `OtherCompOBBs` 中任一组件 OBB 内 $\implies$ 无效。
3. **局部防入地（Underground Guard）**：从 `(OrbitPt.X, OrbitPt.Y, RegionBox.Max.Z + 1000)` 垂直向下至 `RegionBox.Min.Z - 100000` 发射复杂射线（忽略本栋 Actor）。若有命中 `GroundHit.Z`，要求：
   $$\text{OrbitPt.Z} \ge \text{GroundHit.Z} + \text{clamp}(0.5 \cdot \text{StartHeight},\; 50,\; 300)$$
   不满足 $\implies$ 无效（解决斜坡地形上外扩相机插地的问题）。
4. **六方向封闭室检测（Enclosure Test）**：从 `OrbitPt` 向 $\pm X, \pm Y, \pm Z$ 六个方向各发射长度为 $\text{EncloseDist} = \max(1.5 \cdot \text{Margin}, 200\text{ cm})$ 的复杂射线（**不忽略本栋**）。若六个方向**全部**命中几何体，说明相机位于建筑内部 $\implies$ 无效。
5. **底部实体检测（Void Guard）**：从 `OrbitPt` 垂直向下发射复杂射线至 `RegionBox.Min.Z - 100000`（不忽略任何物体）。若无任何命中（悬在场景边界外或空洞上空）$\implies$ 无效。

### 6.5 顶层过渡倾斜环（Oblique Rings）
用于填补水平立面环（Pitch $0^\circ$）与顶部测绘（Tilt）之间的俯仰视角空缺，改善屋顶斜面与高层立面的多视图匹配：
- 取该建筑最高水平环的 `TopRingPolygon`、`TopSurfacePolygon` 与 `TopValidPolygon`。
- 令 $N_{\text{ob}} = \text{clamp}(\text{NumObliqueRings}, 0, 8)$，$\text{MaxPitchDeg} = 90^\circ - \text{clamp}(\text{NadirTiltAngle}, 10^\circ, 70^\circ)$。
- 对 $i = 0 \dots N_{\text{ob}} - 1$：
  $$\text{Blend} = \frac{i + 1}{N_{\text{ob}} + 1}, \qquad \text{PitchDeg} = \text{lerp}\left(20^\circ,\; \max(\text{MaxPitchDeg}, 25^\circ),\; \text{Blend}\right)$$
  $$\text{Raise} = \text{Margin} \cdot \tan(\operatorname{rad}(\text{PitchDeg}))$$
- 复制 `TopRingPolygon` 并将每个点的 $Z$ 增加 `Raise`，**保持 `SurfacePoints` 不变**（仍指向原最高水平环墙面），并直接继承 `TopValidPolygon` 掩码。

### 6.6 沿环等距采样与转角偏航平滑
对每栋建筑的所有环（水平环 + 顶部倾斜环，点数 $M \ge 4$）：
1. **逐段采样**：遍历环边 $i \to (i+1)\bmod M$：
   - 若 `!Valid[i] || !Valid[(i+1)%M]`：跳过该段，若已产生点则标记上一位姿 `BreakAfter = true`，并重置 `DistUntilNext = 0`（防止跨断口插值）。
   - 否则计算水平段长 `SegLen`（`< eps` 跳过），在 `DistUntilNext <= SegLen` 时循环按比例 $t = \text{DistUntilNext} / \text{SegLen}$ 线性插值：
     $$\text{Pos} = \text{lerp}(A, B, t), \qquad \text{LookTarget} = \text{lerp}(\text{Surf}_A, \text{Surf}_B, t)$$
     $$\text{Rot} = (\text{LookTarget} - \text{Pos}).\text{Rotation}()$$
     （若 `LookTarget - Pos` 水平长度为零，回退到边左法向 `(-EdgeDir.Y, EdgeDir.X, 0)`），随后 `DistUntilNext += StepH`；段尾扣除 `DistUntilNext -= SegLen`。
2. **转角平滑（Corner Smoothing）**：
   - 令 $\Delta\psi_{\max} = \max(\text{CornerYawStepDeg}, 1^\circ)$。
   - 顺序输出该环的 `RingPositions[s], RingRotations[s]`；若 `s + 1 < Num` 且 `!BreakAfter[s]`：
     - 计算最短偏航角差 $\Delta\psi = |\text{DeltaAngleDeg}(\text{Yaw}_s, \text{Yaw}_{s+1})| \in [0^\circ, 180^\circ]$。
     - 插入数 $K = \lfloor \Delta\psi / \Delta\psi_{\max} \rfloor$。
     - 若 $K > 0$，对 $k = 1 \dots K$ 令 $t = k / (K + 1)$，插入位置 $\text{lerp}(P_s, P_{s+1}, t)$、旋转 $\operatorname{Slerp}(Q_s, Q_{s+1}, t)$。

---

## 7. 模块三：区域高度图与倾斜/正射蛇形测绘（Region Survey）

仅当 `bIncludeNadir == true` 时执行。

### 7.1 测绘范围 `SurveyBox` 与 `SurveyScope`
1. **全局区域 `RegionBox` 与 `AllTargets`**：
   - `AllTargets` 包含所有 `SurveyTargets` 以及 `Buildings` 成员（即使 `SurveyScope != AllTargets`，地面也始终保留在 `AllTargets` 内，确保站在地面上方斜拍建筑的机位能读到准确的地面 AGL 高度）。
   - 若外部未传入有效 `SurveyRegion`，则取 `AllTargets` 的并集 AABB 为 `RegionBox`。
2. **关注掩码模式（`bUseFocusMask`）**：
   - `AllTargets`：不使用 FocusMask，`SurveyBox = RegionBox`。
   - `SkipGround`：`SurveyFocusTargets` = 所有 `IsGroundLikeActor == false` 的启用物体。
   - `BuildingsOnly`：`SurveyFocusTargets` = `DetectBuildings` 输出的所有建筑成员物体（去重）。
   - 非 `AllTargets` 时，若 `SurveyFocusTargets` 为空则跳过测绘；否则计算其并集包围盒 `FocusBox`，并在 XY 方向按最大倾角 $\tau = \operatorname{rad}(\text{clamp}(\text{NadirTiltAngle}, 0^\circ, 85^\circ))$ 扩展边界：
     $$\text{PadXY} = \max(\text{SurveyGroundBuffer}, 0) + \text{MaxTiltShift} + \frac{1}{2}\max(F_{\text{along}}(\tau), F_{\text{across}}(\tau))$$
     $$\text{SurveyBox} = \big[\text{FocusBox.Min}_{xy} - \text{PadXY},\; \text{FocusBox.Max}_{xy} + \text{PadXY}\big] \times [\text{RegionBox.Min}_z,\; \text{RegionBox.Max}_z]$$
   - *设计意图*：既保证倾斜机位可以站在建筑外围地面上框住建筑边缘，又将 `256×256` 高度图分辨率集中在感兴趣区域内。

### 7.2 2D 区域数字表面模型与多层掩码（`BuildRegionHeightMap`）
1. **栅格规格**：
   - $\text{CellSize} = \text{clamp}(\max(\text{ExtentX}, \text{ExtentY}) / 256,\; 50\text{ cm},\; 1500\text{ cm})$
   - $N_x = \max(1, \lceil \text{ExtentX} / \text{CellSize} \rceil)$，$N_y = \max(1, \lceil \text{ExtentY} / \text{CellSize} \rceil)$，原点 `Origin = SurveyBox.Min.XY`，兜底高度 `FallbackZ = SurveyBox.Min.Z`。
2. **逐列穿透射线（可并行）**：
   - 对每格中心 $(X, Y)$，从 `SurveyBox.Max.Z + 1000` 垂直向下射至 `SurveyBox.Min.Z - 1000`，循环做复杂单命中射线（每次将命中的 Actor 加入忽略列表，最多穿透 `MaxPen = 8` 次）：
     - **首次命中任意物体** $\to$ 记入 `TopAnyZ[i]`（物理防撞天花板，无命中为 $-\infty$）。
     - **首次命中 `AllTargets` 中物体** $\to$ 置 `Occupied[i] = 1` 并记入 `TopZ[i]`（目标 DSM）。
     - 若未启用 FocusMask：命中 `AllTargets` 后即可提前退出穿透循环；若启用 FocusMask：继续穿透直至命中 `FocusTargets` 中物体，置 `FocusOccupied[i] = 1` 后退出。
3. **焦点掩码欧氏缓冲膨胀**（仅当 `bUseFocusMask && SurveyGroundBuffer > 0`）：
   - 对 `FocusOccupied` 执行 2D 精确欧氏平方距离变换 `DistSq`（单位：元胞平方）。
   - 令 $R = \text{SurveyGroundBuffer} / \text{CellSize}$，凡 $\text{DistSq}[i] \le R^2 + 10^{-4}$ 均置 `FocusOccupied[i] = 1`。
4. **原始占据快照**：
   - **必须在 DSM 膨胀前保存**：`RawOccupied = Occupied`。Void Cull 只读取 `RawOccupied`，防止 DSM 膨胀把地图外空白误判为有物体。
5. **DSM 有界最大值膨胀（填补网格缝隙与边缘）**：
   - 对 `Occupied` / `TopZ` 迭代最多 `MaxDilation = 8` 轮（无变化提前终止）：每轮将每个 `Occupied == 0` 元胞赋值为其 8-邻域内所有 `Occupied == 1` 元胞的最大 `TopZ`，并置为已占据。
6. **保守邻域查询接口**：
   - `HeightAt(X, Y)`：返回所在格及 8-邻域（3×3）中 `Occupied != 0` 元胞的 `TopZ` 最大值；若 3×3 全空返回 `FallbackZ`。
   - `ClearanceAt(X, Y)`：返回 3×3 邻域内 `TopAnyZ` 最大值（全空返回 $-\infty$）。
   - *为何取 3×3 最大值*：防止高耸结构刚好紧挨着当前航点所在元胞边界时，因栅格分辨率有限导致相机高度过低。

### 7.3 倾斜地面足迹与步距推导（`TiltedFootprint`）
给定高度 $H = \text{NadirAltitude}$、倾角 $\tau = \operatorname{rad}(\text{TiltDeg})$（$\text{TiltDeg} \in [0^\circ, 85^\circ]$）、半视场角 $\alpha_h = \text{HFOV}/2, \alpha_v = \text{VFOV}/2$：
$$\theta_{\text{near}} = \text{clamp}(\tau - \alpha_v, -1.5, 1.5), \qquad \theta_{\text{far}} = \text{clamp}(\tau + \alpha_v, -1.5, 1.5)$$
- **沿倾斜方向（VFOV 轴）地面投影长度**：
  $$F_{\text{along}} = H \cdot \max(\tan\theta_{\text{far}} - \tan\theta_{\text{near}},\; 0.01)$$
- **垂直倾斜方向（HFOV 轴）地面最窄投影宽度**（取视锥中离垂线最近的角度 $\phi_{\min}$，保证整条航带重叠率不低于设定值）：
  $$\phi_{\min} = \begin{cases} 0, & \theta_{\text{near}} \le 0 \le \theta_{\text{far}} \\ \min(|\theta_{\text{near}}|, |\theta_{\text{far}}|), & \text{otherwise} \end{cases}$$
  $$F_{\text{across}} = \frac{2 H \tan\alpha_h}{\max(\cos\phi_{\min}, 0.05)}$$
- **倾斜中心地面偏移**：$\Delta_{\text{tilt}} = H \tan\tau$。
- **步距**（航向与旁向均使用 `SurveyHOverlap`，不使用 `VOverlap`）：
  $$\text{LeanStep} = \max\left(F_{\text{along}} \cdot \max(1 - \text{SurveyHOverlap}, 0.05),\; 10\text{ cm}\right)$$
  $$\text{PerpStep} = \max\left(F_{\text{across}} \cdot \max(1 - \text{SurveyHOverlap}, 0.05),\; 10\text{ cm}\right)$$
  当倾斜轴沿 X（`bLeanAlongX = true`）时 `StepX = LeanStep, StepY = PerpStep`；沿 Y 时互换 `StepX = PerpStep, StepY = LeanStep`。

### 7.4 Pass 规划与蛇形扫描（Boustrophedon）

| 模式 | `bIncludeOblique` | Pass 列表 `(Yaw, bLeanAlongX, TiltDeg)` | `bAlternateLean` |
| --- | --- | --- | --- |
| **单镜头（默认）** | `false` | `(0°, true, TiltDeg)` | `true`（奇数航带 Yaw $+ 180^\circ$，始终顺航向倾斜，相邻行形成前后立体观测） |
| **5 镜头倾斜摄影** | `true` | 1. `(0°, true, 0°)` 正射<br>2. `(0°, true, TiltDeg)` 倾 `+X`<br>3. `(180°, true, TiltDeg)` 倾 `-X`<br>4. `(90°, false, TiltDeg)` 倾 `+Y`<br>5. `(270°, false, TiltDeg)` 倾 `-Y` | `false`（每个 Pass 固定倾斜方向） |

对每个 Pass：
1. `Y` 从 `SurveyBox.Min.Y` 到 `SurveyBox.Max.Y` 按 `StepY` 递增（`StripIdx = 0, 1, 2, ...`）。
2. 奇数航带 `bReverse = (StripIdx % 2 == 1)`：
   - 航带偏航：`StripYaw = (bAlternateLean && bReverse) ? (Pass.Yaw + 180°) : Pass.Yaw`
   - 航带旋转：`PoseRot = FRotator(Pitch = -(90° - Pass.TiltDeg), Yaw = StripYaw, Roll = 0°)`
   - 地面注视偏移：`ShiftX = TiltShift * cos(StripYaw)`，`ShiftY = TiltShift * sin(StripYaw)`
3. 沿当前航带 `X` 从 `SurveyBox.Min.X` 到 `SurveyBox.Max.X` 按 `StepX` 递增，逐点执行过滤与高程计算（见 7.5）。
4. 若 `bReverse == true`，将本航带保留的点**逆序**写入最终路径；否则正序写入，形成连续蛇形航迹。

### 7.5 测绘航点两级过滤与防撞高程计算
对每个候选点 `(X, Y)`，地面注视中心为 $(\text{LookX}, \text{LookY}) = (X + \text{ShiftX}, Y + \text{ShiftY})$：

1. **过滤 1 — 空白背景剔除（Void Cull）**：
   - 在以 `(LookX, LookY)` 为中心、朝向 `StripYaw`、半尺寸 `(0.5 * FAlong, 0.5 * FAcross)` 的有向矩形内，按 $5 \times 5$ 均匀格心采样（共 25 点）：
     $$u_a = \left(\frac{a + 0.5}{5} \cdot 2 - 1\right) \cdot \frac{F_{\text{along}}}{2}, \qquad v_b = \left(\frac{b + 0.5}{5} \cdot 2 - 1\right) \cdot \frac{F_{\text{across}}}{2}$$
     $$(P_x, P_y) = (\text{LookX} + u_a \cos\psi - v_b \sin\psi,\; \text{LookY} + u_a \sin\psi + v_b \cos\psi)$$
   - 统计落在 `RawOccupied != 0` 的比例 `MeshFraction`。若 $\text{MeshFraction} < 0.8$（超过 20% 落在无目标空白处）$\implies$ 丢弃该位姿。
2. **过滤 2 — 焦点范围过滤（Focus Cull，仅当 `bHasFocusMask`）**：
   - 构造视野核心矩形（默认中央 50% 视野，但在低重叠率时至少宽至 `0.55 * Step` 以确保相邻帧无隙覆盖小物体）：
     $$H_{\text{along}} = \min\left(0.5 F_{\text{along}},\; \max(0.25 F_{\text{along}},\; 0.55 \cdot \text{LeanStep})\right)$$
     $$H_{\text{across}} = \min\left(0.5 F_{\text{across}},\; \max(0.25 F_{\text{across}},\; 0.55 \cdot \text{PerpStep})\right)$$
   - 在该有向矩形内做自适应分辨率采样：$N_a = \text{clamp}(\lceil 2 H_{\text{along}} / \text{CellSize} \rceil, 5, 17)$，$N_b = \text{clamp}(\lceil 2 H_{\text{across}} / \text{CellSize} \rceil, 5, 17)$（确保高空大足迹下每元胞至少 1 个采样点，不会漏过细长建筑）。
   - 若**没有任何**采样点落在 `FocusOccupied != 0` 内 $\implies$ 丢弃该位姿。
3. **恒定 AGL 与防撞抬升**：
   $$\text{SurveyClearance} = \max(0.25 \cdot \text{NadirAltitude},\; 100\text{ cm})$$
   $$\text{CamZ} = \text{HeightAt}(X, Y) + \text{NadirAltitude}$$
   若 $\text{ClearanceAt}(X, Y) > -\infty$：
   $$\text{CamZ} = \max\big(\text{CamZ},\; \text{ClearanceAt}(X, Y) + \text{SurveyClearance}\big)$$
   最终航点位置为 $(X, Y, \text{CamZ})$，旋转为 `PoseRot`。

---

## 8. 跨环境移植指南（给其他 Agent 的实现清单）

### 8.1 目标环境需提供的 4 个最小接口
脱离 Unreal Engine 实现本算法时，只需在目标环境（如 Blender `bmesh/mathutils.bvhtree`、Python `trimesh/embree/open3d`、Unity `Physics`、Isaac Sim/PhysX 等）提供以下 4 个场景查询接口：

| 抽象原语 | UE 对应调用 | 跨环境等价实现示例 |
| --- | --- | --- |
| **1. 物体/组件局部包围盒与世界变换** | `CalcBounds(Identity)` + `GetComponentTransform()` | 读取每个 mesh 节点的本地 OBB/AABB 8 顶点并乘以世界矩阵 `M_world` |
| **2. 粗精度表面顶点提取** | 最粗 LOD `PositionVertexBuffer` | 直接取 mesh 顶点（点数过多时先做体素网格降采样） |
| **3. 复杂三角网格射线查询（单命中 & 穿透多命中，支持忽略列表）** | `LineTraceSingleByChannel` / `LineTraceMultiByChannel` (`bTraceComplex = true`) | Embree / `trimesh.ray.ray_pyembree` / Blender `scene.ray_cast` / BVH 射线求交（循环忽略命中对象实现多穿透） |
| **4. 球体近邻三角网格检测（用于建筑聚类）** | `SweepMultiByChannel(Sphere(Gap))` | 对其他结构的三角网格 BVH 做点到最近面距离查询 `dist <= Gap`，或用密集表面采样的 KD-Tree 查 `radius <= Gap` |

### 8.2 常见移植陷阱与核对要点
1. **单位换算切勿漏改硬编码常量**：若目标环境以 **米（m）** 为单位，本文档所有 cm 常量须同步除以 `100`（如 `ConnectGap = 0.15 m`、`MinBuildingHeight = 3.0 m`、`GroundMinFootprint = 5.0 m`、`GroundMaxRise = 2.0 m`、光栅最小格距 `0.25 m` / `0.50 m`、LOS 偏移 `0.02 m`、防撞最小余量 `1.0 m`、`Step` 下限 `0.10 m`、`ContourStep` 下限 `0.50 m`、`GroundClearance ∈ [0.5, 3.0] m`、`EncloseDist >= 2.0 m` 等）。
2. **手性与欧拉角/朝向约定**：
   - 在右手 Z-up（如 Blender / Open3D / ROS）中，`Yaw` 逆时针为正（与 UE 顺时针相反），只需确保 `ShiftX = TiltShift * cos(yaw)`、`ShiftY = TiltShift * sin(yaw)` 与相机前向向量在水平面的投影方向 `(cos(yaw), sin(yaw))` 保持一致即可；`Pitch` 俯角保证相机从垂线向 `(cos(yaw), sin(yaw))` 方向倾斜 `TiltDeg`。
   - `LookAt(Pos, LookTarget, WorldUp = +Z)` 比手写欧拉角更不易出错，可直接构造相机旋转矩阵。
3. **`RawOccupied` 与膨胀后 `Occupied` 必须分离**：DSM 8 轮最大值膨胀仅用于 `HeightAt` 防边界掉高；`OccupiedFraction`（Void Cull）必须查询膨胀前的 `RawOccupied`，否则会在场景边界外产生大量空拍废片。
4. **单网格凹形建筑必须注入 `BandVerts`**：如果仅用组件包围盒光栅化，一整栋 L 型建筑会退化成矩形，无法进入内角；必须叠加高度带 `[Z - 0.5*StepV, Z + 0.5*StepV]` 内的真实网格顶点。
5. **室内伪环的双重防护缺一不可**：(a) 外部边界洪水填充封闭空洞；(b) Marching Squares 后用 `Foot` 在多边形内外投票剔除孔洞环；(c) `Emit` 阶段六方向封闭射线检测。三者叠加才能彻底杜绝空心模型或带门窗洞口的建筑内部出现非法机位。
6. **高度图垂直穿透次数与射线范围**：`BuildRegionHeightMap` 每列最多穿透 8 层，能穿透高空树冠/未选物体命中下方真实目标及焦点目标；若场景遮挡层数极多，可适当调高 `MaxPen`。

### 8.3 典型场景参数预设参考

| 采集场景 | `bIncludeNadir` | `bIncludeOblique` | `bSideOrbit` | `SurveyScope` | 关键参数建议（cm / deg） |
| --- | --- | --- | --- | --- | --- |
| **大区域轻量倾斜测绘（默认）** | `true` | `false` | `false` | `AllTargets` | `NadirTiltAngle=45°`, `SurveyHOverlap=0.7`, `NadirAltitude=500~2000` |
| **城市街区完整 5 镜头倾斜摄影** | `true` | `true` | `false` | `AllTargets` 或 `SkipGround` | `NadirTiltAngle=45°`, `SurveyHOverlap=0.7~0.8`, `SurveyGroundBuffer=500` |
| **开阔地形只拍建筑群（跳过空地）** | `true` | `true` | `true` | `BuildingsOnly` | `SurveyGroundBuffer=500`, `Margin=500`, `NumObliqueRings=2` |
| **单体/精细建筑立面重建** | `false` 或 `true` | `false` | `true` | `BuildingsOnly` | `Margin=300~500`, `HOverlap=0.6~0.7`, `VOverlap=0.6`, `CornerYawStepDeg=15°`, `NumObliqueRings=2` |
