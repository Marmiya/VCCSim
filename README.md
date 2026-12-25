# VCCSim

**VCCSim** is an Unreal Engine 5 (`UE 5.6` / `UE 5.9`) plugin built by the Visual Computing Research Center, Shenzhen University. It combines an **Editor Dataset Capture & Analysis Studio (`VCCSimEditor`)** with a **Real-Time Embodied Simulation & gRPC Backend (`VCCSim`)** for 3D reconstruction, inverse rendering, material estimation, and embodied AI research in large-scale outdoor and indoor scenes.

---

## VCCSim Studio Panel (Editor Workflow)

Open the docked dark Slate panel inside Unreal Editor from **`Window` → `VCCSim`**.
The top bar displays live rig telemetry (`FlashPawn`, target resolution, active camera count, and pose count), followed by three workspace tabs whose state auto-saves to `VCCSimPanelState.json` and refreshes automatically when switching levels.

### 1. `Setup` Tab — Rig, Cameras & Scene Targets

- **FlashPawn & Cameras**: Auto-detects `BP_FlashPawn` in the level (or pick any `AFlashPawn` in the viewport).
  - **9 Sensor Channels**:

    | Channel | Output Format | Notes |
    |---|---|---|
    | `RGB` | 8-bit sRGB PNG | Direct Editor Viewport capture (default, full Lumen/TAA) or `URGBCameraComponent` (`RGB Camera` toggle) |
    | `RGBLinear` | 16-bit half-float EXR | Linear HDR color |
    | `Depth` | 32-bit float EXR | Scene depth in meters |
    | `Segmentation` | 8-bit PNG | Custom stencil semantic IDs |
    | `Normal` | 16-bit half-float EXR | World-space surface normals (supports `SSAA 2x`) |
    | `BaseColor` | 8-bit sRGB PNG | GBuffer albedo (supports `SSAA 2x`) |
    | `BaseColorLinear` | 16-bit half-float EXR | Linear GBuffer albedo (supports `SSAA 2x`) |
    | `MaterialProperties` | 16-bit PNG | Metallic / Specular / Roughness packed channels (supports `SSAA 2x`) |
    | `Shading` | 8-bit sRGB PNG | Diffuse illumination (`DiffuseScale` configurable on `UShadingCameraComponent`, supports `SSAA 2x`) |

  - **Resolution & Anti-Aliasing**: Apply custom `Width × Height` or one-click presets (`720p`, `1080p`, `2K`) across all cameras, toggle **`SSAA 2x`** on supported GBuffer/Shading channels, warm up render targets (`Cams Ready`), and fix duplicate actor labels (`Fix Duplicate Labels`).
- **Target Actors & Ground Override**:
  - Select target meshes manually or by 3D bounding box (`Add Selected Actors` / `Add Actors In Bounds`), tune building clustering (`Connect gap`, `Min building H/W`), and highlight or hide unmatched/ground actors.
  - **Ground Actors (manual override)**: Explicitly mark terrain/road actors as ground so automated building detection and ground-skipping survey modes exclude them.
- **LookAt Path**: Optionally bind an `AVCCSimLookAtPath` spline for guided viewpoints.

### 2. `Capture` Tab — Path Generation, Lighting & Dataset Export

- **Path Generation**:
  - **Conformal Side Orbit** (`Side Orbit`): Concave-aware multi-ring facade orbits around detected buildings at standoff `Margin` and `Start H` / `H-Overlap` / `V-Overlap`.
  - **Oblique Rings** (`Oblique`): Multi-ring elevated oblique rings above each building.
  - **Aerial Survey** (`Survey`): Tilted or nadir grid sweep over the scene with **`Survey Scope`**:
    - `All Targets` — cover every selected target including ground;
    - `Skip Ground` — cover non-ground structures plus a horizontal ground skirt (`Buffer (m)`);
    - `Buildings Only` — restrict survey passes strictly to detected building clusters plus `Buffer (m)`.
  - **Pose I/O & Preview**: `Generate Poses`, `Show Path` (3D camera frustum visualization), `Load Predefined Pose`, `Save Generated Pose` (`poses.txt` + `intrinsics.json` + `lighting.json`), and interactive `Move Back` / `Move Next` / `Capture This Pose` / `Capture All Poses`.
- **Dataset Configuration & Lighting Schedule**:
  - Configure `Output Dir`, `Scene Name`, and `GT Texture Resolution`.
  - **Lighting Schedule**: 5 customizable sun `(Elevation, Azimuth)` slots with individual `Apply` buttons and batch-selection checkboxes.
  - **Sun Position Calculator**: Compute physical sun angles from Latitude, Longitude, Timezone, Date, and Time (`Calculate` / `Fill Slot`).
- **Dataset Capture (`Photos` / `Mesh` / `Reuse`)**:
  - One-click **`Capture`** runs single-lighting or multi-lighting batch capture across all checked lighting slots, automatically exporting sky HDRI (`sky.exr`), per-pose multi-channel images, camera metadata, and ground-truth glTF meshes/materials (`gt_materials/`).
  - **Smart Reuse (`Reuse`)**: Shares lighting-independent GT channels and `gt_materials/` across multi-lighting captures via `captures/reuse.json` (keyed on poses, scene signature, resolution, FOV, SSAA, and active channels).
  - **Crash-Safe `Resume`**: Persists progress to `captures/capture_session.json` so interrupted multi-lighting sessions can resume cleanly.
  - **`Export Textured Mesh`**: Standalone baked textured glTF export for enabled target actors.

### 3. `Tools` Tab — Scene Analysis & Point Cloud Visualization

- **Scene Analysis**: Initialize `USceneAnalysisManager` to compute and visualize 3D **Coverage**, **Geometric Complexity**, **Safe Zones**, and **Semantic** bounding boxes.
- **Point Cloud Visualization**: Load ASCII or binary `.ply` point clouds (with optional per-point RGB colors and normals) and render transient visualization actors inside the editor viewport without modifying `.umap` assets.

---

### Dataset Output Layout & Conventions

Each dataset capture writes to `<Output Dir>/<Scene Name>/captures/capture_<YYYYMMDD_HHMMSS>[_L<slot>]/`:

```text
<Output Dir>/<Scene Name>/captures/
├── reuse.json                     # Cross-lighting GT & mesh ownership manifest
├── capture_session.json           # Active checkpoint (auto-cleared on completion)
└── capture_20261225_140000_L1/
    ├── poses.txt                  # UE world poses (LH cm: Timestamp X Y Z Qx Qy Qz Qw)
    ├── intrinsics.json            # Width, Height, fx=fy, cx, cy, fov_h_deg, shading_diffuse_scale
    ├── lighting.json              # RH sun direction, intensity, sky/fog, exposure, diffuse scale
    ├── sky.exr                    # Equirectangular sky HDRI (RH world, +Z up)
    ├── RGB/                       # RGB_Cam00_Pose000.png ...
    ├── BaseColor/                 # BaseColor_Cam00_Pose000.png ...
    ├── Normal/                    # Normal_Cam00_Pose000.exr ...
    ├── MaterialProperties/        # MaterialProperties_Cam00_Pose000.png ...
    ├── Shading/                   # Shading_Cam00_Pose000.png ...
    └── gt_materials/              # Per-actor glTF meshes, PBR textures, and manifest.json
```

- **UE World Frame** (`poses.txt`): Left-handed, centimeters (`+X` forward, `+Y` right, `+Z` up).
- **Exported RH World** (`lighting.json`, `sky.exr`): Right-handed (`+X` east/right, `+Y` north/forward, `+Z` up; `X <-> Y` swap from UE).
- **Camera Intrinsics**: Square pixels with horizontal FOV (`fx = fy = Width / (2 * tan(FOV_h / 2))`).

---

## Development Environment & Installation

### Requirements

- **Unreal Engine**: `5.6` or `5.9`
- **OS**: Windows 11 x64
- **IDE / Toolchain**: Visual Studio 2022 (MSVC) or JetBrains Rider

### Setup Steps

1. **Clone into your UE project's `Plugins/` directory (including submodules)**:

   ```bash
   git clone --recurse-submodules https://github.com/Marmiya/VCCSim
   ```

   If cloned without `--recurse-submodules`, initialize submodules afterward:

   ```bash
   git submodule update --init --recursive
   ```

2. **Install Prebuilt gRPC for UE5**:

   Download [GRPC for VCCSim](https://drive.google.com/file/d/11rhmTjRyMszTzqDrmTah0v8Zu6GyfrNo/view?usp=drive_link) and extract it into `Plugins/VCCSim/Source/` so the directory layout matches:

   ```text
   <YourProject>/Plugins/VCCSim/
   └── Source/
       ├── VCCSim/          # Runtime module (sensors, pawns, RDG recorder, gRPC server)
       ├── VCCSimEditor/    # Editor module (Studio Slate panel, path/capture/export tools)
       ├── pb/              # Protobuf schema (VCCSim.proto) & codegen script
       ├── grpc/            # Prebuilt gRPC headers & Win64 libs
       └── tomlplusplus/    # Git submodule for RSConfig.toml parsing
   ```

3. **Build the Project**:
   - In your host project's `Source/*Editor.Target.cs` and `Source/*.Target.cs`, set `DefaultBuildSettings = BuildSettingsVersion.Latest;` (required when switching to `UE 5.9`, also compatible with `UE 5.6`).
   - Right-click your `.uproject` → **Generate Visual Studio project files**, then build in Visual Studio / Rider or via UBT (with Unreal Editor closed):

   ```powershell
   & "<UE_ROOT>\Engine\Build\BatchFiles\Build.bat" <ProjectName>Editor Win64 Development -Project="<PathToUproject>" -WaitMutex -FromMsBuild
   ```

4. **Enable Plugin Content & Runtime GameMode (for Play-in-Editor / gRPC mode)**:
   - In Unreal Editor Content Browser, enable **Show Plugin Content** to access `/VCCSim/` Blueprints (`BP_FlashPawn`, `BP_VCCSimGameMode`, `BP_VCCSimGameInstance`).
   - For runtime simulation maps, set **Game Instance Class** to `BP_VCCSimGameInstance` (Project Settings) and **Game Mode Override** to `BP_VCCSimGameMode` (World Settings).

---

## Runtime Simulation, RDG Recording & gRPC Clients

Alongside the Editor Studio Panel, the `VCCSim` runtime module supports real-time multi-agent simulation, RDG multi-sensor recording (`ARecorder` + `FAsyncFileWriter`), dynamic procedural mesh streaming (`UFMeshManager`), LiDAR scanning (`ULidarComponent`), and an async gRPC server (`RpcServer`).

- **Runtime Configuration (`RSConfig.toml`)**: Default path is `Plugins/VCCSim/Source/VCCSim/RSConfig.toml` (overridable under `<User>/VCCSim`). See [Resources/RSConfig.md](Resources/RSConfig.md) for all options.
- **Cross-Platform Clients**:
  - **Python Client**: [Client/PyClient/Readme.md](Client/PyClient/Readme.md)
  - **C++ Client**: [Client/CppClient/Readme.md](Client/CppClient/Readme.md)
  - **ROS 2 Client**: `Client/ros_client/`

---

## Runtime Keyboard Controls Reference

### Pawn Controls

| Key | Function | Description |
|---|---|---|
| `W` / `S` | Move Forward / Backward | Drive vehicle or fly drone forward/backward |
| `A` / `D` | Move Left / Right | Strafe drone or steer vehicle left/right |
| `Space` / `Left Ctrl` | Ascend / Descend | Increase or decrease drone altitude |
| `Mouse` | Look Around | Control camera orientation |
| `M` | Pause Game | Toggle pause menu |

### Simulation & Recording Controls

| Key | Function | Description |
|---|---|---|
| `R` | Toggle Recording | Start/stop RDG multi-sensor runtime recording |
| `6` / `7` / `8` / `9` / `0` | Toggle Subwindows | Show/hide RGB, Static Mesh, Dynamic Mesh, PointCloud, Depth subwindows |
| `Y` / `U` / `I` / `O` / `P` | Save Subwindows | Save RGB, Static Mesh, Dynamic Mesh, PointCloud, Depth subwindow outputs |
