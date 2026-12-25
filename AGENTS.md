# VCCSim Plugin Workspace

Root: `Plugins/VCCSim` inside Unreal Engine 5.6 host project `VCCSimDev` (`C:\UEProjects\VCCSimDev\VCCSimDev.uproject`, Engine: `C:\Program Files\Epic Games\UE_5.6`, Windows 11 x64).

## Dual-Module Architecture & Repository Structure

VCCSim enforces strict **dual-module separation** (use module boundaries + `VCCSIM_API` exports instead of `#if WITH_EDITOR` directives; Editor depends on Runtime, never the reverse):

- `Source/VCCSim/` — **Runtime module** (actively maintained, included in all builds, must stay free of Editor-only dependencies):
  - `Sensors/` — `UCameraBaseComponent` + 9 camera channels (`RGB`, `RGBLinear`, `Depth`, `Segmentation`, `Normal`, `BaseColor`, `BaseColorLinear`, `MaterialProperties`, `Shading`) and `ULidarComponent`.
  - `Pawns/` — `APawnBase`, `AFlashPawn`, `ADronePawn`, `APreciseDrone`, `ACarPawn`, `AVCCSimPath`, `AVCCSimLookAtPath`.
  - `Simulation/` — `ARecorder` (RDG multi-sensor capture & RPC backend), `UFMeshManager`, `SceneAnalysis` (`USceneAnalysisManager`, `UCoverageAnalyzer`, `UComplexityAnalyzer`, `USafeZoneAnalyzer`, `USemanticAnalyzer`), `ActorRegistry`, `SensorRegistry`.
  - `API/` — Async gRPC server (`RpcServer`, `GRPCCall`) + protobuf definitions & codegen in `Source/pb/` (`VCCSim.proto`, `ProtoGen.cmd`).
  - `Shaders/` — Global shaders for RDG capture (`RGBCapture.usf`, `DepthCapture.usf`, `NormalCapture.usf`, `BaseColorCapture.usf`, `MaterialPropertiesCapture.usf`, `SegmentationCapture.usf`).
  - `IO/` & `Utils/` — `GLTFUtils`, `PLYUtils`, `ImageProcesser`, `AsyncFileWriter`, `ConfigParser` (`RSConfig.toml`), `TrajectoryViewer`, `InsMeshHolder`, `MeshHandlerComponent`.
- `Source/VCCSimEditor/` — **Editor module** (excluded from shipped builds; dark Slate panel & offline dataset capture pipeline):
  - `Editor/` & `Editor/Panels/` — `SVCCSimPanel` (tabbed Slate UI: `Setup`, `Capture`, `Analysis`, `PointCloud`) coordinating `VCCSimPanelSelection`, `VCCSimPanelPathImageCapture`, `VCCSimPanelSceneAnalysis`, `VCCSimPanelPointCloud`.
  - `Utils/` — `FVCCSimUIHelpers` (centralized Slate UI builders & dark theme), `FVCCSimConfigManager` (`VCCSimPanelState.json` persistence), `FImageCaptureService`, `FPathGenerator`, `FGTMaterialExporter`, `FLightingManager`, `FVCCSimSunPositionHelper`, `FSkyHDRICapture`, `FCaptureReuseManifest`, `FCaptureSessionCheckpoint`, `FPointCloudManager`.
- `Content/` — Plugin Blueprints (`BP_FlashPawn`, `BP_VCCSimGameMode`, `BP_VCCSimGameInstance`, HUD/widgets), materials, and test maps. Always verify `Content/` references before deleting any `UCLASS`/`USTRUCT` or `UFUNCTION`.
- `Client/` — Cross-platform gRPC clients (`PyClient/`, `CppClient/`).
- `Source/grpc/` & `Source/tomlplusplus/` — Third-party dependencies (`tomlplusplus` is a git submodule).

## Communication & Review

- **Plain everyday language**: Use clear, direct wording in replies, comments, tables, and reports (avoid empty buzzwords or opaque jargon).
- **Self-explanatory tables & concise proposals**: Table headers must be readable without internal codes. Give at most **2** options when proposing designs or fixes (lead with the recommended one).
- **Independent evaluation of audit/reviewer feedback**: Verify every critique against source code, math, and actual behavior before changing code. Fix genuine flaws thoroughly; push back on unreasonable or out-of-scope suggestions with clear technical rationale.
- **Documentation discipline**: Update existing documentation instead of creating standalone `*_REFACTOR.md` or `CHANGE_SUMMARY.md` files unless explicitly requested.

## Engineering & Coding Iron Rules

1. **Radical honesty**: Escalate blockers, root causes, and limitations immediately. Never fabricate results, hide failures, or mask root causes with cosmetic post-hoc patches.
2. **Fail-fast & no defensive fallbacks**: Never invent unauthorized fallback cascades or silently swallow invalid states by returning fake defaults. Validate inputs, array lengths, world/component pointers, and buffer dimensions explicitly; log clear errors and abort/propagate failure cleanly.
3. **No silent tuning, magic numbers, or downgrades**: Keep resolutions, SSAA factors, exposure/diffuse scales, overlap/margin parameters, and thresholds explicit in config or UI/component properties; never silently alter them. Explain any new geometric or physical constant in the delivery report. Never silently insert resize, blur, or subsampling to hide artifacts.
4. **No legacy code, shims, or dead branches**: Replace obsolete code outright during active development — no backward-compat shims, `@deprecated` tags, commented-out implementations, unused widget pointers, or dead helper paths. Keep code clean without noisy changelog comments (`// replaced X with Y`).
5. **Runtime & Editor separation**: Runtime (`VCCSim`) is a core part of the plugin alongside Editor dataset capture (`VCCSimEditor`). Never break Runtime/gRPC/`ARecorder` APIs when modifying shared sensors or pawns, never use `#if WITH_EDITOR` workarounds in `VCCSim`, and mark cross-module symbols with `VCCSIM_API`.
6. **Production-grade deliverables & data integrity**: Exported dataset artifacts (`poses.txt`, `intrinsics.json`, `lighting.json`, `sky.exr`, PNG/EXR channels, `gt_materials/` glTF + `manifest.json`, `reuse.json`, `capture_session.json`) must stay strictly consistent in coordinate convention, resolution, intrinsics (`fx == fy` from horizontal FOV with square pixels), and reuse signatures. Never write reuse ownership or manifest files for incomplete/failed runs.
7. **Pre-delivery Honesty Checklist**: Append to every reply delivering code changes (highlight any "Yes" or limitation and request approval):
   1. **Code Diff**: Report exact added and deleted code lines (`+X / -Y` lines) and build verification result.
   2. **Parameter Changes**: Modified defaults/resolution or new heuristic thresholds? (`Yes/No` — list & justify.)
   3. **Fallback Logic**: New recovery/fallback branch or post-processing repair? (`Yes/No` — explain why.)
   4. **Data / API Integrity**: Any dataset convention change, silent truncation, or broken Runtime/Editor contract? (Must be `No`.)
   5. **Known Limitations & Remaining Failures**: Report candidly.

## VCCSim C++ & Editor UI Standards

- **File-specific logging (never `LogTemp`)**: Every `.cpp` defines its own `DEFINE_LOG_CATEGORY_STATIC(LogCategoryName, Log, All);` — panel files omit the `VCCSimPanel` prefix (`LogPathImageCapture`), manager classes use the full class name (`LogLightingManager`), and UI files append `UI` (`LogSelectionUI`).
- **Centralized Slate UI (`FVCCSimUIHelpers`)**: All editor panels must use `FVCCSimUIHelpers` (`CreateCollapsibleCard`, `CreateNumericFieldFloat`/`Int`, button styles, `ShowNotification`) rather than duplicating widget builders or styles.
- **Minimal actionable panel UI**: Panels contain actionable controls and essential live state (e.g. selected actor name, loaded point cloud count) only — no config echoes, no inline hint `STextBlock`s (put explanations in `ToolTipText`), and no Idle/Done status text blocks (send operational feedback to Output Log and completion/error toasts via `ShowNotification`).

## Build, Git & UE5 Gotchas

1. **UBT Build Command** (run from PowerShell only when Unreal Editor is closed — Live Coding locks DLLs when the Editor is open):
   ```powershell
   & "C:\Program Files\Epic Games\UE_5.6\Engine\Build\BatchFiles\Build.bat" VCCSimDevEditor Win64 Development -Project="C:\UEProjects\VCCSimDev\VCCSimDev.uproject" -WaitMutex -FromMsBuild
   ```
2. **Git & Submodule**: Always pass `--ignore-submodules` to `git status` / `git diff` (`Source/tomlplusplus` may have restricted permissions). Do not modify `Source/grpc` or `Source/tomlplusplus` unless explicitly asked.
3. **Windows PowerShell 5.1**: Do not use `&&` or `||` command chaining; use `;` and check `$LASTEXITCODE`.
4. **UE5 Threading & GC Safety**:
   - Never pass raw `UTextureRenderTarget2D*` or raw `this` (`UObject`/Slate owner) across `ENamedThreads::ActualRenderingThread` or `AsyncTask`. Fetch `GameThread_GetRenderTargetResource()` on GameThread, capture `TWeakObjectPtr` / `TWeakPtr`, and keep transient `UObject`s (`UTextureRenderTarget2D`, `UGLTFExportOptions`) rooted via `TStrongObjectPtr` or `UPROPERTY`.
   - Never call `FRHIGPUTextureReadback::IsReady/Lock/Unlock` off the RenderThread; never dereference raw `AActor*` on worker threads; use `FEvent` instead of `YieldThread()` busy-wait loops.
   - Always preload `IImageWrapperModule` on GameThread (`StartupModule`) and use `GetModuleChecked` on worker threads.
   - Temporary visualization actors spawned in editor worlds (`VCCSim_PointCloud`, sky capture helpers, etc.) must carry `RF_Transient` so saving a level never pollutes `.umap`.
5. **Coordinate & Camera Conventions**:
   - UE world frame: left-handed cm (`+X` forward, `+Y` right, `+Z` up).
   - Exported RH world (`lighting.json`, `sky.exr`): swap `X <-> Y` (`+X` east/right, `+Y` north/forward, `+Z` up).
   - UE `FOVAngle` is horizontal FOV with square pixels: `fx = fy = Width / (2 * tan(FOV_h / 2))`.
   - SceneCapture `SCS_FinalColorLDR` stores inverted alpha (opaque = 0, sky = 255); always force `Pixel.A = 255` when saving opaque RGB PNGs.
