/*
* Copyright (C) 2025 Visual Computing Research Center, Shenzhen University
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Affero General Public License as published
 * by the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Affero General Public License for more details.
 *
 * You should have received a copy of the GNU Affero General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
*/

#include "Simulation/Recorder.h"
#include "Simulation/ActorRegistry.h"
#include "Engine/TextureRenderTarget2D.h"
#include "RenderGraphBuilder.h"
#include "PixelShaderUtils.h"
#include "RenderGraphUtils.h"
#include "SceneRenderBuilderInterface.h"
#include "SceneRendering.h"
#include "LegacyScreenPercentageDriver.h"
#include "Sensors/LidarSensor.h"
#include "Sensors/DepthCamera.h"

DEFINE_LOG_CATEGORY_STATIC(LogRecorder, Log, All);

class FDepthPS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FDepthPS);
    SHADER_USE_PARAMETER_STRUCT(FDepthPS, FGlobalShader);

    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER_STRUCT_REF(FViewUniformShaderParameters, View)
        SHADER_PARAMETER_RDG_TEXTURE(Texture2D, InputTexture)
        SHADER_PARAMETER_SAMPLER(SamplerState, InputSampler)
        RENDER_TARGET_BINDING_SLOTS()
    END_SHADER_PARAMETER_STRUCT()
};

IMPLEMENT_GLOBAL_SHADER(FDepthPS, "/VCCSim/DepthCapture.usf", "MainPS", SF_Pixel);

class FRGBPS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FRGBPS);
    SHADER_USE_PARAMETER_STRUCT(FRGBPS, FGlobalShader);

    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER_STRUCT_REF(FViewUniformShaderParameters, View)
        SHADER_PARAMETER_RDG_TEXTURE(Texture2D, InputTexture)
        SHADER_PARAMETER_SAMPLER(SamplerState, InputSampler)
        RENDER_TARGET_BINDING_SLOTS()
    END_SHADER_PARAMETER_STRUCT()
};

IMPLEMENT_GLOBAL_SHADER(FRGBPS, "/VCCSim/RGBCapture.usf", "MainPS", SF_Pixel);

class FNormalPS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FNormalPS);
    SHADER_USE_PARAMETER_STRUCT(FNormalPS, FGlobalShader);

    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER_STRUCT_REF(FViewUniformShaderParameters, View)
        SHADER_PARAMETER_RDG_TEXTURE(Texture2D, InputTexture)
        RENDER_TARGET_BINDING_SLOTS()
    END_SHADER_PARAMETER_STRUCT()
};

IMPLEMENT_GLOBAL_SHADER(FNormalPS, "/VCCSim/NormalCapture.usf", "MainPS", SF_Pixel);

class FSegmentationPS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FSegmentationPS);
    SHADER_USE_PARAMETER_STRUCT(FSegmentationPS, FGlobalShader);

    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER_RDG_TEXTURE_SRV(Texture2D<uint2>, CustomStencilTexture)
        RENDER_TARGET_BINDING_SLOTS()
    END_SHADER_PARAMETER_STRUCT()
};

IMPLEMENT_GLOBAL_SHADER(FSegmentationPS, "/VCCSim/SegmentationCapture.usf", "MainPS", SF_Pixel);

class FBaseColorPS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FBaseColorPS);
    SHADER_USE_PARAMETER_STRUCT(FBaseColorPS, FGlobalShader);

    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER_STRUCT_REF(FViewUniformShaderParameters, View)
        SHADER_PARAMETER_RDG_TEXTURE(Texture2D, InputTexture)
        RENDER_TARGET_BINDING_SLOTS()
    END_SHADER_PARAMETER_STRUCT()
};

IMPLEMENT_GLOBAL_SHADER(FBaseColorPS, "/VCCSim/BaseColorCapture.usf", "MainPS", SF_Pixel);

class FMaterialPropertiesPS : public FGlobalShader
{
public:
    DECLARE_GLOBAL_SHADER(FMaterialPropertiesPS);
    SHADER_USE_PARAMETER_STRUCT(FMaterialPropertiesPS, FGlobalShader);

    BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
        SHADER_PARAMETER_STRUCT_REF(FViewUniformShaderParameters, View)
        SHADER_PARAMETER_RDG_TEXTURE(Texture2D, InputTexture)
        SHADER_PARAMETER_RDG_TEXTURE(Texture2D, InputTextureC)
        RENDER_TARGET_BINDING_SLOTS()
    END_SHADER_PARAMETER_STRUCT()
};

IMPLEMENT_GLOBAL_SHADER(FMaterialPropertiesPS, "/VCCSim/MaterialPropertiesCapture.usf", "MainPS", SF_Pixel);

BEGIN_SHADER_PARAMETER_STRUCT(FEnqueueCopyTexturePass, )
    RDG_TEXTURE_ACCESS(Texture, ERHIAccess::CopySrc)
END_SHADER_PARAMETER_STRUCT()

ARecorder::ARecorder()
{
    PrimaryActorTick.bCanEverTick = false;
    PoseFileLock = MakeShared<FCriticalSection>();

    FDateTime Now = FDateTime::Now();
    FString Timestamp = FString::Printf(TEXT("%04d%02d%02d_%02d%02d%02d"),
        Now.GetYear(), Now.GetMonth(), Now.GetDay(),
        Now.GetHour(), Now.GetMinute(), Now.GetSecond());

    RecordingPath = FPaths::Combine(FPaths::ProjectSavedDir(), TEXT("RuntimeLogs"), Timestamp);
}

ARecorder::~ARecorder()
{
    StopRecording();
    ShutdownReadbackWorker();
    ShutdownAsyncWriter();
}

void ARecorder::EndPlay(const EEndPlayReason::Type EndPlayReason)
{
    StopRecording();
    ShutdownReadbackWorker();
    ShutdownAsyncWriter();
    for (auto& Pair : TempRenderTargets)
    {
        if (Pair.Value)
        {
            Pair.Value->ReleaseResource();
        }
    }
    TempRenderTargets.Empty();
    Super::EndPlay(EndPlayReason);
}

void ARecorder::StartRecording()
{
    if (bIsRecording)
    {
        UE_LOG(LogRecorder, Warning, TEXT("Recording already active"));
        return;
    }

    if (!GetWorld())
    {
        UE_LOG(LogRecorder, Error, TEXT("Cannot start recording - no valid world"));
        return;
    }

    InitializeAsyncWriter();
    InitializeReadbackWorker();

    SetupSensorProperties();
    GroupCamerasByPose();

    GetWorld()->GetTimerManager().SetTimer(
        RecordingTimerHandle,
        [this]()
        {
            TickRecording();
        },
        RecorderInterval,
        true
    );

    bIsRecording = true;
    RecordState = true;
}

void ARecorder::StopRecording()
{
    if (!bIsRecording)
    {
        return;
    }

    if (GetWorld() && RecordingTimerHandle.IsValid())
    {
        GetWorld()->GetTimerManager().ClearTimer(RecordingTimerHandle);
        RecordingTimerHandle.Invalidate();
    }

    ShutdownReadbackWorker();
    ShutdownAsyncWriter();

    bIsRecording = false;
    RecordState = false;
    LastSensorCaptureTimes.Empty();
    ActorRegistry.UnregisterAllActors();

    UE_LOG(LogRecorder, Log, TEXT("Recording stopped"));
}

void ARecorder::ToggleRecording()
{
    if (bIsRecording)
    {
        StopRecording();
    }
    else
    {
        StartRecording();
    }
}

void ARecorder::TickRecording()
{
    if (!bIsRecording)
    {
        UE_LOG(LogRecorder, Warning, TEXT("TickRecording: Recording not active"));
        return;
    }

    SensorRegistry.CleanupInvalidEntries();
    CollectData();
}

void ARecorder::CreateActorDirectories(const FString& ActorName, TSet<ESensorType>&& SensorTypes)
{
    IPlatformFile& PlatformFile = FPlatformFileManager::Get().GetPlatformFile();

    FString ActorDir = FPaths::Combine(RecordingPath, ActorName);
    if (PlatformFile.CreateDirectoryTree(*ActorDir))
    {
        UE_LOG(LogRecorder, Log, TEXT("Created actor directory: %s"), *ActorDir);
    }

    for (const ESensorType SensorType : SensorTypes)
    {
        FString SensorDir;
        switch (SensorType)
        {
            case ESensorType::RGBCamera:
                SensorDir = FPaths::Combine(ActorDir, TEXT("RGB"));
                PlatformFile.CreateDirectoryTree(*SensorDir);
                break;
            case ESensorType::DepthCamera:
                SensorDir = FPaths::Combine(ActorDir, TEXT("Depth"));
                PlatformFile.CreateDirectoryTree(*SensorDir);
                break;
            case ESensorType::NormalCamera:
                SensorDir = FPaths::Combine(ActorDir, TEXT("Normal"));
                break;
            case ESensorType::BaseColorCamera:
                SensorDir = FPaths::Combine(ActorDir, TEXT("BaseColor"));
                PlatformFile.CreateDirectoryTree(*SensorDir);
                break;
            case ESensorType::MaterialPropertiesCamera:
                SensorDir = FPaths::Combine(ActorDir, TEXT("MaterialProperties"));
                PlatformFile.CreateDirectoryTree(*SensorDir);
                break;
            case ESensorType::SegmentationCamera:
                SensorDir = FPaths::Combine(ActorDir, TEXT("Segmentation"));
                break;
            case ESensorType::Lidar:
                SensorDir = FPaths::Combine(ActorDir, TEXT("Lidar"));
                break;
            default:
                UE_LOG(LogRecorder, Warning, TEXT("Unknown sensor type for directory creation"));
                continue;
        }
        PlatformFile.CreateDirectoryTree(*SensorDir);
    }
}

void ARecorder::CollectData()
{
    double CurrentTime = FPlatformTime::Seconds();

    CheckRPCTimeouts(CurrentTime);

    // Step 1: Determine which cameras need capture this frame

    for (FCameraViewGroup& ViewGroup : CameraViewGroups)
    {
        for (auto& SensorAndState : ViewGroup.Cameras)
        {
            SensorAndState.Value = ShouldCaptureSensor(SensorAndState.Key, CurrentTime);
        }
    }

    // Step 2: Render current frame and setup readbacks
    RenderViewGroupsRDG(CurrentTime);

    // Step 3: Process LiDAR sensors (no GPU dependency)
    for (const auto& SensorEntry : SensorRegistry.GetAllSensors())
    {
        USensorBaseComponent* Sensor = SensorEntry.GetSensorComponent();
        if (Sensor && Sensor->IsA<ULidarComponent>() && ShouldCaptureSensor(Sensor, CurrentTime))
        {
            SampleLiDARData(Sensor);
        }
    }

    // Step 4: Record actor poses
    RecordActorPoses(std::move(CurrentTime));
}

void ARecorder::RenderViewGroupsRDG(const double& CaptureTime)
{
    if (!GetWorld() || CameraViewGroups.Num() == 0)
    {
        return;
    }

    UWorld* World = GetWorld();
    if (!World || !World->Scene)
    {
        return;
    }

    FSceneInterface* Scene = World->Scene;

    struct FCameraRenderEntry
    {
        TWeakObjectPtr<UCameraBaseComponent> Camera;
        FTextureRenderTargetResource* RTResource = nullptr;
        ESensorType SensorType = ESensorType::RGBCamera;
        int32 SensorIndex = 0;
        FIntPoint Resolution = FIntPoint::ZeroValue;
        float MinRange = 0.0f;
        float MaxRange = 10000.0f;
        TWeakObjectPtr<AActor> OwnerActor;
        FString OwnerActorName;
    };

    struct FCameraGroupData
    {
        TArray<FCameraRenderEntry> Cameras;
        FVector ViewOrigin;
        FMatrix ViewRotationMatrix;
        FMatrix ProjectionMatrix;
        FIntPoint Resolution;
        AActor* OwnerActor;
    };

    TArray<FCameraGroupData> GroupDataArray;

    for (const auto& CameraViewGroup : CameraViewGroups)
    {
        FCameraGroupData GroupData;
        GroupData.OwnerActor = CameraViewGroup.OwnerActor;
        UCameraBaseComponent* RepresentativeCamera = nullptr;

        for (const auto& CamPair : CameraViewGroup.Cameras)
        {
            UCameraBaseComponent* Cam = CamPair.Key;
            if (!CamPair.Value || !IsValid(Cam))
            {
                continue;
            }
            UTextureRenderTarget2D* CamRT = Cam->GetRenderTarget();
            FTextureRenderTargetResource* RTRes = CamRT ? CamRT->GameThread_GetRenderTargetResource() : nullptr;
            if (!RTRes)
            {
                continue;
            }

            if (!RepresentativeCamera)
            {
                RepresentativeCamera = Cam;
            }

            FCameraRenderEntry Entry;
            Entry.Camera = Cam;
            Entry.RTResource = RTRes;
            Entry.SensorType = Cam->GetSensorType();
            Entry.SensorIndex = Cam->GetSensorIndex();
            Entry.Resolution = Cam->GetResolution();
            if (const UDepthCameraComponent* DepthCam = Cast<UDepthCameraComponent>(Cam))
            {
                Entry.MinRange = DepthCam->MinRange;
                Entry.MaxRange = DepthCam->MaxRange;
            }
            Entry.OwnerActor = Cam->GetOwner();
            Entry.OwnerActorName = Cam->GetOwner() ? Cam->GetOwner()->GetName() : TEXT("UnknownActor");
            GroupData.Cameras.Add(MoveTemp(Entry));
        }

        if (GroupData.Cameras.Num() == 0 || !RepresentativeCamera)
        {
            continue;
        }

        GroupData.ViewOrigin = RepresentativeCamera->GetComponentLocation();
        GroupData.ViewRotationMatrix = FInverseRotationMatrix(
            RepresentativeCamera->GetComponentRotation()) *
                FMatrix(
                FPlane(0, 0, 1, 0),
                FPlane(1, 0, 0, 0),
                FPlane(0, 1, 0, 0),
                FPlane(0, 0, 0, 1));

        const float FOVRad = FMath::DegreesToRadians(RepresentativeCamera->FOV);
        const float HalfFOV = FOVRad * 0.5f;
        GroupData.Resolution = RepresentativeCamera->GetResolution();
        if (GroupData.Resolution.X <= 0 || GroupData.Resolution.Y <= 0)
        {
            continue;
        }
        const float AspectRatio = static_cast<float>(GroupData.Resolution.X) / GroupData.Resolution.Y;

        GroupData.ProjectionMatrix = FReversedZPerspectiveMatrix(
            HalfFOV,
            AspectRatio,
            1.0f,
            GNearClippingPlane);

        GroupDataArray.Add(MoveTemp(GroupData));
    }

    if (GroupDataArray.Num() == 0)
    {
        return;
    }

    TUniquePtr<ISceneRenderBuilder> SceneRenderBuilder = ISceneRenderBuilder::Create(Scene);
    const ERHIFeatureLevel::Type FeatureLevel = Scene->GetFeatureLevel();
    TArray<TUniquePtr<FSceneViewFamilyContext>> ViewFamilies;
    ViewFamilies.Reserve(GroupDataArray.Num());
    TWeakObjectPtr<ARecorder> WeakThis(this);

    for (const FCameraGroupData& GroupData : GroupDataArray)
    {
        TObjectPtr<UTextureRenderTarget2D>& CachedRT = TempRenderTargets.FindOrAdd(GroupData.Resolution);
        if (!IsValid(CachedRT))
        {
            CachedRT = NewObject<UTextureRenderTarget2D>(this);
            CachedRT->InitAutoFormat(GroupData.Resolution.X, GroupData.Resolution.Y);
            CachedRT->UpdateResourceImmediate(true);
        }
        FTextureRenderTargetResource* TempRTResource = CachedRT->GameThread_GetRenderTargetResource();
        if (!TempRTResource)
        {
            continue;
        }

        TUniquePtr<FSceneViewFamilyContext> ViewFamily = MakeUnique<FSceneViewFamilyContext>(
            FSceneViewFamily::ConstructionValues(
                TempRTResource,
                Scene,
                FEngineShowFlags(ESFIM_Game))
            .SetTime(FGameTime::GetTimeSinceAppStart())
            .SetRealtimeUpdate(true));

        ViewFamily->EngineShowFlags.ScreenPercentage = false;
        ViewFamily->EngineShowFlags.SetRendering(true);
        ViewFamily->EngineShowFlags.SetPostProcessing(true);
        ViewFamily->SetScreenPercentageInterface(new FLegacyScreenPercentageDriver(
            *ViewFamily, 1.0f));

        FSceneViewInitOptions ViewInitOptions;
        ViewInitOptions.ViewFamily = ViewFamily.Get();
        ViewInitOptions.SetViewRectangle(FIntRect(0, 0, GroupData.Resolution.X, GroupData.Resolution.Y));
        ViewInitOptions.ViewOrigin = GroupData.ViewOrigin;
        ViewInitOptions.ViewRotationMatrix = GroupData.ViewRotationMatrix;
        ViewInitOptions.ProjectionMatrix = GroupData.ProjectionMatrix;
        ViewInitOptions.BackgroundColor = FLinearColor::Black;
        ViewInitOptions.OverrideFarClippingPlaneDistance = -1.0f;

        FSceneView* View = new FSceneView(ViewInitOptions);
        if (GroupData.OwnerActor)
        {
            for (UActorComponent* Component : GroupData.OwnerActor->GetComponents())
            {
                if (UPrimitiveComponent* PrimComp = Cast<UPrimitiveComponent>(Component))
                {
                    View->HiddenPrimitives.Add(PrimComp->GetPrimitiveSceneId());
                }
            }
        }
        ViewFamily->Views.Add(View);

        FSceneRenderer* SceneRenderer = SceneRenderBuilder->CreateSceneRenderer(ViewFamily.Get());
        ViewFamilies.Add(MoveTemp(ViewFamily));

        SceneRenderBuilder->AddRenderer(SceneRenderer, TEXT("VCCSimMultiSensorCapture"),
            [WeakThis, GroupData, FeatureLevel, CaptureTime](FRDGBuilder& GraphBuilder, const FSceneRenderFunctionInputs& Inputs)
            {
                if (!Inputs.Renderer)
                {
                    return false;
                }

                Inputs.Renderer->Render(GraphBuilder, Inputs.SceneUpdateInputs);

                const FSceneTextures& SceneTextures = Inputs.Renderer->GetActiveSceneTextures();

                for (const FCameraRenderEntry& CamEntry : GroupData.Cameras)
                {
                    FTextureRenderTargetResource* RTResource = CamEntry.RTResource;
                    if (!RTResource || !RTResource->GetRenderTargetTexture())
                    {
                        continue;
                    }

                    ESensorType SensorType = CamEntry.SensorType;
                    FString TextureName = FString::Printf(TEXT("CameraRT_%d"), CamEntry.SensorIndex);
                    FRDGTextureRef OutputTexture = GraphBuilder.RegisterExternalTexture(
                        CreateRenderTarget(RTResource->GetRenderTargetTexture(), *TextureName));

                    const FIntPoint Extent = OutputTexture->Desc.Extent;
                    const FIntRect ViewRect(0, 0, Extent.X, Extent.Y);

                    bool bValidSensorType = false;

                    if (SensorType == ESensorType::DepthCamera)
                    {
                        auto* PassParameters = GraphBuilder.AllocParameters<FDepthPS::FParameters>();
                        PassParameters->View = Inputs.Renderer->Views[0].ViewUniformBuffer;
                        PassParameters->InputTexture = SceneTextures.Depth.Resolve;
                        PassParameters->InputSampler = TStaticSamplerState<SF_Point, AM_Clamp, AM_Clamp, AM_Clamp>::GetRHI();
                        PassParameters->RenderTargets[0] = FRenderTargetBinding(OutputTexture, ERenderTargetLoadAction::EClear);

                        TShaderMapRef<FDepthPS> PixelShader(GetGlobalShaderMap(FeatureLevel));
                        FPixelShaderUtils::AddFullscreenPass(GraphBuilder, GetGlobalShaderMap(FeatureLevel),
                            RDG_EVENT_NAME("VCCSimDepthCapture"), PixelShader, PassParameters, ViewRect);
                        bValidSensorType = true;
                    }
                    else if (SensorType == ESensorType::RGBCamera)
                    {
                        auto* PassParameters = GraphBuilder.AllocParameters<FRGBPS::FParameters>();
                        PassParameters->View = Inputs.Renderer->Views[0].ViewUniformBuffer;
                        PassParameters->InputTexture = SceneTextures.Color.Resolve;
                        PassParameters->InputSampler = TStaticSamplerState<SF_Bilinear, AM_Clamp, AM_Clamp, AM_Clamp>::GetRHI();
                        PassParameters->RenderTargets[0] = FRenderTargetBinding(OutputTexture, ERenderTargetLoadAction::EClear);

                        TShaderMapRef<FRGBPS> PixelShader(GetGlobalShaderMap(FeatureLevel));
                        FPixelShaderUtils::AddFullscreenPass(GraphBuilder, GetGlobalShaderMap(FeatureLevel),
                            RDG_EVENT_NAME("VCCSimRGBCapture"), PixelShader, PassParameters, ViewRect);
                        bValidSensorType = true;
                    }
                    else if (SensorType == ESensorType::NormalCamera)
                    {
                        auto* PassParameters = GraphBuilder.AllocParameters<FNormalPS::FParameters>();
                        PassParameters->View = Inputs.Renderer->Views[0].ViewUniformBuffer;
                        PassParameters->InputTexture = SceneTextures.GBufferA;
                        PassParameters->RenderTargets[0] = FRenderTargetBinding(OutputTexture, ERenderTargetLoadAction::EClear);

                        TShaderMapRef<FNormalPS> PixelShader(GetGlobalShaderMap(FeatureLevel));
                        FPixelShaderUtils::AddFullscreenPass(GraphBuilder, GetGlobalShaderMap(FeatureLevel),
                            RDG_EVENT_NAME("VCCSimNormalCapture"), PixelShader, PassParameters, ViewRect);
                        bValidSensorType = true;
                    }
                    else if (SensorType == ESensorType::BaseColorCamera)
                    {
                        auto* PassParameters = GraphBuilder.AllocParameters<FBaseColorPS::FParameters>();
                        PassParameters->View = Inputs.Renderer->Views[0].ViewUniformBuffer;
                        PassParameters->InputTexture = SceneTextures.GBufferC;
                        PassParameters->RenderTargets[0] = FRenderTargetBinding(OutputTexture, ERenderTargetLoadAction::EClear);

                        TShaderMapRef<FBaseColorPS> PixelShader(GetGlobalShaderMap(FeatureLevel));
                        FPixelShaderUtils::AddFullscreenPass(GraphBuilder, GetGlobalShaderMap(FeatureLevel),
                            RDG_EVENT_NAME("VCCSimBaseColorCapture"), PixelShader, PassParameters, ViewRect);
                        bValidSensorType = true;
                    }
                    else if (SensorType == ESensorType::MaterialPropertiesCamera)
                    {
                        auto* PassParameters = GraphBuilder.AllocParameters<FMaterialPropertiesPS::FParameters>();
                        PassParameters->View = Inputs.Renderer->Views[0].ViewUniformBuffer;
                        PassParameters->InputTexture = SceneTextures.GBufferB;
                        PassParameters->InputTextureC = SceneTextures.GBufferC;
                        PassParameters->RenderTargets[0] = FRenderTargetBinding(OutputTexture, ERenderTargetLoadAction::EClear);

                        TShaderMapRef<FMaterialPropertiesPS> PixelShader(GetGlobalShaderMap(FeatureLevel));
                        FPixelShaderUtils::AddFullscreenPass(GraphBuilder, GetGlobalShaderMap(FeatureLevel),
                            RDG_EVENT_NAME("VCCSimMaterialPropertiesCapture"), PixelShader, PassParameters, ViewRect);
                        bValidSensorType = true;
                    }
                    else if (SensorType == ESensorType::SegmentationCamera)
                    {
                        const FRDGTextureSRVRef CustomStencilTexture = SceneTextures.CustomDepth.Stencil;

                        if (CustomStencilTexture)
                        {
                            auto* PassParameters = GraphBuilder.AllocParameters<FSegmentationPS::FParameters>();
                            PassParameters->CustomStencilTexture = CustomStencilTexture;
                            PassParameters->RenderTargets[0] = FRenderTargetBinding(OutputTexture, ERenderTargetLoadAction::EClear);

                            TShaderMapRef<FSegmentationPS> PixelShader(GetGlobalShaderMap(FeatureLevel));
                            FPixelShaderUtils::AddFullscreenPass(GraphBuilder, GetGlobalShaderMap(FeatureLevel),
                                RDG_EVENT_NAME("VCCSimSegmentationCapture"), PixelShader, PassParameters, ViewRect);
                        }
                        else
                        {
                            AddClearRenderTargetPass(GraphBuilder, OutputTexture, FLinearColor::Black);
                        }

                        bValidSensorType = true;
                    }
                    else
                    {
                        UE_LOG(LogRecorder, Error, TEXT("Unsupported sensor type for camera %d"), CamEntry.SensorIndex);
                    }

                    if (bValidSensorType)
                    {
                        TSharedPtr<FRHIGPUTextureReadback> Readback = MakeShared<FRHIGPUTextureReadback>(
                            *FString::Printf(TEXT("CameraReadback_%d"), CamEntry.SensorIndex));

                        FEnqueueCopyTexturePass* PassParameters = GraphBuilder.AllocParameters<FEnqueueCopyTexturePass>();
                        PassParameters->Texture = OutputTexture;

                        GraphBuilder.AddPass(
                            RDG_EVENT_NAME("EnqueueCopyAndEnqueue(%s)", OutputTexture->Name),
                            PassParameters,
                            ERDGPassFlags::Readback,
                            [WeakThis, Readback, OutputTexture, CaptureTime, CamEntry](FRDGAsyncTask, FRHICommandList& RHICmdList)
                            {
                                Readback->EnqueueCopy(RHICmdList, OutputTexture->GetRHI(), FResolveRect());

                                if (ARecorder* Self = WeakThis.Get())
                                {
                                    FPendingReadback PendingData;
                                    PendingData.Readback = Readback;
                                    PendingData.CaptureTimestamp = CaptureTime;
                                    PendingData.Camera = CamEntry.Camera;
                                    PendingData.SensorType = CamEntry.SensorType;
                                    PendingData.SensorIndex = CamEntry.SensorIndex;
                                    PendingData.Resolution = CamEntry.Resolution;
                                    PendingData.MinRange = CamEntry.MinRange;
                                    PendingData.MaxRange = CamEntry.MaxRange;
                                    PendingData.OwnerActor = CamEntry.OwnerActor;
                                    PendingData.OwnerActorName = CamEntry.OwnerActorName;
                                    PendingData.Attempts = 0;

                                    Self->PendingReadbacks.Enqueue(MoveTemp(PendingData));
                                    if (Self->ReadbackWakeEvent)
                                    {
                                        Self->ReadbackWakeEvent->Trigger();
                                    }
                                }
                            });
                    }
                }

                return true;
            });
    }

    SceneRenderBuilder->Execute();
}

void ARecorder::ProcessPendingReadback(const FPendingReadback& PendingData)
{
    if (!PendingData.Readback.IsValid() || bReadbackWorkerShouldStop.load())
    {
        return;
    }

    TWeakObjectPtr<ARecorder> WeakThis(this);
    FPendingReadback DataCopy = PendingData;

    // RHI readback IsReady/Lock/Unlock must execute on the RenderThread (never on a worker thread).
    ENQUEUE_RENDER_COMMAND(VCCSimRecorderReadbackLock)(
        [WeakThis, DataCopy = MoveTemp(DataCopy)](FRHICommandListImmediate& RHICmdList) mutable
        {
            ARecorder* Self = WeakThis.Get();
            if (!Self || Self->bReadbackWorkerShouldStop.load())
            {
                return;
            }

            if (!DataCopy.Readback->IsReady())
            {
                if (++DataCopy.Attempts <= 250)
                {
                    Self->PendingReadbacks.Enqueue(MoveTemp(DataCopy));
                }
                else
                {
                    UE_LOG(LogRecorder, Error, TEXT("Readback timeout for sensor %d"), DataCopy.SensorIndex);
                }
                return;
            }

            int32 RowPitchInPixels = 0;
            const void* PixelData = DataCopy.Readback->Lock(RowPitchInPixels);
            if (!PixelData)
            {
                UE_LOG(LogRecorder, Error, TEXT("Failed to lock readback for sensor %d"), DataCopy.SensorIndex);
                return;
            }

            const FIntPoint Resolution = DataCopy.Resolution;
            const int32 NumPixels = Resolution.X * Resolution.Y;
            const bool bHasPadding = (RowPitchInPixels != Resolution.X);

            FSensorDataPacket Packet;
            Packet.Type = DataCopy.SensorType;
            Packet.SensorIndex = DataCopy.SensorIndex;
            Packet.OwnerActor = DataCopy.OwnerActor.Get();
            Packet.OwnerActorName = DataCopy.OwnerActorName;
            Packet.bValid = (Resolution.X > 0 && Resolution.Y > 0);

            if (Packet.bValid)
            {
                switch (Packet.Type)
                {
                case ESensorType::NormalCamera:
                    {
                        auto NormalData = MakeShared<FNormalCameraData>();
                        NormalData->Timestamp = DataCopy.CaptureTimestamp;
                        NormalData->Width = Resolution.X;
                        NormalData->Height = Resolution.Y;
                        NormalData->SensorIndex = Packet.SensorIndex;
                        NormalData->Data.SetNumUninitialized(NumPixels);
                        const FFloat16Color* SourceColors = static_cast<const FFloat16Color*>(PixelData);

                        if (bHasPadding)
                        {
                            for (int32 Row = 0; Row < Resolution.Y; ++Row)
                            {
                                FMemory::Memcpy(NormalData->Data.GetData() + Row * Resolution.X,
                                    SourceColors + Row * RowPitchInPixels, Resolution.X * sizeof(FFloat16Color));
                            }
                        }
                        else
                        {
                            FMemory::Memcpy(NormalData->Data.GetData(), SourceColors, NumPixels * sizeof(FFloat16Color));
                        }
                        Packet.Data = NormalData;
                        break;
                    }
                case ESensorType::SegmentationCamera:
                    {
                        auto SegData = MakeShared<FSegmentationCameraData>();
                        SegData->Timestamp = DataCopy.CaptureTimestamp;
                        SegData->Width = Resolution.X;
                        SegData->Height = Resolution.Y;
                        SegData->SensorIndex = Packet.SensorIndex;
                        SegData->Data.SetNumUninitialized(NumPixels);
                        const FColor* SourceColors = static_cast<const FColor*>(PixelData);

                        if (bHasPadding)
                        {
                            for (int32 Row = 0; Row < Resolution.Y; ++Row)
                            {
                                FMemory::Memcpy(SegData->Data.GetData() + Row * Resolution.X,
                                    SourceColors + Row * RowPitchInPixels, Resolution.X * sizeof(FColor));
                            }
                        }
                        else
                        {
                            FMemory::Memcpy(SegData->Data.GetData(), SourceColors, NumPixels * sizeof(FColor));
                        }
                        Packet.Data = SegData;
                        break;
                    }
                case ESensorType::MaterialPropertiesCamera:
                    {
                        auto MPData = MakeShared<FMaterialPropertiesCameraData>();
                        MPData->Timestamp = DataCopy.CaptureTimestamp;
                        MPData->Width = Resolution.X;
                        MPData->Height = Resolution.Y;
                        MPData->SensorIndex = Packet.SensorIndex;
                        MPData->Data.SetNumUninitialized(NumPixels);
                        const FColor* SourceColors = static_cast<const FColor*>(PixelData);

                        if (bHasPadding)
                        {
                            for (int32 Row = 0; Row < Resolution.Y; ++Row)
                            {
                                FMemory::Memcpy(MPData->Data.GetData() + Row * Resolution.X,
                                    SourceColors + Row * RowPitchInPixels, Resolution.X * sizeof(FColor));
                            }
                        }
                        else
                        {
                            FMemory::Memcpy(MPData->Data.GetData(), SourceColors, NumPixels * sizeof(FColor));
                        }
                        Packet.Data = MPData;
                        break;
                    }
                case ESensorType::BaseColorCamera:
                    {
                        auto BCData = MakeShared<FBaseColorCameraData>();
                        BCData->Timestamp = DataCopy.CaptureTimestamp;
                        BCData->Width = Resolution.X;
                        BCData->Height = Resolution.Y;
                        BCData->SensorIndex = Packet.SensorIndex;
                        BCData->Data.SetNumUninitialized(NumPixels);
                        const FColor* SourceColors = static_cast<const FColor*>(PixelData);

                        if (bHasPadding)
                        {
                            for (int32 Row = 0; Row < Resolution.Y; ++Row)
                            {
                                FMemory::Memcpy(BCData->Data.GetData() + Row * Resolution.X,
                                    SourceColors + Row * RowPitchInPixels, Resolution.X * sizeof(FColor));
                            }
                        }
                        else
                        {
                            FMemory::Memcpy(BCData->Data.GetData(), SourceColors, NumPixels * sizeof(FColor));
                        }
                        Packet.Data = BCData;
                        break;
                    }
                case ESensorType::RGBCamera:
                    {
                        auto RGBData = MakeShared<FRGBCameraData>();
                        RGBData->Timestamp = DataCopy.CaptureTimestamp;
                        RGBData->Width = Resolution.X;
                        RGBData->Height = Resolution.Y;
                        RGBData->SensorIndex = Packet.SensorIndex;
                        RGBData->RGBData.SetNumUninitialized(NumPixels);
                        const FColor* SourceColors = static_cast<const FColor*>(PixelData);

                        if (bHasPadding)
                        {
                            for (int32 Row = 0; Row < Resolution.Y; ++Row)
                            {
                                FMemory::Memcpy(RGBData->RGBData.GetData() + Row * Resolution.X,
                                    SourceColors + Row * RowPitchInPixels, Resolution.X * sizeof(FColor));
                            }
                        }
                        else
                        {
                            FMemory::Memcpy(RGBData->RGBData.GetData(), SourceColors, NumPixels * sizeof(FColor));
                        }
                        Packet.Data = RGBData;
                        break;
                    }
                case ESensorType::DepthCamera:
                    {
                        auto DepthData = MakeShared<FDepthCameraData>();
                        DepthData->Timestamp = DataCopy.CaptureTimestamp;
                        DepthData->Width = Resolution.X;
                        DepthData->Height = Resolution.Y;
                        DepthData->SensorIndex = Packet.SensorIndex;
                        DepthData->MinRange = DataCopy.MinRange;
                        DepthData->MaxRange = DataCopy.MaxRange;
                        DepthData->DepthData.SetNumUninitialized(NumPixels);
                        const float* SourceDepth = static_cast<const float*>(PixelData);

                        if (bHasPadding)
                        {
                            for (int32 Row = 0; Row < Resolution.Y; ++Row)
                            {
                                FMemory::Memcpy(DepthData->DepthData.GetData() + Row * Resolution.X,
                                    SourceDepth + Row * RowPitchInPixels, Resolution.X * sizeof(float));
                            }
                        }
                        else
                        {
                            FMemory::Memcpy(DepthData->DepthData.GetData(), SourceDepth, NumPixels * sizeof(float));
                        }
                        Packet.Data = DepthData;
                        break;
                    }
                default:
                    Packet.bValid = false;
                    break;
                }
            }

            DataCopy.Readback->Unlock();

            if (Packet.bValid)
            {
                TWeakObjectPtr<UCameraBaseComponent> WeakCam = DataCopy.Camera;
                AsyncTask(ENamedThreads::AnyBackgroundThreadNormalTask,
                    [WeakThis, WeakCam, Packet = MoveTemp(Packet)]() mutable
                    {
                        ARecorder* Recorder = WeakThis.Get();
                        if (!Recorder || Recorder->bReadbackWorkerShouldStop.load())
                        {
                            return;
                        }

                        if (UCameraBaseComponent* Cam = WeakCam.Get())
                        {
                            bool bHasRPCCallback = false;
                            {
                                FScopeLock Lock(&Recorder->RPCRequestLock);
                                bHasRPCCallback = Recorder->PendingRPCCallbacks.Contains(Cam);
                            }
                            if (bHasRPCCallback)
                            {
                                Recorder->TriggerRPCCallbacks(Cam, Packet);
                            }
                        }

                        if (Recorder->bIsRecording && Recorder->FileWriter.IsValid())
                        {
                            Recorder->FileWriter->WriteData(MoveTemp(Packet));
                        }
                    });
            }
        });
}

void ARecorder::SampleLiDARData(USensorBaseComponent* Sensor)
{
    ULidarComponent* Lidar = Cast<ULidarComponent>(Sensor);
    if (!Lidar)
    {
        UE_LOG(LogRecorder, Error, TEXT("Failed to cast sensor to ULidarComponent"));
        return;
    }

    const double CaptureTimestamp = LastSensorCaptureTimes.Contains(Sensor) ? LastSensorCaptureTimes[Sensor] : FPlatformTime::Seconds();
    const int32 SensorIndex = Lidar->GetSensorIndex();
    AActor* OwnerActor = Lidar->GetOwner();
    const FString OwnerActorName = OwnerActor ? OwnerActor->GetName() : TEXT("UnknownActor");
    TWeakObjectPtr<ARecorder> WeakThis(this);
    TWeakObjectPtr<ULidarComponent> WeakLidar(Lidar);

    Async(EAsyncExecution::ThreadPool,
        [WeakThis, WeakLidar, CaptureTimestamp, SensorIndex, OwnerActor, OwnerActorName]()
        {
            ULidarComponent* ValidLidar = WeakLidar.Get();
            ARecorder* Self = WeakThis.Get();
            if (!ValidLidar || !Self)
            {
                return;
            }

            TArray<FVector3f> PointCloudData = ValidLidar->GetPointCloudData();

            FSensorDataPacket Packet;
            Packet.Type = ESensorType::Lidar;
            Packet.SensorIndex = SensorIndex;
            Packet.OwnerActor = OwnerActor;
            Packet.OwnerActorName = OwnerActorName;
            Packet.bValid = true;

            auto LidarData = MakeShared<FLiDARData>();
            LidarData->Timestamp = CaptureTimestamp;
            LidarData->SensorIndex = Packet.SensorIndex;
            LidarData->Data = MoveTemp(PointCloudData);
            Packet.Data = LidarData;

            if (Self->bIsRecording && Self->FileWriter.IsValid())
            {
                Self->FileWriter->WriteData(MoveTemp(Packet));
            }
        });
}

bool ARecorder::ShouldCaptureSensor(USensorBaseComponent* Sensor, double CurrentTime)
{
    bool bConsumeForceRequest = false;
    {
        FScopeLock Lock(&RPCRequestLock);
        if (ForceCaptureThisFrame.Contains(Sensor))
        {
            ForceCaptureThisFrame.Remove(Sensor);
            bConsumeForceRequest = true;
            LastSensorCaptureTimes.Add(Sensor, CurrentTime);
        }
    }

    if (bConsumeForceRequest)
    {
        return true;
    }

    if (!RecordState)
    {
        return false;
    }

    double* IntervalPtr = SensorIntervals.Find(Sensor);
    double SensorInterval = IntervalPtr ? *IntervalPtr : Sensor->GetRecordInterval();
    if (!IntervalPtr)
    {
        SensorIntervals.Add(Sensor, SensorInterval);
    }

    if (SensorInterval < 0.0)
    {
        return false;
    }

    if (!LastSensorCaptureTimes.Contains(Sensor))
    {
        LastSensorCaptureTimes.Add(Sensor, CurrentTime);
        return true;
    }

    const double LastCaptureTime = LastSensorCaptureTimes[Sensor];
    const double TimeSinceLastCapture = CurrentTime - LastCaptureTime;

    if (TimeSinceLastCapture >= SensorInterval)
    {
        LastSensorCaptureTimes[Sensor] = CurrentTime;
        return true;
    }

    return false;
}

void ARecorder::SetupSensorProperties()
{
    for (const FSensorRegistryEntry& Entry : SensorRegistry.GetAllSensors())
    {
        if (Entry.IsValid())
        {
            if (USensorBaseComponent* Sensor = Entry.GetSensorComponent())
            {
                SensorIntervals.Add(Sensor, Sensor->GetRecordInterval());
            }
            else
            {
                UE_LOG(LogRecorder, Warning, TEXT("Invalid sensor component in registry entry"));
            }
        }
    }
}

void ARecorder::GroupCamerasByPose()
{
    CameraViewGroups.Empty();

    TArray<FSensorRegistryEntry> AllSensorEntries = SensorRegistry.GetAllSensors();
    TArray<UCameraBaseComponent*> AllCameras;

    for (const FSensorRegistryEntry& Entry : AllSensorEntries)
    {
        if (Entry.IsValid())
        {
            if (UCameraBaseComponent* Camera = Cast<UCameraBaseComponent>(Entry.GetSensorComponent()))
            {
                AllCameras.Add(Camera);
            }
        }
    }

    TArray<bool> Grouped;
    Grouped.SetNumZeroed(AllCameras.Num());

    int32 ViewIndex = 0;
    for (int32 i = 0; i < AllCameras.Num(); ++i)
    {
        if (Grouped[i])
            continue;

        UCameraBaseComponent* BaseCamera = AllCameras[i];
        FCameraViewGroup NewGroup;
        NewGroup.ViewIndex = ViewIndex++;
        NewGroup.OwnerActor = BaseCamera->GetOwner();
        NewGroup.Cameras.FindOrAdd(BaseCamera) = true;
        Grouped[i] = true;

        for (int32 j = i + 1; j < AllCameras.Num(); ++j)
        {
            if (Grouped[j])
                continue;

            UCameraBaseComponent* OtherCamera = AllCameras[j];
            if (ArePosesSimilar(BaseCamera, OtherCamera))
            {
                NewGroup.Cameras.FindOrAdd(OtherCamera) = true;
                Grouped[j] = true;
            }
        }

        CameraViewGroups.Add(NewGroup);

        UE_LOG(LogRecorder, Log, TEXT("View Group %d: %d"),
            NewGroup.ViewIndex, NewGroup.Cameras.Num());
    }
}

void ARecorder::EnsureOnDemandCaptureSetup()
{
    
    if (bIsRecording)
    {
        return;
    }
    UE_LOG(LogRecorder, Log, TEXT("ARecorder::EnsureOnDemandCaptureSetup()"));
    InitializeReadbackWorker();

    SensorRegistry.CleanupInvalidEntries();
    SetupSensorProperties();
    GroupCamerasByPose();
}

void ARecorder::ScheduleManualCaptureTick()
{
    UE_LOG(LogRecorder, Log, TEXT("ARecorder::ScheduleManualCaptureTick()"));
    bool bExpected = false;
    if (!bManualCaptureTickScheduled.compare_exchange_strong(bExpected, true))
    {
        return;
    }

    TWeakObjectPtr<ARecorder> WeakThis(this);
    AsyncTask(ENamedThreads::GameThread, [WeakThis]()
    {
        if (ARecorder* Recorder = WeakThis.Get())
        {
            Recorder->EnsureOnDemandCaptureSetup();
            Recorder->CollectData();
            Recorder->bManualCaptureTickScheduled.store(false);
        }
    });
}

bool ARecorder::ArePosesSimilar(const UCameraBaseComponent* CamA, const UCameraBaseComponent* CamB) const
{
    if (CamA->GetResolution() != CamB->GetResolution())
        return false;

    if (!FMath::IsNearlyEqual(CamA->FOV, CamB->FOV, 0.1f))
        return false;

    FVector PosA = CamA->GetComponentLocation();
    FVector PosB = CamB->GetComponentLocation();
    float Distance = FVector::Dist(PosA, PosB);
    if (Distance > PositionThreshold)
        return false;

    FRotator RotA = CamA->GetComponentRotation();
    FRotator RotB = CamB->GetComponentRotation();
    float AngularDiff = FMath::Abs(FRotator::NormalizeAxis(RotA.Pitch - RotB.Pitch)) +
                        FMath::Abs(FRotator::NormalizeAxis(RotA.Yaw - RotB.Yaw)) +
                        FMath::Abs(FRotator::NormalizeAxis(RotA.Roll - RotB.Roll));
    if (AngularDiff > RotationThreshold * 3.0f)
        return false;

    return true;
}

void ARecorder::InitializeAsyncWriter()
{
    if (FileWriter.IsValid())
    {
        return;
    }

    FileWriter = MakeUnique<FAsyncFileWriter>(RecordingPath, bBetterVisualsRecording);
    UE_LOG(LogRecorder, Log, TEXT("Async file writer initialized"));
}

void ARecorder::RecordActorPoses(double&& CurrentTime)
{
    ActorRegistry.CleanupInvalidEntries();

    TArray<FActorRegistryEntry> AllActors = ActorRegistry.GetAllActors();

    for (FActorRegistryEntry& Entry : AllActors)
    {
        if (!Entry.IsValid())
        {
            continue;
        }

        AActor* Actor = Entry.GetActor();
        if (!Actor)
        {
            continue;
        }

        FActorRegistryEntry* EntryPtr = ActorRegistry.FindEntry(Actor);
        if (!EntryPtr)
        {
            continue;
        }

        if (EntryPtr->LastRecordTime > 0.0 &&
            (CurrentTime - EntryPtr->LastRecordTime) < EntryPtr->RecordInterval)
        {
            continue;
        }

        EntryPtr->LastRecordTime = CurrentTime;

        FVector Location = Actor->GetActorLocation();
        FQuat Rotation = Actor->GetActorQuat();

        FString PoseLine = FString::Printf(TEXT("%.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n"),
            CurrentTime,
            Location.X, Location.Y, Location.Z,
            Rotation.X, Rotation.Y, Rotation.Z, Rotation.W);

        FString PoseFilePath = EntryPtr->PoseFilePath;

        TSharedPtr<FCriticalSection> LockPtr = PoseFileLock;
        Async(EAsyncExecution::ThreadPool,
            [PoseLine, PoseFilePath, LockPtr]()
            {
                FScopeLock Lock(LockPtr.Get());
                FFileHelper::SaveStringToFile(PoseLine, *PoseFilePath,
                    FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM,
                    &IFileManager::Get(), FILEWRITE_Append);
            });
    }
}

void ARecorder::InitializeReadbackWorker()
{
    if (ReadbackWorker.IsValid())
    {
        return;
    }

    bReadbackWorkerShouldStop.store(false);
    if (!ReadbackWakeEvent)
    {
        ReadbackWakeEvent = FPlatformProcess::GetSynchEventFromPool(/*bIsManualReset=*/false);
    }
    ReadbackWorker = MakeUnique<FReadbackWorker>(this);
    ReadbackThread.Reset(FRunnableThread::Create(ReadbackWorker.Get(),
        TEXT("RecorderReadbackWorker"), 0, TPri_Normal));
    UE_LOG(LogRecorder, Log, TEXT("Readback worker initialized"));
}

void ARecorder::ShutdownReadbackWorker()
{
    bReadbackWorkerShouldStop.store(true);
    if (ReadbackWorker.IsValid())
    {
        ReadbackWorker->Stop();
    }
    if (ReadbackWakeEvent)
    {
        ReadbackWakeEvent->Trigger();
    }
    if (ReadbackThread.IsValid())
    {
        ReadbackThread->WaitForCompletion();
        ReadbackThread.Reset();
    }
    ReadbackWorker.Reset();
    if (ReadbackWakeEvent)
    {
        FPlatformProcess::ReturnSynchEventToPool(ReadbackWakeEvent);
        ReadbackWakeEvent = nullptr;
    }
    PendingReadbacks.Empty();
    UE_LOG(LogRecorder, Log, TEXT("Readback worker shutdown"));
}

void ARecorder::ShutdownAsyncWriter()
{
    if (FileWriter.IsValid())
    {
        FileWriter->Flush();
        FileWriter.Reset();
        UE_LOG(LogRecorder, Log, TEXT("Async file writer shutdown"));
    }
}

uint32 ARecorder::FReadbackWorker::Run()
{
    while (!bShouldStop.load())
    {
        bool bDidWork = false;
        FPendingReadback PendingData;
        while (!bShouldStop.load() && Owner->PendingReadbacks.Dequeue(PendingData))
        {
            bDidWork = true;
            if (!Owner->bReadbackWorkerShouldStop.load())
            {
                Owner->ProcessPendingReadback(PendingData);
            }
        }

        if (!bShouldStop.load())
        {
            if (Owner->ReadbackWakeEvent)
            {
                Owner->ReadbackWakeEvent->Wait(bDidWork ? 2 : 5);
            }
            else
            {
                FPlatformProcess::Sleep(0.002f);
            }
        }
    }
    return 0;
}

void ARecorder::SubmitCameraRequest(
    UCameraBaseComponent* Camera,
    TFunction<void(const FSensorDataPacket&)> OnSuccess,
    TFunction<void(const FString&)> OnError)
{
    if (!Camera)
    {
        OnError(TEXT("Invalid camera pointer"));
        return;
    }

    {
        FScopeLock Lock(&RPCRequestLock);

        static constexpr int32 MaxPendingCallbacksPerCamera = 50;
        TArray<FRPCRequestCallback>& Callbacks = PendingRPCCallbacks.FindOrAdd(Camera);

        if (Callbacks.Num() >= MaxPendingCallbacksPerCamera)
        {
            OnError(TEXT("RPC request queue full for this camera"));
            UE_LOG(LogRecorder, Warning, TEXT("RPC queue full for camera %d"), Camera->GetSensorIndex());
            return;
        }

        FRPCRequestCallback Callback;
        Callback.OnSuccess = OnSuccess;
        Callback.OnError = OnError;
        Callback.RequestTime = FPlatformTime::Seconds();
        Callbacks.Add(MoveTemp(Callback));
        ForceCaptureThisFrame.Add(Camera);
    }

    if (!bIsRecording)
    {
        ScheduleManualCaptureTick();
    }
}

void ARecorder::CheckRPCTimeouts(double CurrentTime)
{
    FScopeLock Lock(&RPCRequestLock);

    TArray<TWeakObjectPtr<USensorBaseComponent>> ToRemove;

    for (auto& Pair : PendingRPCCallbacks)
    {
        TArray<FRPCRequestCallback>& Callbacks = Pair.Value;

        Callbacks.RemoveAll([CurrentTime](const FRPCRequestCallback& CB)
        {
            if (CurrentTime - CB.RequestTime > CB.TimeoutDuration)
            {
                CB.OnError(TEXT("Request timeout"));
                UE_LOG(LogRecorder, Warning, TEXT("RPC request timeout"));
                return true;
            }
            return false;
        });

        if (Callbacks.Num() == 0)
        {
            ToRemove.Add(Pair.Key);
        }
    }

    for (TWeakObjectPtr Sensor : ToRemove)
    {
        PendingRPCCallbacks.Remove(Sensor);
    }
}

void ARecorder::TriggerRPCCallbacks(UCameraBaseComponent* Camera, const FSensorDataPacket& Packet)
{
    TArray<FRPCRequestCallback> CallbacksCopy;

    {
        FScopeLock Lock(&RPCRequestLock);

        if (TArray<FRPCRequestCallback>* Callbacks = PendingRPCCallbacks.Find(Camera))
        {
            CallbacksCopy = *Callbacks;
            PendingRPCCallbacks.Remove(Camera);
        }
    }

    for (const FRPCRequestCallback& CB : CallbacksCopy)
    {
        CB.OnSuccess(Packet);
    }

    UE_LOG(LogRecorder, Log, TEXT("Triggered %d RPC callbacks for camera %d"),
        CallbacksCopy.Num(), Camera->GetSensorIndex());
}
