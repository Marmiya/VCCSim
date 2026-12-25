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
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU Affero General Public License for more details.
*
* You should have received a copy of the GNU Affero General Public License
* along with this program. If not, see <https://www.gnu.org/licenses/>.
*/

#include "Utils/ImageCaptureService.h"
#include "Editor/Panels/VCCSimPanelSelection.h"
#include "Pawns/FlashPawn.h"
#include "Sensors/RGBCamera.h"
#include "Sensors/DepthCamera.h"
#include "Sensors/SegmentationCamera.h"
#include "Sensors/NormalCamera.h"
#include "Sensors/RGBLinearCamera.h"
#include "Sensors/BaseColorCamera.h"
#include "Sensors/BaseColorLinearCamera.h"
#include "Sensors/MaterialPropertiesCamera.h"
#include "Sensors/ShadingCamera.h"
#include "Utils/ImageProcesser.h"
#include "LevelEditorViewport.h"
#include "Editor.h"
#include "Async/Async.h"
#include "Slate/SceneViewport.h"
#include "UnrealClient.h"
#include "HAL/FileManager.h"

DEFINE_LOG_CATEGORY_STATIC(LogImageCaptureService, Log, All);

namespace
{
    // RAII token that increments JobNum on creation and guarantees decrement on either explicit
    // Release() or destruction (even if an async camera callback is dropped), preventing drain deadlocks.
    struct FCaptureJobToken
    {
        TSharedPtr<std::atomic<int32>> JobNum;

        explicit FCaptureJobToken(TSharedPtr<std::atomic<int32>> InJobNum)
            : JobNum(MoveTemp(InJobNum))
        {
            if (JobNum.IsValid())
            {
                JobNum->fetch_add(1);
            }
        }

        ~FCaptureJobToken()
        {
            Release();
        }

        void Release()
        {
            if (JobNum.IsValid())
            {
                JobNum->fetch_sub(1);
                JobNum.Reset();
            }
        }
    };

    // Each modality is written into its own "<Channel>/" subfolder of the capture directory; the
    // async save tasks do not create directories, so this ensures the subfolder exists first.
    FString EnsureChannelDir(const FString& Base, const TCHAR* Channel)
    {
        const FString Dir = Base / Channel;
        IFileManager::Get().MakeDirectory(*Dir, true);
        return Dir;
    }

    // Append one "<Prefix>/<Prefix>_Cam%02d" base name + extension per camera of type TComp on the pawn, using
    // the same camera index and subfolder as the Save* helpers (GetSensorIndex(), falling back to enum order).
    template<typename TComp>
    void CollectChannelBases(AFlashPawn* Pawn, const TCHAR* Prefix, const TCHAR* Ext,
        TArray<TPair<FString, FString>>& Out)
    {
        TArray<TComp*> Cams;
        Pawn->GetComponents<TComp>(Cams);
        for (int32 i = 0; i < Cams.Num(); ++i)
        {
            TComp* C = Cams[i];
            if (!C) continue;
            int32 Idx = C->GetSensorIndex();
            if (Idx < 0) Idx = i;
            Out.Emplace(FString::Printf(TEXT("%s/%s_Cam%02d"), Prefix, Prefix, Idx), FString(Ext));
        }
    }

    // Unified async save dispatch for all SceneCapture-based camera channels.
    // Guarantees: (1) JobNum cannot leak even on dropped readbacks via FCaptureJobToken,
    // (2) SaveJobNum is incremented BEFORE JobNum is decremented so GetInFlightCount() never dips to 0,
    // (3) zero redundant copy into the ThreadPool save task (uses rvalue-ref MoveTemp).
    template<typename TComp, typename TPixel, typename TSaveTask, typename TAsyncTriggerFn, typename TTransformFn>
    void DispatchChannelCapture(
        AFlashPawn* Pawn,
        int32 PoseIndex,
        const FString& InSaveDirectory,
        const TCHAR* ChannelDir,
        const TCHAR* FilePrefix,
        const TCHAR* FileExt,
        const TSharedPtr<std::atomic<int32>>& JobNum,
        const TSharedPtr<std::atomic<int32>>& SaveJobNum,
        bool& bAnyCaptured,
        TAsyncTriggerFn&& TriggerAsyncReadback,
        TTransformFn&& TransformPixels)
    {
        TArray<TComp*> Cameras;
        Pawn->GetComponents<TComp>(Cameras);

        for (int32 i = 0; i < Cameras.Num(); ++i)
        {
            TComp* Camera = Cameras[i];
            if (!Camera) continue;

            int32 CameraIndex = Camera->GetSensorIndex();
            if (CameraIndex < 0) CameraIndex = i;

            const FString Filename = EnsureChannelDir(InSaveDirectory, ChannelDir) /
                FString::Printf(TEXT("%s_Cam%02d_Pose%03d.%s"), FilePrefix, CameraIndex, PoseIndex, FileExt);
            const FIntPoint Size(Camera->GetImageSize().first, Camera->GetImageSize().second);

            TSharedPtr<FCaptureJobToken> Token = MakeShared<FCaptureJobToken>(JobNum);
            TriggerAsyncReadback(Camera,
                [Filename, Size, Token, SaveJobNum, TransformPixels](const TArray<TPixel>& ImageData)
                {
                    if (ImageData.IsEmpty())
                    {
                        UE_LOG(LogImageCaptureService, Warning,
                            TEXT("Empty readback data; skipping save for %s"), *Filename);
                        Token->Release();
                        return;
                    }

                    TArray<TPixel> Prepared = TransformPixels(ImageData);

                    // Overlap SaveJobNum++ BEFORE JobNum-- so GetInFlightCount() never transiently reads 0.
                    SaveJobNum->fetch_add(1);
                    Token->Release();

                    Async(EAsyncExecution::ThreadPool,
                        [Prepared = MoveTemp(Prepared), Size, Filename, SaveJobNum]() mutable
                        {
                            TSaveTask(MoveTemp(Prepared), Size, Filename).DoWork();
                            SaveJobNum->fetch_sub(1);
                        });
                });
            bAnyCaptured = true;
        }
    }
}

FImageCaptureService::FImageCaptureService(TSharedPtr<FVCCSimPanelSelection> InSelectionManager)
    : SelectionManager(InSelectionManager)
{
    JobNum = MakeShared<std::atomic<int32>>(0);
    SaveJobNum = MakeShared<std::atomic<int32>>(0);
}

void FImageCaptureService::CaptureImageFromCurrentPose(
    int32 PoseIndex,
    const FString& InSaveDirectory,
    bool& bAnyCaptured,
    bool bRgbOnly)
{
    TSharedPtr<FVCCSimPanelSelection> SelectionManagerPin = SelectionManager.Pin();
    if (!SelectionManagerPin.IsValid())
    {
        UE_LOG(LogImageCaptureService, Warning, TEXT("SelectionManager is not valid."));
        return;
    }

    AFlashPawn* SelectedFlashPawn = SelectionManagerPin->GetSelectedFlashPawn().Get();
    if (!SelectedFlashPawn)
    {
        UE_LOG(LogImageCaptureService, Warning, TEXT("No FlashPawn selected."));
        return;
    }

    if (SelectedFlashPawn->IsReady())
    {
        if (SelectionManagerPin->IsUsingRGBCamera() && SelectionManagerPin->HasRGBCamera())
        {
            SaveRGB(SelectedFlashPawn, PoseIndex, InSaveDirectory, bAnyCaptured);
        }
        if (SelectionManagerPin->IsUsingRGBLinearCamera() && SelectionManagerPin->HasRGBLinearCamera())
        {
            SaveRGBLinear(SelectedFlashPawn, PoseIndex, InSaveDirectory, bAnyCaptured);
        }
        if (SelectionManagerPin->IsUsingShadingCamera() && SelectionManagerPin->HasShadingCamera())
        {
            SaveShading(SelectedFlashPawn, PoseIndex, InSaveDirectory, bAnyCaptured);
        }
        if (SelectionManagerPin->IsUsingDepthCamera() && SelectionManagerPin->HasDepthCamera())
        {
            SaveDepth(SelectedFlashPawn, PoseIndex, InSaveDirectory, bAnyCaptured);
        }
        if (SelectionManagerPin->IsUsingSegmentationCamera() && SelectionManagerPin->HasSegmentationCamera())
        {
            SaveSeg(SelectedFlashPawn, PoseIndex, InSaveDirectory, bAnyCaptured);
        }
        if (!bRgbOnly)
        {
            if (SelectionManagerPin->IsUsingNormalCamera() && SelectionManagerPin->HasNormalCamera())
            {
                SaveNormal(SelectedFlashPawn, PoseIndex, InSaveDirectory, bAnyCaptured);
            }
            if (SelectionManagerPin->IsUsingBaseColorCamera() && SelectionManagerPin->HasBaseColorCamera())
            {
                SaveBaseColor(SelectedFlashPawn, PoseIndex, InSaveDirectory, bAnyCaptured);
            }
            if (SelectionManagerPin->IsUsingBaseColorLinearCamera() && SelectionManagerPin->HasBaseColorLinearCamera())
            {
                SaveBaseColorLinear(SelectedFlashPawn, PoseIndex, InSaveDirectory, bAnyCaptured);
            }
            if (SelectionManagerPin->IsUsingMaterialPropertiesCamera() && SelectionManagerPin->HasMaterialPropertiesCamera())
            {
                SaveMaterialProperties(SelectedFlashPawn, PoseIndex, InSaveDirectory, bAnyCaptured);
            }
        }

        if (!bAnyCaptured)
        {
            UE_LOG(LogImageCaptureService, Warning, TEXT("No images captured. Ensure cameras are enabled."));
        }
    }
    else
    {
        UE_LOG(LogImageCaptureService, Warning, TEXT("FlashPawn not ready for capture. Wait for it to reach position."));
    }
}

void FImageCaptureService::SaveRGB(AFlashPawn* SelectedFlashPawn, int32 PoseIndex, const FString& InSaveDirectory, bool& bAnyCaptured)
{
    auto SelectionManagerPin = SelectionManager.Pin();
    if (!SelectionManagerPin.IsValid()) return;

    if (SelectionManagerPin->ShouldUseRGBCameraClass())
    {
        DispatchChannelCapture<URGBCameraComponent, FColor, FAsyncImageSaveTask>(
            SelectedFlashPawn, PoseIndex, InSaveDirectory,
            TEXT("RGB"), TEXT("RGB"), TEXT("png"),
            JobNum, SaveJobNum, bAnyCaptured,
            [](URGBCameraComponent* Cam, TFunction<void(const TArray<FColor>&)> Cb) { Cam->AsyncGetRGBImageData(MoveTemp(Cb)); },
            [](const TArray<FColor>& In)
            {
                // SCS_FinalColorLDR writes inverted opacity into alpha (0 on opaque geometry); force opaque PNG.
                TArray<FColor> Out = In;
                for (FColor& Px : Out) { Px.A = 255; }
                return Out;
            });
    }
    else
    {
        CaptureRGBFromViewport(SelectedFlashPawn, PoseIndex, InSaveDirectory, bAnyCaptured);
    }
}

void FImageCaptureService::SaveDepth(AFlashPawn* SelectedFlashPawn, int32 PoseIndex, const FString& InSaveDirectory, bool& bAnyCaptured)
{
    DispatchChannelCapture<UDepthCameraComponent, float, FAsyncDepthEXRSaveTask>(
        SelectedFlashPawn, PoseIndex, InSaveDirectory,
        TEXT("Depth"), TEXT("Depth"), TEXT("exr"),
        JobNum, SaveJobNum, bAnyCaptured,
        [](UDepthCameraComponent* Cam, TFunction<void(const TArray<float>&)> Cb) { Cam->AsyncGetDepthImageData(MoveTemp(Cb)); },
        [](const TArray<float>& In)
        {
            // UE scene depth is centimetres; the EXR depth contract (read_depth) is metres.
            TArray<float> DepthMeters;
            DepthMeters.SetNumUninitialized(In.Num());
            for (int32 idx = 0; idx < In.Num(); ++idx)
            {
                DepthMeters[idx] = In[idx] * 0.01f;
            }
            return DepthMeters;
        });
}

void FImageCaptureService::SaveSeg(AFlashPawn* SelectedFlashPawn, int32 PoseIndex, const FString& InSaveDirectory, bool& bAnyCaptured)
{
    DispatchChannelCapture<USegCameraComponent, FColor, FAsyncImageSaveTask>(
        SelectedFlashPawn, PoseIndex, InSaveDirectory,
        TEXT("Seg"), TEXT("Seg"), TEXT("png"),
        JobNum, SaveJobNum, bAnyCaptured,
        [](USegCameraComponent* Cam, TFunction<void(const TArray<FColor>&)> Cb) { Cam->AsyncGetSegmentationImageData(MoveTemp(Cb)); },
        [](const TArray<FColor>& In)
        {
            TArray<FColor> Out = In;
            for (FColor& Px : Out) { Px.A = 255; }
            return Out;
        });
}

void FImageCaptureService::SaveNormal(AFlashPawn* SelectedFlashPawn, int32 PoseIndex, const FString& InSaveDirectory, bool& bAnyCaptured)
{
    DispatchChannelCapture<UNormalCameraComponent, FFloat16Color, FAsyncEXRSaveTask>(
        SelectedFlashPawn, PoseIndex, InSaveDirectory,
        TEXT("Normal"), TEXT("Normal"), TEXT("exr"),
        JobNum, SaveJobNum, bAnyCaptured,
        [](UNormalCameraComponent* Cam, TFunction<void(const TArray<FFloat16Color>&)> Cb) { Cam->AsyncGetNormalImageData(MoveTemp(Cb)); },
        [](const TArray<FFloat16Color>& In) { return In; });
}

void FImageCaptureService::SaveRGBLinear(AFlashPawn* SelectedFlashPawn, int32 PoseIndex, const FString& InSaveDirectory, bool& bAnyCaptured)
{
    DispatchChannelCapture<URGBLinearCameraComponent, FFloat16Color, FAsyncEXRSaveTask>(
        SelectedFlashPawn, PoseIndex, InSaveDirectory,
        TEXT("RGBLinear"), TEXT("RGBLinear"), TEXT("exr"),
        JobNum, SaveJobNum, bAnyCaptured,
        [](URGBLinearCameraComponent* Cam, TFunction<void(const TArray<FFloat16Color>&)> Cb) { Cam->AsyncGetRGBLinearImageData(MoveTemp(Cb)); },
        [](const TArray<FFloat16Color>& In) { return In; });
}

void FImageCaptureService::SaveBaseColorLinear(AFlashPawn* SelectedFlashPawn, int32 PoseIndex, const FString& InSaveDirectory, bool& bAnyCaptured)
{
    DispatchChannelCapture<UBaseColorLinearCameraComponent, FFloat16Color, FAsyncEXRSaveTask>(
        SelectedFlashPawn, PoseIndex, InSaveDirectory,
        TEXT("BaseColorLinear"), TEXT("BaseColorLinear"), TEXT("exr"),
        JobNum, SaveJobNum, bAnyCaptured,
        [](UBaseColorLinearCameraComponent* Cam, TFunction<void(const TArray<FFloat16Color>&)> Cb) { Cam->AsyncGetBaseColorLinearImageData(MoveTemp(Cb)); },
        [](const TArray<FFloat16Color>& In) { return In; });
}

void FImageCaptureService::SaveBaseColor(AFlashPawn* SelectedFlashPawn, int32 PoseIndex, const FString& InSaveDirectory, bool& bAnyCaptured)
{
    DispatchChannelCapture<UBaseColorCameraComponent, FColor, FAsyncImageSaveTask>(
        SelectedFlashPawn, PoseIndex, InSaveDirectory,
        TEXT("BaseColor"), TEXT("BaseColor"), TEXT("png"),
        JobNum, SaveJobNum, bAnyCaptured,
        [](UBaseColorCameraComponent* Cam, TFunction<void(const TArray<FColor>&)> Cb) { Cam->AsyncGetBaseColorImageData(MoveTemp(Cb)); },
        [](const TArray<FColor>& In)
        {
            TArray<FColor> Out = In;
            for (FColor& Px : Out) { Px.A = 255; }
            return Out;
        });
}

void FImageCaptureService::SaveMaterialProperties(AFlashPawn* SelectedFlashPawn, int32 PoseIndex, const FString& InSaveDirectory, bool& bAnyCaptured)
{
    DispatchChannelCapture<UMaterialPropertiesCameraComponent, FFloat16Color, FAsyncMatProps16SaveTask>(
        SelectedFlashPawn, PoseIndex, InSaveDirectory,
        TEXT("MatProps"), TEXT("MatProps"), TEXT("png"),
        JobNum, SaveJobNum, bAnyCaptured,
        [](UMaterialPropertiesCameraComponent* Cam, TFunction<void(const TArray<FFloat16Color>&)> Cb) { Cam->AsyncGetMaterialPropertiesImageData(MoveTemp(Cb)); },
        [](const TArray<FFloat16Color>& In) { return In; });
}

void FImageCaptureService::SaveShading(AFlashPawn* SelectedFlashPawn, int32 PoseIndex, const FString& InSaveDirectory, bool& bAnyCaptured)
{
    DispatchChannelCapture<UShadingCameraComponent, FColor, FAsyncImageSaveTask>(
        SelectedFlashPawn, PoseIndex, InSaveDirectory,
        TEXT("Shading"), TEXT("Shading"), TEXT("png"),
        JobNum, SaveJobNum, bAnyCaptured,
        [](UShadingCameraComponent* Cam, TFunction<void(const TArray<FColor>&)> Cb) { Cam->AsyncGetShadingImageData(MoveTemp(Cb)); },
        [](const TArray<FColor>& In)
        {
            TArray<FColor> Out = In;
            for (FColor& Px : Out) { Px.A = 255; }
            return Out;
        });
}

// ============================================================================
// DIRECT EDITOR-VIEWPORT RGB CAPTURE
// ============================================================================

FEditorViewportClient* FImageCaptureService::FindPerspectiveViewportClient()
{
    if (!GEditor) return nullptr;
    for (FLevelEditorViewportClient* LevelVC : GEditor->GetLevelViewportClients())
    {
        if (LevelVC && LevelVC->Viewport && !LevelVC->IsOrtho())
        {
            return LevelVC;
        }
    }
    return nullptr;
}

void FImageCaptureService::BeginViewportCaptureSession(AFlashPawn* Pawn)
{
    bViewportSizeFixed = false;
    bSavedViewportCamera = false;
    CurrentFixedViewportSize = FIntPoint::ZeroValue;

    TSharedPtr<FVCCSimPanelSelection> SelectionManagerPin = SelectionManager.Pin();
    if (!SelectionManagerPin.IsValid()
        || !SelectionManagerPin->IsUsingRGBCamera()
        || SelectionManagerPin->ShouldUseRGBCameraClass()
        || !Pawn)
    {
        return;  // RGB disabled, RGBCamera-class path, or no pawn: the viewport is not used for RGB.
    }

    TArray<URGBCameraComponent*> RGBCameras;
    Pawn->GetComponents<URGBCameraComponent>(RGBCameras);
    if (RGBCameras.Num() == 0 || !RGBCameras[0]) return;

    FEditorViewportClient* VC = FindPerspectiveViewportClient();
    if (!VC || !VC->Viewport) return;

    // Preserve the user's editor viewport camera transform & FOV so EndViewportCaptureSession restores it.
    SavedViewLocation = VC->GetViewLocation();
    SavedViewRotation = VC->GetViewRotation();
    SavedViewFOV = VC->ViewFOV;
    bSavedViewportCamera = true;

    const std::pair<int32, int32> Size = RGBCameras[0]->GetImageSize();
    static_cast<FSceneViewport*>(VC->Viewport)->SetFixedViewportSize(Size.first, Size.second);
    CurrentFixedViewportSize = FIntPoint(Size.first, Size.second);

    // The camera teleports between poses, so the motion-blur post-process would smear each
    // captured frame along that jump. Disable it for the session (restored in End...).
    bSavedMotionBlur = VC->EngineShowFlags.MotionBlur != 0;
    VC->EngineShowFlags.SetMotionBlur(false);

    bViewportSizeFixed = true;
    UE_LOG(LogImageCaptureService, Log,
        TEXT("Viewport locked to %dx%d for direct RGB capture"), Size.first, Size.second);
}

void FImageCaptureService::EndViewportCaptureSession()
{
    if (!bViewportSizeFixed && !bSavedViewportCamera) return;

    FEditorViewportClient* VC = FindPerspectiveViewportClient();
    if (VC && VC->Viewport)
    {
        if (bViewportSizeFixed)
        {
            static_cast<FSceneViewport*>(VC->Viewport)->SetFixedViewportSize(0, 0);
            VC->EngineShowFlags.SetMotionBlur(bSavedMotionBlur);
        }
        if (bSavedViewportCamera)
        {
            VC->SetViewLocation(SavedViewLocation);
            VC->SetViewRotation(SavedViewRotation);
            VC->ViewFOV = SavedViewFOV;
        }
        VC->Invalidate();
    }

    bViewportSizeFixed = false;
    bSavedViewportCamera = false;
    CurrentFixedViewportSize = FIntPoint::ZeroValue;
}

void FImageCaptureService::CaptureRGBFromViewport(
    AFlashPawn* Pawn, int32 PoseIndex, const FString& InSaveDirectory, bool& bAnyCaptured)
{
    FEditorViewportClient* VC = FindPerspectiveViewportClient();
    if (!VC || !VC->Viewport)
    {
        UE_LOG(LogImageCaptureService, Error, TEXT("No valid editor viewport found"));
        return;
    }

    TArray<URGBCameraComponent*> RGBCameras;
    Pawn->GetComponents<URGBCameraComponent>(RGBCameras);

    for (int32 i = 0; i < RGBCameras.Num(); ++i)
    {
        URGBCameraComponent* Camera = RGBCameras[i];
        if (!Camera) continue;

        // If multiple RGB cameras have different resolutions, resize the fixed viewport per camera.
        const FIntPoint CamSize(Camera->GetImageSize().first, Camera->GetImageSize().second);
        if (bViewportSizeFixed && CamSize.X > 0 && CamSize.Y > 0 && CamSize != CurrentFixedViewportSize)
        {
            static_cast<FSceneViewport*>(VC->Viewport)->SetFixedViewportSize(CamSize.X, CamSize.Y);
            CurrentFixedViewportSize = CamSize;
        }

        int32 CameraIndex = Camera->GetSensorIndex();
        if (CameraIndex < 0) CameraIndex = i;

        const FString Filename =
            EnsureChannelDir(InSaveDirectory, TEXT("RGB")) / FString::Printf(TEXT("RGB_Cam%02d_Pose%03d.png"), CameraIndex, PoseIndex);
        const FTransform CameraTransform = Camera->GetComponentTransform();

        VC->SetViewLocation(CameraTransform.GetLocation());
        VC->SetViewRotation(CameraTransform.GetRotation().Rotator());
        VC->ViewFOV = Camera->FOV;

        // Warm-up: the camera just jumped to this pose, but the viewport renders with temporal occlusion
        // culling (HZB built from the PREVIOUS frame's depth), Lumen and streaming — all of which need a
        // few frames to converge. Draw throwaway frames first so state settles, then draw the frame we read back.
        for (int32 w = 0; w < ViewportWarmupFrames; ++w)
        {
            VC->Invalidate();
            VC->Viewport->Draw();
        }
        VC->Invalidate();
        VC->Viewport->Draw();

        // The viewport render target is often a float / 10-bit format; ReadPixels lets the
        // engine convert it to 8-bit sRGB FColor correctly. Synchronous read, async save.
        TArray<FColor> Pixels;
        if (!VC->Viewport->ReadPixels(Pixels))
        {
            UE_LOG(LogImageCaptureService, Warning, TEXT("Viewport ReadPixels failed; RGB pose skipped"));
            continue;
        }

        const FIntPoint Sz = VC->Viewport->GetSizeXY();
        if (Sz.X <= 0 || Sz.Y <= 0 || Pixels.Num() != Sz.X * Sz.Y)
        {
            UE_LOG(LogImageCaptureService, Warning,
                TEXT("Viewport ReadPixels size mismatch (%d pixels vs %dx%d); RGB pose skipped"),
                Pixels.Num(), Sz.X, Sz.Y);
            continue;
        }
        for (FColor& Px : Pixels) { Px.A = 255; }

        TSharedPtr<std::atomic<int32>> SaveCounter = SaveJobNum;
        SaveCounter->fetch_add(1);
        Async(EAsyncExecution::ThreadPool,
            [Pixels = MoveTemp(Pixels), Sz, Filename, SaveCounter]() mutable
            {
                FAsyncImageSaveTask(MoveTemp(Pixels), Sz, Filename).DoWork();
                SaveCounter->fetch_sub(1);
            });
        bAnyCaptured = true;
    }
}

TArray<bool> FImageCaptureService::ComputeCompletedPoses(
    AFlashPawn* Pawn,
    const FString& Dir,
    int32 PoseCount,
    bool bRgbOnly) const
{
    TArray<bool> Completed;
    Completed.Init(false, FMath::Max(PoseCount, 0));
    if (!Pawn || PoseCount <= 0)
    {
        return Completed;
    }

    TArray<TPair<FString, FString>> Expected;
    if (TSharedPtr<FVCCSimPanelSelection> SM = SelectionManager.Pin())
    {
        if (SM->IsUsingRGBCamera() && SM->HasRGBCamera())
            CollectChannelBases<URGBCameraComponent>(Pawn, TEXT("RGB"), TEXT("png"), Expected);
        if (SM->IsUsingRGBLinearCamera() && SM->HasRGBLinearCamera())
            CollectChannelBases<URGBLinearCameraComponent>(Pawn, TEXT("RGBLinear"), TEXT("exr"), Expected);
        if (SM->IsUsingShadingCamera() && SM->HasShadingCamera())
            CollectChannelBases<UShadingCameraComponent>(Pawn, TEXT("Shading"), TEXT("png"), Expected);
        if (SM->IsUsingDepthCamera() && SM->HasDepthCamera())
            CollectChannelBases<UDepthCameraComponent>(Pawn, TEXT("Depth"), TEXT("exr"), Expected);
        if (SM->IsUsingSegmentationCamera() && SM->HasSegmentationCamera())
            CollectChannelBases<USegCameraComponent>(Pawn, TEXT("Seg"), TEXT("png"), Expected);
        if (!bRgbOnly)
        {
            if (SM->IsUsingNormalCamera() && SM->HasNormalCamera())
                CollectChannelBases<UNormalCameraComponent>(Pawn, TEXT("Normal"), TEXT("exr"), Expected);
            if (SM->IsUsingBaseColorCamera() && SM->HasBaseColorCamera())
                CollectChannelBases<UBaseColorCameraComponent>(Pawn, TEXT("BaseColor"), TEXT("png"), Expected);
            if (SM->IsUsingBaseColorLinearCamera() && SM->HasBaseColorLinearCamera())
                CollectChannelBases<UBaseColorLinearCameraComponent>(Pawn, TEXT("BaseColorLinear"), TEXT("exr"), Expected);
            if (SM->IsUsingMaterialPropertiesCamera() && SM->HasMaterialPropertiesCamera())
                CollectChannelBases<UMaterialPropertiesCameraComponent>(Pawn, TEXT("MatProps"), TEXT("png"), Expected);
        }
    }

    if (Expected.Num() == 0)
    {
        return Completed;
    }

    IFileManager& FM = IFileManager::Get();
    for (int32 p = 0; p < PoseCount; ++p)
    {
        bool bAll = true;
        for (const TPair<FString, FString>& E : Expected)
        {
            const FString Path = Dir / FString::Printf(TEXT("%s_Pose%03d.%s"), *E.Key, p, *E.Value);
            if (FM.FileSize(*Path) <= 0)
            {
                bAll = false;
                break;
            }
        }
        Completed[p] = bAll;
    }
    return Completed;
}
