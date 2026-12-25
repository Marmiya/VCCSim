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
        TArray<URGBCameraComponent*> RGBCameras;
        SelectedFlashPawn->GetComponents<URGBCameraComponent>(RGBCameras);
        *JobNum += RGBCameras.Num();

        for (int32 i = 0; i < RGBCameras.Num(); ++i)
        {
            URGBCameraComponent* Camera = RGBCameras[i];
            if (Camera)
            {
                int32 CameraIndex = Camera->GetSensorIndex();
                if (CameraIndex < 0) CameraIndex = i;

                FString Filename = EnsureChannelDir(InSaveDirectory, TEXT("RGB")) / FString::Printf(TEXT("RGB_Cam%02d_Pose%03d.png"), CameraIndex, PoseIndex);
                FIntPoint Size = {Camera->GetImageSize().first, Camera->GetImageSize().second};

                Camera->AsyncGetRGBImageData(
                    [Filename, Size, JobNum = this->JobNum, SaveJobNum = this->SaveJobNum](const TArray<FColor>& ImageData)
                    {
                        TArray<FColor> DataCopy = ImageData;
                        *JobNum -= 1;
                        (*SaveJobNum)++;
                        Async(EAsyncExecution::ThreadPool,
                            [DataCopy = MoveTemp(DataCopy), Size, Filename, SaveJobNum]()
                            {
                                FAsyncImageSaveTask(DataCopy, Size, Filename).DoWork();
                                (*SaveJobNum)--;
                            });
                    });
                bAnyCaptured = true;
            }
            else
            {
                *JobNum -= 1;
            }
        }
    }
    else
    {
        CaptureRGBFromViewport(SelectedFlashPawn, PoseIndex, InSaveDirectory, bAnyCaptured);
    }
}

void FImageCaptureService::SaveDepth(AFlashPawn* SelectedFlashPawn, int32 PoseIndex, const FString& InSaveDirectory, bool& bAnyCaptured)
{
    TArray<UDepthCameraComponent*> DepthCameras;
    SelectedFlashPawn->GetComponents<UDepthCameraComponent>(DepthCameras);
    *JobNum += DepthCameras.Num();

    for (int32 i = 0; i < DepthCameras.Num(); ++i)
    {
        UDepthCameraComponent* Camera = DepthCameras[i];
        if (Camera)
        {
            int32 CameraIndex = Camera->GetSensorIndex();
            if (CameraIndex < 0) CameraIndex = i;

            FString DepthFilename = EnsureChannelDir(InSaveDirectory, TEXT("Depth")) / FString::Printf(TEXT("Depth_Cam%02d_Pose%03d.exr"), CameraIndex, PoseIndex);
            FIntPoint Size = {Camera->GetImageSize().first, Camera->GetImageSize().second};

            Camera->AsyncGetDepthImageData(
                [DepthFilename, Size, JobNum = this->JobNum, SaveJobNum = this->SaveJobNum](const TArray<float>& ImageData)
                {
                    // UE scene depth is centimetres; the EXR depth contract (read_depth) is metres.
                    TArray<float> DepthMeters;
                    DepthMeters.SetNum(ImageData.Num());
                    for (int32 idx = 0; idx < ImageData.Num(); ++idx)
                    {
                        DepthMeters[idx] = ImageData[idx] * 0.01f;
                    }

                    *JobNum -= 1;
                    (*SaveJobNum)++;
                    Async(EAsyncExecution::ThreadPool,
                        [DepthMeters = MoveTemp(DepthMeters), Size, DepthFilename, SaveJobNum]()
                        {
                            FAsyncDepthEXRSaveTask(DepthMeters, Size, DepthFilename).DoWork();
                            (*SaveJobNum)--;
                        });
                });
            bAnyCaptured = true;
        }
        else
        {
            *JobNum -= 1;
        }
    }
}

void FImageCaptureService::SaveSeg(AFlashPawn* SelectedFlashPawn, int32 PoseIndex, const FString& InSaveDirectory, bool& bAnyCaptured)
{
    TArray<USegCameraComponent*> SegmentationCameras;
    SelectedFlashPawn->GetComponents<USegCameraComponent>(SegmentationCameras);
    *JobNum += SegmentationCameras.Num();

    for (int32 i = 0; i < SegmentationCameras.Num(); ++i)
    {
        USegCameraComponent* Camera = SegmentationCameras[i];
        if (Camera)
        {
            int32 CameraIndex = Camera->GetSensorIndex();
            if (CameraIndex < 0) CameraIndex = i;

            FString Filename = EnsureChannelDir(InSaveDirectory, TEXT("Seg")) / FString::Printf(TEXT("Seg_Cam%02d_Pose%03d.png"), CameraIndex, PoseIndex);
            FIntPoint Size = {Camera->GetImageSize().first, Camera->GetImageSize().second};

            Camera->AsyncGetSegmentationImageData(
                [Filename, Size, JobNum = this->JobNum, SaveJobNum = this->SaveJobNum](TArray<FColor> ImageData)
                {
                    *JobNum -= 1;
                    (*SaveJobNum)++;
                    Async(EAsyncExecution::ThreadPool,
                        [ImageData = MoveTemp(ImageData), Size, Filename, SaveJobNum]()
                        {
                            FAsyncImageSaveTask(ImageData, Size, Filename).DoWork();
                            (*SaveJobNum)--;
                        });
                });
            bAnyCaptured = true;
        }
        else
        {
            *JobNum -= 1;
        }
    }
}

void FImageCaptureService::SaveNormal(AFlashPawn* SelectedFlashPawn, int32 PoseIndex, const FString& InSaveDirectory, bool& bAnyCaptured)
{
    TArray<UNormalCameraComponent*> NormalCameras;
    SelectedFlashPawn->GetComponents<UNormalCameraComponent>(NormalCameras);
    *JobNum += NormalCameras.Num();

    for (int32 i = 0; i < NormalCameras.Num(); ++i)
    {
        UNormalCameraComponent* Camera = NormalCameras[i];
        if (Camera)
        {
            int32 CameraIndex = Camera->GetSensorIndex();
            if (CameraIndex < 0) CameraIndex = i;

            FString NormalEXRFilename = EnsureChannelDir(InSaveDirectory, TEXT("Normal")) / FString::Printf(TEXT("Normal_Cam%02d_Pose%03d.exr"), CameraIndex, PoseIndex);
            FIntPoint Size = {Camera->GetImageSize().first, Camera->GetImageSize().second};
            
            Camera->AsyncGetNormalImageData(
                [NormalEXRFilename, Size, JobNum = this->JobNum, SaveJobNum = this->SaveJobNum](const TArray<FFloat16Color>& NormalData)
                {
                    TArray<FFloat16Color> DataCopy = NormalData;
                    *JobNum -= 1;
                    (*SaveJobNum)++;
                    Async(EAsyncExecution::ThreadPool,
                        [DataCopy = MoveTemp(DataCopy), Size, NormalEXRFilename, SaveJobNum]()
                        {
                            FAsyncEXRSaveTask(DataCopy, Size, NormalEXRFilename).DoWork();
                            (*SaveJobNum)--;
                        });
                });
            bAnyCaptured = true;
        }
        else
        {
            *JobNum -= 1;
        }
    }
}

void FImageCaptureService::SaveRGBLinear(AFlashPawn* SelectedFlashPawn, int32 PoseIndex, const FString& InSaveDirectory, bool& bAnyCaptured)
{
    TArray<URGBLinearCameraComponent*> RGBLinearCameras;
    SelectedFlashPawn->GetComponents<URGBLinearCameraComponent>(RGBLinearCameras);
    *JobNum += RGBLinearCameras.Num();

    for (int32 i = 0; i < RGBLinearCameras.Num(); ++i)
    {
        URGBLinearCameraComponent* Camera = RGBLinearCameras[i];
        if (Camera)
        {
            int32 CameraIndex = Camera->GetSensorIndex();
            if (CameraIndex < 0) CameraIndex = i;

            FString Filename = EnsureChannelDir(InSaveDirectory, TEXT("RGBLinear")) / FString::Printf(TEXT("RGBLinear_Cam%02d_Pose%03d.exr"), CameraIndex, PoseIndex);
            FIntPoint Size = {Camera->GetImageSize().first, Camera->GetImageSize().second};

            Camera->AsyncGetRGBLinearImageData(
                [Filename, Size, JobNum = this->JobNum, SaveJobNum = this->SaveJobNum](const TArray<FFloat16Color>& ImageData)
                {
                    TArray<FFloat16Color> DataCopy = ImageData;
                    *JobNum -= 1;
                    (*SaveJobNum)++;
                    Async(EAsyncExecution::ThreadPool,
                        [DataCopy = MoveTemp(DataCopy), Size, Filename, SaveJobNum]()
                        {
                            FAsyncEXRSaveTask(DataCopy, Size, Filename).DoWork();
                            (*SaveJobNum)--;
                        });
                });
            bAnyCaptured = true;
        }
        else
        {
            *JobNum -= 1;
        }
    }
}

void FImageCaptureService::SaveBaseColorLinear(AFlashPawn* SelectedFlashPawn, int32 PoseIndex, const FString& InSaveDirectory, bool& bAnyCaptured)
{
    TArray<UBaseColorLinearCameraComponent*> BaseColorLinearCameras;
    SelectedFlashPawn->GetComponents<UBaseColorLinearCameraComponent>(BaseColorLinearCameras);
    *JobNum += BaseColorLinearCameras.Num();

    for (int32 i = 0; i < BaseColorLinearCameras.Num(); ++i)
    {
        UBaseColorLinearCameraComponent* Camera = BaseColorLinearCameras[i];
        if (Camera)
        {
            int32 CameraIndex = Camera->GetSensorIndex();
            if (CameraIndex < 0) CameraIndex = i;

            FString Filename = EnsureChannelDir(InSaveDirectory, TEXT("BaseColorLinear")) / FString::Printf(TEXT("BaseColorLinear_Cam%02d_Pose%03d.exr"), CameraIndex, PoseIndex);
            FIntPoint Size = {Camera->GetImageSize().first, Camera->GetImageSize().second};

            Camera->AsyncGetBaseColorLinearImageData(
                [Filename, Size, JobNum = this->JobNum, SaveJobNum = this->SaveJobNum](const TArray<FFloat16Color>& ImageData)
                {
                    TArray<FFloat16Color> DataCopy = ImageData;
                    *JobNum -= 1;
                    (*SaveJobNum)++;
                    Async(EAsyncExecution::ThreadPool,
                        [DataCopy = MoveTemp(DataCopy), Size, Filename, SaveJobNum]()
                        {
                            FAsyncEXRSaveTask(DataCopy, Size, Filename).DoWork();
                            (*SaveJobNum)--;
                        });
                });
            bAnyCaptured = true;
        }
        else
        {
            *JobNum -= 1;
        }
    }
}

void FImageCaptureService::SaveBaseColor(AFlashPawn* SelectedFlashPawn, int32 PoseIndex, const FString& InSaveDirectory, bool& bAnyCaptured)
{
    TArray<UBaseColorCameraComponent*> Cameras;
    SelectedFlashPawn->GetComponents<UBaseColorCameraComponent>(Cameras);
    *JobNum += Cameras.Num();

    for (int32 i = 0; i < Cameras.Num(); ++i)
    {
        UBaseColorCameraComponent* Camera = Cameras[i];
        if (Camera)
        {
            int32 CameraIndex = Camera->GetSensorIndex();
            if (CameraIndex < 0) CameraIndex = i;

            FString Filename = EnsureChannelDir(InSaveDirectory, TEXT("BaseColor")) / FString::Printf(TEXT("BaseColor_Cam%02d_Pose%03d.png"), CameraIndex, PoseIndex);
            FIntPoint Size = {Camera->GetImageSize().first, Camera->GetImageSize().second};

            Camera->AsyncGetBaseColorImageData(
                [Filename, Size, JobNum = this->JobNum, SaveJobNum = this->SaveJobNum](const TArray<FColor>& ImageData)
                {
                    TArray<FColor> DataCopy = ImageData;
                    for (FColor& Pixel : DataCopy) Pixel.A = 255;
                    *JobNum -= 1;
                    (*SaveJobNum)++;
                    Async(EAsyncExecution::ThreadPool,
                        [DataCopy = MoveTemp(DataCopy), Size, Filename, SaveJobNum]()
                        {
                            FAsyncImageSaveTask(DataCopy, Size, Filename).DoWork();
                            (*SaveJobNum)--;
                        });
                });
            bAnyCaptured = true;
        }
        else
        {
            *JobNum -= 1;
        }
    }
}

void FImageCaptureService::SaveMaterialProperties(AFlashPawn* SelectedFlashPawn, int32 PoseIndex, const FString& InSaveDirectory, bool& bAnyCaptured)
{
    TArray<UMaterialPropertiesCameraComponent*> Cameras;
    SelectedFlashPawn->GetComponents<UMaterialPropertiesCameraComponent>(Cameras);
    *JobNum += Cameras.Num();

    for (int32 i = 0; i < Cameras.Num(); ++i)
    {
        UMaterialPropertiesCameraComponent* Camera = Cameras[i];
        if (Camera)
        {
            int32 CameraIndex = Camera->GetSensorIndex();
            if (CameraIndex < 0) CameraIndex = i;

            FString Filename = EnsureChannelDir(InSaveDirectory, TEXT("MatProps")) / FString::Printf(TEXT("MatProps_Cam%02d_Pose%03d.png"), CameraIndex, PoseIndex);
            FIntPoint Size = {Camera->GetImageSize().first, Camera->GetImageSize().second};

            Camera->AsyncGetMaterialPropertiesImageData(
                [Filename, Size, JobNum = this->JobNum, SaveJobNum = this->SaveJobNum](const TArray<FFloat16Color>& ImageData)
                {
                    TArray<FFloat16Color> DataCopy = ImageData;
                    *JobNum -= 1;
                    (*SaveJobNum)++;
                    Async(EAsyncExecution::ThreadPool,
                        [DataCopy = MoveTemp(DataCopy), Size, Filename, SaveJobNum]()
                        {
                            FAsyncMatProps16SaveTask(DataCopy, Size, Filename).DoWork();
                            (*SaveJobNum)--;
                        });
                });
            bAnyCaptured = true;
        }
        else
        {
            *JobNum -= 1;
        }
    }
}

void FImageCaptureService::SaveShading(AFlashPawn* SelectedFlashPawn, int32 PoseIndex, const FString& InSaveDirectory, bool& bAnyCaptured)
{
    TArray<UShadingCameraComponent*> ShadingCameras;
    SelectedFlashPawn->GetComponents<UShadingCameraComponent>(ShadingCameras);
    *JobNum += ShadingCameras.Num();

    for (int32 i = 0; i < ShadingCameras.Num(); ++i)
    {
        UShadingCameraComponent* Camera = ShadingCameras[i];
        if (Camera)
        {
            int32 CameraIndex = Camera->GetSensorIndex();
            if (CameraIndex < 0) CameraIndex = i;

            FString Filename = EnsureChannelDir(InSaveDirectory, TEXT("Shading")) / FString::Printf(TEXT("Shading_Cam%02d_Pose%03d.png"), CameraIndex, PoseIndex);
            FIntPoint Size = {Camera->GetImageSize().first, Camera->GetImageSize().second};

            Camera->AsyncGetShadingImageData(
                [Filename, Size, JobNum = this->JobNum, SaveJobNum = this->SaveJobNum](const TArray<FColor>& ImageData)
                {
                    TArray<FColor> DataCopy = ImageData;
                    for (FColor& Pixel : DataCopy) Pixel.A = 255;
                    *JobNum -= 1;
                    (*SaveJobNum)++;
                    Async(EAsyncExecution::ThreadPool,
                        [DataCopy = MoveTemp(DataCopy), Size, Filename, SaveJobNum]()
                        {
                            FAsyncImageSaveTask(DataCopy, Size, Filename).DoWork();
                            (*SaveJobNum)--;
                        });
                });
            bAnyCaptured = true;
        }
        else
        {
            *JobNum -= 1;
        }
    }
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

    const std::pair<int32, int32> Size = RGBCameras[0]->GetImageSize();
    static_cast<FSceneViewport*>(VC->Viewport)->SetFixedViewportSize(Size.first, Size.second);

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
    if (!bViewportSizeFixed) return;
    bViewportSizeFixed = false;

    FEditorViewportClient* VC = FindPerspectiveViewportClient();
    if (VC && VC->Viewport)
    {
        static_cast<FSceneViewport*>(VC->Viewport)->SetFixedViewportSize(0, 0);
        VC->EngineShowFlags.SetMotionBlur(bSavedMotionBlur);
    }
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
        // few frames to converge. The first frame after a jump culls parts of buildings using the old
        // pose's depth, so they go missing (and appear the next pose). Draw throwaway frames first so the
        // occlusion / Lumen / streaming state settles to this pose, then draw the frame we read back.
        for (int32 w = 0; w < ViewportWarmupFrames; ++w)
        {
            VC->Invalidate();
            VC->Viewport->Draw();
        }
        VC->Invalidate();
        VC->Viewport->Draw();

        // The viewport render target is often a float / 10-bit format; ReadPixels lets the
        // engine convert it to 8-bit sRGB FColor correctly (a raw GPU readback misinterprets
        // a non-BGRA8 target → colour moire). Synchronous read, async save.
        TArray<FColor> Pixels;
        if (!VC->Viewport->ReadPixels(Pixels))
        {
            UE_LOG(LogImageCaptureService, Warning, TEXT("Viewport ReadPixels failed; RGB pose skipped"));
            continue;
        }
        for (FColor& Px : Pixels) { Px.A = 255; }

        const FIntPoint Sz = VC->Viewport->GetSizeXY();
        TSharedPtr<std::atomic<int32>> SaveCounter = SaveJobNum;
        (*SaveCounter)++;
        Async(EAsyncExecution::ThreadPool,
            [Pixels = MoveTemp(Pixels), Sz, Filename, SaveCounter]()
            {
                FAsyncImageSaveTask(Pixels, Sz, Filename).DoWork();
                (*SaveCounter)--;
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

    // Build the expected (base, ext) list once: it is constant across poses (channels × cameras),
    // differing only by the _Pose%03d suffix appended per pose below. Mirrors
    // CaptureImageFromCurrentPose's checkbox-driven selection, gated the same way by bRgbOnly.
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
        return Completed;   // nothing known to expect → treat all poses as not done (capture everything)
    }

    IFileManager& FM = IFileManager::Get();
    for (int32 p = 0; p < PoseCount; ++p)
    {
        bool bAll = true;
        for (const TPair<FString, FString>& E : Expected)
        {
            const FString Path = Dir / FString::Printf(TEXT("%s_Pose%03d.%s"), *E.Key, p, *E.Value);
            if (FM.FileSize(*Path) <= 0)   // -1 missing, 0 empty (e.g. truncated at crash) → not done
            {
                bAll = false;
                break;
            }
        }
        Completed[p] = bAll;
    }
    return Completed;
}
