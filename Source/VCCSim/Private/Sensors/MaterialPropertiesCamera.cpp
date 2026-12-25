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

DEFINE_LOG_CATEGORY_STATIC(LogMaterialPropertiesCamera, Log, All);

#include "Sensors/MaterialPropertiesCamera.h"
#include "RenderingThread.h"
#include "UObject/ConstructorHelpers.h"
#include "RHI.h"

UMaterialPropertiesCameraComponent::UMaterialPropertiesCameraComponent()
{
    static ConstructorHelpers::FObjectFinder<UMaterialInterface> DefaultMatPropsMat(
        TEXT("/VCCSim/Materials/M_MatPropsCapture.M_MatPropsCapture"));
    if (DefaultMatPropsMat.Succeeded())
    {
        MatPropsMaterial = DefaultMatPropsMat.Object;
    }
}

void UMaterialPropertiesCameraComponent::Configure(const FSensorConfig& Config)
{
    if (!bBPConfigured)
    {
        const auto& CamConfig = static_cast<const FMaterialPropertiesCameraConfig&>(Config);
        FOV    = CamConfig.FOV;
        Width  = CamConfig.Width;
        Height = CamConfig.Height;
    }

    RecordInterval = Config.RecordInterval;

    ComputeIntrinsics();
    InitializeRenderTargets();
    SetCaptureComponent();
}

void UMaterialPropertiesCameraComponent::SetCaptureComponent() const
{
    Super::SetCaptureComponent();

    CaptureComponent->CaptureSource = SCS_FinalColorHDR;
    CaptureComponent->bAlwaysPersistRenderingState = true;

    UMaterialInterface* EffectiveMat = MatPropsMaterial;
    if (!EffectiveMat)
    {
        EffectiveMat = LoadObject<UMaterialInterface>(
            nullptr, TEXT("/VCCSim/Materials/M_MatPropsCapture"));
    }
    if (EffectiveMat)
    {
        CaptureComponent->PostProcessSettings.WeightedBlendables.Array.Empty();
        CaptureComponent->PostProcessSettings.WeightedBlendables.Array.Add(
            FWeightedBlendable(1.0f, EffectiveMat));
    }
    else
    {
        UE_LOG(LogMaterialPropertiesCamera, Error,
            TEXT("M_MatPropsCapture not found at /VCCSim/Materials/M_MatPropsCapture"));
    }

    auto& SF = CaptureComponent->ShowFlags;
    SF.DisableFeaturesForUnlit();
    SF.SetPostProcessing(true);
    SF.SetPostProcessMaterial(true);
    SF.SetMotionBlur(false);
    SF.SetDepthOfField(false);
    SF.SetLensFlares(false);
    SF.SetVignette(false);
    SF.SetGrain(false);
    SF.SetAntiAliasing(false);
}

void UMaterialPropertiesCameraComponent::InitializeRenderTargets()
{
    const FIntPoint RTSize = GetRenderTargetSize();
    RenderTarget = NewObject<UTextureRenderTarget2D>(this);
    RenderTarget->bForceLinearGamma = true;
    RenderTarget->SRGB = false;
    RenderTarget->RenderTargetFormat = RTF_RGBA16f;
    RenderTarget->bGPUSharedFlag = true;
    RenderTarget->bAutoGenerateMips = false;
    RenderTarget->InitCustomFormat(RTSize.X, RTSize.Y, PF_FloatRGBA, true);
}

void UMaterialPropertiesCameraComponent::CaptureMaterialPropertiesScene()
{
    RunOnGameThread(this, [](UMaterialPropertiesCameraComponent* Self)
    {
        if (!Self->CheckComponentAndRenderTarget())
        {
            UE_LOG(LogMaterialPropertiesCamera, Warning,
                TEXT("Component or RenderTarget not valid! Try to initialize them."));
            Self->InitializeRenderTargets();
            Self->SetCaptureComponent();
        }
        if (Self->CaptureComponent)
        {
            Self->CaptureComponent->CaptureSceneDeferred();
        }
    });
}

void UMaterialPropertiesCameraComponent::AsyncGetMaterialPropertiesImageData(
    TFunction<void(const TArray<FFloat16Color>&)> Callback)
{
    auto SharedCallback = MakeShared<TFunction<void(const TArray<FFloat16Color>&)>>(MoveTemp(Callback));
    RunOnGameThread(this,
        [SharedCallback](UMaterialPropertiesCameraComponent* Self)
        {
            if (!Self->CheckComponentAndRenderTarget())
            {
                UE_LOG(LogMaterialPropertiesCamera, Warning,
                    TEXT("Component or RenderTarget not valid! Try to initialize them."));
                Self->InitializeRenderTargets();
                Self->SetCaptureComponent();
            }

            if (!Self->CaptureComponent)
            {
                if (SharedCallback->IsSet()) (*SharedCallback)(TArray<FFloat16Color>());
                return;
            }

            Self->CaptureComponent->CaptureScene();

            const int32 W = Self->Width;
            const int32 H = Self->Height;
            const int32 SSAA = Self->GetSSAAFactor();
            Self->EnqueueReadback(
                [W, H, SSAA, SharedCallback](const void* Mapped, int32 RowPitchInPixels)
                {
                    TArray<FFloat16Color> Data;
                    UCameraBaseComponent::CopyOrDownsampleFloat16Linear(Mapped, RowPitchInPixels, W, H, SSAA, Data);
                    if (SharedCallback->IsSet()) (*SharedCallback)(Data);
                });
        },
        [SharedCallback]()
        {
            if (SharedCallback->IsSet()) (*SharedCallback)(TArray<FFloat16Color>());
        });
}
