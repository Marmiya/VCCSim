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

DEFINE_LOG_CATEGORY_STATIC(LogShadingCamera, Log, All);

#include "Sensors/ShadingCamera.h"
#include "SceneView.h"
#include "SceneViewExtension.h"
#include "RenderingThread.h"
#include "Async/AsyncWork.h"
#include "RHI.h"

namespace
{
    /**
     * Component-local view extension that overrides G-Buffer DiffuseColor to
     * (DiffuseScale, DiffuseScale, DiffuseScale) and SpecularColor to (0,0,0) only for the owning
     * UShadingCameraComponent's SceneCaptureComponent2D. Because this only modifies the camera
     * view's G-Buffer parameters, Lumen's scene surface cache retains true material albedos
     * (preserving physically accurate indirect color bleeding) and real material normal maps
     * remain intact.
     */
    class FShadingSceneViewExtension final : public ISceneViewExtension
    {
    public:
        explicit FShadingSceneViewExtension(const UShadingCameraComponent* InOwner)
            : OwnerComponent(InOwner)
        {
        }

        virtual void SetupView(FSceneViewFamily& InViewFamily, FSceneView& InView) override
        {
            const float Scale = OwnerComponent.IsValid()
                ? FMath::Clamp(OwnerComponent->DiffuseScale, 0.01f, 1.0f)
                : ShadingCameraDefaults::DiffuseScale;
            InView.DiffuseOverrideParameter  = FVector4f(Scale, Scale, Scale, 0.0f);
            InView.SpecularOverrideParameter = FVector4f(0.0f, 0.0f, 0.0f, 0.0f);
        }

    private:
        TWeakObjectPtr<const UShadingCameraComponent> OwnerComponent;
    };
}

UShadingCameraComponent::UShadingCameraComponent()
{
    ShadingViewExtension = MakeShared<FShadingSceneViewExtension, ESPMode::ThreadSafe>(this);
}

void UShadingCameraComponent::Configure(const FSensorConfig& Config)
{
    if (!bBPConfigured)
    {
        const auto& ShadingConfig = static_cast<const FShadingCameraConfig&>(Config);
        FOV          = ShadingConfig.FOV;
        Width        = ShadingConfig.Width;
        Height       = ShadingConfig.Height;
        DiffuseScale = ShadingConfig.DiffuseScale;
    }

    RecordInterval = Config.RecordInterval;

    ComputeIntrinsics();
    InitializeRenderTargets();
    SetCaptureComponent();
}

void UShadingCameraComponent::SetCaptureComponent() const
{
    Super::SetCaptureComponent();
    if (!CaptureComponent) return;

    CaptureComponent->CaptureSource = SCS_FinalColorLDR;
    CaptureComponent->bAlwaysPersistRenderingState = true;
    CaptureComponent->PrimaryComponentTick.bCanEverTick = true;
    CaptureComponent->bRenderInMainRenderer = true;
    CaptureComponent->bUseRayTracingIfEnabled = true;

    auto& SF = CaptureComponent->ShowFlags;
    SF.SetDiffuse(true);
    SF.SetSpecular(false);
    SF.SetGlobalIllumination(true);
    SF.SetLumenGlobalIllumination(true);
    SF.SetReflectionEnvironment(false);
    SF.SetScreenSpaceReflections(false);
    SF.SetLumenReflections(false);
    SF.SetAmbientCubemap(false);

    // Keep level exposure (matches RGB), disable filmic S-curve and artistic post-process effects
    // so sRGB encodes pure gamma-corrected diffuse illumination.
    SF.SetToneCurve(false);
    SF.SetColorGrading(false);
    SF.SetBloom(false);
    SF.SetLocalExposure(false);
    SF.SetSceneColorFringe(false);
    SF.SetMotionBlur(false);
    SF.SetDepthOfField(false);
    SF.SetLensFlares(false);
    SF.SetVignette(false);
    SF.SetGrain(false);
    SF.SetAntiAliasing(false);

    if (ShadingViewExtension.IsValid())
    {
        const ISceneViewExtension* RawExt = ShadingViewExtension.Get();
        const bool bAlreadyAdded = CaptureComponent->SceneViewExtensions.ContainsByPredicate(
            [RawExt](const TWeakPtr<ISceneViewExtension, ESPMode::ThreadSafe>& Entry)
            {
                return Entry.Pin().Get() == RawExt;
            });
        if (!bAlreadyAdded)
        {
            CaptureComponent->SceneViewExtensions.Add(ShadingViewExtension);
        }
    }
}

void UShadingCameraComponent::InitializeRenderTargets()
{
    const FIntPoint RTSize = GetRenderTargetSize();
    RenderTarget = NewObject<UTextureRenderTarget2D>(this);
    RenderTarget->bForceLinearGamma = false;
    RenderTarget->SRGB = true;
    RenderTarget->RenderTargetFormat = RTF_RGBA8_SRGB;
    RenderTarget->bGPUSharedFlag = true;
    RenderTarget->bAutoGenerateMips = false;
    RenderTarget->InitCustomFormat(RTSize.X, RTSize.Y, PF_B8G8R8A8, false);
}

void UShadingCameraComponent::AsyncGetShadingImageData(
    TFunction<void(const TArray<FColor>&)> Callback)
{
    auto SharedCallback = MakeShared<TFunction<void(const TArray<FColor>&)>>(MoveTemp(Callback));
    RunOnGameThread(this,
        [SharedCallback](UShadingCameraComponent* Self)
        {
            if (!Self->CheckComponentAndRenderTarget())
            {
                UE_LOG(LogShadingCamera, Warning,
                    TEXT("Component or RenderTarget not valid! Try to initialize them."));
                Self->InitializeRenderTargets();
                Self->SetCaptureComponent();
            }

            if (!Self->CaptureComponent)
            {
                if (SharedCallback->IsSet()) (*SharedCallback)(TArray<FColor>());
                return;
            }

            Self->CaptureComponent->CaptureScene();

            const int32 W = Self->Width;
            const int32 H = Self->Height;
            const int32 SSAA = Self->GetSSAAFactor();
            Self->EnqueueReadback(
                [W, H, SSAA, SharedCallback](const void* Mapped, int32 RowPitchInPixels)
                {
                    TArray<FColor> Data;
                    UCameraBaseComponent::CopyOrDownsampleColorSRGB(Mapped, RowPitchInPixels, W, H, SSAA, Data);
                    if (SharedCallback->IsSet()) (*SharedCallback)(Data);
                });
        },
        [SharedCallback]()
        {
            if (SharedCallback->IsSet()) (*SharedCallback)(TArray<FColor>());
        });
}
