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

#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "SensorBase.h"
#include "Engine/TextureRenderTarget2D.h"
#include "RHIResources.h"
#include "RHIGPUReadback.h"
#include "MaterialPropertiesCamera.generated.h"

namespace MaterialPropertiesCameraDefaults
{
    constexpr float FOV    = 90.0f;
    constexpr int32 Width  = 512;
    constexpr int32 Height = 512;
}

class FMaterialPropertiesCameraConfig : public FCameraConfig
{
public:
    FMaterialPropertiesCameraConfig()
    {
        FOV    = MaterialPropertiesCameraDefaults::FOV;
        Width  = MaterialPropertiesCameraDefaults::Width;
        Height = MaterialPropertiesCameraDefaults::Height;
    }
};

UCLASS(ClassGroup = (VCCSIM), meta = (BlueprintSpawnableComponent))
class VCCSIM_API UMaterialPropertiesCameraComponent : public UCameraBaseComponent
{
    GENERATED_BODY()

public:
    UMaterialPropertiesCameraComponent() = default;
    virtual void Configure(const FSensorConfig& Config) override final;

    UFUNCTION(BlueprintCallable, Category = "MaterialPropertiesCamera")
    void CaptureMaterialPropertiesScene();

    void AsyncGetMaterialPropertiesImageData(TFunction<void(const TArray<FFloat16Color>&)> Callback);

    virtual UTextureRenderTarget2D* GetRenderTarget() const override { return RenderTarget; }
    virtual ESensorType GetSensorType() const override { return ESensorType::MaterialPropertiesCamera; }
    virtual bool SupportsSSAA() const override { return true; }

    const TArray<FFloat16Color>& GetCombinedData() const { return MaterialPropertiesData; }

protected:
    virtual void InitializeRenderTargets() override;
    virtual void SetCaptureComponent() const override;

    void ProcessMaterialPropertiesTexture(TFunction<void()> OnComplete);
    void ProcessMaterialPropertiesTextureParam(TFunction<void(const TArray<FFloat16Color>&)> OnComplete);

private:
    TArray<FFloat16Color> MaterialPropertiesData;

    template<typename CallbackType>
    void ProcessMaterialPropertiesTextureTemplate(CallbackType&& Callback);
};

template<typename CallbackType>
void UMaterialPropertiesCameraComponent::ProcessMaterialPropertiesTextureTemplate(CallbackType&& Callback)
{
    if (!RenderTarget)
    {
        UE_LOG(LogTemp, Error, TEXT("MaterialPropertiesRenderTarget is null!"));
        return;
    }

    if (MaterialPropertiesData.Num() != Width * Height)
    {
        MaterialPropertiesData.SetNumUninitialized(Width * Height);
    }

    const int32 SSAA = GetSSAAFactor();
    struct FReadSurfaceContext
    {
        TArray<FFloat16Color>* OutData;
        FIntRect Rect;
        int32 OutW;
        int32 OutH;
        int32 SSAA;
    } Context { &MaterialPropertiesData, FIntRect(0, 0, Width * SSAA, Height * SSAA), Width, Height, SSAA };

    auto SharedCallback = MakeShared<std::decay_t<CallbackType>>(std::forward<CallbackType>(Callback));

    UTextureRenderTarget2D* RT = RenderTarget;

    ENQUEUE_RENDER_COMMAND(ReadMaterialPropertiesSurfaceCommand)(
        [RT, Context, SharedCallback](FRHICommandListImmediate& RHICmdList)
        {
            if (!RT) return;

            FTextureRenderTargetResource* RTRes = RT->GetRenderTargetResource();
            if (!RTRes) return;

            if (Context.SSAA <= 1)
            {
                RHICmdList.ReadSurfaceFloatData(
                    RTRes->GetRenderTargetTexture(),
                    Context.Rect,
                    *Context.OutData,
                    FReadSurfaceDataFlags()
                );
            }
            else
            {
                TArray<FFloat16Color> RawData;
                RHICmdList.ReadSurfaceFloatData(
                    RTRes->GetRenderTargetTexture(),
                    Context.Rect,
                    RawData,
                    FReadSurfaceDataFlags()
                );
                if (RawData.Num() == Context.Rect.Width() * Context.Rect.Height())
                {
                    UCameraBaseComponent::CopyOrDownsampleFloat16Linear(
                        RawData.GetData(), Context.Rect.Width(), Context.OutW, Context.OutH, Context.SSAA, *Context.OutData);
                }
            }

            if constexpr (std::is_invocable_v<std::decay_t<CallbackType>>)
            { (*SharedCallback)(); }
            else if constexpr (std::is_invocable_v<std::decay_t<CallbackType>, const TArray<FFloat16Color>&>)
            { (*SharedCallback)(*Context.OutData); }
        }
    );
}
