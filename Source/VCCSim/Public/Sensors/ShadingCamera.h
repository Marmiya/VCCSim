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
#include "ShadingCamera.generated.h"

class ISceneViewExtension;

namespace ShadingCameraDefaults
{
    constexpr int32 Width = 1920;
    constexpr int32 Height = 1080;
    constexpr float DiffuseScale = 0.25f;
}

class FShadingCameraConfig : public FCameraConfig
{
public:
    float DiffuseScale = ShadingCameraDefaults::DiffuseScale;

    FShadingCameraConfig()
    {
        Width = ShadingCameraDefaults::Width;
        Height = ShadingCameraDefaults::Height;
    }
};

/**
 * Captures per-pixel diffuse illumination (shading) in sRGB by overriding the camera's G-Buffer
 * DiffuseColor to (DiffuseScale, DiffuseScale, DiffuseScale) and SpecularColor to (0,0,0) via a
 * component-local ISceneViewExtension. Preserves real material normal maps and real Lumen GI bounce
 * colors (the scene's materials are not modified), uses the level's manual exposure to match RGB,
 * and disables filmic ToneCurve / artistic post-process effects so sRGB encodes clean
 * gamma-corrected diffuse illumination. Recover unscaled linear shading via
 * sRGB_to_linear(Shading) / DiffuseScale.
 */
UCLASS(ClassGroup = (VCCSIM), meta = (BlueprintSpawnableComponent))
class VCCSIM_API UShadingCameraComponent : public UCameraBaseComponent
{
    GENERATED_BODY()

public:
    UShadingCameraComponent();
    virtual void Configure(const FSensorConfig& Config) override final;

    virtual UTextureRenderTarget2D* GetRenderTarget() const override { return RenderTarget; }
    virtual ESensorType GetSensorType() const override { return ESensorType::ShadingCamera; }
    virtual bool SupportsSSAA() const override { return true; }

    void AsyncGetShadingImageData(TFunction<void(const TArray<FColor>&)> Callback);

    /**
     * Linear albedo override written to G-Buffer DiffuseColor = (DiffuseScale, DiffuseScale, DiffuseScale).
     * Lower values (e.g. 0.25) give extra highlight headroom so sunlit surfaces do not clip to 255 in
     * 8-bit sRGB; true linear shading is recovered by sRGB_to_linear(Shading) / DiffuseScale.
     */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Camera|Config",
        meta = (ClampMin = "0.01", ClampMax = "1.0", UIMin = "0.05", UIMax = "1.0"))
    float DiffuseScale = ShadingCameraDefaults::DiffuseScale;

protected:
    virtual void InitializeRenderTargets() override;
    virtual void SetCaptureComponent() const override;

private:
    /** Component-local view extension attached only to this camera's CaptureComponent (never global). */
    TSharedPtr<ISceneViewExtension, ESPMode::ThreadSafe> ShadingViewExtension;
};
