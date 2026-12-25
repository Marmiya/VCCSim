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
    UMaterialPropertiesCameraComponent();
    virtual void Configure(const FSensorConfig& Config) override final;

    UFUNCTION(BlueprintCallable, Category = "MaterialPropertiesCamera")
    void CaptureMaterialPropertiesScene();

    void AsyncGetMaterialPropertiesImageData(TFunction<void(const TArray<FFloat16Color>&)> Callback);

    virtual UTextureRenderTarget2D* GetRenderTarget() const override { return RenderTarget; }
    virtual ESensorType GetSensorType() const override { return ESensorType::MaterialPropertiesCamera; }
    virtual bool SupportsSSAA() const override { return true; }

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "MaterialPropertiesCamera|Config")
    UMaterialInterface* MatPropsMaterial = nullptr;

protected:
    virtual void InitializeRenderTargets() override;
    virtual void SetCaptureComponent() const override;
};
