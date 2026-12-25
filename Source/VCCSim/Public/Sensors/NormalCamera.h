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
#include "Materials/MaterialInterface.h"
#include "RHIResources.h"
#include "NormalCamera.generated.h"

namespace NormalCameraDefaults
{
	constexpr int32 Width = 1920;
	constexpr int32 Height = 1080;
}

class FNormalCameraConfig: public FCameraConfig
{
public:
    FNormalCameraConfig()
    {
        Width = NormalCameraDefaults::Width;
        Height = NormalCameraDefaults::Height;
    }
};

UCLASS(ClassGroup = (VCCSIM), meta = (BlueprintSpawnableComponent))
class VCCSIM_API UNormalCameraComponent : public UCameraBaseComponent
{
    GENERATED_BODY()

public:
    UNormalCameraComponent();
    virtual void Configure(const FSensorConfig& Config) override final;

    UFUNCTION(BlueprintCallable, Category = "NormalCamera")
    void CaptureNormalScene();
    UFUNCTION(BlueprintCallable, Category = "NormalCamera")
    void CaptureNormalSceneAndProcess();
    virtual UTextureRenderTarget2D* GetRenderTarget() const override { return RenderTarget; }

    // For grpc server
    void AsyncGetNormalImageData(TFunction<void(const TArray<FFloat16Color>&)> Callback);

    // UCameraBaseComponent interface
    virtual ESensorType GetSensorType() const override { return ESensorType::NormalCamera; }
    virtual bool SupportsSSAA() const override { return true; }

protected:
    virtual void InitializeRenderTargets() override;
    virtual void SetCaptureComponent() const override;
};
