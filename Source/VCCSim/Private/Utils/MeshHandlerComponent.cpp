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

#include "Utils/MeshHandlerComponent.h"
#include "Simulation/MeshManager.h"
#include "UObject/ConstructorHelpers.h"
#include "DataStructures/Mesh.h"

DEFINE_LOG_CATEGORY_STATIC(LogMeshHandlerComponent, Log, All);

UMeshHandlerComponent::UMeshHandlerComponent()
{
    PrimaryComponentTick.bCanEverTick = false;
    CurrentBufferIndex = 0;
    bIsFirstMesh = true;

    bWantsInitializeComponent = true;
    bAutoActivate = true;

    // Make sure component can be moved
    Mobility = EComponentMobility::Movable;

    // Material will be loaded in BeginPlay
    MeshMaterial = nullptr;

    // Initialize mesh buffers
    for (int32 i = 0; i < 2; ++i)
    {
        MeshBuffers[i].bNeedsUpdate = false;
    }
}

void UMeshHandlerComponent::OnRegister()
{
    Super::OnRegister();

    // Create procedural mesh component
    MeshComponent = NewObject<UProceduralMeshComponent>(this);
    if (!MeshComponent)
    {
        UE_LOG(LogMeshHandlerComponent, Error,
            TEXT("MeshHandler Failed to create ProceduralMeshComponent"));
        return;
    }
    MeshComponent->SetUsingAbsoluteLocation(true);
    MeshComponent->SetUsingAbsoluteRotation(true);
    MeshComponent->SetUsingAbsoluteScale(true);
    MeshComponent->SetWorldTransform(FTransform::Identity);
    
    MeshComponent->RegisterComponent();
    
    MeshComponent->SetVisibility(true);
    MeshComponent->bVisibleInSceneCaptureOnly = false;
    
    // Optimize for frequent updates
    MeshComponent->SetCollisionEnabled(ECollisionEnabled::NoCollision);
    MeshComponent->SetTranslucentSortPriority(100);
    MeshComponent->SetCastShadow(false);
    MeshComponent->SetMobility(EComponentMobility::Movable);
    MeshComponent->bUseAsyncCooking = true;
    MeshComponent->bReceivesDecals = false;
    
    // Load and set material
    FString MaterialPath =
        TEXT("/VCCSim/Materials/M_Dynamic_mesh.M_Dynamic_mesh");
    MeshMaterial = Cast<UMaterialInterface>(StaticLoadObject(
        UMaterialInterface::StaticClass(), nullptr, *MaterialPath));
    
    if (MeshMaterial)
    {
        MeshComponent->SetMaterial(0, MeshMaterial);
    }
    else
    {
        UE_LOG(LogMeshHandlerComponent, Error,
            TEXT("MeshHandler Failed to load material"));
    }

    // Set up timer for mesh updates
    if (GetWorld())
    {
        GetWorld()->GetTimerManager().SetTimer(
            UpdateTimerHandle,
            this,
            &UMeshHandlerComponent::UpdateMeshInternal,
            0.0333f,
            true
        );
    }
    else
    {
        UE_LOG(LogMeshHandlerComponent, Error,
            TEXT("World not available in OnRegister"));
    }
    
}

void UMeshHandlerComponent::EndPlay(const EEndPlayReason::Type EndPlayReason)
{
    if (GetWorld())
    {
        GetWorld()->GetTimerManager().ClearTimer(UpdateTimerHandle);
    }
    Super::EndPlay(EndPlayReason);
}

void UMeshHandlerComponent::UpdateMeshFromGRPC(
    const uint8* MeshData, uint32 DataSize, const FTransform& Transform)
{
    // Only lock when accessing the write buffer
    const int32 WriteBufferIndex = 1 - CurrentBufferIndex;
    
    {
        FScopeLock Lock(&MeshUpdateLock);
        if (MeshBuffers[WriteBufferIndex].bNeedsUpdate)
        {
            UE_LOG(LogMeshHandlerComponent, Warning,
                TEXT("Mesh buffer is still being processed. "
                     "Skipping update."));
            return;
        }
    }
    
    FMeshData& WriteBuffer = MeshBuffers[WriteBufferIndex];
    
    WriteBuffer.Vertices.Empty();
    WriteBuffer.Normals.Empty();
    WriteBuffer.Triangles.Empty();

    // Parse and validate binary mesh via shared UFMeshManager::ProcessMeshData
    TArray<FVector> BaseVertices;
    TArray<FVector> BaseNormals;
    TArray<int32> BaseTriangles;
    if (!UFMeshManager::ProcessMeshData(MeshData, DataSize, BaseVertices, BaseNormals, BaseTriangles))
    {
        return;
    }

    // Now create the extruded mesh
    const float ExtrusionDepth = 5.0f;
    const int32 NumVertices = BaseVertices.Num();

    WriteBuffer.Vertices.Reserve(NumVertices * 2);
    WriteBuffer.Normals.Reserve(NumVertices * 2);
    WriteBuffer.Triangles.Reserve(BaseTriangles.Num() * 2 + NumVertices * 6);

    for (int32 i = 0; i < NumVertices; ++i)
    {
        WriteBuffer.Vertices.Add(BaseVertices[i]);
        WriteBuffer.Normals.Add(BaseNormals[i]);

        WriteBuffer.Vertices.Add(BaseVertices[i] + (BaseNormals[i] * ExtrusionDepth));
        WriteBuffer.Normals.Add(BaseNormals[i]);
    }

    for (int32 i = 0; i < BaseTriangles.Num(); i += 3)
    {
        int32 i0 = BaseTriangles[i] * 2;
        int32 i1 = BaseTriangles[i + 1] * 2;
        int32 i2 = BaseTriangles[i + 2] * 2;

        WriteBuffer.Triangles.Add(i0);
        WriteBuffer.Triangles.Add(i1);
        WriteBuffer.Triangles.Add(i2);

        WriteBuffer.Triangles.Add(i0 + 1);
        WriteBuffer.Triangles.Add(i2 + 1);
        WriteBuffer.Triangles.Add(i1 + 1);
    }

    for (int32 i = 0; i < BaseTriangles.Num(); i += 3)
    {
        int32 i0 = BaseTriangles[i] * 2;
        int32 i1 = BaseTriangles[i + 1] * 2;
        int32 i2 = BaseTriangles[i + 2] * 2;

        WriteBuffer.Triangles.Add(i0);
        WriteBuffer.Triangles.Add(i0 + 1);
        WriteBuffer.Triangles.Add(i1);

        WriteBuffer.Triangles.Add(i1);
        WriteBuffer.Triangles.Add(i0 + 1);
        WriteBuffer.Triangles.Add(i1 + 1);

        WriteBuffer.Triangles.Add(i1);
        WriteBuffer.Triangles.Add(i1 + 1);
        WriteBuffer.Triangles.Add(i2);

        WriteBuffer.Triangles.Add(i2);
        WriteBuffer.Triangles.Add(i1 + 1);
        WriteBuffer.Triangles.Add(i2 + 1);

        WriteBuffer.Triangles.Add(i2);
        WriteBuffer.Triangles.Add(i2 + 1);
        WriteBuffer.Triangles.Add(i0);

        WriteBuffer.Triangles.Add(i0);
        WriteBuffer.Triangles.Add(i2 + 1);
        WriteBuffer.Triangles.Add(i0 + 1);
    }
    
    WriteBuffer.Transform = Transform;
    
    {
        FScopeLock Lock(&MeshUpdateLock);
        WriteBuffer.bNeedsUpdate = true;
    }
}

void UMeshHandlerComponent::UpdateMeshInternal()
{
    bool needsSwap = false;
    {
        FScopeLock Lock(&MeshUpdateLock);
        if (MeshBuffers[1 - CurrentBufferIndex].bNeedsUpdate)
        {
            needsSwap = true;
            // Swap buffers
            CurrentBufferIndex = 1 - CurrentBufferIndex;
        }
    }

    if (!needsSwap)
    {
        return;
    }
    
    FMeshData& ActiveBuffer = MeshBuffers[CurrentBufferIndex];

    // Ensure we have valid mesh component before proceeding
    if (!MeshComponent)
    {
        UE_LOG(LogMeshHandlerComponent, Error, TEXT("MeshComponent is null during update!"));
        return;
    }

    if (!bIsFirstMesh)
    {
        MeshComponent->ClearMeshSection(0);
    }
    
    MeshComponent->CreateMeshSection_LinearColor(
        0,
        ActiveBuffer.Vertices,
        ActiveBuffer.Triangles,
        ActiveBuffer.Normals,
        EmptyUVs,
        EmptyColors,
        EmptyTangents,
        false
    );

    bIsFirstMesh = false;

    // Mark buffer as processed
    {
        FScopeLock Lock(&MeshUpdateLock);
        ActiveBuffer.bNeedsUpdate = false;
    }
}
