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
#include "Components/ActorComponent.h"
#include "ProceduralMeshComponent.h"
#include <atomic>
#include "MeshManager.generated.h"

struct FVCCSimConfig;
struct FMeshHeader;
struct FCompactVertex;

// Structure to hold mesh data for processing
USTRUCT()
struct FMeshBufferData
{
    GENERATED_BODY()

    TArray<FVector> Vertices;
    TArray<FVector> Normals;
    TArray<int32> Triangles;
    TArray<FVector2D> UVs;
    FTransform Transform;
    bool bNeedsUpdate;
    TSharedPtr<std::atomic<bool>> ProcessingTaskComplete;

    FMeshBufferData() : bNeedsUpdate(false) {}
};

// Structure to track each mesh instance
USTRUCT()
struct FMeshInstance
{
    GENERATED_BODY()

    UPROPERTY()
    UProceduralMeshComponent* MeshComponent;
    
    FMeshBufferData MeshBuffers[2];
    int32 CurrentBufferIndex;
    bool bIsFirstMesh;
    bool bIsActive;

    FMeshInstance() 
        : MeshComponent(nullptr)
        , CurrentBufferIndex(0)
        , bIsFirstMesh(true)
        , bIsActive(false) 
    {}
};

UCLASS()
class VCCSIM_API UFMeshManager : public UObject
{
    GENERATED_BODY()

public:
    UFMeshManager();
    void RConfigure(const FVCCSimConfig& Config);

    // GRPC Call interfaces
    int32 AddGlobalMesh();
    bool RemoveGlobalMesh(int32 MeshID);
    bool UpdateMesh(int32 MeshID, const uint8* MeshData,
        uint32 DataSize, const FTransform& Transform);
    
    // Clear all meshes (useful for cleanup)
    void ClearAllMeshes();

    // Material used for all meshes
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "VCCSim|MeshManager")
    UMaterialInterface* MeshMaterial;
    
    // Update interval for mesh rendering (in seconds)
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "VCCSim|MeshManager")
    float MeshUpdateInterval = 1.f / 30.f;

    static bool ProcessMeshData(const uint8* MeshData, uint32 DataSize, 
    TArray<FVector>& OutVertices, TArray<FVector>& OutNormals, 
    TArray<int32>& OutTriangles);

protected:
    UPROPERTY()
    TMap<int32, UProceduralMeshComponent*> MeshComponents;
    TMap<int32, TSharedPtr<FMeshInstance>> MeshInstanceData;
    TMap<int32, TSharedPtr<FCriticalSection>> MeshUpdateLocks;
    
    // Counter for generating unique mesh IDs
    int32 NextMeshID = 1;
    
    // Thread safety for mesh operations
    FCriticalSection MeshMapLock;
    
    UPROPERTY()
    AActor* OwnerActor = nullptr;
    FTimerHandle UpdateTimerHandle;
    
    UProceduralMeshComponent* CreateProceduralMeshComponent();
    
    FMeshInstance* FindMeshInstance(int32 MeshID);
    
    // Internal update method called by timer
    void UpdateMeshesInternal();
    
    static void CalculateVertexNormals(const TArray<FVector>& InVertices, 
        const TArray<int32>& InTriangles, TArray<FVector>& OutNormals);

private:
    int32 AddGlobalMeshInternal();
    bool RemoveGlobalMeshInternal(int32 MeshID);
};

class FMeshProcessingWorker : public FNonAbandonableTask
{
public:
    FMeshProcessingWorker(const uint8* InMeshData, uint32 InDataSize, 
                        TSharedPtr<FMeshInstance> InInstance,
                        int32 InWriteBufferIndex,
                        TSharedPtr<std::atomic<bool>> InProcessingComplete)
        : DataSize(InDataSize)
        , Instance(MoveTemp(InInstance))
        , WriteBufferIndex(InWriteBufferIndex)
        , ProcessingComplete(MoveTemp(InProcessingComplete))
    {
        // Make a deep copy of the mesh data to avoid lifetime issues
        DataCopy.AddUninitialized(DataSize);
        FMemory::Memcpy(DataCopy.GetData(), InMeshData, DataSize);
    }

    void DoWork()
    {
        if (Instance.IsValid())
        {
            FMeshBufferData& Buf = Instance->MeshBuffers[WriteBufferIndex];
            UFMeshManager::ProcessMeshData(
                DataCopy.GetData(), DataSize, Buf.Vertices, Buf.Normals, Buf.Triangles);
        }
        if (ProcessingComplete.IsValid())
        {
            ProcessingComplete->store(true, std::memory_order_release);
        }
    }

    FORCEINLINE TStatId GetStatId() const
    {
        RETURN_QUICK_DECLARE_CYCLE_STAT(FMeshProcessingWorker,
            STATGROUP_ThreadPoolAsyncTasks);
    }

private:
    uint32 DataSize;
    TArray<uint8> DataCopy;
    TSharedPtr<FMeshInstance> Instance;
    int32 WriteBufferIndex = 0;
    TSharedPtr<std::atomic<bool>> ProcessingComplete;
};