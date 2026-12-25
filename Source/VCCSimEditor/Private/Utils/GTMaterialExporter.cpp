#include "Utils/GTMaterialExporter.h"
#include "Utils/VCCSimUIHelpers.h"
#include "IO/GLTFUtils.h"
#include "Engine/StaticMeshActor.h"
#include "Engine/StaticMesh.h"
#include "Components/StaticMeshComponent.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "EngineUtils.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/SecureHash.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonWriter.h"
#include "Materials/MaterialInterface.h"
#include "Materials/Material.h"
#include "HAL/PlatformFileManager.h"
#include "Misc/ScopedSlowTask.h"
#include "Misc/ScopeExit.h"
#include "Exporters/GLTFExporter.h"
#include "Options/GLTFExportOptions.h"
#include "UObject/StrongObjectPtr.h"
#include "Components/DynamicMeshComponent.h"
#include "UDynamicMesh.h"
#include "DynamicMesh/DynamicMesh3.h"
#include "DynamicMeshToMeshDescription.h"
#include "StaticMeshAttributes.h"
#include "MeshDescription.h"
#include "Pawns/FlashPawn.h"
#include "Pawns/SimLookAtPath.h"

DEFINE_LOG_CATEGORY_STATIC(LogGTMaterialExporter, Log, All);

namespace
{
    TArray<TSharedPtr<FJsonValue>> MakeVec3Json(const FVector& V)
    {
        return {
            MakeShareable(new FJsonValueNumber(V.X)),
            MakeShareable(new FJsonValueNumber(V.Y)),
            MakeShareable(new FJsonValueNumber(V.Z))
        };
    }

    FString SanitizeFolderName(const FString& RawLabel)
    {
        FString Clean = RawLabel;
        static const TCHAR InvalidChars[] = { TEXT(':'), TEXT('/'), TEXT('\\'), TEXT('*'), TEXT('?'), TEXT('"'), TEXT('<'), TEXT('>'), TEXT('|') };
        for (TCHAR C : InvalidChars)
        {
            Clean.ReplaceCharInline(C, TEXT('_'));
        }
        Clean.TrimStartAndEndInline();
        return Clean.IsEmpty() ? TEXT("UnnamedActor") : Clean;
    }
}

FGTMaterialExporter::FGTMaterialExporter() {}

bool FGTMaterialExporter::HasExportableMeshMaterials(const AActor* Actor)
{
    if (!Actor) return false;

    TArray<UStaticMeshComponent*> MeshComps;
    Actor->GetComponents<UStaticMeshComponent>(MeshComps);
    for (UStaticMeshComponent* MC : MeshComps)
    {
        if (MC && MC->GetStaticMesh() && MC->GetNumMaterials() > 0)
        {
            return true;
        }
    }
    return false;
}

bool FGTMaterialExporter::HasExportableMeshGeometry(const AActor* Actor)
{
    if (!Actor) return false;
    if (HasExportableMeshMaterials(Actor)) return true;

    TArray<UDynamicMeshComponent*> DynComps;
    Actor->GetComponents<UDynamicMeshComponent>(DynComps);
    for (UDynamicMeshComponent* DMC : DynComps)
    {
        if (!DMC) continue;
        UDynamicMesh* DynObj = DMC->GetDynamicMesh();
        if (DynObj && DynObj->GetTriangleCount() > 0)
        {
            return true;
        }
    }
    return false;
}

UStaticMesh* FGTMaterialExporter::BuildStaticMeshFromDynamic(UDynamicMeshComponent* DMC)
{
    if (!DMC) return nullptr;
    UDynamicMesh* DynObj = DMC->GetDynamicMesh();
    if (!DynObj || DynObj->GetTriangleCount() == 0) return nullptr;

    FMeshDescription MeshDesc;
    FStaticMeshAttributes Attributes(MeshDesc);
    Attributes.Register();

    DynObj->ProcessMesh([&MeshDesc](const UE::Geometry::FDynamicMesh3& ReadMesh)
    {
        FDynamicMeshToMeshDescription Converter;
        Converter.Convert(&ReadMesh, MeshDesc, /*bCopyTangents=*/true);
    });

    if (MeshDesc.Vertices().Num() == 0 || MeshDesc.Triangles().Num() == 0)
        return nullptr;

    UStaticMesh* StaticMesh = NewObject<UStaticMesh>(GetTransientPackage(), NAME_None, RF_Transient);
    StaticMesh->NeverStream = true;

    // Mirror the component's material slots so per-slot is_glass classification survives.
    const int32 NumMats = FMath::Max(DMC->GetNumMaterials(), 1);
    for (int32 i = 0; i < NumMats; ++i)
    {
        UMaterialInterface* Mat = DMC->GetMaterial(i);
        if (!Mat) Mat = UMaterial::GetDefaultMaterial(MD_Surface);
        StaticMesh->GetStaticMaterials().Add(FStaticMaterial(Mat, *FString::Printf(TEXT("Slot_%d"), i)));
    }

    StaticMesh->bAllowCPUAccess = true;

    UStaticMesh::FBuildMeshDescriptionsParams BuildParams;
    BuildParams.bBuildSimpleCollision = false;
    BuildParams.bFastBuild = false;
    BuildParams.bCommitMeshDescription = true;
    BuildParams.bAllowCpuAccess = true;

    TArray<const FMeshDescription*> Descriptions;
    Descriptions.Add(&MeshDesc);
    if (!StaticMesh->BuildFromMeshDescriptions(Descriptions, BuildParams))
        return nullptr;

    return StaticMesh;
}

bool FGTMaterialExporter::IsGlassMaterial(const UMaterialInterface* Mat)
{
    if (!Mat) return false;

    // Match material asset name rather than full package path so unrelated opaque assets
    // stored under folders like /Game/Interior/... are not misclassified as glass.
    const FString Name = Mat->GetName().ToLower();
    static const TCHAR* GlassTokens[] = {
        TEXT("window"), TEXT("glass"), TEXT("interior")
    };
    for (const TCHAR* Token : GlassTokens)
    {
        if (Name.Contains(Token)) return true;
    }

    if (Mat->GetBlendMode() == BLEND_Translucent) return true;
    if (Mat->GetShadingModels().HasShadingModel(MSM_ThinTranslucent)) return true;
    return false;
}

bool FGTMaterialExporter::IsCaptureInfraActor(const AActor* Actor)
{
    if (!Actor) return true;
    // Our own capture / visualization infrastructure — never a scene target.
    return Actor->IsA<AFlashPawn>() || Actor->IsA<AVCCSimLookAtPath>();
}

bool FGTMaterialExporter::WriteManifest(
    AActor* Actor,
    const FString& Label,
    const FString& SceneName,
    int32 TextureResolution,
    const FString& ActorDir)
{
    FGLTFMeshData GltfData;
    if (!FGLTFUtils::LoadMeshData(ActorDir / TEXT("mesh.gltf"), GltfData))
    {
        UE_LOG(LogGTMaterialExporter, Warning, TEXT("GT Manifest '%s': cannot read or parse mesh.gltf"), *Label);
        return false;
    }

    TSharedPtr<FJsonObject> Root = MakeShareable(new FJsonObject);
    Root->SetStringField(TEXT("label"), Label);
    Root->SetStringField(TEXT("scene_name"), SceneName);
    Root->SetStringField(TEXT("exported_at"), FDateTime::Now().ToString());
    Root->SetStringField(TEXT("gltf_file"), TEXT("mesh.gltf"));
    Root->SetNumberField(TEXT("texture_resolution"), TextureResolution);

    {
        TSharedPtr<FJsonObject> T = MakeShareable(new FJsonObject);
        const FRotator Rot = Actor->GetActorRotation();
        T->SetArrayField(TEXT("location"), MakeVec3Json(Actor->GetActorLocation()));
        T->SetArrayField(TEXT("rotation"), TArray<TSharedPtr<FJsonValue>>{
            MakeShareable(new FJsonValueNumber(Rot.Pitch)),
            MakeShareable(new FJsonValueNumber(Rot.Yaw)),
            MakeShareable(new FJsonValueNumber(Rot.Roll))
        });
        T->SetArrayField(TEXT("scale"), MakeVec3Json(Actor->GetActorScale3D()));
        Root->SetObjectField(TEXT("ue_transform"), T);
    }

    {
        FVector Origin, Extent;
        Actor->GetActorBounds(false, Origin, Extent);
        TSharedPtr<FJsonObject> AABB = MakeShareable(new FJsonObject);
        AABB->SetArrayField(TEXT("min"), MakeVec3Json(Origin - Extent));
        AABB->SetArrayField(TEXT("max"), MakeVec3Json(Origin + Extent));
        Root->SetObjectField(TEXT("world_aabb_ue"), AABB);
    }

    TArray<UMaterialInterface*> Materials;
    TMap<FString, UMaterialInterface*> MaterialsByName;
    {
        TArray<UStaticMeshComponent*> MeshComps;
        Actor->GetComponents<UStaticMeshComponent>(MeshComps);
        for (UStaticMeshComponent* MC : MeshComps)
        {
            if (!MC || !MC->GetStaticMesh()) continue;
            for (int32 m = 0; m < MC->GetNumMaterials(); ++m)
            {
                UMaterialInterface* Mat = MC->GetMaterial(m);
                Materials.Add(Mat);
                if (Mat)
                {
                    MaterialsByName.FindOrAdd(Mat->GetName(), Mat);
                }
            }
        }
    }

    TArray<TSharedPtr<FJsonValue>> SlotsArray;

    for (int32 PrimIdx = 0; PrimIdx < GltfData.PrimToMaterial.Num(); ++PrimIdx)
    {
        const int32 MatIdx = GltfData.PrimToMaterial[PrimIdx];

        TSharedPtr<FJsonObject> Slot = MakeShareable(new FJsonObject);
        Slot->SetNumberField(TEXT("slot"), PrimIdx);

        // Match glTF material name against UE materials first so multi-section meshes or
        // omitted empty slots do not shift material_name / is_glass onto the wrong primitive.
        UMaterialInterface* MatchedMat = nullptr;
        FString GltfMatName;
        if (GltfData.Materials.IsValidIndex(MatIdx))
        {
            GltfMatName = GltfData.Materials[MatIdx].Name;
            if (!GltfMatName.IsEmpty())
            {
                if (UMaterialInterface** ByName = MaterialsByName.Find(GltfMatName))
                {
                    MatchedMat = *ByName;
                }
            }
        }
        if (!MatchedMat && Materials.IsValidIndex(MatIdx))
        {
            MatchedMat = Materials[MatIdx];
        }
        if (!MatchedMat && Materials.IsValidIndex(PrimIdx))
        {
            MatchedMat = Materials[PrimIdx];
        }

        const FString MatName = MatchedMat ? MatchedMat->GetName() : GltfMatName;
        const bool bIsGlass = MatchedMat ? IsGlassMaterial(MatchedMat) : false;
        Slot->SetStringField(TEXT("material_name"), MatName);
        Slot->SetBoolField(TEXT("is_glass"), bIsGlass);

        if (MatIdx >= 0 && MatIdx < GltfData.Materials.Num())
        {
            const FGLTFMeshData::FMaterialTextures& MatTex = GltfData.Materials[MatIdx];
            if (!MatTex.BaseColor.IsEmpty())
                Slot->SetStringField(TEXT("basecolor"), MatTex.BaseColor);
            if (!MatTex.MetallicRoughness.IsEmpty())
                Slot->SetStringField(TEXT("metallic_roughness"), MatTex.MetallicRoughness);
            if (!MatTex.Normal.IsEmpty())
                Slot->SetStringField(TEXT("normal"), MatTex.Normal);
            if (!MatTex.Occlusion.IsEmpty())
                Slot->SetStringField(TEXT("occlusion"), MatTex.Occlusion);
        }

        SlotsArray.Add(MakeShareable(new FJsonValueObject(Slot)));
    }

    Root->SetArrayField(TEXT("slots"), SlotsArray);

    FString JsonStr;
    TSharedRef<TJsonWriter<>> Writer = TJsonWriterFactory<>::Create(&JsonStr);
    FJsonSerializer::Serialize(Root.ToSharedRef(), Writer);
    return FFileHelper::SaveStringToFile(JsonStr, *(ActorDir / TEXT("manifest.json")));
}

bool FGTMaterialExporter::RunExport(
    const TArray<FString>& ActorLabels,
    UWorld* World,
    const FString& BaseDir,
    const FString& SceneName,
    int32 TextureResolution,
    const FString& Signature,
    bool bBakeTextures,
    FSimpleDelegate OnComplete)
{
    if (bExportInProgress)
    {
        OnComplete.ExecuteIfBound();
        return false;
    }

    bExportInProgress = true;
    FSimpleDelegate Wrapped = FSimpleDelegate::CreateLambda([this, OnComplete]()
    {
        bExportInProgress = false;
        OnComplete.ExecuteIfBound();
    });

    const bool bOk = ExportMaterials(ActorLabels, World, BaseDir, SceneName,
        TextureResolution, Signature, bBakeTextures, Wrapped);
    bExportInProgress = false;
    return bOk;
}

bool FGTMaterialExporter::ExportMaterials(
    const TArray<FString>& ActorLabels,
    UWorld* World,
    const FString& BaseDir,
    const FString& SceneName,
    int32 TextureResolution,
    const FString& Signature,
    bool bBakeTextures,
    FSimpleDelegate OnComplete)
{
    if (!World)
    {
        const FString Msg = TEXT("GT Exporter: World is not valid.");
        UE_LOG(LogGTMaterialExporter, Error, TEXT("%s"), *Msg);
        FVCCSimUIHelpers::ShowNotification(Msg, true);
        OnComplete.ExecuteIfBound();
        return false;
    }

    FPlatformFileManager::Get().GetPlatformFile().CreateDirectoryTree(*BaseDir);

    TMap<FString, AActor*> LabelMap;
    for (TActorIterator<AActor> It(World); It; ++It)
        if (AActor* A = *It) LabelMap.Add(A->GetActorLabel(), A);

    TArray<AActor*> Actors;
    TArray<FString> Labels;
    TArray<AActor*> TempDynamicActors;

    for (const FString& Label : ActorLabels)
    {
        AActor** Found = LabelMap.Find(Label);
        if (!Found)
        {
            UE_LOG(LogGTMaterialExporter, Warning, TEXT("GT Export: actor '%s' not found"), *Label);
            continue;
        }
        const bool bHasStatic = HasExportableMeshMaterials(*Found);
        if (bHasStatic)
        {
            Actors.Add(*Found);
            Labels.Add(Label);
        }

        // Convert any dynamic mesh components (e.g. ADynamicMeshActor roofs) to transient
        // static-mesh actors so they export cleanly even if the actor also owns static meshes.
        TArray<UDynamicMeshComponent*> DynComps;
        (*Found)->GetComponents<UDynamicMeshComponent>(DynComps);
        int32 Converted = 0;
        for (int32 di = 0; di < DynComps.Num(); ++di)
        {
            UStaticMesh* SM = BuildStaticMeshFromDynamic(DynComps[di]);
            if (!SM) continue;

            FActorSpawnParameters SpawnParams;
            SpawnParams.ObjectFlags |= RF_Transient;
            SpawnParams.SpawnCollisionHandlingOverride = ESpawnActorCollisionHandlingMethod::AlwaysSpawn;
            AStaticMeshActor* Temp = World->SpawnActor<AStaticMeshActor>(
                AStaticMeshActor::StaticClass(), DynComps[di]->GetComponentTransform(), SpawnParams);
            if (!Temp) continue;

            Temp->SetMobility(EComponentMobility::Movable);
            if (UStaticMeshComponent* MC = Temp->GetStaticMeshComponent())
                MC->SetStaticMesh(SM);
            Temp->SetActorEnableCollision(false);
            Temp->SetActorHiddenInGame(true);

            const FString OutLabel = (bHasStatic || DynComps.Num() > 1)
                ? FString::Printf(TEXT("%s_dyn%d"), *Label, di)
                : Label;
            Temp->SetActorLabel(OutLabel);
            Actors.Add(Temp);
            Labels.Add(OutLabel);
            TempDynamicActors.Add(Temp);
            ++Converted;
        }
        if (!bHasStatic && Converted == 0)
        {
            UE_LOG(LogGTMaterialExporter, Warning,
                TEXT("GT Export: actor '%s' has no exportable static or dynamic mesh, skipped"), *Label);
        }
    }

    ON_SCOPE_EXIT
    {
        for (AActor* TempActor : TempDynamicActors)
        {
            if (IsValid(TempActor))
            {
                World->DestroyActor(TempActor);
            }
        }
    };

    if (Actors.IsEmpty())
    {
        const FString Msg = TEXT("No valid actors with materials to export.");
        UE_LOG(LogGTMaterialExporter, Warning, TEXT("%s"), *Msg);
        FVCCSimUIHelpers::ShowNotification(Msg, true);
        OnComplete.ExecuteIfBound();
        return false;
    }

    // Root Options with TStrongObjectPtr so GC triggered during long SlowTask export loops cannot collect it.
    TStrongObjectPtr<UGLTFExportOptions> Options(NewObject<UGLTFExportOptions>());
    Options->ExportUniformScale = 0.01f;
    if (bBakeTextures)
    {
        Options->BakeMaterialInputs = EGLTFMaterialBakeMode::Simple;
        Options->DefaultMaterialBakeSize.X = TextureResolution;
        Options->DefaultMaterialBakeSize.Y = TextureResolution;
        Options->DefaultMaterialBakeSize.bAutoDetect = false;
        Options->TextureImageFormat = EGLTFTextureImageFormat::PNG;
    }
    else
    {
        Options->BakeMaterialInputs = EGLTFMaterialBakeMode::Disabled;
    }
    Options->bExportLights = false;
    Options->bExportCameras = false;
    Options->bExportAnimationSequences = false;
    Options->bExportLevelSequences = false;
    Options->DefaultLevelOfDetail = 0;

    if (bBakeTextures)
    {
        const FString GltfPath = BaseDir / TEXT("scene.gltf");
        const TSet<AActor*> SelectedActors(Actors);
        FGLTFExportMessages Messages;

        FScopedSlowTask SceneTask(1.0f, FText::FromString(FString::Printf(
            TEXT("Exporting textured scene (%d actors)..."), Actors.Num())));
        SceneTask.MakeDialog(false);
        SceneTask.EnterProgressFrame(1.0f);

        const bool bSceneOk = UGLTFExporter::ExportToGLTF(World, GltfPath, Options.Get(), SelectedActors, Messages);

        for (const FString& W : Messages.Warnings)
            UE_LOG(LogGTMaterialExporter, Warning, TEXT("GLTF scene: %s"), *W);
        for (const FString& E : Messages.Errors)
            UE_LOG(LogGTMaterialExporter, Error, TEXT("GLTF scene: %s"), *E);

        if (!bSceneOk)
        {
            UE_LOG(LogGTMaterialExporter, Error, TEXT("Textured scene export failed -> %s"), *GltfPath);
            OnComplete.ExecuteIfBound();
            return false;
        }

        TSharedPtr<FJsonObject> SceneRoot = MakeShareable(new FJsonObject);
        SceneRoot->SetStringField(TEXT("scene_name"), SceneName);
        SceneRoot->SetStringField(TEXT("exported_at"), FDateTime::Now().ToString());
        SceneRoot->SetStringField(TEXT("signature"), Signature);
        SceneRoot->SetStringField(TEXT("gltf_file"), TEXT("scene.gltf"));
        SceneRoot->SetNumberField(TEXT("texture_resolution"), TextureResolution);

        TArray<TSharedPtr<FJsonValue>> ActorsJson;
        for (int32 i = 0; i < Actors.Num(); ++i)
        {
            const AActor* Actor = Actors[i];
            const FRotator Rot = Actor->GetActorRotation();
            FVector Origin, Extent;
            Actor->GetActorBounds(false, Origin, Extent);

            TSharedPtr<FJsonObject> A = MakeShareable(new FJsonObject);
            A->SetStringField(TEXT("label"), Labels[i]);
            A->SetArrayField(TEXT("location"), MakeVec3Json(Actor->GetActorLocation()));
            A->SetArrayField(TEXT("rotation"), MakeVec3Json(FVector(Rot.Pitch, Rot.Yaw, Rot.Roll)));
            A->SetArrayField(TEXT("scale"), MakeVec3Json(Actor->GetActorScale3D()));
            A->SetArrayField(TEXT("aabb_min"), MakeVec3Json(Origin - Extent));
            A->SetArrayField(TEXT("aabb_max"), MakeVec3Json(Origin + Extent));
            ActorsJson.Add(MakeShareable(new FJsonValueObject(A)));
        }
        SceneRoot->SetArrayField(TEXT("actors"), ActorsJson);

        FString SceneJson;
        TSharedRef<TJsonWriter<>> SceneWriter = TJsonWriterFactory<>::Create(&SceneJson);
        FJsonSerializer::Serialize(SceneRoot.ToSharedRef(), SceneWriter);
        FFileHelper::SaveStringToFile(SceneJson, *(BaseDir / TEXT("manifest.json")));

        UE_LOG(LogGTMaterialExporter, Log, TEXT("Textured scene export done: %d actors -> %s"),
            Actors.Num(), *GltfPath);
        OnComplete.ExecuteIfBound();
        return true;
    }

    int32 SuccessCount = 0;
    bool bCancelled = false;
    TArray<FString> ExportedLabels;
    FScopedSlowTask SlowTask(Actors.Num(), FText::FromString(TEXT("Exporting GT materials...")));
    SlowTask.MakeDialog(true);

    for (int32 i = 0; i < Actors.Num(); ++i)
    {
        const FString& Label = Labels[i];
        AActor* Actor = Actors[i];

        SlowTask.EnterProgressFrame(1.0f, FText::FromString(FString::Printf(TEXT("Exporting: %s (%d/%d)"), *Label, i + 1, Actors.Num())));
        if (SlowTask.ShouldCancel())
        {
            bCancelled = true;
            UE_LOG(LogGTMaterialExporter, Warning, TEXT("GT Export cancelled by user after %d/%d actors"), i, Actors.Num());
            break;
        }

        const FString FolderName = SanitizeFolderName(Label);
        const FString ActorDir = BaseDir / FolderName;
        IFileManager::Get().MakeDirectory(*ActorDir, true);
        const FString GltfPath = ActorDir / TEXT("mesh.gltf");

        TSet<AActor*> SelectedActors = { Actor };
        FGLTFExportMessages Messages;
        const bool bExportOk = UGLTFExporter::ExportToGLTF(World, GltfPath, Options.Get(), SelectedActors, Messages);

        for (const FString& W : Messages.Warnings)
            UE_LOG(LogGTMaterialExporter, Warning, TEXT("GLTF '%s': %s"), *Label, *W);
        for (const FString& E : Messages.Errors)
            UE_LOG(LogGTMaterialExporter, Error, TEXT("GLTF '%s': %s"), *Label, *E);

        if (!bExportOk)
        {
            UE_LOG(LogGTMaterialExporter, Warning, TEXT("GT Export '%s': GLTFExporter failed"), *Label);
            continue;
        }

        const bool bManifestOk = WriteManifest(Actor, Label, SceneName, TextureResolution, ActorDir);
        if (!bManifestOk)
        {
            UE_LOG(LogGTMaterialExporter, Warning, TEXT("GT Export '%s': manifest write failed"), *Label);
        }
        else
        {
            ++SuccessCount;
            ExportedLabels.Add(FolderName);
        }
    }

    const int32 Total = Actors.Num();
    const bool bAllSucceeded = !bCancelled && (SuccessCount == Total) && (SuccessCount > 0);
    if (bAllSucceeded)
    {
        TSharedPtr<FJsonObject> SceneRoot = MakeShareable(new FJsonObject);
        SceneRoot->SetStringField(TEXT("scene_name"), SceneName);
        SceneRoot->SetStringField(TEXT("exported_at"), FDateTime::Now().ToString());
        SceneRoot->SetStringField(TEXT("signature"), Signature);
        TArray<TSharedPtr<FJsonValue>> ActorsJson;
        for (const FString& ExportedLabel : ExportedLabels)
        {
            TSharedPtr<FJsonObject> A = MakeShareable(new FJsonObject);
            A->SetStringField(TEXT("label"), ExportedLabel);
            ActorsJson.Add(MakeShareable(new FJsonValueObject(A)));
        }
        SceneRoot->SetArrayField(TEXT("actors"), ActorsJson);
        FString SceneJson;
        TSharedRef<TJsonWriter<>> SceneWriter = TJsonWriterFactory<>::Create(&SceneJson);
        FJsonSerializer::Serialize(SceneRoot.ToSharedRef(), SceneWriter);
        FFileHelper::SaveStringToFile(SceneJson, *(BaseDir / TEXT("manifest.json")));
    }

    const FString Msg = bAllSucceeded
        ? FString::Printf(TEXT("GT export done: %d/%d actors -> %s"), SuccessCount, Total, *BaseDir)
        : FString::Printf(TEXT("GT export %s: %d/%d succeeded -> %s"),
            bCancelled ? TEXT("cancelled") : TEXT("completed with errors"), SuccessCount, Total, *BaseDir);
    UE_LOG(LogGTMaterialExporter, Log, TEXT("%s"), *Msg);
    FVCCSimUIHelpers::ShowNotification(Msg, !bAllSucceeded);
    OnComplete.ExecuteIfBound();
    return bAllSucceeded;
}

FString FGTMaterialExporter::ComputeSignature(
    UWorld* World,
    const TArray<FString>& SeedLabels,
    const FString& SceneName,
    int32 TextureResolution)
{
    if (!World)
    {
        return FString();
    }

    TMap<FString, AActor*> LabelMap;
    for (TActorIterator<AActor> It(World); It; ++It)
        if (AActor* A = *It) LabelMap.Add(A->GetActorLabel(), A);

    TArray<FString> Sorted = SeedLabels;
    Sorted.Sort();

    FString Canon = FString::Printf(
        TEXT("scene=%s;res=%d"), *SceneName, TextureResolution);

    for (const FString& Label : Sorted)
    {
        Canon += TEXT(";A=") + Label;
        AActor** Found = LabelMap.Find(Label);
        if (!Found || !*Found)
        {
            Canon += TEXT("|missing");
            continue;
        }
        AActor* Actor = *Found;
        Canon += TEXT("|loc=") + Actor->GetActorLocation().ToString();
        Canon += TEXT("|rot=") + Actor->GetActorRotation().ToString();
        Canon += TEXT("|scl=") + Actor->GetActorScale3D().ToString();

        TArray<UStaticMeshComponent*> MeshComps;
        Actor->GetComponents<UStaticMeshComponent>(MeshComps);
        for (UStaticMeshComponent* MC : MeshComps)
        {
            if (!MC) continue;
            UStaticMesh* SM = MC->GetStaticMesh();
            Canon += TEXT("|m=") + (SM ? SM->GetPathName() : FString(TEXT("none")));
            if (const UInstancedStaticMeshComponent* ISM = Cast<UInstancedStaticMeshComponent>(MC))
            {
                Canon += FString::Printf(TEXT("|inst=%d"), ISM->GetInstanceCount());
            }
            for (int32 m = 0; m < MC->GetNumMaterials(); ++m)
            {
                UMaterialInterface* Mat = MC->GetMaterial(m);
                Canon += TEXT("|mat=") + (Mat ? Mat->GetPathName() : FString(TEXT("none")));
            }
        }
        TArray<UDynamicMeshComponent*> DynComps;
        Actor->GetComponents<UDynamicMeshComponent>(DynComps);
        for (UDynamicMeshComponent* DMC : DynComps)
        {
            if (!DMC) continue;
            UDynamicMesh* Dyn = DMC->GetDynamicMesh();
            Canon += FString::Printf(TEXT("|dyn=%d"), Dyn ? Dyn->GetTriangleCount() : 0);
            for (int32 m = 0; m < DMC->GetNumMaterials(); ++m)
            {
                UMaterialInterface* Mat = DMC->GetMaterial(m);
                Canon += TEXT("|dmat=") + (Mat ? Mat->GetPathName() : FString(TEXT("none")));
            }
        }
    }

    return FMD5::HashAnsiString(*Canon);
}

FString FGTMaterialExporter::ComputeSceneSignature(UWorld* World)
{
    if (!World)
    {
        return FString();
    }

    TArray<FString> Lines;
    for (TActorIterator<AActor> It(World); It; ++It)
    {
        AActor* Actor = *It;
        if (!Actor || IsCaptureInfraActor(Actor)) continue;

        TArray<UStaticMeshComponent*> MeshComps;   // includes ISM / HISM (subclasses)
        Actor->GetComponents<UStaticMeshComponent>(MeshComps);
        TArray<UDynamicMeshComponent*> DynComps;
        Actor->GetComponents<UDynamicMeshComponent>(DynComps);
        if (MeshComps.Num() == 0 && DynComps.Num() == 0) continue;

        FString Line = Actor->GetActorLabel() + TEXT("|") + Actor->GetActorTransform().ToString();

        for (UStaticMeshComponent* MC : MeshComps)
        {
            if (!MC) continue;
            UStaticMesh* SM = MC->GetStaticMesh();
            Line += TEXT("|sm=") + (SM ? SM->GetPathName() : FString(TEXT("none")));
            if (const UInstancedStaticMeshComponent* ISM = Cast<UInstancedStaticMeshComponent>(MC))
            {
                Line += FString::Printf(TEXT("|inst=%d"), ISM->GetInstanceCount());
            }
            for (int32 m = 0; m < MC->GetNumMaterials(); ++m)
            {
                UMaterialInterface* Mat = MC->GetMaterial(m);
                Line += TEXT("|mat=") + (Mat ? Mat->GetPathName() : FString(TEXT("none")));
            }
        }
        for (UDynamicMeshComponent* DMC : DynComps)
        {
            if (!DMC) continue;
            UDynamicMesh* Dyn = DMC->GetDynamicMesh();
            Line += FString::Printf(TEXT("|dyn=%d"), Dyn ? Dyn->GetTriangleCount() : 0);
            for (int32 m = 0; m < DMC->GetNumMaterials(); ++m)
            {
                UMaterialInterface* Mat = DMC->GetMaterial(m);
                Line += TEXT("|dmat=") + (Mat ? Mat->GetPathName() : FString(TEXT("none")));
            }
        }
        Lines.Add(Line);
    }

    Lines.Sort();   // actor iteration order is not stable; sort for a deterministic hash
    FString Canon;
    for (const FString& L : Lines)
    {
        Canon += L + TEXT("\n");
    }
    return FMD5::HashAnsiString(*Canon);
}

