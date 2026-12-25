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

DEFINE_LOG_CATEGORY_STATIC(LogFlashPawn, Log, All);

#include "Pawns/FlashPawn.h"
#include "Pawns/SimPath.h"

AFlashPawn::AFlashPawn()
{
	PrimaryActorTick.bCanEverTick = true;
	FlashRoot = CreateDefaultSubobject<USceneComponent>(TEXT("FlashRoot"));
	RootComponent = FlashRoot;
}

void AFlashPawn::SetTarget(FVector Location, FRotator Rotation)
{
	TargetLocation = Location;
	TargetRotation = Rotation;
	bUsePath = false;
	bAcqReady = false;
	bUseTarget = true;
}

void AFlashPawn::SetPath(
	const TArray<FVector>& Positions, const TArray<FRotator>& Rotations)
{
	if (Positions.IsEmpty() || Positions.Num() != Rotations.Num())
	{
		UE_LOG(LogFlashPawn, Warning, TEXT("AFlashPawn::SetPath: "
			"Positions and Rotations must be non-empty and have the same length!"));
		return;
	}

	if (!Path)
	{
		if (UWorld* World = GetWorld())
		{
			Path = World->SpawnActor<AVCCSimPath>();
		}
	}
	if (!Path)
	{
		UE_LOG(LogFlashPawn, Warning, TEXT("AFlashPawn::SetPath: Path actor is not available."));
		return;
	}

	Path->SetNewTrajectory(Positions, Rotations);
	bUseTarget = false;
	bAcqReady = false;
	bMoveReady = true;
	bUsePath = true;
	CurrentPathIndex = 0;
}

void AFlashPawn::SetPathPanel(
	const TArray<FVector>& Positions, const TArray<FRotator>& Rotations)
{
	if (Positions.Num() != Rotations.Num())
	{
		UE_LOG(LogFlashPawn, Warning, TEXT("AFlashPawn::SetPathPanel: Positions/Rotations length mismatch (%d vs %d)"),
			Positions.Num(), Rotations.Num());
		return;
	}
	PendingPositions = Positions;
	PendingRotations = Rotations;
	CurrentIndex = 0;
	if (PendingPositions.IsEmpty())
	{
		bAcqReady = false;
		return;
	}
	SetActorLocationAndRotation(
		PendingPositions[CurrentIndex], PendingRotations[CurrentIndex]);
	bAcqReady = true;
}

void AFlashPawn::MoveForward()
{
	if (PendingPositions.IsEmpty() || PendingPositions.Num() != PendingRotations.Num())
	{
		bAcqReady = false;
		return;
	}
	CurrentIndex++;
	if (CurrentIndex >= PendingPositions.Num())
	{
		CurrentIndex = 0;
	}
	SetActorLocationAndRotation(
		PendingPositions[CurrentIndex], PendingRotations[CurrentIndex]);

	bAcqReady = true;
}

void AFlashPawn::MoveBackward()
{
	if (PendingPositions.IsEmpty() || PendingPositions.Num() != PendingRotations.Num())
	{
		bAcqReady = false;
		return;
	}
	CurrentIndex--;
	if (CurrentIndex < 0)
	{
		CurrentIndex = PendingPositions.Num() - 1;
	}
	SetActorLocationAndRotation(
		PendingPositions[CurrentIndex], PendingRotations[CurrentIndex]);

	bAcqReady = true;
}

void AFlashPawn::MoveTo(const int32& Index)
{
	if (PendingPositions.IsEmpty() || PendingPositions.Num() != PendingRotations.Num())
	{
		bAcqReady = false;
		return;
	}
	CurrentIndex = FMath::Clamp(Index, 0, PendingPositions.Num() - 1);
	SetActorLocationAndRotation(
		PendingPositions[CurrentIndex], PendingRotations[CurrentIndex]);

	bAcqReady = true;
}

void AFlashPawn::GetCurrentPath(
	TArray<FVector>& Positions, TArray<FRotator>& Rotations) const
{
	Positions = PendingPositions;
	Rotations = PendingRotations;
}

void AFlashPawn::BeginPlay()
{
	Super::BeginPlay();
	if (!Path)
	{
		if (UWorld* World = GetWorld())
		{
			Path = World->SpawnActor<AVCCSimPath>();
		}
	}
}

void AFlashPawn::Tick(float DeltaSeconds)
{
	Super::Tick(DeltaSeconds);
	if (bUseTarget && bUsePath)
	{
		UE_LOG(LogFlashPawn, Warning, TEXT("AFlashPawn::Tick: "
			"Both Target and Path are being used!"));
		return;
	}
	if (bUseTarget)
	{
		SetActorLocationAndRotation(TargetLocation, TargetRotation);
		bAcqReady = true;
		bUseTarget = false;
	}
	if (bUsePath && bMoveReady)
	{
		if (Path && CurrentPathIndex < Path->GetNumberOfSplinePoints())
		{
			SetActorLocationAndRotation(
				Path->GetLocationAtSplinePoint(CurrentPathIndex),
				Path->GetRotationAtSplinePoint(CurrentPathIndex));
			CurrentPathIndex++;
			bAcqReady = true;
			bMoveReady = false;
		}
		else
		{
			bUsePath = false;
		}
	}
}
