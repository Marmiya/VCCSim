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
#include "Async/AsyncWork.h"

struct FDCPoint;

class VCCSIM_API FAsyncImageSaveTask : public FNonAbandonableTask
{
public:
    FAsyncImageSaveTask(
       const TArray<FColor>& InPixels,
       FIntPoint InSize, const FString& InFilePath)
       : Pixels(InPixels)
       , Size(InSize)
       , FilePath(InFilePath)
    {}

    void DoWork();

    FORCEINLINE TStatId GetStatId() const
    {
       RETURN_QUICK_DECLARE_CYCLE_STAT(FAsyncImageSaveTask,
          STATGROUP_ThreadPoolAsyncTasks);
    }

private:
    TArray<FColor> Pixels;
    FIntPoint Size;
    FString FilePath;
};

class VCCSIM_API FAsyncDepthSaveTask : public FNonAbandonableTask
{
public:
    FAsyncDepthSaveTask(
        const TArray<float>& InDepthPixels,
        FIntPoint InSize, 
        const FString& InFilePath)
        : DepthPixels(InDepthPixels)
        , Size(InSize)
        , FilePath(InFilePath)
    {}

    void DoWork();

    FORCEINLINE TStatId GetStatId() const
    {
        RETURN_QUICK_DECLARE_CYCLE_STAT(FAsyncDepth16SaveTask,
           STATGROUP_ThreadPoolAsyncTasks);
    }

private:
    TArray<float> DepthPixels;
    FIntPoint Size;
    FString FilePath;
};

class VCCSIM_API FAsyncDepthEXRSaveTask : public FNonAbandonableTask
{
public:
    FAsyncDepthEXRSaveTask(
        const TArray<float>& InDepthMeters,
        FIntPoint InSize,
        const FString& InFilePath)
        : DepthMeters(InDepthMeters)
        , Size(InSize)
        , FilePath(InFilePath)
    {}

    void DoWork();

    FORCEINLINE TStatId GetStatId() const
    {
        RETURN_QUICK_DECLARE_CYCLE_STAT(FAsyncDepthEXRSaveTask,
           STATGROUP_ThreadPoolAsyncTasks);
    }

private:
    TArray<float> DepthMeters;
    FIntPoint Size;
    FString FilePath;
};

class FAsyncPLYSaveTask : public FNonAbandonableTask
{
public:
    FAsyncPLYSaveTask(const TArray<FDCPoint>& InPointCloud, const FString& InFilePath)
        : PointCloud(InPointCloud)
        , FilePath(InFilePath)
    {
    }

    void DoWork();
    
    FORCEINLINE TStatId GetStatId() const
    {
        RETURN_QUICK_DECLARE_CYCLE_STAT(FAsyncPLYSaveTask,
            STATGROUP_ThreadPoolAsyncTasks);
    }

private:
    TArray<FDCPoint> PointCloud;
    FString FilePath;
};

class VCCSIM_API FAsyncEXRSaveTask : public FNonAbandonableTask
{
public:
    FAsyncEXRSaveTask(
        const TArray<FFloat16Color>& InPixels,
        FIntPoint InSize,
        const FString& InFilePath)
        : Pixels(InPixels)
        , Size(InSize)
        , FilePath(InFilePath)
    {}

    void DoWork();

    FORCEINLINE TStatId GetStatId() const
    {
        RETURN_QUICK_DECLARE_CYCLE_STAT(FAsyncEXRSaveTask,
           STATGROUP_ThreadPoolAsyncTasks);
    }

private:
    TArray<FFloat16Color> Pixels;
    FIntPoint Size;
    FString FilePath;
};

class VCCSIM_API FAsyncMatProps16SaveTask : public FNonAbandonableTask
{
public:
    FAsyncMatProps16SaveTask(
        const TArray<FFloat16Color>& InPixels,
        FIntPoint InSize,
        const FString& InFilePath)
        : Pixels(InPixels)
        , Size(InSize)
        , FilePath(InFilePath)
    {}

    void DoWork();

    FORCEINLINE TStatId GetStatId() const
    {
        RETURN_QUICK_DECLARE_CYCLE_STAT(FAsyncMatProps16SaveTask,
           STATGROUP_ThreadPoolAsyncTasks);
    }

private:
    TArray<FFloat16Color> Pixels;
    FIntPoint Size;
    FString FilePath;
};

class VCCSIM_API FAsyncDepthVisualSaveTask : public FNonAbandonableTask
{
public:
    FAsyncDepthVisualSaveTask(
        const TArray<float>& InDepthData,
        FIntPoint InSize,
        const FString& InFilePath)
        : DepthData(InDepthData)
        , Size(InSize)
        , FilePath(InFilePath)
    {}

    void DoWork();

    FORCEINLINE TStatId GetStatId() const
    {
        RETURN_QUICK_DECLARE_CYCLE_STAT(FAsyncDepthVisualSaveTask,
           STATGROUP_ThreadPoolAsyncTasks);
    }

private:
    void CalculateDynamicRange(float& OutMinRange, float& OutMaxRange) const;

    TArray<float> DepthData;
    FIntPoint Size;
    FString FilePath;
};

class VCCSIM_API FAsyncNormalVisualSaveTask : public FNonAbandonableTask
{
public:
    FAsyncNormalVisualSaveTask(
        const TArray<FLinearColor>& InNormalPixels,
        FIntPoint InSize,
        const FString& InFilePath)
        : NormalPixels(InNormalPixels)
        , Size(InSize)
        , FilePath(InFilePath)
    {}

    void DoWork();

    FORCEINLINE TStatId GetStatId() const
    {
        RETURN_QUICK_DECLARE_CYCLE_STAT(FAsyncNormalVisualSaveTask,
           STATGROUP_ThreadPoolAsyncTasks);
    }

private:
    TArray<FLinearColor> NormalPixels;
    FIntPoint Size;
    FString FilePath;
};