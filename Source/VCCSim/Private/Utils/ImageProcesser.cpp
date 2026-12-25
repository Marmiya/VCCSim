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

#include "Utils/ImageProcesser.h"
#include "ImageUtils.h"
#include "IImageWrapper.h"
#include "IImageWrapperModule.h"

DEFINE_LOG_CATEGORY_STATIC(LogImageProcesser, Log, All);

void FAsyncImageSaveTask::DoWork()
{
    if (Size.X <= 0 || Size.Y <= 0 || Pixels.Num() != Size.X * Size.Y)
    {
        UE_LOG(LogImageProcesser, Error, TEXT("PNG save size mismatch for %s (got %d pixels, expected %dx%d)"),
            *FilePath, Pixels.Num(), Size.X, Size.Y);
        return;
    }

    TArray64<uint8> CompressedBitmap;
    FImageUtils::PNGCompressImageArray(Size.X, Size.Y, Pixels,
       CompressedBitmap);

    if (!FFileHelper::SaveArrayToFile(CompressedBitmap, *FilePath))
    {
       UE_LOG(LogImageProcesser, Error, TEXT("Failed to save image to file: %s"), *FilePath);
    }
}

void FAsyncDepthSaveTask::DoWork()
{
    if (Size.X <= 0 || Size.Y <= 0 || DepthPixels.Num() != Size.X * Size.Y) return;

    TArray<uint16> DepthData16;
    DepthData16.Reserve(DepthPixels.Num());

    for (const float& DepthPixel : DepthPixels)
    {
        const float SafeVal = FMath::IsFinite(DepthPixel)
            ? FMath::Clamp(DepthPixel, 0.0f, 65535.0f)
            : 65535.0f;
        const uint16 Depth16 = static_cast<uint16>(FMath::RoundToInt(SafeVal));
        DepthData16.Add(Depth16);
    }
    
    // Get preloaded image wrapper module (safe from worker threads)
    IImageWrapperModule& ImageWrapperModule =
        FModuleManager::GetModuleChecked<IImageWrapperModule>(FName("ImageWrapper"));
    TSharedPtr<IImageWrapper> ImageWrapper =
        ImageWrapperModule.CreateImageWrapper(EImageFormat::PNG);
    
    if (ImageWrapper.IsValid())
    {
        // Convert uint16 array to uint8 array for image wrapper (little endian)
        TArray<uint8> RawData;
        RawData.Reserve(DepthData16.Num() * 2);
        
        for (uint16 Value : DepthData16)
        {
            RawData.Add(Value & 0xFF);        // Low byte
            RawData.Add((Value >> 8) & 0xFF); // High byte
        }
        
        if (ImageWrapper->SetRaw(
            RawData.GetData(), 
            RawData.Num(), 
            Size.X, 
            Size.Y, 
            ERGBFormat::Gray, 
            16
        ))
        {
            // Get compressed PNG data
            TArray64<uint8> CompressedData = ImageWrapper->GetCompressed();
            
            // Save to file
            if (!FFileHelper::SaveArrayToFile(CompressedData, *FilePath))
            {
                UE_LOG(LogImageProcesser, Error, TEXT("Failed to save 16-bit depth "
                                            "image to file: %s"), *FilePath);
            }
        }
        else
        {
            UE_LOG(LogImageProcesser, Error, TEXT("Failed to set raw data for 16-bit "
                                        "depth image: %s"), *FilePath);
        }
    }
    else
    {
        UE_LOG(LogImageProcesser, Error, TEXT("Failed to create PNG image wrapper "
                                    "for 16-bit depth saving"));
    }
}

void FAsyncDepthEXRSaveTask::DoWork()
{
    if (DepthMeters.IsEmpty()) return;

    FImage Image;
    Image.Init(Size.X, Size.Y, ERawImageFormat::R32F);
    TArrayView64<float> ImageData = Image.AsR32F();

    if (ImageData.Num() != DepthMeters.Num())
    {
        UE_LOG(LogImageProcesser, Error, TEXT("Depth EXR size mismatch: Expected %lld, got %d"),
            ImageData.Num(), DepthMeters.Num());
        return;
    }

    FMemory::Memcpy(ImageData.GetData(), DepthMeters.GetData(), DepthMeters.Num() * sizeof(float));

    IImageWrapperModule& ImageWrapperModule =
        FModuleManager::GetModuleChecked<IImageWrapperModule>(FName("ImageWrapper"));

    TArray64<uint8> CompressedData;
    if (ImageWrapperModule.CompressImage(CompressedData, EImageFormat::EXR, Image, 100)
        && CompressedData.Num() > 0)
    {
        if (!FFileHelper::SaveArrayToFile(CompressedData, *FilePath))
        {
            UE_LOG(LogImageProcesser, Error, TEXT("Failed to save depth EXR to file: %s"), *FilePath);
        }
    }
    else
    {
        UE_LOG(LogImageProcesser, Error, TEXT("Failed to compress depth to EXR: %s"), *FilePath);
    }
}

void FAsyncMatProps16SaveTask::DoWork()
{
    if (Size.X <= 0 || Size.Y <= 0 || Pixels.Num() != Size.X * Size.Y) return;

    TArray<uint8> RawData;
    RawData.Reserve(Pixels.Num() * 4 * 2);

    auto AppendChannel16 = [&RawData](float Value)
    {
        const float Clamped = FMath::IsFinite(Value) ? FMath::Clamp(Value, 0.0f, 1.0f) : 0.0f;
        const uint16 V = static_cast<uint16>(FMath::RoundToInt(Clamped * 65535.0f));
        RawData.Add(V & 0xFF);
        RawData.Add((V >> 8) & 0xFF);
    };

    // M_MatPropsCapture renders standard glTF ORM (R=occlusion, G=roughness,
    // B=metallic); stored verbatim.
    for (const FFloat16Color& Pixel : Pixels)
    {
        AppendChannel16(Pixel.R.GetFloat());
        AppendChannel16(Pixel.G.GetFloat());
        AppendChannel16(Pixel.B.GetFloat());
        AppendChannel16(1.0f);
    }

    IImageWrapperModule& ImageWrapperModule =
        FModuleManager::GetModuleChecked<IImageWrapperModule>(FName("ImageWrapper"));
    TSharedPtr<IImageWrapper> ImageWrapper =
        ImageWrapperModule.CreateImageWrapper(EImageFormat::PNG);

    if (!ImageWrapper.IsValid())
    {
        UE_LOG(LogImageProcesser, Error, TEXT("Failed to create PNG image wrapper "
                                    "for 16-bit material properties saving"));
        return;
    }

    if (ImageWrapper->SetRaw(
        RawData.GetData(),
        RawData.Num(),
        Size.X,
        Size.Y,
        ERGBFormat::RGBA,
        16
    ))
    {
        TArray64<uint8> CompressedData = ImageWrapper->GetCompressed();
        if (!FFileHelper::SaveArrayToFile(CompressedData, *FilePath))
        {
            UE_LOG(LogImageProcesser, Error, TEXT("Failed to save 16-bit material "
                                        "properties image to file: %s"), *FilePath);
        }
    }
    else
    {
        UE_LOG(LogImageProcesser, Error, TEXT("Failed to set raw data for 16-bit "
                                    "material properties image: %s"), *FilePath);
    }
}

void FAsyncEXRSaveTask::DoWork()
{
    // Use modern UE image API with FImage
    FImage Image;
    // Assertion failed: Format == ERawImageFormat::RGBA16F if we use RGBA32F and then call AsRGBA16F
    Image.Init(Size.X, Size.Y, ERawImageFormat::RGBA16F);

    // Convert FFloat16Color to FImage data
    TArrayView64<FFloat16Color> ImageData = Image.AsRGBA16F();

    if (ImageData.Num() != Pixels.Num())
    {
        UE_LOG(LogImageProcesser, Error, TEXT("Image data size mismatch: Expected %lld, got %d"),
            ImageData.Num(), Pixels.Num());
        return;
    }

    for (int32 i = 0; i < Pixels.Num(); ++i)
    {
        ImageData[i] = Pixels[i];
    }

    // Get preloaded image wrapper module (safe from worker threads)
    IImageWrapperModule& ImageWrapperModule =
        FModuleManager::GetModuleChecked<IImageWrapperModule>(FName("ImageWrapper"));

    // Compress image using modern API
    TArray64<uint8> CompressedData;
    bool bSuccess = ImageWrapperModule.CompressImage(
        CompressedData,
        EImageFormat::EXR,
        Image,
        100
    );

    if (bSuccess && CompressedData.Num() > 0)
    {
        // Save to file
        if (!FFileHelper::SaveArrayToFile(CompressedData, *FilePath))
        {
            UE_LOG(LogImageProcesser, Error, TEXT("Failed to save EXR image to file: %s"), *FilePath);
        }
    }
    else
    {
        UE_LOG(LogImageProcesser, Error, TEXT("Failed to compress image to EXR format: %s"), *FilePath);
    }
}