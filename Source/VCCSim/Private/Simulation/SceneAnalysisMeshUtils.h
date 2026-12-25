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
#include "ProceduralMeshComponent.h"

namespace VCCSimSceneAnalysis
{
    inline void AppendBoxMesh(
        const FVector& BoxMin,
        const FVector& BoxMax,
        const FColor& Color,
        bool bCornerNormals,
        TArray<FVector>& Vertices,
        TArray<int32>& Triangles,
        TArray<FVector>& Normals,
        TArray<FVector2D>& UV0,
        TArray<FColor>& VertexColors,
        TArray<FProcMeshTangent>& Tangents)
    {
        const int32 Base = Vertices.Num();

        Vertices.Add(FVector(BoxMin.X, BoxMin.Y, BoxMin.Z)); // 0: bottom left back
        Vertices.Add(FVector(BoxMax.X, BoxMin.Y, BoxMin.Z)); // 1: bottom right back
        Vertices.Add(FVector(BoxMax.X, BoxMax.Y, BoxMin.Z)); // 2: bottom right front
        Vertices.Add(FVector(BoxMin.X, BoxMax.Y, BoxMin.Z)); // 3: bottom left front
        Vertices.Add(FVector(BoxMin.X, BoxMin.Y, BoxMax.Z)); // 4: top left back
        Vertices.Add(FVector(BoxMax.X, BoxMin.Y, BoxMax.Z)); // 5: top right back
        Vertices.Add(FVector(BoxMax.X, BoxMax.Y, BoxMax.Z)); // 6: top right front
        Vertices.Add(FVector(BoxMin.X, BoxMax.Y, BoxMax.Z)); // 7: top left front

        for (int32 i = 0; i < 8; ++i)
        {
            VertexColors.Add(Color);
            Tangents.Add(FProcMeshTangent(1, 0, 0));
        }

        UV0.Add(FVector2D(0, 0));
        UV0.Add(FVector2D(1, 0));
        UV0.Add(FVector2D(1, 1));
        UV0.Add(FVector2D(0, 1));
        UV0.Add(FVector2D(0, 0));
        UV0.Add(FVector2D(1, 0));
        UV0.Add(FVector2D(1, 1));
        UV0.Add(FVector2D(0, 1));

        if (bCornerNormals)
        {
            Normals.Add(FVector(-1, -1, -1).GetSafeNormal());
            Normals.Add(FVector(1, -1, -1).GetSafeNormal());
            Normals.Add(FVector(1, 1, -1).GetSafeNormal());
            Normals.Add(FVector(-1, 1, -1).GetSafeNormal());
            Normals.Add(FVector(-1, -1, 1).GetSafeNormal());
            Normals.Add(FVector(1, -1, 1).GetSafeNormal());
            Normals.Add(FVector(1, 1, 1).GetSafeNormal());
            Normals.Add(FVector(-1, 1, 1).GetSafeNormal());
        }
        else
        {
            Normals.Add(FVector(0, 0, -1));
            Normals.Add(FVector(0, 0, -1));
            Normals.Add(FVector(0, 0, -1));
            Normals.Add(FVector(0, 0, -1));
            Normals.Add(FVector(0, 0, 1));
            Normals.Add(FVector(0, 0, 1));
            Normals.Add(FVector(0, 0, 1));
            Normals.Add(FVector(0, 0, 1));
        }

        static constexpr int32 BoxIndices[36] = {
            0, 1, 2,  0, 2, 3, // Bottom
            4, 6, 5,  4, 7, 6, // Top
            3, 2, 6,  3, 6, 7, // Front
            0, 5, 1,  0, 4, 5, // Back
            0, 3, 7,  0, 7, 4, // Left
            1, 6, 2,  1, 5, 6  // Right
        };
        for (int32 Offset : BoxIndices)
        {
            Triangles.Add(Base + Offset);
        }
    }
}
