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
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU Affero General Public License for more details.
*
* You should have received a copy of the GNU Affero General Public License
* along with this program. If not, see <https://www.gnu.org/licenses/>.
*/

#include "Editor/Panels/VCCSimPanelPointCloud.h"
#include "Utils/VCCSimUIHelpers.h"
#include "Misc/Paths.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Layout/SWrapBox.h"
#include "Widgets/SBoxPanel.h"
#include "Widgets/Text/STextBlock.h"

TSharedRef<SWidget> FVCCSimPanelPointCloud::CreatePointCloudPanel()
{
    return FVCCSimUIHelpers::CreateCollapsibleCard(
        TEXT("Point Cloud Visualization"),
        SNew(SVerticalBox)

        // Status readout well
        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            FVCCSimUIHelpers::CreateWell(
                SNew(SVerticalBox)
                + SVerticalBox::Slot().AutoHeight().Padding(FMargin(0.f, 0.f, 0.f, 3.f))
                [
                    SAssignNew(PointCloudStatusText, STextBlock)
                    .Font(FVCCSimUIHelpers::FontMono())
                    .ColorAndOpacity(FVCCSimUIHelpers::ColorTextPrimary())
                    .Text_Lambda([this]()
                    {
                        if (!PointCloudMgr || !PointCloudMgr->IsLoaded())
                        {
                            return FText::FromString(TEXT("No point cloud loaded"));
                        }
                        return FText::FromString(FString::Printf(TEXT("%s (%d pts)"),
                            *FPaths::GetBaseFilename(PointCloudMgr->GetLoadedPath()),
                            PointCloudMgr->GetPointCount()));
                    })
                ]
                + SVerticalBox::Slot().AutoHeight()
                [
                    SNew(SHorizontalBox)
                    + SHorizontalBox::Slot().FillWidth(1.f)
                    [
                        SAssignNew(PointCloudColorStatusText, STextBlock)
                        .Font(FVCCSimUIHelpers::FontMicroLabel())
                        .ColorAndOpacity_Lambda([this]()
                        {
                            return FSlateColor((PointCloudMgr && PointCloudMgr->HasColors())
                                ? FVCCSimUIHelpers::ColorSuccess()
                                : FVCCSimUIHelpers::ColorTextMuted());
                        })
                        .Text_Lambda([this]()
                        {
                            return FText::FromString((PointCloudMgr && PointCloudMgr->HasColors())
                                ? TEXT("● Colors") : TEXT("○ No Colors"));
                        })
                    ]
                    + SHorizontalBox::Slot().FillWidth(1.f)
                    [
                        SAssignNew(PointCloudNormalStatusText, STextBlock)
                        .Font(FVCCSimUIHelpers::FontMicroLabel())
                        .ColorAndOpacity_Lambda([this]()
                        {
                            return FSlateColor((PointCloudMgr && PointCloudMgr->HasNormals())
                                ? FVCCSimUIHelpers::ColorAccent()
                                : FVCCSimUIHelpers::ColorTextMuted());
                        })
                        .Text_Lambda([this]()
                        {
                            return FText::FromString((PointCloudMgr && PointCloudMgr->HasNormals())
                                ? TEXT("● Normals") : TEXT("○ No Normals"));
                        })
                    ]
                ],
                FMargin(8.f, 6.f))
        ]

        // Display toggles
        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            CreatePointCloudNormalControls()
        ]

        // Actions
        + SVerticalBox::Slot()
        .AutoHeight()
        [
            CreatePointCloudButtons()
        ],
        bPointCloudSectionExpanded,
        FVCCSimUIHelpers::CreateStatusBadge(
            [this]()
            {
                if (!PointCloudMgr || !PointCloudMgr->IsLoaded())
                    return FText::FromString(TEXT("Empty"));
                return FText::FromString(FString::Printf(TEXT("%d pts"), PointCloudMgr->GetPointCount()));
            },
            [this]()
            {
                return (PointCloudMgr && PointCloudMgr->IsLoaded())
                    ? FVCCSimUIHelpers::ColorAccent()
                    : FVCCSimUIHelpers::ColorTextMuted();
            }));
}

TSharedRef<SWidget> FVCCSimPanelPointCloud::CreatePointCloudButtons()
{
    return SNew(SHorizontalBox)
        + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(0.f, 0.f, 3.f, 0.f))
        [
            FVCCSimUIHelpers::CreateDynamicButton(
                []() { return FText::FromString(TEXT("Load PLY")); },
                FVCCSimUIHelpers::GetSecondaryButtonStyle(),
                [this]() { return OnLoadPointCloudClicked(); },
                nullptr,
                TEXT("Load a .ply point cloud file"),
                FMargin(6.f, 4.f),
                &LoadPointCloudButton)
        ]
        + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(1.5f, 0.f))
        [
            FVCCSimUIHelpers::CreateDynamicButton(
                [this]()
                {
                    return FText::FromString((PointCloudMgr && PointCloudMgr->IsVisualized())
                        ? TEXT("Hide") : TEXT("Show"));
                },
                FVCCSimUIHelpers::GetPrimaryButtonStyle(),
                [this]() { return OnTogglePointCloudVisualizationClicked(); },
                [this]() { return PointCloudMgr && PointCloudMgr->IsLoaded(); },
                TEXT("Toggle point cloud rendering in the viewport"),
                FMargin(6.f, 4.f),
                &VisualizePointCloudButton)
        ]
        + SHorizontalBox::Slot().FillWidth(0.8f).Padding(FMargin(3.f, 0.f, 0.f, 0.f))
        [
            FVCCSimUIHelpers::CreateActionButton(
                TEXT("Clear"),
                FVCCSimUIHelpers::GetDangerButtonStyle(),
                [this]() { return OnClearPointCloudClicked(); },
                [this]() { return PointCloudMgr && PointCloudMgr->IsLoaded(); },
                TEXT("Unload and clear point cloud visualization"),
                FMargin(6.f, 4.f))
        ];
}

TSharedRef<SWidget> FVCCSimPanelPointCloud::CreatePointCloudNormalControls()
{
    return SNew(SWrapBox)
        .UseAllottedSize(true)
        .InnerSlotPadding(FVector2D(6.f, 5.f))
        + SWrapBox::Slot()
        [
            FVCCSimUIHelpers::CreateToggleChip(
                TEXT("Show Colors"),
                TEXT("Render vertex colors from the loaded point cloud"),
                [this]() { return bShowColors; },
                [this]() { OnShowColorsChanged(bShowColors ? ECheckBoxState::Unchecked : ECheckBoxState::Checked); },
                [this]() { return PointCloudMgr && PointCloudMgr->IsLoaded() && PointCloudMgr->HasColors(); })
        ]
        + SWrapBox::Slot()
        [
            FVCCSimUIHelpers::CreateToggleChip(
                TEXT("Show Normals"),
                TEXT("Render surface normals from the loaded point cloud"),
                [this]() { return bShowNormals; },
                [this]() { OnShowNormalsChanged(bShowNormals ? ECheckBoxState::Unchecked : ECheckBoxState::Checked); },
                [this]() { return PointCloudMgr && PointCloudMgr->IsLoaded() && PointCloudMgr->HasNormals(); })
        ];
}
